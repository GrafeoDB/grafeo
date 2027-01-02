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
//! - **Quads:** `Session::insert_rdf_quads` (#855) writes one call over several graphs as one
//!   SPARQL update does, and `Session::contains_rdf_quad` reads what the transaction sees.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main rdf_typed_triple_writes::
//! ```

#![cfg(all(feature = "sparql", feature = "triple-store"))]

use std::collections::BTreeSet;

use grafeo_common::utils::error::{Error, ErrorCode, Result};
use grafeo_core::graph::rdf::turtle::TurtleSerializer;
use grafeo_core::graph::rdf::{LatestUse, RdfView, Term, Triple};
use grafeo_engine::session::Session;
use grafeo_engine::{Config, GrafeoDB, RdfFormat};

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

    /// One call with quads of three graphs reports the events of the one SPARQL update that
    /// inserts them, in its order and at its epoch.
    #[test]
    fn the_quads_of_one_call_report_the_events_of_one_sparql_update() {
        let typed = GrafeoDB::with_config(Config::in_memory().with_cdc()).unwrap();
        assert_eq!(typed.session().insert_rdf_quads(quads()).unwrap(), 4);
        let by_sparql = GrafeoDB::with_config(Config::in_memory().with_cdc()).unwrap();
        sparql(&by_sparql.session(), &insert_data(&quads()));
        let events = triple_events(&typed);
        assert_eq!(events, triple_events(&by_sparql));
        assert_eq!(events.len(), 4, "{events:#?}");
    }
}

#[cfg(all(feature = "wal", feature = "grafeo-file"))]
mod wal_groups {
    use super::*;
    use std::path::{Path, PathBuf};

    use grafeo_common::storage::log_record::{LogRecord, read_log_records};
    use grafeo_engine::config::DurabilityMode;
    use grafeo_storage::wal::{ScanOptions, WalScan, list_wal_directory};

    fn wal_dir(path: &Path) -> PathBuf {
        let mut sidecar = path.as_os_str().to_owned();
        sidecar.push(".wal");
        PathBuf::from(sidecar)
    }

    /// The triple records of each WAL group of `db`, open at `path`, that has any. The file's id
    /// comes from the open database, whose lock keeps Windows from reading the file.
    fn triple_groups(db: &GrafeoDB, path: &Path) -> Vec<Vec<LogRecord>> {
        let database_id = db.file_manager().unwrap().database_id();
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

        let groups = triple_groups(&typed, &typed_path);
        assert_eq!(groups, triple_groups(&by_sparql, &sparql_path));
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

    /// One call with quads of three graphs is one WAL group, with the records the one SPARQL
    /// update that inserts them logs.
    #[test]
    fn the_quads_of_one_call_are_one_group() {
        let dir = tempfile::tempdir().unwrap();
        let typed_path = dir.path().join("typed.grafeo");
        let sparql_path = dir.path().join("sparql.grafeo");
        let typed = open(&typed_path);
        assert_eq!(typed.session().insert_rdf_quads(quads()).unwrap(), 4);
        let by_sparql = open(&sparql_path);
        sparql(&by_sparql.session(), &insert_data(&quads()));

        let groups = triple_groups(&typed, &typed_path);
        assert_eq!(groups, triple_groups(&by_sparql, &sparql_path));
        assert_eq!(
            groups.iter().map(Vec::len).collect::<Vec<_>>(),
            [4],
            "{groups:#?}"
        );
        assert_eq!(held(&typed), held(&by_sparql));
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
            db.file_manager().unwrap().copy_to(&copy).unwrap();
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

// ---------------------------------------------------------------------------
// The calls beside SPARQL: the same change by SPARQL on a second database is the oracle
// ---------------------------------------------------------------------------

const PARIS: &str = "http://ex.org/paris";
const BERLIN: &str = "http://ex.org/berlin";

fn knows(subject: &str, object: &str) -> Triple {
    triple(subject, "knows", iri(object))
}

/// How a test writes: by the typed calls, or the same change by SPARQL.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Way {
    Typed,
    Sparql,
}

const WAYS: [Way; 2] = [Way::Typed, Way::Sparql];

impl Way {
    fn insert(self, session: &Session, graph: Option<&str>, triples: &[Triple]) -> Result<()> {
        match self {
            Self::Typed => session.insert_triples(graph, triples.to_vec()).map(drop),
            Self::Sparql => session
                .execute_sparql(&data("INSERT", graph, triples))
                .map(drop),
        }
    }

    fn delete(self, session: &Session, graph: Option<&str>, triples: &[Triple]) -> Result<()> {
        match self {
            Self::Typed => session.delete_triples(graph, triples).map(drop),
            Self::Sparql => session
                .execute_sparql(&data("DELETE", graph, triples))
                .map(drop),
        }
    }
}

/// `INSERT DATA` or `DELETE DATA` of `triples`; a triple displays as N-Triples.
fn data(verb: &str, graph: Option<&str>, triples: &[Triple]) -> String {
    let triples: Vec<String> = triples.iter().map(ToString::to_string).collect();
    let triples = triples.join(" ");
    match graph {
        Some(graph) => format!("{verb} DATA {{ GRAPH <{graph}> {{ {triples} }} }}"),
        None => format!("{verb} DATA {{ {triples} }}"),
    }
}

/// Quads of the default graph and two named graphs, in turns, with one of them twice.
#[cfg(any(feature = "cdc", all(feature = "wal", feature = "grafeo-file")))]
fn quads() -> Vec<(Option<&'static str>, Triple)> {
    vec![
        (Some(PARIS), knows("mia", "jules")),
        (None, knows("mia", "jules")),
        (Some(BERLIN), knows("hans", "jules")),
        (Some(PARIS), knows("mia", "jules")),
        (Some(PARIS), knows("vincent", "jules")),
    ]
}

/// The one `INSERT DATA` of `quads`, in their order.
#[cfg(any(feature = "cdc", all(feature = "wal", feature = "grafeo-file")))]
fn insert_data(quads: &[(Option<&str>, Triple)]) -> String {
    let quads: Vec<String> = quads
        .iter()
        .map(|(graph, triple)| match graph {
            Some(graph) => format!("GRAPH <{graph}> {{ {triple} }}"),
            None => triple.to_string(),
        })
        .collect();
    format!("INSERT DATA {{ {} }}", quads.join(" "))
}

/// The rows of `query` in `session`, sorted.
fn rows(session: &Session, query: &str) -> Vec<String> {
    let result = session.execute_sparql(query).unwrap();
    let mut rows: Vec<String> = result.rows().iter().map(|row| format!("{row:?}")).collect();
    rows.sort();
    rows
}

/// Every triple SPARQL in `session` reads: those of the default graph, then those of the others.
fn read(session: &Session) -> [Vec<String>; 2] {
    [
        "SELECT ?s ?p ?o WHERE { ?s ?p ?o }",
        "SELECT ?g ?s ?p ?o WHERE { GRAPH ?g { ?s ?p ?o } }",
    ]
    .map(|query| rows(session, query))
}

/// Every triple the store holds, with its graph (`-` for the default one), and its graphs' names.
fn stored(db: &GrafeoDB) -> (BTreeSet<String>, Vec<String>) {
    let view = RdfView::latest(LatestUse::Test);
    let store = db.rdf_store();
    let mut all: BTreeSet<String> = store
        .triples(&view)
        .iter()
        .map(|triple| format!("- {triple}"))
        .collect();
    let mut graphs = store.graph_names(&view);
    graphs.sort();
    for name in &graphs {
        let graph = store.graph_latest(name).unwrap();
        all.extend(
            graph
                .triples(&view)
                .iter()
                .map(|triple| format!("{name} {triple}")),
        );
    }
    (all, graphs)
}

#[cfg(feature = "cdc")]
/// Triples of every kind of object but a blank node, whose label SPARQL does not keep.
fn every_kind() -> Vec<Triple> {
    const INTEGER: &str = "http://www.w3.org/2001/XMLSchema#integer";

    let is = |object: Term| Triple::new(iri("richard"), iri("is"), object);
    vec![
        knows("richard", "jared"),
        is(Term::literal("Richard")),
        is(Term::literal("")),
        is(Term::literal("a \"quote\", a \\ and\na line, \u{1f600}")),
        is(Term::lang_literal("Richard", "en")),
        is(Term::lang_literal("Richard", "nl-BE")),
        is(Term::typed_literal("26", INTEGER)),
        is(Term::typed_literal("026", INTEGER)),
        is(Term::typed_literal("26", "http://ex.org/age")),
        Triple::new(iri("Zo\u{eb}"), iri("knows"), iri("richard")),
    ]
}

#[cfg(feature = "cdc")]
/// The statements of the comparison: the graph, whether they insert, and their triples.
fn statements() -> Vec<(Option<&'static str>, bool, Vec<Triple>)> {
    let all = every_kind();
    let hans = knows("hans", "shosanna");
    vec![
        (None, true, all.clone()),
        (Some(PARIS), true, all[..4].to_vec()),
        // One is there, one is there twice.
        (
            None,
            true,
            vec![all[0].clone(), knows("mia", "jules"), knows("mia", "jules")],
        ),
        (Some(BERLIN), true, vec![hans.clone()]),
        // One is named twice, one is not there.
        (
            None,
            false,
            vec![
                all[1].clone(),
                all[1].clone(),
                knows("nobody", "jules"),
                all[6].clone(),
            ],
        ),
        (Some(PARIS), false, all[..2].to_vec()),
        (Some(BERLIN), false, vec![hans.clone()]),
        (Some("http://ex.org/nowhere"), false, vec![hans]),
        (None, true, vec![all[1].clone()]),
    ]
}

/// The same inserts and deletes leave the same triples, graphs and change events, each statement
/// on its own and all of them in one transaction, which reads each before its commit.
#[cfg(feature = "cdc")]
#[test]
fn the_calls_change_what_the_same_sparql_updates_change() {
    for in_one in [false, true] {
        let [typed, sparql] = WAYS.map(|way| {
            let db = GrafeoDB::with_config(Config::in_memory().with_cdc()).unwrap();
            let mut session = db.session();
            way.insert(&session, None, &[knows("mia", "vincent")])
                .unwrap();
            if in_one {
                session.begin_transaction().unwrap();
            }
            let mut reads = Vec::new();
            for (graph, inserts, triples) in statements() {
                if inserts {
                    way.insert(&session, graph, &triples).unwrap();
                } else {
                    way.delete(&session, graph, &triples).unwrap();
                }
                reads.push(read(&session));
            }
            if in_one {
                session.commit().unwrap();
            }
            let events: Vec<_> = db
                .changes_between(grafeo_common::types::EpochId::new(0), db.current_epoch())
                .unwrap()
                .into_iter()
                .map(|event| {
                    (
                        event.epoch,
                        format!("{:?} {:?}", event.kind, event.entity_id),
                        event.triple_subject,
                        event.triple_predicate,
                        event.triple_object,
                        event.triple_graph,
                    )
                })
                .collect();
            (reads, stored(&db), events, db.current_epoch())
        });
        assert!(typed.2.len() > 5, "{} events", typed.2.len());
        assert_eq!(typed, sparql, "in one transaction: {in_one}");
    }
}

/// The counts are of the triples that changed, as the transaction sees them: not a repeated one,
/// not an insert of one that is there, not a delete of one that is not. What a transaction undoes
/// itself gives no change event.
#[cfg(feature = "cdc")]
#[test]
fn the_counts_are_of_the_triples_that_changed() {
    for graph in [None, Some(PARIS)] {
        let db = GrafeoDB::with_config(Config::in_memory().with_cdc()).unwrap();
        let mut session = db.session();
        let (mia, jules) = (knows("mia", "jules"), knows("jules", "vincent"));
        let insert = |session: &Session, triples: &[&Triple], what: &str, count: usize| {
            let triples = triples.iter().map(|&triple| triple.clone());
            let inserted = session.insert_triples(graph, triples).unwrap();
            assert_eq!(inserted, count, "{graph:?}: insert {what}");
        };
        let delete = |session: &Session, triples: &[&Triple], what: &str, count: usize| {
            let triples: Vec<Triple> = triples.iter().map(|&triple| triple.clone()).collect();
            let deleted = session.delete_triples(graph, &triples).unwrap();
            assert_eq!(deleted, count, "{graph:?}: delete {what}");
        };
        insert(&session, &[&mia, &mia], "a repeated one", 1);
        insert(&session, &[&mia, &jules], "one there, one new", 1);
        insert(&session, &[&mia], "one there", 0);
        delete(&session, &[&jules, &jules], "one named twice", 1);
        delete(&session, &[&jules], "one not there", 0);

        let events = |db: &GrafeoDB| {
            db.changes_between(grafeo_common::types::EpochId::new(0), db.current_epoch())
                .unwrap()
                .len()
        };
        let before = events(&db);
        session.begin_transaction().unwrap();
        insert(&session, &[&jules], "a new one, in a transaction", 1);
        insert(&session, &[&jules], "one it inserted", 0);
        delete(&session, &[&jules, &mia], "its own and a committed one", 2);
        delete(&session, &[&jules, &mia], "both again", 0);
        insert(&session, &[&mia], "one it deleted", 1);
        session.commit().unwrap();
        assert_eq!(events(&db), before, "{graph:?}: a net nothing");
        assert_eq!(stored(&db).0.len(), 1, "{graph:?}");
    }
}

/// A delete from a graph that is not there counts nothing and does not create it. An insert
/// creates its graph, but not one without a name.
#[test]
fn an_insert_creates_its_graph_and_a_delete_does_not() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let triple = [knows("mia", "jules")];
    assert_eq!(session.delete_triples(Some(PARIS), &triple).unwrap(), 0);
    assert_eq!(stored(&db).1, [""; 0], "no graph after a delete");
    session
        .insert_triples(Some(""), triple.to_vec())
        .expect_err("a new graph without a name");
    assert_eq!(stored(&db).1, [""; 0], "no graph after a refused insert");
    let inserted = session.insert_triples(Some(PARIS), triple.to_vec());
    assert_eq!(inserted.unwrap(), 1);
    assert_eq!(stored(&db).1, [PARIS]);
}

/// A blank node keeps its label, so its triples are found by value: in the transaction, in a later
/// one, and after a reopen. The same label in two calls is one node.
#[cfg(all(feature = "wal", feature = "grafeo-file"))]
#[test]
fn a_blank_node_is_found_by_its_label() {
    let nucleus = || Term::blank("nucleus");
    let triples = [
        Triple::new(nucleus(), iri("made_by"), iri("hooli")),
        Triple::new(iri("gavin"), iri("owns"), nucleus()),
        Triple::new(nucleus(), iri("near"), Term::blank("b0")),
    ];
    for reopen in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("labels.grafeo");
        let mut db = GrafeoDB::open(&path).unwrap();
        for graph in [None, Some(PARIS)] {
            let what = format!("{graph:?}, reopened: {reopen}");
            let mut session = db.session();
            session.begin_transaction().unwrap();
            let first = session.insert_triples(graph, triples[..1].to_vec());
            assert_eq!(first.unwrap(), 1, "{what}");
            let all = session.insert_triples(graph, triples.to_vec());
            assert_eq!(all.unwrap(), 2, "{what}");
            let deleted = session.delete_triples(graph, &triples[1..2]);
            assert_eq!(deleted.unwrap(), 1, "{what}: in the transaction");
            let again = session.insert_triples(graph, triples[1..2].to_vec());
            assert_eq!(again.unwrap(), 1, "{what}");
            session.commit().unwrap();
        }
        let made_by = rows(
            &db.session(),
            "SELECT ?o WHERE { <http://ex.org/gavin> <http://ex.org/owns> ?n . \
             ?n <http://ex.org/made_by> ?o }",
        );
        assert_eq!(made_by.len(), 1, "one node, so a join finds both triples");
        if reopen {
            db.close().unwrap();
            drop(db);
            db = GrafeoDB::open(&path).unwrap();
        }
        for graph in [None, Some(PARIS)] {
            let deleted = db.session().delete_triples(graph, &triples).unwrap();
            assert_eq!(deleted, 3, "{graph:?}, reopened: {reopen}");
        }
        assert_eq!(stored(&db).0.len(), 0, "reopened: {reopen}");
        db.close().unwrap();
    }
}

/// A triple that is no RDF triple fails the whole call with an error that says so, wherever it
/// stands in the batch, and the triple beside it is not written. A transaction keeps what it did
/// before and goes on.
#[test]
fn an_invalid_triple_fails_the_whole_call() {
    let (there, new) = (knows("mia", "jules"), knows("jules", "vincent"));
    let shapes = [
        (
            "a literal subject",
            Triple::new_unchecked(Term::literal("Mia"), iri("knows"), iri("jules")),
        ),
        (
            "a blank predicate",
            Triple::new_unchecked(iri("mia"), Term::blank("knows"), iri("jules")),
        ),
        (
            "a literal predicate",
            Triple::new_unchecked(iri("mia"), Term::literal("knows"), iri("jules")),
        ),
    ];
    for (shape, invalid) in &shapes {
        for bits in 0..8 {
            let [inserts, first, in_transaction] = [1, 2, 4].map(|bit| bits & bit != 0);
            let what = format!(
                "{shape}, insert: {inserts}, first: {first}, in a transaction: {in_transaction}"
            );
            let db = GrafeoDB::new_in_memory();
            let mut session = db.session();
            session.insert_triples(None, vec![there.clone()]).unwrap();
            if in_transaction {
                session.begin_transaction().unwrap();
                session
                    .insert_triples(Some(PARIS), vec![there.clone()])
                    .unwrap();
            }
            // Alone, the valid one would change the store.
            let valid = if inserts { &new } else { &there };
            let mut batch = vec![valid.clone(), invalid.clone()];
            if first {
                batch.reverse();
            }
            let outcome = if inserts {
                session.insert_triples(None, batch)
            } else {
                session.delete_triples(None, &batch)
            };
            let error = outcome.expect_err(&what);
            assert!(matches!(error, Error::InvalidValue(_)), "{what}: {error:?}");
            assert!(
                error.to_string().contains("nothing was written"),
                "{what}: {error}"
            );
            let mut want = vec![format!("- {there}")];
            if in_transaction {
                let next = session.insert_triples(Some(BERLIN), vec![there.clone()]);
                assert_eq!(next.unwrap(), 1, "{what}: the transaction goes on");
                session.commit().unwrap();
                want.extend([PARIS, BERLIN].map(|graph| format!("{graph} {there}")));
            }
            assert_eq!(stored(&db).0, want.into_iter().collect(), "{what}");
        }
    }
}

/// A session that may not write, that reads at an earlier epoch or whose database is closed
/// refuses the calls as it refuses an `INSERT` of GQL, with a batch without triples too.
#[cfg(feature = "gql")]
#[test]
fn a_session_that_may_not_write_refuses_the_calls() {
    let kinds: [(&str, fn(&GrafeoDB) -> Session); 5] = [
        ("a read-only session", GrafeoDB::session_read_only),
        ("a reading role", |db| {
            db.session_with_role(grafeo_engine::auth::Role::ReadOnly)
        }),
        ("a read-only transaction", |db| {
            let session = db.session();
            session.execute("START TRANSACTION READ ONLY").unwrap();
            session
        }),
        ("an earlier epoch", |db| {
            let session = db.session();
            session.set_viewing_epoch(db.current_epoch());
            session
        }),
        ("a closed database", |db| {
            let session = db.session();
            db.close().unwrap();
            session
        }),
    ];
    let there = [knows("mia", "jules")];
    for (kind, opened) in kinds {
        let db = GrafeoDB::new_in_memory();
        Way::Sparql.insert(&db.session(), None, &there).unwrap();
        let session = opened(&db);
        let want = session
            .execute("INSERT (:Person)")
            .expect_err(kind)
            .error_code();
        for verb in ["INSERT", "DELETE"] {
            session
                .execute_sparql(&data(verb, None, &there))
                .expect_err(kind);
            for triples in [&there[..], &[]] {
                let what = format!("{kind}, {verb} of {} triples", triples.len());
                let got = if verb == "INSERT" {
                    session.insert_triples(None, triples.to_vec())
                } else {
                    session.delete_triples(None, triples)
                };
                let got = got.expect_err(&what);
                assert_eq!(got.error_code(), want, "{what}: {got}");
            }
        }
    }
}

/// A closed session pulls nothing from the caller's iterator, which may have no end.
#[test]
fn a_closed_session_pulls_no_triple() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    db.close().unwrap();
    let pulled = std::cell::Cell::new(0);
    let triples = || {
        std::iter::repeat_with(|| {
            pulled.set(pulled.get() + 1);
            alix_knows_gus()
        })
        .take(3)
    };
    for (call, result) in [
        ("triples", session.insert_triples(None, triples())),
        (
            "quads",
            session.insert_rdf_quads(triples().map(|triple| (Some(PEOPLE), triple))),
        ),
    ] {
        let error = result.expect_err(call);
        assert_eq!(error.error_code().as_str(), "GRAFEO-T007", "{call}");
    }
    assert_eq!(pulled.get(), 0);
}

/// A batch without triples changes nothing and creates no graph.
#[test]
fn an_empty_batch_changes_nothing() {
    let db = GrafeoDB::new_in_memory();
    let mut session = db.session();
    for in_transaction in [false, true] {
        if in_transaction {
            session.begin_transaction().unwrap();
        }
        for graph in [None, Some(PARIS)] {
            assert_eq!(session.insert_triples(graph, Vec::new()).unwrap(), 0);
            assert_eq!(session.delete_triples(graph, &[]).unwrap(), 0);
        }
        if in_transaction {
            session.commit().unwrap();
        }
        assert_eq!(stored(&db), (BTreeSet::new(), Vec::new()));
    }
}

/// Two transactions that change one triple conflict as the same SPARQL updates do, with
/// `GRAFEO-T001`, and the second leaves nothing.
#[test]
fn two_transactions_on_one_triple_conflict() {
    let there = [knows("mia", "jules")];
    let new = [knows("jules", "vincent")];
    // What the first and the second do to the triple: inserts (true) and deletes.
    let pairs: [(&[Triple], &[bool], &[bool]); 4] = [
        (&there, &[false], &[false]),
        (&there, &[false], &[false, true]),
        (&new, &[true], &[true]),
        (&new, &[true], &[true, false]),
    ];
    for graph in [None, Some(PARIS)] {
        let mut conflicts = 0;
        for (triple, first, second) in pairs {
            let [typed, sparql] = WAYS.map(|way| {
                let db = GrafeoDB::new_in_memory();
                way.insert(&db.session(), graph, &there).unwrap();
                let mut sessions = [db.session(), db.session()];
                for session in &mut sessions {
                    session.begin_transaction().unwrap();
                }
                let mut outcome = Ok(());
                for (session, steps) in sessions.iter().zip([first, second]) {
                    for &inserts in steps {
                        outcome = outcome.and_then(|()| {
                            if inserts {
                                way.insert(session, graph, triple)
                            } else {
                                way.delete(session, graph, triple)
                            }
                        });
                    }
                }
                for session in &mut sessions {
                    outcome = outcome.and_then(|()| session.commit().map(drop));
                }
                drop(sessions);
                (outcome.map_err(|error| error.error_code()), stored(&db))
            });
            assert_eq!(
                typed, sparql,
                "{graph:?}, {triple:?}: {first:?}, {second:?}"
            );
            conflicts += usize::from(typed.0 == Err(ErrorCode::TransactionConflict));
        }
        assert!(conflicts >= 2, "{graph:?}: {conflicts} conflicts");
    }
}

/// A checkpoint beside a transaction with typed writes, then a crash: the reopened database has
/// what committed, before the checkpoint and after it, and nothing of the open transaction.
#[cfg(all(feature = "wal", feature = "grafeo-file"))]
#[test]
fn a_checkpoint_and_a_crash_keep_the_committed_writes_only() {
    let blank = Triple::new(Term::blank("b0"), iri("knows"), iri("jules"));
    let [mia, hans, vincent] = ["mia", "hans", "vincent"].map(|name| [knows(name, "jules")]);
    let (_dir, db) = crate::common::replay::reopened_after_crash(
        &grafeo_common::test_path!("a_checkpoint_and_a_crash_keep_the_committed_writes_only"),
        |path| GrafeoDB::open(path).unwrap(),
        |db| {
            let session = db.session();
            for graph in [None, Some(PARIS)] {
                let both = [mia.clone(), hans.clone()].concat();
                session.insert_triples(graph, both).unwrap();
            }
            // Open until the process exits.
            let mut open = db.session();
            open.begin_transaction().unwrap();
            for graph in [None, Some(PARIS), Some(BERLIN)] {
                open.insert_triples(graph, vincent.to_vec()).unwrap();
                open.delete_triples(graph, &mia).unwrap();
            }
            db.wal_checkpoint().unwrap();
            session.insert_triples(None, vec![blank.clone()]).unwrap();
            session.delete_triples(Some(PARIS), &hans).unwrap();
            std::mem::forget(open);
        },
    );
    let want = [
        format!("- {}", mia[0]),
        format!("- {}", hans[0]),
        format!("- {blank}"),
        format!("{PARIS} {}", mia[0]),
    ];
    assert_eq!(stored(&db), (want.into(), vec![PARIS.to_string()]));
    db.close().unwrap();
}

/// After a graph operation in the same transaction the calls write on what it left, as SPARQL
/// does: read before the commit and after it.
#[test]
fn the_calls_write_on_what_a_graph_operation_left() {
    const ROME: &str = "http://ex.org/rome";

    let [mia, hans] = ["mia", "hans"].map(|name| [knows(name, "jules")]);
    for operation in [
        "CLEAR GRAPH <http://ex.org/paris>",
        "CLEAR DEFAULT",
        "CLEAR ALL",
        "DROP GRAPH <http://ex.org/paris>",
        "DROP ALL",
        "CREATE GRAPH <http://ex.org/rome>",
        "COPY <http://ex.org/paris> TO <http://ex.org/berlin>",
        "COPY DEFAULT TO <http://ex.org/rome>",
        "MOVE <http://ex.org/paris> TO <http://ex.org/rome>",
        "ADD <http://ex.org/paris> TO DEFAULT",
    ] {
        let [typed, sparql] = WAYS.map(|way| {
            let db = GrafeoDB::new_in_memory();
            let mut session = db.session();
            for (graph, triple) in [
                (None, &mia),
                (Some(PARIS), &mia),
                (Some(PARIS), &hans),
                (Some(BERLIN), &hans),
            ] {
                Way::Sparql.insert(&session, graph, triple).unwrap();
            }
            session.begin_transaction().unwrap();
            session.execute_sparql(operation).unwrap();
            let mut reads = vec![read(&session)];
            for graph in [None, Some(PARIS), Some(BERLIN), Some(ROME)] {
                // One the operation may have taken or brought, and a new one.
                let both = [mia[0].clone(), knows("vincent", "jules")];
                way.insert(&session, graph, &both).unwrap();
                reads.push(read(&session));
                way.delete(&session, graph, &hans).unwrap();
                reads.push(read(&session));
            }
            session.commit().unwrap();
            (reads, stored(&db))
        });
        assert_eq!(typed, sparql, "{operation}");
    }
}

/// After a `DROP GRAPH` in the open transaction, `contains_rdf_quad` finds no quad of the graph
/// but one the transaction wrote since; another session still finds the dropped ones, and so does
/// this one after the rollback.
#[test]
fn a_quad_of_a_graph_dropped_in_the_transaction_is_not_contained() {
    let db = GrafeoDB::new_in_memory();
    let mut session = db.session();
    let other = db.session();
    let [mia, hans] = ["mia", "hans"].map(|name| knows(name, "jules"));
    session
        .insert_rdf_quads([None, Some(PARIS), Some(BERLIN)].map(|graph| (graph, mia.clone())))
        .unwrap();
    let contains =
        |session: &Session, graph, triple| session.contains_rdf_quad(graph, triple).unwrap();

    session.begin_transaction().unwrap();
    sparql(&session, "DROP GRAPH ex:paris");
    assert!(!contains(&session, Some(PARIS), &mia), "dropped");
    assert!(contains(&session, None, &mia), "the default graph");
    assert!(contains(&session, Some(BERLIN), &mia), "another graph");
    assert!(contains(&other, Some(PARIS), &mia), "not committed");

    session
        .insert_rdf_quads([(Some(PARIS), hans.clone())])
        .unwrap();
    assert!(contains(&session, Some(PARIS), &hans), "written since");
    assert!(!contains(&session, Some(PARIS), &mia), "still dropped");

    session.rollback().unwrap();
    assert!(contains(&session, Some(PARIS), &mia), "rolled back");
    assert!(!contains(&session, Some(PARIS), &hans), "rolled back");
}

/// A triple read from one database and written to another is written by its terms: the ids it
/// carries are of the database it came from. SPARQL in the transaction reads it by a scan, by its
/// subject and by its object, and reads the same after the commit.
#[test]
fn a_triple_of_another_database_is_written_by_its_terms() {
    let source = GrafeoDB::new_in_memory();
    let there = [knows("monica", "laurie"), knows("richard", "jared")];
    Way::Sparql.insert(&source.session(), None, &there).unwrap();
    let foreign: Vec<Triple> = source
        .rdf_store()
        .triples(&RdfView::latest(LatestUse::Test))
        .iter()
        .map(|triple| Triple::clone(triple))
        .collect();
    assert_eq!(foreign.len(), 2);
    assert!(
        foreign.iter().all(|triple| triple.ids().is_some()),
        "they carry the source's ids"
    );

    for graph in [None, Some(PARIS)] {
        let reads = |session: &Session| {
            let mut reads = read(session).to_vec();
            for pattern in [
                "<http://ex.org/richard> ?p ?x",
                "?x ?p <http://ex.org/jared>",
                "<http://ex.org/gavin> ?p ?x",
                "?x ?p <http://ex.org/dinesh>",
            ] {
                let pattern = match graph {
                    Some(graph) => format!("GRAPH <{graph}> {{ {pattern} }}"),
                    None => pattern.to_string(),
                };
                reads.push(rows(
                    session,
                    &format!("SELECT ?x ?p WHERE {{ {pattern} }}"),
                ));
            }
            reads
        };
        let [typed, sparql] = WAYS.map(|way| {
            // Other terms under the same ids.
            let db = GrafeoDB::new_in_memory();
            let mut session = db.session();
            let own = [knows("gavin", "hooli"), knows("gilfoyle", "dinesh")];
            way.insert(&session, None, &own).unwrap();
            session.begin_transaction().unwrap();
            way.insert(&session, graph, &foreign).unwrap();
            let pending = reads(&session);
            session.commit().unwrap();
            let committed = reads(&session);
            session.begin_transaction().unwrap();
            way.delete(&session, graph, &foreign[..1]).unwrap();
            let deleted = reads(&session);
            session.commit().unwrap();
            (pending, committed, deleted, stored(&db))
        });
        assert_eq!(typed, sparql, "{graph:?}");
        assert_eq!(typed.0, typed.1, "{graph:?}: before and after the commit");
    }
}

/// `count` triples, each with a subject of its own.
fn many(prefix: &str, count: usize) -> Vec<Triple> {
    (0..count)
        .map(|i| knows(&format!("{prefix}{i}"), "hooli"))
        .collect()
}

/// A write that meets the memory limit halfway fails with `GRAFEO-S001` and leaves nothing of
/// itself, its reservation neither: the transaction keeps what it did before, and takes a small
/// write that it takes at the same limit without the refused one. A SPARQL update does the same.
/// The write is refused many times: one refusal that keeps a part of its memory can go unseen.
///
/// The limit is searched for, from what the loaded database holds: the first ones at which the
/// small write fits and the large one does not.
#[test]
fn a_write_refused_at_the_memory_limit_gives_its_memory_back() {
    const HELD: usize = 5_000;
    const SMALL: usize = 100;
    const REFUSALS: usize = 20;
    const STEP: usize = 64 * 1024;

    let load = |limit: usize| {
        let db = GrafeoDB::with_config(Config::in_memory().with_memory_limit(limit)).unwrap();
        let loaded = db.batch_insert_rdf(many("employee", HELD));
        loaded.is_ok().then_some(db)
    };
    let held = load(1 << 30)
        .unwrap()
        .buffer_manager()
        .stats()
        .total_allocated;
    let count = |session: &Session| rows(session, "SELECT (COUNT(*) AS ?n) WHERE { ?s ?p ?o }");
    let small = many("new", SMALL);
    let mut wrong = Vec::new();
    for way in WAYS {
        for (inserts, large) in [(true, many("other", HELD)), (false, many("employee", HELD))] {
            let mut refused = 0;
            for limit in (1..=64).map(|step| held + step * STEP) {
                let what = format!("{way:?}, insert: {inserts}, {} over", limit - held);
                let Some(db) = load(limit) else { continue };
                let mut session = db.session();
                session.begin_transaction().unwrap();
                if way.insert(&session, None, &small).is_err() {
                    continue;
                }
                session.rollback().unwrap();

                session.begin_transaction().unwrap();
                let first = [knows("mia", "jules")];
                way.insert(&session, Some(PARIS), &first).unwrap();
                let before = count(&session);
                let write = || {
                    if inserts {
                        way.insert(&session, None, &large)
                    } else {
                        way.delete(&session, None, &large)
                    }
                };
                if write().is_ok() {
                    break;
                }
                for _ in 1..REFUSALS {
                    let error = write().expect_err(&what);
                    assert_eq!(
                        error.error_code(),
                        ErrorCode::StorageFull,
                        "{what}: {error}"
                    );
                }
                assert_eq!(
                    count(&session),
                    before,
                    "{what}: nothing of the refused write"
                );
                match way.insert(&session, None, &small) {
                    Ok(()) => {
                        session.commit().unwrap();
                        assert_eq!(stored(&db).0.len(), HELD + SMALL + 1, "{what}");
                    }
                    Err(error) => wrong.push(format!("{what}: the small write: {error}")),
                }
                refused += 1;
                if refused == 3 {
                    break;
                }
            }
            if refused == 0 {
                wrong.push(format!(
                    "{way:?}, insert: {inserts}: at no limit was the large write refused alone"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

/// The default graph's triples by value, each blank node as one (a reader gives blank nodes
/// labels of its own; each triple here has at most one).
fn by_value(db: &GrafeoDB) -> BTreeSet<String> {
    let name = |term: &Term| {
        if term.is_blank_node() {
            "_:#".to_string()
        } else {
            format!("{term:?}")
        }
    };
    db.rdf_store()
        .triples(&RdfView::latest(LatestUse::Test))
        .iter()
        .map(|t| {
            format!(
                "{} {} {}",
                name(t.subject()),
                name(t.predicate()),
                name(t.object())
            )
        })
        .collect()
}

/// Every triple both calls take, an export writes so that a load reads it back by value, as
/// N-Triples and as Turtle: an IRI with `>`, a space or a backslash, a label with a space or a
/// `:`. The calls take what 0.6.3 took; only `insert_triples` refuses a malformed language tag,
/// which no document can hold.
#[test]
fn an_inserted_triple_is_read_back_from_its_export() {
    let with = |place: &str, text: &str| {
        let odd = format!("http://ex.org/a{text}b");
        let label = format!("a{text}b");
        let [s, p, o] = [iri("mia"), iri("knows"), iri("jules")];
        match place {
            "subject" => Triple::new(Term::iri(odd), p, o),
            "predicate" => Triple::new(s, Term::iri(odd), o),
            "object" => Triple::new(s, p, Term::iri(odd)),
            "datatype" => Triple::new(s, p, Term::typed_literal("1", odd)),
            "language" => Triple::new(s, p, Term::lang_literal("Mia", label)),
            "subject label" => Triple::new(Term::blank(label), p, o),
            "object label" => Triple::new(s, p, Term::blank(label)),
            _ => Triple::new(s, p, Term::literal(label)),
        }
    };
    let texts = [
        "", "-", " ", ">", "<", "\"", "\\", "\n", "\r", "\t", "{", "|", ".", "\\u0041", "\u{e9}",
        "@", ":",
    ];
    let mut wrong = Vec::new();
    for place in [
        "subject",
        "predicate",
        "object",
        "datatype",
        "language",
        "subject label",
        "object label",
        "value",
    ] {
        for text in texts {
            let triple = with(place, text);
            let no_tag = place == "language"
                && !grafeo_common::types::rdf::is_language_tag(&format!("a{text}b"));
            for typed in [true, false] {
                let what = format!("{place} with {text:?}, insert_triples: {typed}");
                let db = GrafeoDB::new_in_memory();
                let outcome = if typed {
                    db.session().insert_triples(None, vec![triple.clone()])
                } else {
                    db.batch_insert_rdf(vec![triple.clone()])
                };
                if typed && no_tag {
                    assert!(
                        matches!(outcome, Err(Error::InvalidValue(_))),
                        "{what}: {outcome:?}"
                    );
                    assert!(held(&db).is_empty(), "{what}: nothing is written");
                    continue;
                }
                assert_eq!(outcome.unwrap(), 1, "{what}");
                if no_tag {
                    // A tag has no escape: no document holds this one.
                    continue;
                }
                let triples = db.rdf_store().triples(&RdfView::latest(LatestUse::Test));
                let documents = [
                    (RdfFormat::NTriples, db.rdf_store().to_nquads().unwrap()),
                    (
                        RdfFormat::Turtle,
                        TurtleSerializer::new().to_string(&triples).unwrap(),
                    ),
                ];
                for (format, document) in documents {
                    let copy = GrafeoDB::new_in_memory();
                    let read = copy.load_rdf_text(&document, format, None);
                    if !matches!(read, Ok(1)) || by_value(&copy) != by_value(&db) {
                        wrong.push(format!("{what}: {format:?} {document:?}: {read:?}"));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));

    // A graph's name is written with its escapes in the N-Quads export.
    let db = GrafeoDB::new_in_memory();
    let name = "http://ex.org/a>b";
    assert_eq!(
        db.session()
            .insert_triples(Some(name), [knows("mia", "jules")])
            .unwrap(),
        1
    );
    let document = db.rdf_store().to_nquads().unwrap();
    assert!(
        document.contains(" <http://ex.org/a\\u003Eb> .\n"),
        "{document}"
    );
}

/// A document that 0.6.3 loads still loads: an IRI that a `\\u` escape gives a `>` or a
/// backslash, and the export writes it back with the escape.
#[test]
fn a_document_with_escaped_iris_loads_and_exports_as_it_was() {
    let document = "<http://ex.org/a\\u003Eb> <http://ex.org/knows> <http://ex.org/x\\u005Cy> .\n";
    let db = GrafeoDB::new_in_memory();
    assert_eq!(
        db.load_rdf_text(document, RdfFormat::NTriples, None)
            .unwrap(),
        1
    );
    let odd = Triple::new(
        Term::iri("http://ex.org/a>b"),
        iri("knows"),
        Term::iri("http://ex.org/x\\y"),
    );
    assert_eq!(
        by_value(&db),
        BTreeSet::from([format!(
            "{:?} {:?} {:?}",
            odd.subject(),
            odd.predicate(),
            odd.object()
        )])
    );
    assert_eq!(db.rdf_store().to_nquads().unwrap(), document);
    let session = db.session();
    assert_eq!(session.delete_triples(None, &[odd]).unwrap(), 1);
}
