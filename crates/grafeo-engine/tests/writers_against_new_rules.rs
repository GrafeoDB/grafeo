//! A commit whose writes were checked before a rule changed is checked again against every kind of
//! rule, for every statement that tightens one; and a new rule on endpoints reads the edges there.
//!
//! Tests first: today the recheck reads only required properties and uniqueness, and only a new
//! type or constraint makes a commit recheck at all, so these commits go through and a committed
//! row breaks a committed rule.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main writers_against_new_rules::
//! ```

use grafeo_common::utils::gqlstatus::GqlStatus;
use grafeo_engine::GrafeoDB;
use grafeo_engine::session::Session;

fn run_all(session: &Session, statements: &[&str]) {
    for statement in statements {
        session
            .execute(statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
    }
}

fn count(session: &Session, query: &str) -> usize {
    session.execute(query).unwrap().rows().len()
}

/// Opens a writer on `graph`, writes `write`, runs `rule` from another session, and returns the
/// database with the writer's commit failing as a rule's violation, and its write gone.
fn the_commit_fails(setup: &[&str], graph: Option<&str>, write: &str, rule: &str, rows: &str) {
    let db = GrafeoDB::new_in_memory();
    run_all(&db.session(), setup);
    let mut writer = db.session();
    if let Some(graph) = graph {
        writer.execute(&format!("USE GRAPH {graph}")).unwrap();
    }
    writer.begin_transaction().unwrap();
    writer
        .execute(write)
        .unwrap_or_else(|error| panic!("{write}: {error}"));
    db.session()
        .execute(rule)
        .unwrap_or_else(|error| panic!("{rule}: {error}"));
    let error = writer
        .commit()
        .expect_err(&format!("{write}, then {rule}: the commit went through"));
    assert_eq!(GqlStatus::from(&error).as_str(), "G2000", "{rule}: {error}");
    assert_eq!(count(&writer, rows), 0, "{rule}: the write stays");
}

// ---------------------------------------------------------------------------
// What the recheck reads (catalog/mod.rs:2738)
// ---------------------------------------------------------------------------

#[test]
fn a_value_of_another_type_than_a_new_rule_fails_the_commit() {
    the_commit_fails(
        &[],
        None,
        "INSERT (:City {size: 'large'})",
        "CREATE NODE TYPE City (size INT64)",
        "MATCH (c:City) RETURN c.size",
    );
}

#[test]
fn an_edge_value_of_another_type_than_a_new_rule_fails_the_commit() {
    the_commit_fails(
        &[],
        None,
        "INSERT (:City)-[:ROAD {km: 'far'}]->(:City)",
        "CREATE EDGE TYPE ROAD (km INT64)",
        "MATCH ()-[r:ROAD]->() RETURN r.km",
    );
}

#[test]
fn an_edge_between_ends_a_new_rule_refuses_fails_the_commit() {
    the_commit_fails(
        &[],
        None,
        "INSERT (:Town)-[:ROAD]->(:Town)",
        "CREATE EDGE TYPE ROAD CONNECTING (City) TO (City)",
        "MATCH ()-[r:ROAD]->() RETURN id(r)",
    );
}

/// A closed type: the property is undeclared once the type takes it away.
#[test]
fn a_property_a_new_rule_no_longer_declares_fails_the_commit() {
    the_commit_fails(
        &[
            "CREATE NODE TYPE City (name STRING, size INT64)",
            "CREATE GRAPH TYPE atlas (NODE TYPE City)",
            "CREATE GRAPH maps TYPED atlas",
        ],
        Some("maps"),
        "INSERT (:City {name: 'Paris', size: 3})",
        "ALTER NODE TYPE City DROP PROPERTY size",
        "MATCH (c:City) RETURN c.name",
    );
}

// ---------------------------------------------------------------------------
// What makes a commit recheck (catalog/mod.rs:45)
// ---------------------------------------------------------------------------

#[test]
fn a_new_required_property_of_a_node_type_fails_the_commit() {
    the_commit_fails(
        &["CREATE NODE TYPE City (name STRING)"],
        None,
        "INSERT (:City {name: 'Paris'})",
        "ALTER NODE TYPE City ADD PROPERTY size INTEGER NOT NULL",
        "MATCH (c:City) RETURN c.name",
    );
}

#[test]
fn a_new_required_property_of_an_edge_type_fails_the_commit() {
    the_commit_fails(
        &["CREATE EDGE TYPE ROAD (km INTEGER)"],
        None,
        "INSERT (:City)-[:ROAD {km: 3}]->(:City)",
        "ALTER EDGE TYPE ROAD ADD PROPERTY toll INTEGER NOT NULL",
        "MATCH ()-[r:ROAD]->() RETURN r.km",
    );
}

/// A label a closed graph type stops allowing: `ALTER GRAPH TYPE ... DROP NODE TYPE`.
#[test]
fn a_node_type_a_graph_type_stops_listing_fails_the_commit() {
    the_commit_fails(
        &[
            "CREATE NODE TYPE City (name STRING)",
            "CREATE NODE TYPE Town (name STRING)",
            "CREATE GRAPH TYPE atlas (NODE TYPE City, NODE TYPE Town)",
            "CREATE GRAPH maps TYPED atlas",
        ],
        Some("maps"),
        "INSERT (:City {name: 'Paris'})",
        "ALTER GRAPH TYPE atlas DROP NODE TYPE City",
        "MATCH (c:City) RETURN c.name",
    );
}

/// An edge type likewise.
#[test]
fn an_edge_type_a_graph_type_stops_listing_fails_the_commit() {
    the_commit_fails(
        &[
            "CREATE NODE TYPE City (name STRING)",
            "CREATE EDGE TYPE ROAD (km INT64)",
            "CREATE EDGE TYPE RAIL (km INT64)",
            "CREATE GRAPH TYPE atlas (NODE TYPE City, EDGE TYPE ROAD, EDGE TYPE RAIL)",
            "CREATE GRAPH maps TYPED atlas",
        ],
        Some("maps"),
        "INSERT (:City {name: 'Paris'})-[:ROAD {km: 3}]->(:City {name: 'Prague'})",
        "ALTER GRAPH TYPE atlas DROP EDGE TYPE ROAD",
        "MATCH ()-[r:ROAD]->() RETURN r.km",
    );
}

/// A type an open graph type starts listing: its rules now hold in the bound graph.
#[test]
fn a_type_an_open_graph_type_starts_listing_fails_the_commit() {
    the_commit_fails(
        &[
            "CREATE NODE TYPE Town (name STRING)",
            // Another graph type declares it inline, so no rule by label holds in the open graph
            // yet (a standalone type a graph type lists stays a rule by label, #764).
            "CREATE GRAPH TYPE elsewhere (NODE TYPE City (name STRING NOT NULL))",
            "CREATE GRAPH TYPE o {node_types: [Town], edge_types: [], open: true}",
            "CREATE GRAPH free TYPED o",
        ],
        Some("free"),
        "INSERT (:City {size: 3})",
        "ALTER GRAPH TYPE o ADD NODE TYPE City",
        "MATCH (c:City) RETURN c.size",
    );
}

/// A writer that meets each new rule commits: the recheck takes nothing it should not.
#[test]
fn a_writer_that_meets_the_new_rule_commits() {
    let db = GrafeoDB::new_in_memory();
    let mut writer = db.session();
    writer.begin_transaction().unwrap();
    writer
        .execute("INSERT (:City {name: 'Paris', size: 3})-[:ROAD {km: 3}]->(:City {name: 'Rome'})")
        .unwrap();
    let rules = db.session();
    run_all(
        &rules,
        &[
            "CREATE NODE TYPE City (name STRING, size INT64)",
            "CREATE EDGE TYPE ROAD CONNECTING (City) TO (City) (km INT64)",
        ],
    );
    writer.commit().unwrap();
    assert_eq!(count(&rules, "MATCH (:City)-[:ROAD]->(:City) RETURN 1"), 1);
}

// ---------------------------------------------------------------------------
// A rule on endpoints over the edges there (catalog/mod.rs:2890)
// ---------------------------------------------------------------------------

#[test]
fn endpoints_over_edges_that_break_them_are_refused() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    run_all(&session, &["INSERT (:City)-[:ROAD]->(:Town)"]);
    let error = session
        .execute("CREATE EDGE TYPE ROAD CONNECTING (Town) TO (Town)")
        .expect_err("an edge from a City is there");
    assert_eq!(GqlStatus::from(&error).as_str(), "G2000", "{error}");
    assert_eq!(count(&session, "SHOW EDGE TYPES"), 0, "leaves nothing");
    session
        .execute("INSERT (:City)-[:ROAD]->(:Town)")
        .unwrap_or_else(|error| panic!("no rule was left: {error}"));
}

#[test]
fn endpoints_over_edges_that_meet_them_are_accepted() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    run_all(
        &session,
        &[
            "INSERT (:City)-[:ROAD]->(:Town)",
            "CREATE EDGE TYPE ROAD CONNECTING (City) TO (Town)",
        ],
    );
    assert!(session.execute("INSERT (:Town)-[:ROAD]->(:City)").is_err());
}

#[test]
fn a_copy_into_a_typed_graph_checks_the_endpoints() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    run_all(
        &session,
        &[
            "CREATE GRAPH TYPE strict { (:City {name STRING})-[:ROAD]->(:City), (:Town {name STRING}) }",
            "CREATE GRAPH loose",
            "USE GRAPH loose",
            "INSERT (:Town {name: 'Delft'})-[:ROAD]->(:City {name: 'Paris'})",
            "USE GRAPH default",
        ],
    );
    let error = session
        .execute("CREATE GRAPH checked TYPED strict AS COPY OF loose")
        .expect_err("the edge starts at a Town");
    assert_eq!(GqlStatus::from(&error).as_str(), "G2000", "{error}");
}

// ---------------------------------------------------------------------------
// A vector index, which fixes what its property takes, and the batch calls
// ---------------------------------------------------------------------------

/// Writes made before a rule and committed after it, by a transaction and by
/// a batch call.
#[cfg(all(
    feature = "testing-statement-injection",
    feature = "vector-index",
    feature = "text-index"
))]
mod indexes_and_batches {
    use std::collections::HashMap;
    use std::sync::Arc;

    use grafeo_common::testing::commit_hook::after_next_data_write;
    use grafeo_common::types::{NodeId, PropertyKey, Value};
    use grafeo_common::utils::error::Result;
    use grafeo_engine::GrafeoDB;

    /// How an index on `:Doc(emb)` is made while the write is open.
    #[derive(Clone, Copy, Debug)]
    enum Index {
        Call,
        Statement,
        Transaction,
    }

    const INDEXES: [Index; 3] = [Index::Call, Index::Statement, Index::Transaction];

    impl Index {
        fn create(self, db: &GrafeoDB) {
            const STATEMENT: &str =
                "CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 2 METRIC 'cosine'";
            match self {
                Self::Call => db
                    .create_vector_index("Doc", "emb", Some(2), None, None, None, None)
                    .unwrap(),
                Self::Statement => {
                    db.execute(STATEMENT).unwrap();
                }
                Self::Transaction => {
                    let mut session = db.session();
                    session.begin_transaction().unwrap();
                    session.execute(STATEMENT).unwrap();
                    session.commit().unwrap();
                }
            }
        }
    }

    /// How the node is written: by a transaction that is open when `rule` runs,
    /// or by a batch call that has written it and not committed yet.
    #[derive(Clone, Copy, Debug)]
    enum Writer {
        Transaction,
        Batch,
    }

    const WRITERS: [Writer; 2] = [Writer::Transaction, Writer::Batch];

    impl Writer {
        fn write(
            self,
            db: &Arc<GrafeoDB>,
            properties: &[(&str, Value)],
            rule: impl FnOnce(&GrafeoDB) + Send + 'static,
        ) -> Result<()> {
            match self {
                Self::Transaction => {
                    let mut session = db.session();
                    session.begin_transaction().unwrap();
                    session
                        .create_node_with_props(&["Doc"], properties.iter().cloned())
                        .unwrap();
                    rule(db);
                    session.commit()
                }
                Self::Batch => {
                    let row: HashMap<PropertyKey, Value> = properties
                        .iter()
                        .map(|(key, value)| (PropertyKey::new(*key), value.clone()))
                        .collect();
                    let shared = Arc::clone(db);
                    after_next_data_write(move || {
                        let (done, finished) = std::sync::mpsc::channel();
                        let thread = std::thread::spawn(move || {
                            rule(&shared);
                            done.send(()).unwrap();
                        });
                        match finished.recv_timeout(std::time::Duration::from_secs(60)) {
                            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                                panic!("the rule waited for the batch");
                            }
                            _ => thread.join().unwrap(),
                        }
                        Ok(())
                    });
                    db.batch_create_nodes_with_props("Doc", vec![row]).map(drop)
                }
            }
        }
    }

    fn vector(values: &[f32]) -> Value {
        Value::Vector(values.into())
    }

    fn list(values: &[f64]) -> Value {
        Value::List(values.iter().copied().map(Value::Float64).collect())
    }

    /// A database with one indexable document.
    fn one_document() -> Arc<GrafeoDB> {
        let db = GrafeoDB::new_in_memory();
        db.execute("INSERT (:Doc {id: 1, emb: vector([1.0, 0.0])})")
            .unwrap();
        Arc::new(db)
    }

    fn nearest(db: &GrafeoDB) -> Vec<NodeId> {
        db.vector_search("Doc", "emb", &[0.0, 1.0], 10, None, None)
            .unwrap()
            .into_iter()
            .map(|(node, _)| node)
            .collect()
    }

    /// The refused write left nothing, and the next one commits.
    fn assert_only_the_document_is_left(db: &Arc<GrafeoDB>, writer: Writer, what: &str) {
        assert_eq!(db.node_count().unwrap(), 1, "{what}");
        writer
            .write(db, &[("id", Value::Int64(3))], |_| {})
            .unwrap_or_else(|error| panic!("{what}: the next write: {error}"));
        assert_eq!(db.node_count().unwrap(), 2, "{what}");
    }

    #[test]
    fn a_vector_the_new_index_cannot_take_is_refused() {
        for index in INDEXES {
            for writer in WRITERS {
                for (value, reason) in [
                    (vector(&[1.0, 0.0, 0.0]), "2 dimensions, got a vector of 3"),
                    (vector(&[f32::NAN, 0.0]), "cannot measure"),
                    (
                        Value::List([Value::Float64(1.0), Value::String("x".into())].into()),
                        "takes a list of numbers",
                    ),
                ] {
                    let what = format!("{index:?}, {writer:?}, {reason}");
                    let db = one_document();
                    let error = writer
                        .write(&db, &[("emb", value)], move |db| index.create(db))
                        .expect_err(&what)
                        .to_string();
                    assert!(error.contains(reason), "{what}: {error}");
                    assert_only_the_document_is_left(&db, writer, &what);
                }
            }
        }
    }

    /// A list the index takes as a vector would stay a list, and out of every
    /// search: the commit is a conflict, and run again it stores the vector.
    #[test]
    fn a_list_the_new_index_takes_is_a_conflict() {
        for index in INDEXES {
            for writer in WRITERS {
                let what = format!("{index:?}, {writer:?}");
                let db = one_document();
                let properties = [("emb", list(&[0.0, 1.0]))];
                let error = writer
                    .write(&db, &properties, move |db| index.create(db))
                    .expect_err(&what)
                    .to_string();
                assert!(error.contains("GRAFEO-T001"), "{what}: {error}");
                assert_eq!(db.node_count().unwrap(), 1, "{what}");

                writer.write(&db, &properties, |_| {}).unwrap();
                let found = nearest(&db);
                assert_eq!(found.len(), 2, "{what}");
                assert_eq!(
                    db.get_node(found[0]).unwrap().unwrap().get_property("emb"),
                    Some(&vector(&[0.0, 1.0])),
                    "{what}"
                );
            }
        }
    }

    /// A list of another size is refused as one written now is, not as a
    /// conflict: run again, it would fail again.
    #[test]
    fn a_list_of_another_size_is_refused() {
        for writer in WRITERS {
            let db = one_document();
            let error = writer
                .write(&db, &[("emb", list(&[0.0, 1.0, 0.0]))], |db| {
                    Index::Call.create(db);
                })
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("2 dimensions, got a vector of 3"),
                "{writer:?}: {error}"
            );
            assert_only_the_document_is_left(&db, writer, &format!("{writer:?}"));
        }
    }

    #[test]
    fn a_vector_the_new_index_takes_is_committed_and_found() {
        for index in INDEXES {
            for writer in WRITERS {
                let db = one_document();
                writer
                    .write(&db, &[("emb", vector(&[0.0, 1.0]))], move |db| {
                        index.create(db);
                    })
                    .unwrap_or_else(|error| panic!("{index:?}, {writer:?}: {error}"));
                assert_eq!(nearest(&db).len(), 2, "{index:?}, {writer:?}");
            }
        }
    }

    /// An index on another label or property, one that is dropped again, and the
    /// indexes that take any value refuse nothing.
    #[test]
    fn what_does_not_hold_the_write_refuses_nothing() {
        let others: [(&str, fn(&GrafeoDB)); 5] = [
            ("another label", |db| {
                db.execute("INSERT (:Page {emb: vector([1.0, 0.0])})")
                    .unwrap();
                db.create_vector_index("Page", "emb", Some(2), None, None, None, None)
                    .unwrap();
            }),
            ("another property", |db| {
                db.create_vector_index("Doc", "summary", Some(2), None, None, None, None)
                    .unwrap();
            }),
            ("dropped again", |db| {
                Index::Call.create(db);
                assert!(db.drop_vector_index("Doc", "emb").unwrap());
            }),
            ("a text index", |db| {
                db.create_text_index("Doc", "emb").unwrap();
            }),
            ("a property index", |db| {
                db.create_property_index("emb").unwrap();
            }),
        ];
        for (what, other) in others {
            for writer in WRITERS {
                for value in [vector(&[1.0, 0.0, 0.0]), list(&[0.0, 1.0])] {
                    writer
                        .write(&one_document(), &[("emb", value)], other)
                        .unwrap_or_else(|error| panic!("{what}, {writer:?}: {error}"));
                }
            }
        }
    }

    /// A type or a constraint made while the write is open holds for it.
    #[test]
    fn a_write_the_new_type_or_constraint_forbids_is_refused() {
        let rules = [
            "CREATE NODE TYPE Doc (id INT64, name STRING NOT NULL)",
            "CREATE CONSTRAINT doc_id FOR (d:Doc) ON (d.id) UNIQUE",
            "CREATE CONSTRAINT doc_name FOR (d:Doc) ON (d.name) NOT NULL",
        ];
        for rule in rules {
            for writer in WRITERS {
                let what = format!("{rule}, {writer:?}");
                let db = Arc::new(GrafeoDB::new_in_memory());
                db.execute("INSERT (:Doc {id: 1, name: 'Gavin'})").unwrap();
                let error = writer
                    .write(&db, &[("id", Value::Int64(1))], move |db| {
                        db.execute(rule).unwrap();
                    })
                    .expect_err(&what)
                    .to_string();
                assert!(error.contains("GRAFEO-V001"), "{what}: {error}");
                assert_eq!(db.node_count().unwrap(), 1, "{what}");
                writer
                    .write(
                        &db,
                        &[
                            ("id", Value::Int64(2)),
                            ("name", Value::String("Jared".into())),
                        ],
                        |_| {},
                    )
                    .unwrap_or_else(|error| panic!("{what}: the next write: {error}"));
            }
        }
    }
}
