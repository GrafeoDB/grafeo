//! A constraint belongs to the schema it is made in, as a type does.
//!
//! Tests first, from the ruling: made under a session schema it checks the writes in that schema
//! only, is listed and dropped there, and its name is free in every other schema. Made outside
//! every schema it holds there, which is also what a constraint of an older file means: the file
//! does not say in which schema it was made. Before, every constraint was checked outside the
//! schemas only, wherever it was made.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main constraints_in_a_schema::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_common::utils::GqlStatus;
use grafeo_engine::GrafeoDB;
use grafeo_engine::session::Session;

/// Each kind with two writes, the second of which breaks it.
const KINDS: [(&str, [&str; 2]); 3] = [
    ("UNIQUE", ["INSERT (:Stop {name: 'a'})"; 2]),
    ("NODE KEY", ["INSERT (:Stop {name: 'a'})"; 2]),
    (
        "NOT NULL",
        ["INSERT (:Stop {name: 'a'})", "INSERT (:Stop {k: 1})"],
    ),
];
const RULE: &str = "CREATE CONSTRAINT r FOR (n:Stop) ON (n.name) UNIQUE";

fn run(session: &Session, statements: &[&str]) {
    for statement in statements {
        session
            .execute(statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
    }
}

/// A database with the schemas `s` and `t`.
fn schemas() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    run(&db.session(), &["CREATE SCHEMA s", "CREATE SCHEMA t"]);
    db
}

/// Works in `schema` from here on, or outside every schema.
fn enter(session: &Session, schema: Option<&str>) {
    match schema {
        Some(schema) => run(session, &[&format!("SESSION SET SCHEMA {schema}")]),
        None => run(session, &["SESSION RESET SCHEMA"]),
    }
}

/// Whether the second of `writes` is refused where `session` works. Removes what they wrote.
fn holds(session: &Session, writes: [&str; 2]) -> bool {
    run(session, &[writes[0]]);
    let refused = match session.execute(writes[1]) {
        Ok(_) => false,
        Err(error) => {
            assert!(error.to_string().contains("GRAFEO-V001"), "{error}");
            true
        }
    };
    run(session, &["MATCH (n:Stop) DETACH DELETE n"]);
    refused
}

/// The names and labels `SHOW CONSTRAINTS` lists.
fn listed(session: &Session) -> Vec<[Value; 2]> {
    (session.execute("SHOW CONSTRAINTS").unwrap().rows().iter())
        .map(|row| [row[0].clone(), row[2].clone()])
        .collect()
}

fn named(name: &str) -> Vec<[Value; 2]> {
    vec![[Value::from(name), Value::from("Stop")]]
}

/// Three kinds, on a declared type and on a bare label, made in a schema and outside: each holds
/// and is listed where it was made, and nowhere else.
#[test]
fn it_holds_where_it_was_made() {
    for (kind, writes) in KINDS {
        for typed in [false, true] {
            for made in [Some("s"), None] {
                let db = schemas();
                let session = db.session();
                enter(&session, made);
                if typed {
                    run(&session, &["CREATE NODE TYPE Stop (name STRING, k INT64)"]);
                }
                run(
                    &session,
                    &[&format!(
                        "CREATE CONSTRAINT r FOR (n:Stop) ON (n.name) {kind}"
                    )],
                );
                for at in [Some("s"), Some("t"), None] {
                    enter(&session, at);
                    let case = format!("{kind}, typed: {typed}, made in {made:?}, at {at:?}");
                    assert_eq!(holds(&session, writes), at == made, "{case}");
                    let expected = if at == made { named("r") } else { Vec::new() };
                    assert_eq!(listed(&session), expected, "{case}");
                }
            }
        }
    }
}

/// Cypher's spelling and Cypher's writes, and a write through the direct API.
#[test]
fn cypher_and_the_direct_api_keep_to_the_schema() {
    let db = schemas();
    let session = db.session();
    enter(&session, Some("s"));
    session
        .execute_cypher("CREATE CONSTRAINT r FOR (n:Stop) REQUIRE n.name IS UNIQUE")
        .unwrap();
    for at in ["s", "t"] {
        enter(&session, Some(at));
        let create = "CREATE (:Stop {name: 'a'})";
        session.execute_cypher(create).unwrap();
        assert_eq!(session.execute_cypher(create).is_err(), at == "s", "{at}");
        let direct = session.create_node_with_props(&["Stop"], [("name", Value::from("a"))]);
        assert_eq!(direct.is_err(), at == "s", "{at}, direct");
    }
}

/// The graphs of the schema, made before the rule and after it, with and without a graph type.
#[test]
fn it_holds_in_every_graph_of_its_schema() {
    let db = schemas();
    let session = db.session();
    enter(&session, Some("s"));
    run(
        &session,
        &[
            "CREATE NODE TYPE Stop (name STRING)",
            "CREATE GRAPH TYPE stops (NODE TYPE Stop)",
            "CREATE GRAPH before",
            "CREATE GRAPH typed_before TYPED stops",
            RULE,
            "CREATE GRAPH after",
            "CREATE GRAPH typed_after TYPED stops",
        ],
    );
    for graph in ["before", "typed_before", "after", "typed_after"] {
        run(&session, &[&format!("SESSION SET GRAPH {graph}")]);
        assert!(holds(&session, KINDS[0].1), "{graph}");
    }
    enter(&session, Some("t"));
    run(
        &session,
        &["CREATE GRAPH before", "SESSION SET GRAPH before"],
    );
    assert!(!holds(&session, KINDS[0].1), "a graph of another schema");
}

/// Data is judged where the rule holds: duplicates in its schema refuse the constraint and leave
/// nothing, those of another schema or outside do not, also beside a type of the same name there.
#[test]
fn only_the_data_of_its_schema_refuses_it() {
    let twice = ["INSERT (:Stop {name: 'a'})"; 2];
    for (made, held) in [
        (Some("s"), Some("t")),
        (Some("s"), None),
        (None, Some("s")),
        (Some("s"), Some("s")),
        (None, None),
    ] {
        for typed in [false, true] {
            let db = schemas();
            let session = db.session();
            enter(&session, held);
            if typed {
                run(&session, &["CREATE NODE TYPE Stop (name STRING)"]);
            }
            run(&session, &twice);
            enter(&session, made);
            let case = format!("made in {made:?}, held in {held:?}, typed: {typed}");
            match session.execute(RULE) {
                Ok(_) => assert_ne!(made, held, "{case}"),
                Err(error) => {
                    assert_eq!(made, held, "{case}: {error}");
                    let text = error.to_string();
                    assert!(text.contains("GRAFEO-V001"), "{case}: {text}");
                    assert!(
                        text.contains("constraint 'r' does not hold: more than one node of :Stop"),
                        "{case}: {text}"
                    );
                    assert!(listed(&session).is_empty(), "{case}");
                }
            }
        }
    }
}

/// One name, given or made up, in two schemas and outside: three constraints, each dropped by
/// itself, and a second one in the same place is refused.
#[test]
fn a_name_is_free_in_every_other_schema() {
    for (statement, name) in [
        (RULE, "r"),
        (
            "CREATE CONSTRAINT FOR (n:Stop) ON (n.name) UNIQUE",
            "Stop_name_unique",
        ),
    ] {
        let db = schemas();
        let session = db.session();
        let places = [Some("s"), Some("t"), None];
        for at in places {
            enter(&session, at);
            run(&session, &[statement]);
            let error = session.execute(statement).expect_err("the name is taken");
            assert!(
                (error.to_string()).contains(&format!("constraint '{name}' already exists")),
                "{error}"
            );
        }
        for (dropped, at) in places.into_iter().enumerate() {
            enter(&session, at);
            run(&session, &[&format!("DROP CONSTRAINT {name}")]);
            for (index, at) in places.into_iter().enumerate() {
                enter(&session, at);
                assert_eq!(
                    holds(&session, KINDS[0].1),
                    index > dropped,
                    "{name}, {at:?}"
                );
            }
        }
        let error = (session.execute(&format!("DROP CONSTRAINT {name}"))).expect_err("dropped");
        assert_eq!(GqlStatus::from(&error).as_str(), "42002", "{error}");
    }
}

/// `IF NOT EXISTS` and `IF EXISTS` look in the current schema: a rule of the same name elsewhere
/// does not keep the statement from making it, or from finding nothing to drop.
#[test]
fn if_exists_looks_in_the_schema() {
    let db = schemas();
    let session = db.session();
    run(&session, &[RULE]);
    enter(&session, Some("s"));
    run(&session, &["DROP CONSTRAINT IF EXISTS r"]);
    run(
        &session,
        &["CREATE CONSTRAINT IF NOT EXISTS r FOR (n:Stop) ON (n.name) UNIQUE"],
    );
    assert!(holds(&session, KINDS[0].1), "made in the schema");
    enter(&session, None);
    assert!(holds(&session, KINDS[0].1), "the one outside stays");
}

const NO_SLASH: &str = "must not contain '/' (reserved as schema/graph separator)";

/// A name with a slash would stand in another schema, so it is refused everywhere, in both
/// languages and with `IF NOT EXISTS`. The name in the schema stays free.
#[test]
fn a_name_with_a_slash_is_refused() {
    let db = schemas();
    let session = db.session();
    for at in [None, Some("s")] {
        enter(&session, at);
        for (cypher, statement) in [
            (
                false,
                "CREATE CONSTRAINT `s/r` FOR (n:Stop) ON (n.name) UNIQUE",
            ),
            (
                false,
                "CREATE CONSTRAINT IF NOT EXISTS `s/r` FOR (n:Stop) ON (n.name) UNIQUE",
            ),
            (
                true,
                "CREATE CONSTRAINT `s/r` FOR (n:Stop) REQUIRE n.name IS UNIQUE",
            ),
        ] {
            let made = if cypher {
                session.execute_cypher(statement)
            } else {
                session.execute(statement)
            };
            let error = made.expect_err(statement);
            assert_eq!(GqlStatus::from(&error).as_str(), "42000", "{error}");
            let text = error.to_string();
            assert!(
                text.contains(&format!("Constraint name 's/r' {NO_SLASH}")),
                "{at:?}, {statement}: {text}"
            );
            assert!(listed(&session).is_empty(), "{at:?}, {statement}");
        }
    }
    run(&session, &[RULE]);
    assert!(holds(&session, KINDS[0].1));
}

/// Within a schema a label with a slash would name a type in a schema inside it, and check
/// nothing: it is refused there, also with `IF NOT EXISTS`.
#[test]
fn a_label_with_a_slash_is_refused_in_a_schema() {
    let db = schemas();
    let session = db.session();
    enter(&session, Some("s"));
    for start in ["r", "IF NOT EXISTS r", ""] {
        let statement = format!("CREATE CONSTRAINT {start} FOR (n:`s/Stop`) ON (n.name) UNIQUE");
        let error = session.execute(&statement).expect_err(&statement);
        assert_eq!(GqlStatus::from(&error).as_str(), "42000", "{error}");
        assert!(
            (error.to_string()).contains(&format!("Label 's/Stop' {NO_SLASH}")),
            "{statement}: {error}"
        );
        assert!(listed(&session).is_empty(), "{statement}");
    }
}

/// Outside every schema the quoted label keeps its meaning, the type in that schema. The
/// constraint is listed and dropped outside, under the name given or made up, and takes no name
/// in the schema.
#[test]
fn a_label_with_a_slash_outside_names_the_type_in_the_schema() {
    for (given, name) in [("r", "r"), ("", "s_Stop_name_unique")] {
        let db = schemas();
        let session = db.session();
        run(
            &session,
            &[&format!(
                "CREATE CONSTRAINT {given} FOR (n:`s/Stop`) ON (n.name) UNIQUE"
            )],
        );
        assert_eq!(
            listed(&session),
            [[Value::from(name), Value::from("s/Stop")]],
            "{name}"
        );
        assert!(!holds(&session, KINDS[0].1), "{name}, outside");
        enter(&session, Some("s"));
        assert!(holds(&session, KINDS[0].1), "{name}, in s");
        assert!(listed(&session).is_empty(), "{name}, in s");
        run(&session, &[RULE, "DROP CONSTRAINT r"]);
        assert!(holds(&session, KINDS[0].1), "{name}, the first one stays");
        enter(&session, None);
        run(&session, &[&format!("DROP CONSTRAINT {name}")]);
        enter(&session, Some("s"));
        assert!(!holds(&session, KINDS[0].1), "{name}, dropped");
    }
}

/// A name an open transaction took is free in every other schema, and taken in its own. The rule
/// is one without an index, whose name is one for the whole database.
#[test]
fn an_open_transaction_claims_the_name_in_its_schema_only() {
    let rule = "CREATE CONSTRAINT r FOR (n:Stop) ON (n.name) NOT NULL";
    let places = [None, Some("s"), Some("t")];
    for claimed in places {
        let db = schemas();
        let mut first = db.session();
        enter(&first, claimed);
        first.begin_transaction().unwrap();
        run(&first, &[rule]);
        let second = db.session();
        for at in places {
            enter(&second, at);
            match second.execute(rule) {
                Ok(_) => assert_ne!(at, claimed, "claimed in {claimed:?}"),
                Err(error) => assert!(
                    at == claimed && error.to_string().contains("GRAFEO-T001"),
                    "claimed in {claimed:?}, made in {at:?}: {error}"
                ),
            }
        }
        first.commit().unwrap();
        for at in places {
            enter(&second, at);
            assert_eq!(listed(&second), named("r"), "{at:?}");
        }
    }
}

/// The index a rule builds is on the label itself, so `DROP CONSTRAINT` names it as before.
#[test]
fn its_index_is_on_the_label() {
    let db = schemas();
    let session = db.session();
    enter(&session, Some("s"));
    run(&session, &["INSERT (:Stop {name: 'a'})", RULE]);
    let dropped = session.execute("DROP CONSTRAINT r").unwrap();
    let status = dropped.status_message.expect("a status");
    assert!(
        status.contains("index 'r' stays, DROP INDEX r removes it"),
        "{status}"
    );
    run(&session, &["DROP INDEX r"]);
}

/// The type goes only after the constraint on it, and the schema only after the type.
#[test]
fn it_keeps_its_type_and_its_schema() {
    let db = schemas();
    let session = db.session();
    enter(&session, Some("s"));
    run(&session, &["CREATE NODE TYPE Stop (name STRING)", RULE]);
    let error = session.execute("DROP NODE TYPE Stop").expect_err("a rule");
    assert!(
        (error.to_string()).contains("constraint 'r' is on it: drop the constraint first"),
        "{error}"
    );
    enter(&session, None);
    assert!(session.execute("DROP SCHEMA s").is_err());
    enter(&session, Some("s"));
    run(&session, &["DROP CONSTRAINT r", "DROP NODE TYPE Stop"]);
    enter(&session, None);
    run(&session, &["DROP SCHEMA s"]);
}

/// A type dropped in one session and a rule made on it in another, one of them in an open
/// transaction. When the drop commits last, that commit fails. When the rule does, it commits,
/// and holds without the declared type.
#[test]
fn a_type_dropped_beside_a_new_rule_on_it() {
    for at in [Some("s"), None] {
        for (first, second, drop_last) in [
            ("DROP NODE TYPE Stop", RULE, true),
            (RULE, "DROP NODE TYPE Stop", false),
        ] {
            let db = schemas();
            let (mut open, other) = (db.session(), db.session());
            enter(&open, at);
            enter(&other, at);
            run(&other, &["CREATE NODE TYPE Stop (name STRING, k INT64)"]);
            open.begin_transaction().unwrap();
            run(&open, &[first]);
            run(&other, &[second]);
            match open.commit() {
                Ok(()) => assert!(!drop_last, "{at:?}: the drop committed under the rule"),
                Err(error) => assert!(
                    drop_last && error.to_string().contains("GRAFEO-T001"),
                    "{at:?}, {first}: {error}"
                ),
            }
            assert_eq!(listed(&other), named("r"), "{at:?}, {first}");
            assert!(holds(&other, KINDS[0].1), "{at:?}, {first}");
        }
    }
}

/// In a transaction the rule holds at once, is gone after a rollback and stays after a commit.
#[test]
fn a_transaction_makes_it_in_its_schema() {
    let db = schemas();
    let mut session = db.session();
    enter(&session, Some("s"));
    for commit in [false, true] {
        session.begin_transaction().unwrap();
        run(&session, &[RULE]);
        assert_eq!(listed(&session), named("r"));
        assert!(holds(&session, KINDS[0].1), "in the transaction");
        if commit {
            session.commit().unwrap();
        } else {
            session.rollback().unwrap();
        }
        assert_eq!(holds(&session, KINDS[0].1), commit);
        enter(&session, None);
        assert!(!holds(&session, KINDS[0].1), "outside");
        enter(&session, Some("s"));
    }
}

/// A constraint made outside means what it means in an older file, whose record has the same form:
/// it is not moved to a schema with a type of that name. There it is made again.
#[test]
fn one_from_outside_is_not_moved() {
    let db = schemas();
    let session = db.session();
    run(&session, &[RULE]);
    enter(&session, Some("s"));
    run(&session, &["CREATE NODE TYPE Stop (name STRING)"]);
    assert_eq!(listed(&session), [] as [[Value; 2]; 0]);
    assert!(!holds(&session, KINDS[0].1));
    run(&session, &["INSERT (:Stop {name: 'a'})"; 2]);
    let error = session.execute(RULE).expect_err("duplicates are there");
    assert!(error.to_string().contains("GRAFEO-V001"), "{error}");
    run(&session, &["MATCH (n:Stop) DETACH DELETE n", RULE]);
    assert!(holds(&session, KINDS[0].1));
    run(&session, &["DROP CONSTRAINT r"]);
    enter(&session, None);
    assert_eq!(listed(&session), named("r"));
    assert!(holds(&session, KINDS[0].1), "the one outside stays");
}

/// After a crash, from the log, and after a close, from the file.
#[cfg(all(feature = "wal", feature = "grafeo-file"))]
#[test]
fn it_survives_a_reopen() {
    fn check(db: &GrafeoDB, how: &str) {
        let session = db.session();
        for (at, rule) in [(Some("s"), true), (Some("t"), false), (None, false)] {
            enter(&session, at);
            assert_eq!(holds(&session, KINDS[0].1), rule, "{how}, {at:?}");
            let expected = if rule { named("r") } else { Vec::new() };
            assert_eq!(listed(&session), expected, "{how}, {at:?}");
        }
    }
    fn write(db: &GrafeoDB) {
        run(
            &db.session(),
            &[
                "CREATE SCHEMA s",
                "CREATE SCHEMA t",
                "SESSION SET SCHEMA s",
                RULE,
            ],
        );
    }
    let (_dir, replayed) = crate::common::replay::reopened_after_crash(
        &grafeo_common::test_path!("it_survives_a_reopen"),
        |path| GrafeoDB::open(path).unwrap(),
        write,
    );
    check(&replayed, "from the log");

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("line.grafeo");
    let db = GrafeoDB::open(&path).unwrap();
    write(&db);
    db.close().unwrap();
    let db = GrafeoDB::open(&path).unwrap();
    check(&db, "from the file");
    db.close().unwrap();
}
