//! Stored procedures that call each other, however deep and however large their bodies: a session
//! without external access reads every body a statement reaches before it plans the statement, and
//! takes no more stack for a long chain than for one body.
//!
//! An overflow ends the process, so each case runs in a child process, on the stack
//! `statement_depth.rs` runs every statement on.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main stored_procedure_depth::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::testing::child_process;
use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;
use grafeo_engine::auth::{Identity, Role};
use grafeo_engine::session::Session;

use crate::statement_depth::on_small_stack;

const CASE_VAR: &str = "GRAFEO_STORED_PROCEDURE_DEPTH_CASE";

/// The clauses of a body near the plan depth limit of one statement.
const LONG: usize = 100;

/// Each case by its name, which is the name of its test.
const CASES: [(&str, fn()); 3] = [
    ("long_bodies_without_access", long_bodies_without_access),
    ("a_load_below_long_bodies", a_load_below_long_bodies),
    ("many_calls_of_each", many_calls_of_each),
];

fn in_child(case: &str) {
    let output =
        child_process::output(grafeo_common::child_test!("depth_child").env(CASE_VAR, case))
            .unwrap_or_else(|error| panic!("{case}: {error}"));
    assert!(
        output.status.success(),
        "{case}: {}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Child-process entry for [`in_child`]; a no-op when run directly.
#[test]
fn depth_child() {
    let Ok(case) = std::env::var(CASE_VAR) else {
        return;
    };
    let (_, run) = CASES
        .iter()
        .find(|(name, _)| *name == case)
        .expect("a case of this file");
    on_small_stack(*run);
}

/// A database with one `:Hub` and the procedures `p0` to `p{procedures - 1}`: `p0` has the body
/// `first`, and each other calls the one before it `calls` times and adds 1 to its `x` in each of
/// `clauses` clauses.
fn chain(procedures: usize, clauses: usize, calls: usize, first: &str) -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Hub {size: 0})").unwrap();
    let create = |name: usize, body: &str| {
        db.execute(&format!(
            "CREATE PROCEDURE p{name}() RETURNS (x INTEGER) AS {{ {body} }}"
        ))
        .unwrap();
    };
    create(0, first);
    for name in 1..procedures {
        let below = name - 1;
        let more: Vec<String> = (1..calls)
            .map(|call| format!("CALL p{below}() YIELD x AS x{call} "))
            .collect();
        let more = more.concat();
        create(
            name,
            &format!(
                "MATCH (h:Hub) CALL p{below}() YIELD x {more}{}RETURN x",
                "WITH x + 1 AS x ".repeat(clauses)
            ),
        );
    }
    db
}

const ONE: &str = "RETURN 1 AS x";

/// The first value of `query`'s rows, or its error.
fn run(session: &Session, language: &str, query: &str) -> Result<Vec<Value>, String> {
    session
        .execute_language(query, language, None)
        .map(|result| result.rows().iter().map(|row| row[0].clone()).collect())
        .map_err(|error| error.to_string())
}

/// A session that may read and write, and not reach outside the database.
fn without_access(db: &GrafeoDB) -> Session {
    db.session_with_identity(Identity::new("jules", [Role::ReadWrite]))
}

/// A session without external access reads the bodies before the statement is planned, for
/// `EXPLAIN` too.
#[test]
fn a_chain_of_long_bodies_is_read_for_outside_access_on_a_small_stack() {
    in_child("long_bodies_without_access");
}

fn long_bodies_without_access() {
    let db = chain(15, LONG, 1, ONE);
    let session = without_access(&db);
    let query = "MATCH (h:Hub) CALL p14() YIELD x RETURN x";
    let plan = run(&session, "gql", &format!("EXPLAIN {query}")).unwrap();
    assert_ne!(plan.len(), 0);
}

/// The last body of the chain loads a file: the statement is refused for that, before anything
/// is planned or read.
#[test]
fn a_load_at_the_end_of_a_chain_of_long_bodies_is_refused_without_access() {
    in_child("a_load_below_long_bodies");
}

fn a_load_below_long_bodies() {
    let db = chain(
        15,
        LONG,
        1,
        "CALL grafeo.load_nodes_csv({path: 'nobody-wrote-this.csv', labels: ['Person'], \
         key: 'id'}) YIELD created RETURN created AS x",
    );
    let session = without_access(&db);
    let query = "MATCH (h:Hub) CALL p14() YIELD x RETURN x";
    for query in [query.to_string(), format!("EXPLAIN {query}")] {
        let error = run(&session, "gql", &query).expect_err(&query);
        assert!(
            error.contains("external access") && error.contains("load_nodes_csv"),
            "`{query}`: {error}"
        );
    }
}

/// Each body calls the one before it four times, 4^14 ways to the last: a body is read once for
/// the statement, not once per way to it, or this never ends.
#[test]
fn a_body_is_read_once_for_outside_access() {
    in_child("many_calls_of_each");
}

fn many_calls_of_each() {
    let db = chain(15, 1, 4, ONE);
    let plan = run(
        &without_access(&db),
        "gql",
        "EXPLAIN MATCH (h:Hub) CALL p14() YIELD x RETURN x",
    )
    .unwrap();
    assert_ne!(plan.len(), 0);
}
