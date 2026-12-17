//! A plain `DELETE` of a node and of its relationships in one statement deletes them all, whatever
//! their order in the list and whatever row names which: a node is refused only for a relationship
//! that the statement leaves (ISO/IEC 39075 13.5, G1001 "edges still exist"; openCypher TCK 2024.3
//! Delete4 [1]). Each node was checked at its own row, so a relationship a later row deletes
//! counted against it. A refused statement leaves everything in place.
//!
//! Gremlin's `drop()` and GraphQL's deletes always take the relationships along, and SQL/PGQ has
//! no delete, so these are GQL and Cypher.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main delete_with_its_edges::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_common::utils::error::Error;
use grafeo_common::utils::gqlstatus::GqlStatus;
use grafeo_engine::database::QueryResult;
use grafeo_engine::{Config, GrafeoDB, Session};

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

fn run(session: &Session, language: &str, query: &str) -> Result<QueryResult, Error> {
    match language {
        "gql" => session.execute(query),
        "cypher" => session.execute_cypher(query),
        other => panic!("unknown language {other}"),
    }
}

/// Databases that hold what `setup` creates: one that keeps backward edges and one that does not,
/// since a node's incoming relationships are found in two ways.
fn databases(setup: &str) -> [(&'static str, GrafeoDB); 2] {
    [
        ("backward edges", Config::in_memory()),
        (
            "no backward edges",
            Config::in_memory().without_backward_edges(),
        ),
    ]
    .map(|(name, config)| {
        let db = GrafeoDB::with_config(config).unwrap();
        db.execute_cypher(setup).unwrap();
        (name, db)
    })
}

/// The nodes and the relationships, in a fixed order, with their names.
fn contents(session: &Session) -> Vec<Vec<Value>> {
    let mut all = Vec::new();
    for query in [
        "MATCH (n) RETURN n.name ORDER BY n.name",
        "MATCH (a)-[r]->(b) RETURN a.name, r.n, b.name ORDER BY a.name, r.n, b.name",
    ] {
        all.extend(session.execute_cypher(query).unwrap().rows().to_vec());
    }
    all
}

fn counts(session: &Session) -> (i64, i64) {
    let count = |query: &str| {
        session.execute_cypher(query).unwrap().rows()[0][0]
            .as_int64()
            .unwrap()
    };
    (
        count("MATCH (n) RETURN count(n)"),
        count("MATCH ()-[r]->() RETURN count(r)"),
    )
}

/// Vincent knows Jules and Mia.
const TWO_OUT: &str = "CREATE (v:Hub {name: 'Vincent'}), \
     (v)-[:KNOWS {n: 1}]->(:P {name: 'Jules'}), (v)-[:KNOWS {n: 2}]->(:P {name: 'Mia'})";
/// Vincent knows Jules, and Butch knows Vincent.
const IN_AND_OUT: &str = "CREATE (v:Hub {name: 'Vincent'}), \
     (v)-[:KNOWS {n: 1}]->(:P {name: 'Jules'}), (:P {name: 'Butch'})-[:KNOWS {n: 2}]->(v)";
/// Vincent knows Jules, who knows Mia.
const CHAIN: &str = "CREATE (:P {name: 'Vincent'})-[:KNOWS {n: 1}]->(:P {name: 'Jules'})\
     -[:KNOWS {n: 2}]->(:P {name: 'Mia'})";
/// Hans knows himself.
const SELF_LOOP: &str = "CREATE (h:P {name: 'Hans'}), (h)-[:KNOWS {n: 1}]->(h)";
/// Vincent and Jules: two relationships one way and one back.
const PARALLEL: &str = "CREATE (v:P {name: 'Vincent'}), (j:P {name: 'Jules'}), \
     (v)-[:KNOWS {n: 1}]->(j), (v)-[:KNOWS {n: 2}]->(j), (j)-[:KNOWS {n: 3}]->(v)";

/// Every statement that deletes a node together with all its relationships succeeds, and what it
/// counts is what is gone.
#[test]
fn a_node_goes_with_the_relationships_the_statement_deletes() {
    // The nodes and relationships each statement deletes.
    for (setup, query, nodes, edges) in [
        // Several relationships, so several rows name the node; each order of the list.
        (TWO_OUT, "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE k, p, v", 3, 2),
        (TWO_OUT, "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE v, k, p", 3, 2),
        (TWO_OUT, "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE p, v, k", 3, 2),
        // The other ends stay.
        (TWO_OUT, "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE v, k", 1, 2),
        (TWO_OUT, "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE p, k", 2, 2),
        // One relationship: the node before it in the list.
        (
            TWO_OUT,
            "MATCH (v:Hub)-[k:KNOWS {n: 1}]->(p) DELETE p, k",
            1,
            1,
        ),
        // Incoming ones count as well.
        (
            IN_AND_OUT,
            "MATCH (v:Hub)-[k:KNOWS]-(p) DELETE v, k, p",
            3,
            2,
        ),
        (
            IN_AND_OUT,
            "MATCH (v:Hub)-[k:KNOWS]-(p) DELETE k, p, v",
            3,
            2,
        ),
        // A node whose relationships two rows hold, at its other end in the second.
        (CHAIN, "MATCH (a:P)-[k:KNOWS]->(b:P) DELETE a, b, k", 3, 2),
        (CHAIN, "MATCH (a:P)-[k:KNOWS]->(b:P) DELETE k, a, b", 3, 2),
        (CHAIN, "MATCH (a:P)-[k:KNOWS]->(b:P) DELETE a, k", 2, 2),
        (CHAIN, "MATCH (a:P)-[k:KNOWS]->(b:P) DELETE k, b", 2, 2),
        (
            CHAIN,
            "MATCH (a:P)-[k:KNOWS]->(b:P)-[l:KNOWS]->(c:P) DELETE b, a, c, l, k",
            3,
            2,
        ),
        // A relationship from a node to itself.
        (SELF_LOOP, "MATCH (h:P)-[k:KNOWS]->(h) DELETE h, k", 1, 1),
        (SELF_LOOP, "MATCH (h:P)-[k:KNOWS]->(h) DELETE k, h", 1, 1),
        // Two nodes that share relationships, each in several rows.
        (PARALLEL, "MATCH (a:P)-[k:KNOWS]-(b:P) DELETE a, b, k", 2, 3),
        (
            PARALLEL,
            "MATCH (a:P)-[k:KNOWS]->(b:P) DELETE k, b, a",
            2,
            3,
        ),
        // Named twice in the list.
        (
            TWO_OUT,
            "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE v, v, k, k, p",
            3,
            2,
        ),
    ] {
        for language in LANGUAGES {
            for (adjacency, db) in databases(setup) {
                let what = format!("{language}, {adjacency}: {query}");
                let session = db.session();
                let before = counts(&session);
                let result = run(&session, language, query)
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                assert_eq!(
                    (result.counters.nodes_deleted, result.counters.edges_deleted),
                    (nodes, edges),
                    "counted, {what}"
                );
                let gone = |count: u64| i64::try_from(count).unwrap();
                assert_eq!(
                    counts(&session),
                    (before.0 - gone(nodes), before.1 - gone(edges)),
                    "left, {what}"
                );
            }
        }
    }
}

/// The rows pass the delete as they came, each once.
#[test]
fn the_rows_of_the_delete_come_back() {
    for language in LANGUAGES {
        for (adjacency, db) in databases(TWO_OUT) {
            let result = run(
                &db.session(),
                language,
                "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE v, k, p RETURN count(*) AS c",
            )
            .unwrap_or_else(|error| panic!("{language}, {adjacency}: {error}"));
            assert_eq!(
                result.rows(),
                [[Value::Int64(2)]],
                "{language}, {adjacency}"
            );
        }
    }
}

/// More rows than one chunk of an operator holds (2,048), so the node's relationships are spread
/// over several.
#[test]
fn a_hub_goes_with_more_relationships_than_a_chunk_holds() {
    let setup = "CREATE (v:Hub {name: 'Vincent'}) WITH v UNWIND range(1, 5000) AS i \
                 CREATE (v)-[:KNOWS {n: i}]->(:P {name: 'Jules'})";
    for (list, nodes) in [("k, p, v", 5_001), ("v, k, p", 5_001), ("v, k", 1)] {
        for language in LANGUAGES {
            for (adjacency, db) in databases(setup) {
                let what = format!("{language}, {adjacency}: DELETE {list}");
                let session = db.session();
                let query = format!("MATCH (v:Hub)-[k:KNOWS]->(p) DELETE {list}");
                let counters = run(&session, language, &query)
                    .unwrap_or_else(|error| panic!("{what}: {error}"))
                    .counters;
                assert_eq!(
                    (counters.nodes_deleted, counters.edges_deleted),
                    (nodes, 5_000),
                    "{what}"
                );
                let left = 5_001 - i64::try_from(nodes).unwrap();
                assert_eq!(counts(&session), (left, 0), "{what}");
            }
        }
    }
}

/// A statement that would leave a relationship without its node, and what it leaves.
const REFUSED: [(&str, &str); 5] = [
    // The statement names one of Vincent's two relationships.
    (
        TWO_OUT,
        "MATCH (v:Hub)-[k:KNOWS {n: 1}]->(p) DELETE k, p, v",
    ),
    (
        TWO_OUT,
        "MATCH (v:Hub)-[k:KNOWS {n: 1}]->(p) DELETE v, k, p",
    ),
    // Butch's relationship to Vincent is not in the statement.
    (IN_AND_OUT, "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE v, k, p"),
    // None is.
    (TWO_OUT, "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE v, p"),
    (SELF_LOOP, "MATCH (h:P) DELETE h"),
];

fn assert_edges_still_exist(result: Result<QueryResult, Error>, what: &str) {
    let error = result.err().unwrap_or_else(|| panic!("accepted: {what}"));
    assert_eq!(
        GqlStatus::from(&error),
        GqlStatus::EDGES_STILL_EXIST,
        "{what}: {error}"
    );
}

/// A relationship the statement leaves refuses its node, and nothing of the statement stays.
#[test]
fn a_relationship_the_statement_leaves_refuses_the_node() {
    for (setup, query) in REFUSED {
        for language in LANGUAGES {
            for (adjacency, db) in databases(setup) {
                let what = format!("{language}, {adjacency}: {query}");
                let session = db.session();
                let before = contents(&session);
                assert_edges_still_exist(run(&session, language, query), &what);
                assert_eq!(contents(&session), before, "{what}");
            }
        }
    }
}

/// The refusal comes after thousands of rows that were fine: the one node with a relationship
/// more is the last, and everything before it stays too.
#[test]
fn a_refusal_in_a_late_row_leaves_the_rows_before_it() {
    let setup = "UNWIND range(1, 3000) AS i \
                 CREATE (:Hub {name: 'Vincent', i: i})-[:KNOWS {n: 1}]->(:P {name: 'Jules'}) \
                 WITH count(*) AS c MATCH (v:Hub {i: 3000}) \
                 CREATE (v)-[:LIKES {n: 2}]->(:P {name: 'Mia'})";
    for language in LANGUAGES {
        for (adjacency, db) in databases(setup) {
            let what = format!("{language}, {adjacency}");
            let session = db.session();
            assert_eq!(counts(&session), (6_001, 3_001), "the setup, {what}");
            assert_edges_still_exist(
                run(
                    &session,
                    language,
                    "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE k, p, v",
                ),
                &what,
            );
            assert_eq!(counts(&session), (6_001, 3_001), "{what}");
        }
    }
}

/// In an explicit transaction the refused statement alone is undone: the writes before it stay,
/// the transaction goes on and commits them.
#[test]
fn a_refusal_keeps_the_transactions_earlier_writes() {
    for (setup, query) in REFUSED {
        for language in LANGUAGES {
            for (adjacency, db) in databases(setup) {
                let what = format!("{language}, {adjacency}: {query}");
                let mut session = db.session();
                session.begin_transaction().unwrap();
                session
                    .execute_cypher(
                        "CREATE (:New {name: 'Django'})-[:KNOWS {n: 9}]->(:New {name: 'Shosanna'})",
                    )
                    .unwrap();
                let before = contents(&session);
                assert_edges_still_exist(run(&session, language, query), &what);
                assert_eq!(contents(&session), before, "in the transaction, {what}");
                session
                    .commit()
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                assert_eq!(contents(&db.session()), before, "committed, {what}");
            }
        }
    }
}

/// The same delete in a transaction: relationships the transaction made count and go as well, and
/// a rollback brings everything back.
#[test]
fn a_transaction_deletes_its_own_relationships_with_the_node() {
    let more = "MATCH (v:Hub) CREATE (v)-[:KNOWS {n: 9}]->(:P {name: 'Django'})";
    let delete = "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE v, k, p";
    for language in LANGUAGES {
        for commit in [false, true] {
            for (adjacency, db) in databases(TWO_OUT) {
                let what = format!("{language}, {adjacency}, commit {commit}");
                let before = contents(&db.session());
                let mut session = db.session();
                session.begin_transaction().unwrap();
                session.execute_cypher(more).unwrap();
                let counters = run(&session, language, delete)
                    .unwrap_or_else(|error| panic!("{what}: {error}"))
                    .counters;
                assert_eq!(
                    (counters.nodes_deleted, counters.edges_deleted),
                    (4, 3),
                    "{what}"
                );
                assert_eq!(counts(&session), (0, 0), "{what}");
                assert_eq!(contents(&db.session()), before, "another session, {what}");
                if commit {
                    session
                        .commit()
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    assert_eq!(counts(&db.session()), (0, 0), "{what}");
                } else {
                    session.rollback().unwrap();
                    assert_eq!(contents(&db.session()), before, "{what}");
                }
            }
        }
    }
}

/// Items that come as values of one variable, a relationship or a node by row.
#[test]
fn a_list_of_nodes_and_relationships_is_deleted_whole() {
    for list in ["v, k, p", "k, p, v", "p, v, v, k"] {
        for language in LANGUAGES {
            for (adjacency, db) in databases(TWO_OUT) {
                let what = format!("{language}, {adjacency}: [{list}]");
                let session = db.session();
                let query = format!("MATCH (v:Hub)-[k:KNOWS]->(p) UNWIND [{list}] AS x DELETE x");
                run(&session, language, &query).unwrap_or_else(|error| panic!("{what}: {error}"));
                assert_eq!(counts(&session), (0, 0), "{what}");
            }
        }
    }
}

/// GQL's items may be expressions (GD04), and every one is evaluated before anything is deleted:
/// the node an item finds through a relationship is found, though the relationship goes too.
#[test]
fn an_expression_item_is_evaluated_before_the_delete() {
    for list in [
        "k, startNode(k), p",
        "startNode(k), k, endNode(k)",
        "endNode(k), startNode(k), k",
    ] {
        for (adjacency, db) in databases(TWO_OUT) {
            let what = format!("{adjacency}: DELETE {list}");
            let session = db.session();
            let query = format!("MATCH (v:Hub)-[k:KNOWS]->(p) DELETE {list}");
            session
                .execute(&query)
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            assert_eq!(counts(&session), (0, 0), "{what}");
        }
    }
}

/// A null beside the node and its relationships is passed over.
#[test]
fn a_null_beside_the_node_and_its_relationships() {
    for list in ["x, v, k, p", "v, x, k, p", "k, p, v, x"] {
        for language in LANGUAGES {
            for (adjacency, db) in databases(TWO_OUT) {
                let what = format!("{language}, {adjacency}: DELETE {list}");
                let session = db.session();
                let query = format!(
                    "MATCH (v:Hub)-[k:KNOWS]->(p) OPTIONAL MATCH (v)-[:LIKES]->(x) DELETE {list}"
                );
                run(&session, language, &query).unwrap_or_else(|error| panic!("{what}: {error}"));
                assert_eq!(counts(&session), (0, 0), "{what}");
            }
        }
    }
}

/// Each DELETE clause is whole before the next: relationships first and their node in a second
/// clause is fine, the node first is refused, though the second clause would delete what is left.
#[test]
fn each_delete_clause_is_checked_at_its_own_end() {
    let hub = "CREATE (v:Hub {name: 'Vincent'}) WITH v UNWIND range(1, 5000) AS i \
               CREATE (v)-[:KNOWS {n: i}]->(:P {name: 'Jules'})";
    for (setup, before) in [(TWO_OUT, (3, 2)), (hub, (5_001, 5_000))] {
        for language in LANGUAGES {
            for (adjacency, db) in databases(setup) {
                let what = format!("{language}, {adjacency}, {} nodes", before.0);
                let session = db.session();
                assert_edges_still_exist(
                    run(
                        &session,
                        language,
                        "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE v DELETE k",
                    ),
                    &what,
                );
                assert_eq!(counts(&session), before, "{what}");
            }
            for query in [
                "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE k DELETE v",
                "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE k WITH v DELETE v",
            ] {
                for (adjacency, db) in databases(setup) {
                    let what = format!("{language}, {adjacency}, {} nodes: {query}", before.0);
                    let session = db.session();
                    run(&session, language, query)
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    assert_eq!(counts(&session), (before.0 - 1, 0), "{what}");
                }
            }
        }
    }
}

/// A relationship the same query made before the delete counts: the node is refused, and the
/// relationship is gone with the rest of the query.
#[test]
fn a_relationship_made_by_the_same_query_refuses_the_node() {
    for (language, create) in [("gql", "INSERT"), ("cypher", "CREATE")] {
        for (adjacency, db) in databases("CREATE (:Hub {name: 'Vincent'}), (:P {name: 'Jules'})") {
            let what = format!("{language}, {adjacency}");
            let session = db.session();
            let query =
                format!("MATCH (v:Hub), (p:P) {create} (v)-[:KNOWS {{n: 1}}]->(p) DELETE v");
            assert_edges_still_exist(run(&session, language, &query), &what);
            assert_eq!(counts(&session), (2, 0), "{what}");
        }
    }
}

/// What follows the delete runs on its rows and sees a graph without what it deleted, and a limit
/// on the rows does not limit the delete.
#[test]
fn what_follows_the_delete_sees_it_done() {
    let delete = "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE v, k";
    let seen = "MATCH (p:P {seen: true}) RETURN count(p)";
    let logged = "MATCH (l:Log) RETURN count(l)";
    // After the delete, the rows of the statement, then a question and its answer.
    for (language, after, rows, question, answer) in [
        ("both", "RETURN 1 AS c LIMIT 1", vec![vec![1]], seen, 0),
        ("both", "RETURN 1 AS c LIMIT 0", vec![], seen, 0),
        ("both", "SET p.seen = true", vec![], seen, 2),
        ("gql", "INSERT (:Log {name: 'Berlin'})", vec![], logged, 2),
        (
            "cypher",
            "CREATE (:Log {name: 'Berlin'})",
            vec![],
            logged,
            2,
        ),
        (
            "both",
            "WITH count(*) AS c MATCH (n) RETURN c, count(n) AS left_over",
            vec![vec![2, 2]],
            seen,
            0,
        ),
        (
            "gql",
            "RETURN count(*) AS c NEXT MATCH (n) RETURN c, count(n) AS left_over",
            vec![vec![2, 2]],
            seen,
            0,
        ),
        (
            "both",
            "MATCH (n) RETURN count(*) AS pairs",
            vec![vec![4]],
            seen,
            0,
        ),
    ] {
        let rows: Vec<Vec<Value>> = rows
            .into_iter()
            .map(|row| row.into_iter().map(Value::Int64).collect())
            .collect();
        for spoken in LANGUAGES {
            if language != "both" && language != spoken {
                continue;
            }
            for (adjacency, db) in databases(TWO_OUT) {
                let what = format!("{spoken}, {adjacency}: {after}");
                let session = db.session();
                let result = run(&session, spoken, &format!("{delete} {after}"))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                assert_eq!(result.rows(), rows, "{what}");
                let left = session
                    .execute_cypher("MATCH (n) WHERE NOT n:Log RETURN count(n)")
                    .unwrap();
                assert_eq!(left.rows(), [[Value::Int64(2)]], "{what}");
                let found = session.execute_cypher(question).unwrap();
                assert_eq!(found.rows(), [[Value::Int64(answer)]], "{what}");
            }
        }
    }
}

/// A delete that has to see all its rows first holds them in the query's memory, so a query limit
/// too small refuses it before anything is deleted. Nodes without relationships wait for nothing,
/// so more of them go under the same limit.
#[test]
fn a_query_memory_limit_refuses_the_delete_that_holds_its_rows() {
    let setup = "CREATE (v:Hub {name: 'Vincent'}) WITH v UNWIND range(1, 20000) AS i \
                 CREATE (v)-[:KNOWS {n: i}]->(:P {name: 'Jules'}), (:Free {name: 'Mia'})";
    // Three ids a row are 480,000 bytes.
    let limit = 256 << 10;
    for language in LANGUAGES {
        let db = GrafeoDB::with_config(Config::in_memory().with_query_memory_limit(limit)).unwrap();
        db.execute_cypher(setup).unwrap();
        let session = db.session();
        let error = run(
            &session,
            language,
            "MATCH (v:Hub)-[k:KNOWS]->(p) DELETE v, k, p",
        )
        .expect_err("its rows pass the limit");
        assert_eq!(
            error.error_code().as_str(),
            "GRAFEO-S001",
            "{language}: {error}"
        );
        assert_eq!(counts(&session), (40_001, 20_000), "{language}");
        run(&session, language, "MATCH (f:Free) DELETE f")
            .unwrap_or_else(|error| panic!("{language}: {error}"));
        assert_eq!(counts(&session), (20_001, 20_000), "{language}");
    }
}
