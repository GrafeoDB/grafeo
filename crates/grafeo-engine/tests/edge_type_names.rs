//! A pattern's edge types match the stored types regardless of ASCII case:
//! the planner resolves the names a pattern gives to the names the store
//! holds, read once per plan, and to those the statement creates before it;
//! the store matches those exactly. Every operator that walks typed edges
//! goes through it.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main edge_type_names::
//! ```

use grafeo_engine::GrafeoDB;

fn graph() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:Person {name: 'Alix'})-[:KNOWS]->(:Person {name: 'Gus'})-[:KNOWS]->\
         (:Person {name: 'Vincent'})",
    )
    .unwrap();
    db
}

fn count(db: &GrafeoDB, query: &str) -> String {
    let result = db.execute(query).unwrap();
    result.rows()[0][0].to_string()
}

#[test]
fn an_expand_matches_the_stored_type_in_any_case() {
    let db = graph();
    for query in [
        "MATCH ()-[:KNOWS]->() RETURN count(*)",
        "MATCH ()-[:knows]->() RETURN count(*)",
        "MATCH ()-[:Knows]->() RETURN count(*)",
        "MATCH ()<-[:knows]-() RETURN count(*)",
    ] {
        assert_eq!(count(&db, query), "2", "{query}");
    }
    assert_eq!(count(&db, "MATCH ()-[:LIKES]->() RETURN count(*)"), "0");
}

#[test]
fn a_variable_length_path_matches_in_any_case() {
    let db = graph();
    assert_eq!(
        count(
            &db,
            "MATCH (:Person {name: 'Alix'})-[:knows*1..2]->(p) RETURN count(p)"
        ),
        "2"
    );
}

#[test]
fn a_shortest_path_matches_in_any_case() {
    let db = graph();
    assert_eq!(
        count(
            &db,
            "MATCH p = SHORTEST 1 (:Person {name: 'Alix'})-[:knows]->+(:Person {name: 'Vincent'}) \
             RETURN count(p)"
        ),
        "1"
    );
}

#[test]
fn a_subquery_pattern_matches_in_any_case() {
    let db = graph();
    assert_eq!(
        count(
            &db,
            "MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:knows]->() } RETURN count(p)"
        ),
        "2"
    );
    assert_eq!(
        count(
            &db,
            "MATCH (p:Person {name: 'Gus'}) RETURN COUNT { MATCH (p)-[:Knows]-() }"
        ),
        "2"
    );
}

/// Two stored types that differ only in case both match a name in either
/// case.
#[test]
fn types_that_differ_in_case_both_match() {
    let db = graph();
    db.execute(
        "MATCH (a:Person {name: 'Vincent'}), (b:Person {name: 'Alix'}) INSERT (a)-[:knows]->(b)",
    )
    .unwrap();
    assert_eq!(count(&db, "MATCH ()-[:KNOWS]->() RETURN count(*)"), "3");
    assert_eq!(count(&db, "MATCH ()-[:knows]->() RETURN count(*)"), "3");
}

/// The rows of `query` (Cypher or GQL) and the relationships it leaves, in a
/// database whose only type is `known`.
fn outcome(query: &str, cypher: bool, known: &str) -> String {
    let db = GrafeoDB::new_in_memory();
    db.execute(&format!("INSERT (:K)-[:{known}]->(:K)"))
        .unwrap();
    let result = if cypher {
        db.execute_cypher(query)
    } else {
        db.execute(query)
    };
    let rows = format!(
        "{:?}",
        result.unwrap_or_else(|e| panic!("{query}: {e}")).rows()
    );
    let left = db
        .execute_cypher(
            "MATCH (x)-[r]->() WHERE NOT x:K RETURN type(r) AS t, r.n AS n, count(*) AS c \
             ORDER BY t, n",
        )
        .unwrap();
    format!("{rows} leaves {:?}", left.rows())
}

/// A type new to the database, which the statement creates in one case and
/// matches in another, is matched as one the database had before.
#[test]
#[cfg(feature = "cypher")]
fn a_type_the_statement_creates_matches_in_any_case() {
    for query in [
        "MERGE (a)-[:LIKES]->(b)",
        "MERGE (a)-[:LIKES]->(b) MERGE (a)-[:likes]->(b)",
        "MERGE (b)-[:LIKES]-(a)",
        "MERGE (a)-[r:LIKES]->(b) ON MATCH SET r.n = 1 ON CREATE SET r.n = 2 RETURN r.n AS n",
        "WITH a MATCH (a)-[r:LIKES]->() DELETE r",
        "WITH a MATCH (a)-[r:LIKES]->() SET r.n = 1 RETURN r.n AS n",
        "WITH a OPTIONAL MATCH (a)-[r:LIKES]->() RETURN r IS NULL AS none",
        "WITH a RETURN COUNT { (a)-[:LIKES]->() } AS n",
        "WITH a WHERE EXISTS { (a)-[:LIKES]->() } RETURN count(*) AS n",
        "WITH a MATCH (a)-[:LIKES*1..2]->(x) RETURN count(*) AS n",
        "WITH a, b CALL { WITH a, b MERGE (a)-[r:LIKES]->(b) RETURN type(r) AS t } RETURN t",
        "FOREACH (i IN [1, 2] | MERGE (a)-[:LIKES]->(b))",
        // A body that runs once a row reads the type before it creates it
        "WITH a, b UNWIND [1, 2] AS i CALL { WITH a, b, i MERGE (a)-[:LIKES {n: i}]->(b) \
         MERGE (a)-[:Likes {n: 3 - i}]->(b) RETURN 1 AS o } RETURN count(*) AS c",
        "WITH a, b UNWIND [1, 2] AS i CALL { WITH a, b, i OPTIONAL MATCH (a)-[r:LIKES]->(b) \
         WITH a, b, i, count(r) AS c CREATE (a)-[:Likes {n: c}]->(b) RETURN 1 AS o } \
         RETURN count(*) AS c",
        // CREATE keeps the case it is given: two types
        "CREATE (a)-[:LIKES]->(b)",
    ] {
        for create in [
            "CREATE (a:Z), (b:Y)",
            "CREATE (a:Z)-[:Likes]->(b:Y)",
            "MERGE (a:Z) MERGE (b:Y) MERGE (a)-[:Likes]->(b)",
            "CREATE (a:Z), (b:Y) FOREACH (i IN [1] | CREATE (a)-[:Likes]->(b))",
            "CREATE (a:Z), (b:Y) WITH a, b \
             CALL { WITH a, b CREATE (a)-[:Likes]->(b) RETURN 1 AS one } WITH a, b",
        ] {
            let query = format!("{create} {query}");
            assert_eq!(
                outcome(&query, true, "Other"),
                outcome(&query, true, "Likes"),
                "{query}"
            );
        }
    }
    // One relationship, whichever spelling of the two came first
    let query = "CREATE (a:Z), (b:Y) \
                 FOREACH (i IN [1, 2] | MERGE (a)-[:LIKES]->(b) MERGE (a)-[:Likes]->(b))";
    let left = outcome(query, true, "Other");
    assert!(
        left.ends_with(r#"leaves [[String("LIKES"), Null, Int64(1)]]"#),
        "{left}"
    );
}

#[test]
#[cfg(feature = "cypher")]
fn a_type_a_gql_statement_inserts_matches_in_any_case() {
    for query in [
        "MATCH (:Z)-[r:LIKES]->() DELETE r",
        "MATCH (:Z)-[r:LIKES]->() SET r.n = 1 RETURN r.n AS n",
        "MATCH p = ANY SHORTEST (:Z)-[:LIKES]->+(:Y) RETURN length(p) AS n",
        "MATCH (a:Z) RETURN COUNT { MATCH (a)-[:LIKES]->() } AS n",
    ] {
        let query = format!("INSERT (:Z)-[:Likes]->(:Y) NEXT {query}");
        assert_eq!(
            outcome(&query, false, "Other"),
            outcome(&query, false, "Likes"),
            "{query}"
        );
    }
}
