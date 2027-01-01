//! An `ORDER BY ... LIMIT` computes only its sort keys before the top-k, and the items that cannot
//! raise after it (`PlannerRule::ProjectAfterTopK`): a property of a node or an edge the pattern
//! binds, a literal or a parameter is read for the rows the limit keeps, not for every row. Every
//! other item (a function call, a property of a value `WITH` binds, anything under `DISTINCT`)
//! stays before, so no error moves or disappears.
//!
//! The answer is the one the rule off gives, its column types and rows in order, an error the
//! same error, in GQL and Cypher. Each comparison runs on one session with the rule toggled.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main project_after_top_k::
//! ```

#![cfg(feature = "gql")]

use std::collections::HashMap;

use grafeo_common::types::{PropertyKey, Value};
use grafeo_engine::GrafeoDB;
use grafeo_engine::query::optimizer::{PlannerRule, PlannerRules};
use grafeo_engine::session::Session;

use crate::errors_past_a_limit::in_chunks_of;

/// Twelve `:C` comments (two share a creation time, one has no content), five `:P` people, and
/// replies from the first eight comments to people, with a weight.
fn comments() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "UNWIND range(0, 11) AS i INSERT (:C {id: 'comment_' + toString(i), \
         content: CASE WHEN i = 3 THEN null ELSE 'text ' + toString(i % 5) END, \
         created: CASE WHEN i = 7 THEN 1000 ELSE 1000 + i * 37 % 11 END, length: 20 + i % 4 * 5})",
    )
    .unwrap();
    db.execute(
        "UNWIND ['Vincent', 'Jules', 'Mia', 'Butch', 'Django'] AS name INSERT (:P {name: name})",
    )
    .unwrap();
    db.execute(
        "MATCH (m:C), (p:P) WHERE toInteger(substring(m.id, 8)) < 8 \
         AND p.name = ['Vincent', 'Jules', 'Mia', 'Butch', 'Django'][toInteger(substring(m.id, 8)) % 5] \
         INSERT (m)-[:REPLY {w: toInteger(substring(m.id, 8)) * 3}]->(p)",
    )
    .unwrap();
    db
}

#[derive(Clone, Copy, Debug)]
enum Language {
    Gql,
    Cypher,
}

fn answer_with(
    session: &mut Session,
    rules: PlannerRules,
    language: Language,
    query: &str,
    params: &HashMap<String, Value>,
) -> String {
    session.set_planner_rules(rules);
    let result = match language {
        Language::Gql => session.execute_with_params(query, params.clone()),
        Language::Cypher => session.execute_cypher_with_params(query, params.clone()),
    };
    match result {
        // The column types are part of the answer: a kept entity must stay an entity.
        Ok(result) => format!(
            "{:?} {:?} {:?}",
            result.columns,
            result.column_types,
            result.rows()
        ),
        Err(error) => format!("error: {error}"),
    }
}

/// The query with the rule and without it, on one session.
fn both(session: &mut Session, language: Language, query: &str) -> (String, String) {
    let params = HashMap::from([
        ("p".to_string(), Value::from("Alix")),
        ("five".to_string(), Value::Int64(5)),
    ]);
    let all = PlannerRules::all();
    let after = answer_with(session, all, language, query, &params);
    let before = answer_with(
        session,
        all.with(PlannerRule::ProjectAfterTopK, false),
        language,
        query,
        &params,
    );
    session.set_planner_rules(all);
    (after, before)
}

/// Each shape the rule meets, in both languages (the same text reads in both).
const QUERIES: &[&str] = &[
    // graph-bench's order plus limit
    "MATCH (m:C) WHERE m.length >= 30 RETURN m.id AS id, m.content AS content, m.created AS created \
     ORDER BY created DESC, id ASC LIMIT 5",
    // ties on the key, a limit past the rows, a null content
    "MATCH (m:C) RETURN m.content AS content, m.created AS created ORDER BY created LIMIT 4",
    "MATCH (m:C) RETURN m.id AS id, m.content AS content ORDER BY id LIMIT 50",
    // a literal, a parameter and the node itself beside the deferred property
    "MATCH (m:C) RETURN m.id AS id, 1 AS one, $p AS p, m AS node, m.content AS content ORDER BY id DESC LIMIT 3",
    // a sort key the return leaves out
    "MATCH (m:C) RETURN m.content AS content ORDER BY m.created DESC, m.id LIMIT 3",
    // a function call stays before the top-k
    "MATCH (m:C) RETURN m.id AS id, toUpper(m.content) AS loud, m.length AS length ORDER BY id LIMIT 3",
    // DISTINCT keeps every item before
    "MATCH (m:C) RETURN DISTINCT m.content AS content, m.length AS length ORDER BY content LIMIT 3",
    // an OPTIONAL MATCH's nulls: their properties are null after the top-k too
    "MATCH (m:C) OPTIONAL MATCH (m)-[r:REPLY]->(p:P) RETURN m.id AS id, p.name AS name, r.w AS w \
     ORDER BY id LIMIT 10",
    // an edge's and a far end's properties
    "MATCH (m:C)-[r:REPLY]->(p:P) RETURN r.w AS w, p.name AS name, m.id AS id ORDER BY id DESC LIMIT 4",
    // a property of a value WITH binds stays before
    "MATCH (m:C) WITH m, {a: m.content} AS r RETURN m.id AS id, r.a AS a, m.length AS length \
     ORDER BY id LIMIT 3",
    // a key computed from a returned alias
    "MATCH (m:C) RETURN m.id AS id, m.content AS content ORDER BY m.length + 0 DESC, id LIMIT 3",
    // SKIP before the LIMIT
    "MATCH (m:C) RETURN m.id AS id, m.content AS content ORDER BY id SKIP 2 LIMIT 3",
    // kept items that hold entities, through the projection below: a list of a path's nodes and a
    // map holding a node, beside a deferred property
    concat!(
        "MATCH p = (m:C)-[r:REPLY]->(x:P) RETURN nodes(p) AS ns, m.content AS content, ",
        "m.id AS id ORDER BY id LIMIT 3"
    ),
    "MATCH (m:C) RETURN {n: m} AS wrapped, m.content AS content, m.id AS id ORDER BY id LIMIT 3",
    // a key that reads the record of a renamed node or edge
    "MATCH (n:C) RETURN n AS m, n.content AS content ORDER BY m._id DESC LIMIT 2",
    "MATCH (n:C) RETURN n AS m, n.content AS content ORDER BY -m._id LIMIT 2",
    "MATCH (:C)-[r:REPLY]->(:P) RETURN r AS e, r.w AS w ORDER BY e._source DESC LIMIT 2",
    // a key that reads something of a column that hides a variable: a node, an edge, maps with and
    // without the key, one of unknown values, and one beside an item that the key repeats
    "MATCH (m:C)-[:REPLY]->(p:P) RETURN m AS p, m.content AS content ORDER BY p.length, p.id LIMIT 3",
    "MATCH (m:C)-[:REPLY]->(p:P) RETURN m AS p, m.content AS content ORDER BY -p.length, p.id LIMIT 3",
    "MATCH (m:C)-[r:REPLY]->(p:P) RETURN r AS p, m.content AS content ORDER BY p.w DESC LIMIT 3",
    "MATCH (m:C)-[:REPLY]->(p:P) RETURN {k: m.id} AS p, m.content AS content ORDER BY p.k DESC LIMIT 3",
    "MATCH (m:C)-[:REPLY]->(p:P) RETURN {x: 1} AS p, m.content AS content ORDER BY p.k, m.id LIMIT 3",
    "MATCH (m:C)-[:REPLY]->(p:P) UNWIND [{k: m.id}, null] AS x \
     RETURN x AS p, m.content AS content ORDER BY p.k DESC LIMIT 3",
    "MATCH (m:C)-[:REPLY]->(p:P) RETURN p.name AS p, m.content AS content, m.id AS id \
     ORDER BY p.name, id LIMIT 3",
    "MATCH (m:C)-[:REPLY]->(p:P) RETURN m.id AS p, m.content AS content, p.name AS name \
     ORDER BY toUpper(p.name), p LIMIT 3",
    // the same where a value has nothing for the key, an error with the rule and without it
    "MATCH (m:C)-[:REPLY]->(p:P) RETURN m.id AS p, m.content AS content ORDER BY p.name LIMIT 3",
    "MATCH (m:C)-[:REPLY]->(p:P) RETURN m.id AS p, m.content AS content ORDER BY -p.age LIMIT 3",
    // an item that raises fails as it does without the rule
    "MATCH (m:C) RETURN m.id AS id, m.length / 0 AS broken, m.content AS content ORDER BY id LIMIT 3",
    // one of a row the limit drops, under a key that is not returned
    "MATCH (m:C) RETURN m.content AS content, 1 / (m.length - 35) AS broken ORDER BY m.length LIMIT 1",
    // every column of the pattern beside an item (Cypher alone reads it)
    "MATCH (m:C) RETURN *, m.content AS t ORDER BY m.created LIMIT 2",
];

/// Every shape gives the answer the rule off gives, in GQL and Cypher.
#[test]
fn every_shape_answers_as_without_the_rule() {
    let db = comments();
    let mut session = db.session();
    let mut wrong = Vec::new();
    for language in [Language::Gql, Language::Cypher] {
        for query in QUERIES {
            let (after, before) = both(&mut session, language, query);
            if after != before {
                wrong.push(format!(
                    "{language:?}: {query}\n  after  {after}\n  before {before}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// `ORDER BY m._id` reads the record of the returned node, so the limit keeps the first rows of
/// that order: the rule sorted by a property no node has.
///
/// Reported by Threadwise in #882.
#[test]
fn a_limit_keeps_the_first_rows_by_the_id_in_the_record() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Note {id: 1, text: 'b'})-[:R {w: 1}]->(:Note {id: 2, text: 'a'})-[:R {w: 2}]->(:Tag)")
        .unwrap();
    for language in ["gql", "cypher"] {
        for (query, expected) in [
            (
                "MATCH (n:Note) RETURN n AS m, n.text AS text ORDER BY m._id DESC LIMIT 1",
                Value::from("a"),
            ),
            (
                "MATCH (n:Note) RETURN n AS m, n.text AS text ORDER BY -m._id LIMIT 1",
                Value::from("a"),
            ),
            (
                "MATCH ()-[r:R]->() RETURN r AS e, r.w AS w ORDER BY e._target DESC LIMIT 1",
                Value::Int64(2),
            ),
        ] {
            let result = db.execute_language(query, language, None).unwrap();
            let found: Vec<&Value> = result.rows().iter().map(|row| &row[1]).collect();
            assert_eq!(found, [&expected], "{language} `{query}`");
        }
    }
}

/// The sort keys that the RETURN of [`UNRETURNED`] does not give: up and down, nulls at either end,
/// ties across the limit, two of which one is a column, and of an edge, a far node and an OPTIONAL
/// MATCH's null.
const KEYS: &[&str] = &[
    "m.created",
    "m.created DESC",
    "m.length",
    "m.length DESC, m.id",
    "m.content NULLS FIRST, m.id",
    "m.content DESC NULLS LAST, m.created",
    "loud DESC, m.length",
    "m.none, m.created",
    "r.w DESC, m.id",
    "p.name, m.id DESC",
    "m._id DESC",
    "m._labels, m.id",
    "r._type, m.created",
];

/// The items of a RETURN under a key it does not give: with aliases and without,
/// beside a call, a literal, a parameter, a volatile call left out, an edge and a map, under names
/// that look like the key's, and forms that stay as they are.
const UNRETURNED: &[&str] = &[
    "m.content AS content, toUpper(m.id) AS loud",
    "m.content, toUpper(m.id) AS loud",
    "m.content AS content, m.id, toUpper(m.id) AS loud",
    "m.content, p.name, r.w, toUpper(m.id) AS loud",
    "m.content AS m_created, m.id AS `m.created`, toUpper(m.id) AS loud",
    "m.content, m.content AS again, toUpper(m.content) AS loud",
    "r AS e, p.name AS who, {n: m} AS wrapped, m.content AS content, toUpper(m.id) AS loud",
    "m.id AS id, 1 AS one, $p AS given, toUpper(m.id) AS loud",
    // Without a name for the call: it has to stay
    "m.content AS content, size(m.id), toUpper(m.id) AS loud",
    // Its items are its rows
    "DISTINCT m.content AS content, m.created AS created, toUpper(m.id) AS loud",
];

/// What cuts the sorted rows: none, one, within ties, at and past the twelve rows, by a parameter.
const CUTS: &[&str] = &[
    "LIMIT 0",
    "LIMIT 1",
    "LIMIT 5",
    "LIMIT 50",
    "LIMIT $five",
    "SKIP 0 LIMIT 3",
    "SKIP 1 LIMIT 1",
    "SKIP 5 LIMIT 4",
    "SKIP $five LIMIT $five",
    "SKIP 12 LIMIT 3",
    "SKIP 40 LIMIT 3",
    "SKIP 4",
];

/// A key that the RETURN does not give (#890), and a SKIP before the LIMIT: the rows, their order
/// and their types are those of the rule off.
///
/// Reported by Threadwise in #890.
#[test]
fn a_key_that_is_not_returned_answers_as_without_the_rule() {
    let db = comments();
    let mut session = db.session();
    let mut wrong = Vec::new();
    for language in [Language::Gql, Language::Cypher] {
        for items in UNRETURNED {
            for key in KEYS {
                for cut in CUTS {
                    let query = format!(
                        "MATCH (m:C) OPTIONAL MATCH (m)-[r:REPLY]->(p:P) \
                         RETURN {items} ORDER BY {key} {cut}"
                    );
                    let (after, before) = both(&mut session, language, &query);
                    if after != before {
                        wrong.push(format!(
                            "{language:?}: {query}\n  after  {after}\n  before {before}"
                        ));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The rows of a hand-made order, by a key that no column gives, in chunks of one, two and three
/// rows too: the items read after the sort are those of its rows, whichever chunk they came in.
/// Without a limit `RETURN n` runs as a sort that projects what it kept.
#[test]
fn a_key_that_is_not_returned_keeps_the_first_rows_of_its_order() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "UNWIND [['Mia', 3], ['Gus', 1], ['Alix', 2], ['Butch', 2]] AS row \
         INSERT (:Note {text: row[0], at: row[1]})",
    )
    .unwrap();
    db.execute("INSERT (:Note {text: 'Jules'})").unwrap();
    // The note without a time is last in GQL and first in Cypher.
    for (language, newest_first) in [
        ("gql", vec!["Mia", "Alix", "Butch", "Gus", "Jules"]),
        ("cypher", vec!["Jules", "Mia", "Alix", "Butch", "Gus"]),
    ] {
        for (rest, expected) in [
            ("ORDER BY n.at LIMIT 2", vec!["Gus", "Alix"]),
            ("ORDER BY n.at LIMIT 3", vec!["Gus", "Alix", "Butch"]),
            ("ORDER BY n.at, n.text DESC LIMIT 2", vec!["Gus", "Butch"]),
            ("ORDER BY n.at SKIP 1 LIMIT 2", vec!["Alix", "Butch"]),
            ("ORDER BY n.at SKIP 3 LIMIT 9", vec!["Mia", "Jules"]),
            ("ORDER BY n.at SKIP 2", vec!["Butch", "Mia", "Jules"]),
            ("ORDER BY n.at DESC", newest_first),
            (
                "ORDER BY n.at",
                vec!["Gus", "Alix", "Butch", "Mia", "Jules"],
            ),
        ] {
            for item in ["n.text", "n.text AS t", "n"] {
                let query = format!("MATCH (n:Note) RETURN {item} {rest}");
                for size in [None, Some(1), Some(2), Some(3)] {
                    let result =
                        in_chunks_of(size, || db.execute_language(&query, language, None)).unwrap();
                    let found: Vec<&str> = (result.rows().iter().map(|row| match &row[0] {
                        Value::Map(node) => node[&PropertyKey::new("text")].as_str().unwrap(),
                        text => text.as_str().unwrap(),
                    }))
                    .collect();
                    assert_eq!(
                        found, expected,
                        "{language} in chunks of {size:?} `{query}`"
                    );
                }
            }
        }
    }
}

/// The languages that share the rule: a key beside the columns gives the rows of the rule off.
#[cfg(all(feature = "graphql", feature = "gremlin", feature = "sql-pgq"))]
#[test]
fn the_other_languages_answer_as_without_the_rule() {
    let db = comments();
    for (language, query) in [
        (
            "graphql",
            "{ c(orderBy: { created: DESC }, first: 3) { content id } }",
        ),
        (
            "graphql",
            "{ c(orderBy: { length: ASC }, first: 3, skip: 2) { content } }",
        ),
        (
            "gremlin",
            "g.V().hasLabel('C').order().by('created', desc).limit(3).values('content')",
        ),
        (
            "sql",
            "SELECT t.content FROM GRAPH_TABLE (MATCH (m:C) COLUMNS (m.content AS content, \
             m.created AS created)) AS t ORDER BY t.created DESC LIMIT 3",
        ),
        (
            "sql",
            "SELECT content FROM GRAPH_TABLE (MATCH (m:C) COLUMNS (m.content AS content, \
             m.created AS created)) ORDER BY created LIMIT 3 OFFSET 2",
        ),
    ] {
        let answer = |on: bool| {
            let mut session = db.session();
            session.set_planner_rules(PlannerRules::all().with(PlannerRule::ProjectAfterTopK, on));
            match session.execute_language(query, language, None) {
                Ok(result) => format!("{:?} {:?}", result.columns, result.rows()),
                Err(error) => panic!("{language} `{query}`: {error}"),
            }
        };
        assert_eq!(answer(true), answer(false), "{language} `{query}`");
    }
}

/// Pages of one row, each sorted anew, are together the whole sorted result, ties included.
#[test]
fn pages_of_one_row_give_the_whole_result() {
    let db = comments();
    let query = "MATCH (m:C) RETURN m.id, m.content AS content ORDER BY m.length";
    let whole = db.execute(query).unwrap().rows().to_vec();
    assert_eq!(whole.len(), 12);
    let pages: Vec<Vec<Value>> = (0..12)
        .flat_map(|skip| {
            let page = db.execute(&format!("{query} SKIP {skip} LIMIT 1"));
            page.unwrap().rows().to_vec()
        })
        .collect();
    assert_eq!(pages, whole);
}

/// A node that has a property of the name `_id`, a deleted one that an older snapshot still sees,
/// and a file opened again: a key that is not returned reads what the rule off reads.
#[test]
fn a_key_that_is_not_returned_reads_its_own_view() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("notes.grafeo");
    let queries = [
        "MATCH (m:C) RETURN m.content AS content, m.id ORDER BY m.created DESC LIMIT 4",
        "MATCH (m:C) RETURN m.content AS content, m.id ORDER BY m._id DESC LIMIT 4",
        "MATCH (m:C) RETURN m.content AS content, m.id ORDER BY m.length SKIP 2 LIMIT 4",
    ];
    let answers = |session: &mut Session| {
        queries.map(|query| {
            let (after, before) = both(session, Language::Gql, query);
            assert_eq!(after, before, "`{query}`");
            assert!(!after.starts_with("error"), "`{query}`: {after}");
            after
        })
    };
    let written = {
        let db = GrafeoDB::open(&path).unwrap();
        db.execute(
            "UNWIND range(0, 9) AS i INSERT (:C {id: 'comment_' + toString(i), `_id`: 0 - i, \
             content: 'text ' + toString(i), created: i * 7 % 10, length: i % 3})",
        )
        .unwrap();
        let mut reader = db.session();
        reader.begin_transaction().unwrap();
        let before = answers(&mut reader);
        db.execute("MATCH (m:C) WHERE m.created > 6 DETACH DELETE m")
            .unwrap();
        db.execute("MATCH (m:C) SET m.created = 0 - m.created, m.content = 'changed'")
            .unwrap();
        assert_eq!(
            answers(&mut reader),
            before,
            "the snapshot reads what it saw"
        );
        reader.rollback().unwrap();
        let written = answers(&mut db.session());
        assert_ne!(written, before);
        db.close().unwrap();
        written
    };
    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(answers(&mut db.session()), written, "after a reopen");
}

/// After a write of the statement the reads stay where they were, one row at a time too.
#[test]
fn a_write_before_the_return_reads_as_without_the_rule() {
    for write in [
        "MATCH (m:C) SET m.created = 0 - m.created",
        "MATCH (m:C) SET m.created = 0 - m.created WITH m MATCH (m)-[:REPLY]->(:P)",
        "MATCH (m:C) WITH m SET m.content = m.id",
    ] {
        for rest in [
            "RETURN m.content AS content ORDER BY m.created LIMIT 3",
            "RETURN m.content ORDER BY m.created, m.id LIMIT 3",
            "RETURN m.id AS id, m.content AS content ORDER BY id SKIP 1 LIMIT 3",
        ] {
            for language in [Language::Gql, Language::Cypher] {
                let query = format!("{write} {rest}");
                let answer = |on: bool| {
                    let rules = PlannerRules::all().with(PlannerRule::ProjectAfterTopK, on);
                    let db = comments();
                    answer_with(&mut db.session(), rules, language, &query, &HashMap::new())
                };
                let after = answer(true);
                assert_eq!(after, answer(false), "{language:?} `{query}`");
                assert!(!after.starts_with("error"), "`{query}`: {after}");
            }
        }
    }
}

/// An old snapshot reads its own view through the deferred items: content changed after it began
/// is read as it was, for the rows the limit keeps.
#[test]
fn an_old_snapshot_reads_the_deferred_items_at_its_view() {
    let db = comments();
    let query = "MATCH (m:C) RETURN m.id AS id, m.content AS content ORDER BY id LIMIT 3";
    let mut reader = db.session();
    reader.begin_transaction().unwrap();
    let before = both(&mut reader, Language::Gql, query);
    db.execute("MATCH (m:C) SET m.content = 'changed'").unwrap();
    let under = both(&mut reader, Language::Gql, query);
    assert_eq!(under.0, under.1);
    assert_eq!(under, before, "the snapshot reads what it saw");
    reader.rollback().unwrap();
}

fn plan(db: &GrafeoDB, query: &str, rules: PlannerRules) -> String {
    let mut session = db.session();
    session.set_planner_rules(rules);
    let result = session.execute(&format!("EXPLAIN {query}")).unwrap();
    result.rows()[0][0].as_str().unwrap().to_string()
}

/// The deferred items move above the limit where the rule may move them, and nothing moves where
/// it may not: under `DISTINCT`, when no item can move, or with the rule off.
#[test]
fn the_plan_defers_only_what_it_may() {
    let db = comments();
    let all = PlannerRules::all();
    let moved = "MATCH (m:C) RETURN m.id AS id, m.content AS content ORDER BY id LIMIT 3";
    for query in [
        moved,
        // entities kept below, beside the deferred content
        concat!(
            "MATCH p = (m:C)-[r:REPLY]->(x:P) RETURN nodes(p) AS ns, m.content AS content, ",
            "m.id AS id ORDER BY id LIMIT 3"
        ),
        "MATCH (m:C) RETURN {n: m} AS wrapped, m.content AS content, m.id AS id ORDER BY id LIMIT 3",
        // `node` is a new name, and `m` the variable itself
        "MATCH (m:C) RETURN m AS node, m.content AS content ORDER BY node.id LIMIT 3",
        "MATCH (m:C) RETURN m, m.content AS content ORDER BY m.id LIMIT 3",
        // a key that reads the column itself, though it has the name of a variable
        "MATCH (m:C)-[:REPLY]->(p:P) RETURN m.id AS p, m.content AS content ORDER BY p LIMIT 3",
        "MATCH (m:C)-[:REPLY]->(p:P) RETURN m.id AS p, m.content AS content ORDER BY p DESC LIMIT 3",
        "MATCH (m:C)-[:REPLY]->(p:P) RETURN m.id AS p, m.content AS content ORDER BY toLower(p) LIMIT 3",
        "MATCH (m:C)-[:REPLY]->(p:P) RETURN m AS p, m.content AS content ORDER BY -p.length LIMIT 3",
        "MATCH (m:C)-[:REPLY]->(p:P) RETURN {k: m.length} AS p, m.content AS content ORDER BY -p.k LIMIT 3",
        // or something of it, whether that is known to be there or checked in each row
        "MATCH (m:C)-[:REPLY]->(p:P) RETURN m AS p, m.content AS content ORDER BY p.length LIMIT 3",
        "MATCH (m:C)-[r:REPLY]->(p:P) RETURN r AS p, m.content AS content ORDER BY p.w LIMIT 3",
        "MATCH (m:C)-[:REPLY]->(p:P) RETURN {k: m.length} AS p, m.content AS content ORDER BY p.k LIMIT 3",
        // a key that is not returned (#890), of a node and of an edge, and items without a name
        "MATCH (m:C) RETURN m.content AS content ORDER BY m.created LIMIT 3",
        "MATCH (m:C) RETURN m.content ORDER BY m.created DESC, m.id LIMIT 3",
        "MATCH (m:C) RETURN m.content, m.created ORDER BY m.created LIMIT 3",
        "MATCH (m:C)-[r:REPLY]->(p:P) RETURN p.name, m.content AS content ORDER BY r.w LIMIT 3",
        "MATCH (m:C) RETURN m.content, m.id AS id ORDER BY id LIMIT 3",
        "MATCH (m:C) RETURN m.content, toUpper(m.id) AS loud ORDER BY m.created LIMIT 3",
        // a SKIP before the LIMIT
        "MATCH (m:C) RETURN m.id AS id, m.content AS content ORDER BY id SKIP 2 LIMIT 3",
        "MATCH (m:C) RETURN m.content ORDER BY m.created SKIP $s LIMIT 3",
    ] {
        let text = plan(&db, query, all);
        assert!(
            text.starts_with("Return") && text.contains("Limit"),
            "the content is read above the limit for {query}:\n{text}"
        );
    }
    for query in [
        "MATCH (m:C) RETURN DISTINCT m.content AS content, m.id AS id ORDER BY id LIMIT 3",
        "MATCH (m:C) RETURN m.id AS id, toUpper(m.content) AS loud ORDER BY id LIMIT 3",
        "MATCH (m:C) WITH m, {a: m.content} AS r RETURN m.id AS id, r.a AS a ORDER BY id LIMIT 3",
        "MATCH (m:C) RETURN m.id AS id ORDER BY id LIMIT 3",
        "MATCH (n:C) RETURN n AS m, n.content AS content ORDER BY m._id LIMIT 3",
        "MATCH (m:C) RETURN m.id AS id, m.content AS content ORDER BY id",
        // a key that repeats an item beside a column that has the name of its variable
        "MATCH (m:C)-[:REPLY]->(p:P) RETURN p.name AS p, m.content AS content ORDER BY p.name LIMIT 3",
        "MATCH (m:C)-[r:REPLY]->(:P) RETURN r.w AS r, m.content AS content ORDER BY r.w SKIP 1 LIMIT 3",
        "MATCH (m:C)-[:REPLY]->(p:P) RETURN m.id AS p, p.name AS n, m.content AS content ORDER BY p, p.name LIMIT 3",
        // a key that is not returned and may raise, is a whole node, or has a subquery
        "MATCH (m:C) RETURN m.content AS content ORDER BY 0 - m.created LIMIT 3",
        "MATCH (m:C) RETURN m.content AS content ORDER BY m LIMIT 3",
        "MATCH (m:C) RETURN m.content AS content ORDER BY COUNT { (m)-[:REPLY]->(:P) } LIMIT 3",
        "MATCH (m:C) WITH {k: m.id} AS v, m RETURN m.content AS content ORDER BY v.k LIMIT 3",
        // an item without a name that has to stay, and nothing read but the keys
        "MATCH (m:C) RETURN m.content AS content, size(m.id) ORDER BY m.created LIMIT 3",
        "MATCH (m:C) RETURN m.id ORDER BY m.id LIMIT 3",
        "MATCH (m:C) RETURN m.id AS a, m.id AS b ORDER BY m.id LIMIT 3",
        // a set, a write before the RETURN, and a SKIP alone
        "MATCH (m:C) RETURN DISTINCT m.content AS content, m.created AS created ORDER BY m.created LIMIT 3",
        "MATCH (m:C) SET m.seen = true RETURN m.content AS content ORDER BY m.created LIMIT 3",
        "MATCH (m:C) SET m.seen = true RETURN m.content, m.id AS id ORDER BY id LIMIT 3",
        "MATCH (m:C) SET m.seen = true RETURN m.id AS id, m.content AS content ORDER BY id SKIP 1 LIMIT 3",
        "MATCH (m:C) RETURN m.content AS content ORDER BY m.created SKIP 2",
    ] {
        let text = plan(&db, query, all);
        assert!(
            !text.starts_with("Return"),
            "nothing moves for {query}:\n{text}"
        );
    }
    let off = plan(&db, moved, all.with(PlannerRule::ProjectAfterTopK, false));
    assert!(!off.starts_with("Return"), "{off}");
}
