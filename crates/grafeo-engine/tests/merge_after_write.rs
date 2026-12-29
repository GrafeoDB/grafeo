//! A `MERGE` after a write in the same query sees everything the query wrote
//! before it, as clause-at-a-time semantics ask (ISO GQL, openCypher): it
//! reads its whole writing input first, as `MATCH` and `OPTIONAL MATCH` do,
//! so a row finds what a later row's earlier clause wrote instead of creating
//! it again. Here the row `i` writes the node `k: i`, and its `MERGE` looks
//! for `k: n + 1 - i`, which a later row writes for the first half of the
//! rows. A `MERGE` still sees what it created for the rows before: two rows
//! with one key create one node. For node and relationship patterns, with
//! `ON MATCH SET` and `ON CREATE SET`, with and without a property index, in
//! GQL and Cypher. These queries write, so they are no cases of the
//! differential test corpus (which only reads).
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main merge_after_write::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::{GrafeoDB, Session};

#[derive(Debug, Clone, Copy)]
enum Language {
    Gql,
    Cypher,
}

const LANGUAGES: [Language; 2] = [Language::Gql, Language::Cypher];

/// The rows the input writes, one node `(:P {k: i})` each.
const ROWS: i64 = 300;

/// More rows than a chunk holds (2048).
const MANY_ROWS: i64 = 2100;

fn run(session: &Session, language: Language, query: &str) -> Vec<Vec<Value>> {
    let result = match language {
        Language::Gql => session.execute(query),
        Language::Cypher => session.execute_cypher(query),
    };
    result
        .unwrap_or_else(|error| panic!("{language:?} `{query}` failed: {error}"))
        .rows()
        .to_vec()
}

fn int(value: i64) -> Value {
    Value::Int64(value)
}

/// The writing input of `rows` rows, `(:P {k: i})` each, followed by `rest`,
/// in which `LAST` stands for `rows + 1`.
fn after_node_writes(language: Language, rows: i64, rest: &str) -> String {
    let rest = rest.replace("LAST", &(rows + 1).to_string());
    match language {
        Language::Gql => format!("FOR i IN range(1, {rows}) INSERT (:P {{k: i}}) WITH i {rest}"),
        Language::Cypher => {
            format!("UNWIND range(1, {rows}) AS i CREATE (:P {{k: i}}) WITH i {rest}")
        }
    }
}

/// The number of `P` nodes, and of those with a `matched` and a `created`
/// property.
const COUNT_P: &str = "MATCH (p:P) RETURN count(p), count(p.matched), count(p.created)";

/// Runs the writing input of `rows` rows followed by `rest` on a new
/// database, with and without a property index on `k`, in both languages,
/// and checks [`COUNT_P`] after it.
fn assert_merges(rows: i64, rest: &str, counts: [i64; 3]) {
    for language in LANGUAGES {
        for indexed in [false, true] {
            if rows > ROWS && !indexed {
                // A scan per row of so many rows would make the test slow.
                continue;
            }
            let db = GrafeoDB::new_in_memory();
            if indexed {
                db.create_property_index("k").unwrap();
            }
            let session = db.session();
            let query = after_node_writes(language, rows, rest);
            run(&session, language, &query);
            assert_eq!(
                run(&session, language, COUNT_P),
                [counts.map(int)],
                "{language:?} `{query}` (index: {indexed})"
            );
        }
    }
}

#[test]
fn a_merge_after_a_write_finds_the_later_rows_nodes() {
    assert_merges(ROWS, "MERGE (t:P {k: LAST - i})", [ROWS, 0, 0]);
    assert_merges(MANY_ROWS, "MERGE (t:P {k: LAST - i})", [MANY_ROWS, 0, 0]);
}

/// Every row matches, so `ON MATCH SET` runs for every node and `ON CREATE
/// SET` for none.
#[test]
fn a_merge_after_a_write_matches_with_on_match_set() {
    assert_merges(
        ROWS,
        "MERGE (t:P {k: LAST - i}) ON MATCH SET t.matched = i ON CREATE SET t.created = i",
        [ROWS, ROWS, 0],
    );
}

/// The row 1 looks for `k: LAST`, which no row writes: that one node is
/// created, the others are matched.
#[test]
fn a_merge_after_a_write_creates_only_what_no_row_wrote() {
    assert_merges(
        ROWS,
        "MERGE (t:P {k: LAST + 1 - i}) ON MATCH SET t.matched = i ON CREATE SET t.created = i",
        [ROWS + 1, ROWS - 1, 1],
    );
}

/// GQL takes a `MERGE` right after an `INSERT`.
#[test]
fn a_merge_right_after_an_insert_finds_the_later_rows_nodes() {
    for indexed in [false, true] {
        let db = GrafeoDB::new_in_memory();
        if indexed {
            db.create_property_index("k").unwrap();
        }
        let session = db.session();
        let query = format!(
            "FOR i IN range(1, {ROWS}) INSERT (:P {{k: i}}) MERGE (t:P {{k: {LAST} - i}}) \
             ON MATCH SET t.matched = i ON CREATE SET t.created = i",
            LAST = ROWS + 1
        );
        run(&session, Language::Gql, &query);
        assert_eq!(
            run(&session, Language::Gql, COUNT_P),
            [[int(ROWS), int(ROWS), int(0)]],
            "`{query}` (index: {indexed})"
        );
    }
}

/// A `MERGE` after a write still sees what it created for the rows before
/// its own: the two rows of key 3 create one node.
#[test]
fn a_merge_after_a_write_sees_its_own_earlier_rows() {
    for language in LANGUAGES {
        let db = GrafeoDB::new_in_memory();
        let session = db.session();
        let query = match language {
            Language::Gql => {
                "FOR i IN [1, 2] INSERT (:N {k: i}) WITH i \
                              FOR k IN [3, 3, 19] MERGE (:P {k: k})"
            }
            Language::Cypher => {
                "UNWIND [1, 2] AS i CREATE (:N {k: i}) WITH i \
                                 UNWIND [3, 3, 19] AS k MERGE (:P {k: k})"
            }
        };
        run(&session, language, query);
        assert_eq!(
            run(&session, language, COUNT_P),
            [[int(2), int(0), int(0)]],
            "{language:?} `{query}`"
        );
    }
}

/// The row `i` merges the hubs `k: i` and `k: i + 1` and links them, then
/// merges the link from `k: 5 - i` to `k: 6 - i`, which the row `5 - i`
/// writes: for the first rows a later one. Every link is matched.
#[test]
fn a_relationship_merge_after_a_write_finds_the_later_rows_edges() {
    for language in LANGUAGES {
        let db = GrafeoDB::new_in_memory();
        let session = db.session();
        let query = match language {
            Language::Gql => {
                "FOR i IN range(1, 4) MERGE (a:Hub {k: i}) MERGE (b:Hub {k: i + 1}) \
                 INSERT (a)-[:R]->(b) WITH i MERGE (c:Hub {k: 5 - i}) MERGE (d:Hub {k: 6 - i}) \
                 MERGE (c)-[r:R]->(d) ON MATCH SET r.matched = i ON CREATE SET r.created = i"
            }
            Language::Cypher => {
                "UNWIND range(1, 4) AS i MERGE (a:Hub {k: i}) MERGE (b:Hub {k: i + 1}) \
                 CREATE (a)-[:R]->(b) WITH i MERGE (c:Hub {k: 5 - i}) MERGE (d:Hub {k: 6 - i}) \
                 MERGE (c)-[r:R]->(d) ON MATCH SET r.matched = i ON CREATE SET r.created = i"
            }
        };
        run(&session, language, query);
        assert_eq!(
            run(
                &session,
                language,
                "MATCH ()-[r:R]->() RETURN count(r), count(r.matched), count(r.created)"
            ),
            [[int(4), int(4), int(0)]],
            "{language:?} `{query}`"
        );
        assert_eq!(
            run(&session, language, "MATCH (h:Hub) RETURN count(h)"),
            [[int(5)]],
            "{language:?} `{query}`"
        );
    }
}

/// The same links between the hubs `k: 1` to `k: 5` that are there before
/// the query, with the relationship `MERGE` right after the write of the
/// links (no `MERGE` of nodes between them).
#[test]
fn a_relationship_merge_right_after_a_create_finds_the_later_rows_edges() {
    for language in LANGUAGES {
        let db = GrafeoDB::new_in_memory();
        let session = db.session();
        run(
            &session,
            Language::Cypher,
            "UNWIND range(1, 5) AS k CREATE (:Hub {k: k})",
        );
        let (rows, insert) = match language {
            Language::Gql => ("FOR i IN range(1, 4)", "INSERT"),
            Language::Cypher => ("UNWIND range(1, 4) AS i", "CREATE"),
        };
        let query = format!(
            "{rows} MATCH (a:Hub {{k: i}}), (b:Hub {{k: i + 1}}), (c:Hub {{k: 5 - i}}), \
             (d:Hub {{k: 6 - i}}) {insert} (a)-[:R]->(b) \
             MERGE (c)-[r:R]->(d) ON MATCH SET r.matched = i ON CREATE SET r.created = i"
        );
        run(&session, language, &query);
        assert_eq!(
            run(
                &session,
                language,
                "MATCH ()-[r:R]->() RETURN count(r), count(r.matched), count(r.created)"
            ),
            [[int(4), int(4), int(0)]],
            "{language:?} `{query}`"
        );
    }
}

/// `PROFILE` runs the plan too, and writes what the query writes.
#[test]
fn a_merge_after_a_write_profiles() {
    for language in LANGUAGES {
        let db = GrafeoDB::new_in_memory();
        let session = db.session();
        let query = after_node_writes(language, 3, "MERGE (t:P {k: LAST - i}) RETURN count(*)");
        let rows = run(&session, language, &format!("PROFILE {query}"));
        let Value::String(text) = &rows[0][0] else {
            panic!("{language:?} `PROFILE {query}` returned {rows:?}");
        };
        assert!(
            text.lines().next().unwrap_or_default().contains("rows=1"),
            "{language:?} the top line of\n{text}"
        );
        assert_eq!(
            run(&session, language, COUNT_P),
            [[int(3), int(0), int(0)]],
            "{language:?} `PROFILE {query}`"
        );
    }
}

/// The rows of the #288 chain: `from` and `to` words with the type ids of
/// their link.
fn word_rows(rows: &[(&str, &str, &[i64])]) -> Value {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use grafeo_common::types::PropertyKey;

    let rows: Vec<Value> = rows
        .iter()
        .map(|(from, to, types)| {
            let map: BTreeMap<PropertyKey, Value> = [
                (PropertyKey::new("from"), Value::from(*from)),
                (PropertyKey::new("to"), Value::from(*to)),
                (
                    PropertyKey::new("type_ids"),
                    Value::List(types.iter().copied().map(Value::Int64).collect()),
                ),
            ]
            .into_iter()
            .collect();
            Value::Map(Arc::new(map))
        })
        .collect();
    Value::List(rows.into())
}

/// The user's chain of #288: two node MERGEs, a relationship MERGE between
/// them and a SET that appends the type ids the relationship does not have
/// yet. Run twice, it keeps one node per word, one relationship per pair and
/// each type id once, with and without a property index on `name`.
#[test]
fn chained_merge_upsert_appends_list_once() {
    const CHAIN: &str = concat!(
        "UNWIND $rows AS row ",
        "MERGE (a:Word {name: row.from}) ",
        "MERGE (b:Word {name: row.to}) ",
        "MERGE (a)-[r:FORM]->(b) ",
        "SET r.types = COALESCE(r.types, []) + ",
        "[t IN row.type_ids WHERE NOT t IN COALESCE(r.types, [])]",
    );

    for indexed in [false, true] {
        let db = GrafeoDB::new_in_memory();
        if indexed {
            db.create_property_index("name").unwrap();
        }
        let session = db.session();
        let params = std::collections::HashMap::from([(
            "rows".to_string(),
            word_rows(&[("go", "went", &[1, 2]), ("go", "gone", &[2])]),
        )]);
        for _ in 0..2 {
            session
                .execute_cypher_with_params(CHAIN, params.clone())
                .unwrap_or_else(|error| panic!("index: {indexed}: {error}"));
        }
        assert_eq!(
            run(&session, Language::Cypher, "MATCH (w:Word) RETURN count(w)"),
            [[int(3)]],
            "index: {indexed}"
        );
        assert_eq!(
            run(
                &session,
                Language::Cypher,
                "MATCH (a:Word)-[r:FORM]->(b:Word) RETURN a.name, b.name, r.types ORDER BY b.name"
            ),
            [
                vec![
                    Value::from("go"),
                    Value::from("gone"),
                    Value::List(vec![int(2)].into())
                ],
                vec![
                    Value::from("go"),
                    Value::from("went"),
                    Value::List(vec![int(1), int(2)].into())
                ],
            ],
            "index: {indexed}"
        );
    }
}

/// `EXPLAIN` names the index a MERGE looks its node up through (#288): with
/// a property index on `name` the plan shows `Merge (w) [index: name]`, and
/// without one the same MERGE shows no index, in GQL and Cypher.
#[test]
fn explain_shows_the_index_a_merge_uses() {
    for language in LANGUAGES {
        for indexed in [false, true] {
            let db = GrafeoDB::new_in_memory();
            if indexed {
                db.create_property_index("name").unwrap();
            }
            let session = db.session();
            let plan = run(
                &session,
                language,
                "EXPLAIN MERGE (w:Word {name: 'go'}) RETURN w.name",
            );
            let Value::String(plan) = &plan[0][0] else {
                panic!("{language:?}: EXPLAIN returns its plan as text: {plan:?}");
            };
            let merge = plan
                .lines()
                .find(|line| line.trim_start().starts_with("Merge (w)"))
                .unwrap_or_else(|| panic!("{language:?}: a Merge line in {plan}"));
            assert_eq!(
                merge.contains("[index: name]"),
                indexed,
                "{language:?} (index: {indexed}): {plan}"
            );
        }
    }
}

/// The paths of `(x)-[r]->(y)` as the properties of the three.
const PATHS: &str = "MATCH (x)-[r]->(y) RETURN properties(x), properties(r), properties(y) \
                     ORDER BY toString(properties(x)), toString(properties(y))";

/// Runs `CREATE` with `pattern` once and `MERGE` with it twice, after `before`, and asserts that
/// both leave the same paths: a value reads a node before it in the pattern, and the second
/// `MERGE` finds what the first one made.
fn assert_merges_as_created(language: Language, before: &str, pattern: &str) -> Vec<Vec<Value>> {
    let create = match language {
        Language::Gql => "INSERT",
        Language::Cypher => "CREATE",
    };
    let [created, merged] = [(create, 1), ("MERGE", 2)].map(|(clause, times)| {
        let db = GrafeoDB::new_in_memory();
        db.execute("INSERT (:Y {k: 7})").unwrap();
        let session = db.session();
        for _ in 0..times {
            run(&session, language, &format!("{before} {clause} {pattern}"));
        }
        run(&session, Language::Cypher, PATHS)
    });
    assert_eq!(merged, created, "{language:?} {before} {pattern}");
    assert!(!merged.is_empty(), "{language:?} {before} {pattern}");
    merged
}

/// A value in a merged path reads the nodes the `MERGE` makes before it, as in a `CREATE`. It was
/// null, so each run made another path.
#[test]
fn a_merged_path_reads_the_nodes_it_makes() {
    for language in LANGUAGES {
        let unwind = match language {
            Language::Gql => "FOR i IN [1, 2]",
            Language::Cypher => "UNWIND [1, 2] AS i",
        };
        for (before, pattern) in [
            ("", "(a:A {k: 1})-[:R]->(b:V {k: a.k})"),
            ("", "(a:A {k: 1})<-[:R]-(b:V {k: a.k})"),
            ("", "(a:A {k: 1})-[:R {w: a.k}]->(b:V {k: 5})"),
            (
                "",
                "(a:A {k: 1})-[:R]->(b:V {k: a.k + 1})-[:R]->(c:V {k: a.k + b.k})",
            ),
            (
                "MATCH (y:Y)",
                "(a:A {k: 1})-[:R]->(y)-[:R]->(b:V {k: a.k, l: y.k})",
            ),
            (unwind, "(a:A {k: i})-[:R]->(b:V {k: a.k})"),
        ] {
            assert_merges_as_created(language, before, pattern);
        }
        for value in [
            "coalesce(a.k, 0)",
            "a['k']",
            "keys(a)",
            "properties(a)",
            "id(a)",
            "labels(a)",
            "a IS NULL",
            "a = a",
            "[a.k, a.l]",
            "CASE WHEN a.k = 1 THEN 'one' ELSE 'other' END",
            "[a IN [{k: 5}] | a.k][0]",
            "[x IN [2] | a.k + x][0]",
        ] {
            let pattern = format!("(a:A {{k: 1, l: 'x', z: null}})-[:R]->(b:V {{k: {value}}})");
            assert_merges_as_created(language, "", &pattern);
        }
        // A key that the node does not have is null, which no second run finds
        let db = GrafeoDB::new_in_memory();
        let session = db.session();
        run(
            &session,
            language,
            "MERGE (a:A {k: 1})-[:R]->(b:V {k: a.z, l: 2})",
        );
        let stored = run(&session, language, "MATCH (b:V) RETURN b.k, b.l");
        assert_eq!(stored, [[Value::Null, int(2)]], "{language:?}");
    }
    let pattern = "(a:A {k: 1})-[:R]->(b:V {k: a{.k}})";
    assert_merges_as_created(Language::Cypher, "", pattern);
}

/// A random value is one value for the node and for what reads it.
#[test]
fn a_merged_path_reads_the_random_value_it_stores() {
    for language in LANGUAGES {
        let db = GrafeoDB::new_in_memory();
        let session = db.session();
        let query = "MERGE (a:A {k: rand()})-[:R]->(b:V {k: a.k})";
        run(&session, language, query);
        let same = run(
            &session,
            language,
            "MATCH (a:A)-[:R]->(b:V) RETURN a.k = b.k",
        );
        assert_eq!(same, [[Value::Bool(true)]], "{language:?}");
    }
}

/// Each node of a long path reads the one before it: one step each, however long the path.
#[test]
fn a_long_merged_path_reads_node_after_node() {
    let nodes: Vec<String> = (0..59)
        .map(|at| format!("(n{}:N {{k: n{at}.k + n{at}.k - {at} + 1}})", at + 1))
        .collect();
    let pattern = format!("(n0:N {{k: 0}})-[:R]->{}", nodes.join("-[:R]->"));
    for language in LANGUAGES {
        let paths = assert_merges_as_created(language, "", &pattern);
        assert_eq!(paths.len(), 59, "{language:?}");
    }
}

/// The node itself is no property value, as in a `CREATE`.
#[test]
fn a_node_of_a_merged_path_is_no_property_value() {
    for language in LANGUAGES {
        for value in [
            "a",
            "[a]",
            "{n: a}",
            "coalesce(a, 1)",
            "CASE WHEN true THEN a END",
            "CASE WHEN true THEN a ELSE 1 END",
            "[a][0]",
            "head([a])",
        ] {
            let db = GrafeoDB::new_in_memory();
            let query = format!("MERGE (a:A {{k: 1}})-[:R]->(b:V {{k: {value}}})");
            let result = match language {
                Language::Gql => db.execute(&query),
                Language::Cypher => db.execute_cypher(&query),
            };
            let error = result.expect_err(&query).to_string();
            assert!(
                error.starts_with("GRAFEO-Q006"),
                "{language:?} {query}: {error}"
            );
            assert!(
                error.contains("is no property value"),
                "{language:?} {query}: {error}"
            );
            assert_eq!(db.node_count().unwrap(), 0, "{language:?} {query}");
        }
    }
}

/// Two writers that merge one such path at once make it once: the second gets the retryable write
/// conflict, in a transaction or alone, keeps nothing of what it made, and finds the path when it
/// tries again. An id differs in each transaction, so it is no part of what the two claim.
#[test]
fn two_merges_of_a_path_that_reads_its_nodes_make_it_once() {
    for language in LANGUAGES {
        for value in ["a.k", "id(a)"] {
            for (unique, alone) in [(false, false), (false, true), (true, false), (true, true)] {
                let case = format!("{language:?} {value}, unique {unique}, alone {alone}");
                let db = GrafeoDB::new_in_memory();
                if unique {
                    db.execute("CREATE CONSTRAINT a_key FOR (a:A) ON (a.k) UNIQUE")
                        .unwrap();
                }
                let query = format!("MERGE (a:A {{k: 1}})-[:R]->(b:V {{k: {value}}})");
                let (mut first, mut second) = (db.session(), db.session());
                first.begin_transaction().unwrap();
                if !alone {
                    second.begin_transaction().unwrap();
                }
                run(&first, language, &query);
                let lost = match language {
                    Language::Gql => second.execute(&query),
                    Language::Cypher => second.execute_cypher(&query),
                };
                let error = lost.expect_err(&case).error_code();
                assert!(error.is_retryable(), "{case}: {error:?}");
                if !alone {
                    second.rollback().unwrap();
                }
                assert_eq!(db.node_count().unwrap(), 0, "{case}");
                first.commit().unwrap();
                run(&second, language, &query);
                let made = "MATCH (n) OPTIONAL MATCH (n)-[r]->() RETURN count(n), count(r)";
                let made = run(&db.session(), language, made);
                assert_eq!(made, [[int(2), int(1)]], "{case}");
            }
        }
    }
}
