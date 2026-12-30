//! The items of one `SET` apply in the order written, in GQL and Cypher: a
//! property item after a map item on the same variable is not lost
//! (`SET n = {id: 9}, n.name = 'x'` removed `name` in GQL).
//!
//! - every order of property, map and label items on one element, against a
//!   model that applies them one after the other: nodes, edges, maps written
//!   and as parameters;
//! - the same after a close and a reopen;
//! - items on two variables, where GQL and Cypher differ on purpose: GQL reads
//!   a value before the map item is written (ISO/IEC 39075 13.3 GR 6) unless a
//!   property item follows a map item on its own variable;
//! - a duplicate of a `UNIQUE` property, found in the order written;
//! - rows that reach one node, a `CALL` body, the `SET` after a MERGE.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main set_item_order::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// One item of a `SET` on `n`.
#[derive(Clone, Copy, Debug)]
enum Item {
    Property(&'static str, i64),
    /// `n = {...}` with `true`, `n += {...}` with `false`.
    Map(bool, &'static [(&'static str, i64)]),
    Label,
}

const ITEMS: [Item; 5] = [
    Item::Property("a", 1),
    Item::Property("b", 2),
    Item::Map(true, &[("a", 3), ("c", 3)]),
    Item::Map(false, &[("b", 4), ("d", 4)]),
    Item::Label,
];

/// Each order of each selection of `items`, the empty one left out.
fn orders(items: &[Item]) -> Vec<Vec<Item>> {
    let mut all = Vec::new();
    for (index, first) in items.iter().enumerate() {
        let mut rest = items.to_vec();
        rest.remove(index);
        all.push(vec![*first]);
        for mut order in orders(&rest) {
            order.insert(0, *first);
            all.push(order);
        }
    }
    all
}

/// The items as a `SET` clause, its maps written out or as parameters.
fn clause(items: &[Item], as_parameters: bool) -> (String, HashMap<String, Value>) {
    let mut parameters = HashMap::new();
    let mut written = Vec::new();
    for item in items {
        written.push(match item {
            Item::Property(key, value) => format!("n.{key} = {value}"),
            Item::Label => "n:X".to_string(),
            Item::Map(replace, entries) => {
                let (sign, name) = if *replace {
                    ("=", "replace")
                } else {
                    ("+=", "add")
                };
                if as_parameters {
                    let map = entries
                        .iter()
                        .map(|(key, value)| ((*key).into(), Value::Int64(*value)))
                        .collect();
                    parameters.insert(name.to_string(), Value::Map(Arc::new(map)));
                    format!("n {sign} ${name}")
                } else {
                    let entries: Vec<String> = entries
                        .iter()
                        .map(|(key, value)| format!("{key}: {value}"))
                        .collect();
                    format!("n {sign} {{{}}}", entries.join(", "))
                }
            }
        });
    }
    (format!("SET {}", written.join(", ")), parameters)
}

/// What an element that held `{id: 0, a: 0}` holds after `items`, one after
/// the other.
fn model(items: &[Item]) -> BTreeMap<String, i64> {
    let mut held = BTreeMap::from([("id".to_string(), 0), ("a".to_string(), 0)]);
    for item in items {
        match item {
            Item::Property(key, value) => {
                held.insert((*key).to_string(), *value);
            }
            Item::Map(replace, entries) => {
                if *replace {
                    held.clear();
                }
                held.extend(
                    entries
                        .iter()
                        .map(|(key, value)| ((*key).to_string(), *value)),
                );
            }
            Item::Label => {}
        }
    }
    held
}

const NODE: &str = "MATCH (n:P)";
const EDGE: &str = "MATCH (:Q)-[n:R]->()";

/// A node and an edge that hold `{id: 0, a: 0}`.
fn seed(db: &GrafeoDB) {
    db.execute("INSERT (:P {id: 0, a: 0}), (:Q)-[:R {id: 0, a: 0}]->(:Q)")
        .unwrap();
}

fn seeded() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    seed(&db);
    db
}

/// The properties of what `pattern` binds to `n`, all of them integers.
fn held(db: &GrafeoDB, pattern: &str) -> BTreeMap<String, i64> {
    let result = db
        .execute_cypher(&format!("{pattern} RETURN properties(n)"))
        .unwrap();
    assert_eq!(result.rows().len(), 1, "{pattern}");
    let Value::Map(map) = &result.rows()[0][0] else {
        panic!("{:?}", result.rows());
    };
    map.iter()
        .map(|(key, value)| match value {
            Value::Int64(value) => (key.as_str().to_string(), *value),
            other => panic!("{key}: {other:?}"),
        })
        .collect()
}

fn run(db: &GrafeoDB, language: &str, query: &str, parameters: HashMap<String, Value>) {
    db.execute_language(query, language, Some(parameters))
        .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
}

fn assert_written_order(pattern: &str, items: &[Item], as_parameters: bool) {
    for order in orders(items) {
        let (clause, parameters) = clause(&order, as_parameters);
        let labelled = i64::from(order.iter().any(|item| matches!(item, Item::Label)));
        for language in LANGUAGES {
            let db = seeded();
            let query = format!("{pattern} {clause}");
            run(&db, language, &query, parameters.clone());
            assert_eq!(held(&db, pattern), model(&order), "{language}: {query}");
            let result = db.execute("MATCH (n:X) RETURN count(n)").unwrap();
            assert_eq!(
                result.rows()[0][0],
                Value::Int64(labelled),
                "{language}: {query}"
            );
        }
    }
}

#[test]
fn every_order_of_items_on_a_node() {
    assert_written_order(NODE, &ITEMS, false);
}

#[test]
fn every_order_of_items_on_a_node_with_maps_as_parameters() {
    assert_written_order(NODE, &ITEMS, true);
}

/// An edge takes no label.
#[test]
fn every_order_of_items_on_an_edge() {
    assert_written_order(EDGE, &ITEMS[..4], false);
    assert_written_order(EDGE, &ITEMS[..4], true);
}

/// Two items on one property: the last one written holds, whatever stands
/// between them.
#[test]
fn the_last_item_on_a_property_holds() {
    for (items, a) in [
        ("n.a = 1, n.a = 2", 2),
        ("n.a = 1, n += {b: 5}, n.a = 2", 2),
        ("n += {a: 1}, n.a = 2, n += {a: 3}", 3),
        ("n += {a: 1}, n.a = 2, n:X, n.b = 0", 2),
        ("n = {a: 1}, n = {b: 1}, n.a = 2", 2),
        ("n = {b: 1}, n.a = 2, n.a = n.a + 5", 7),
    ] {
        for language in LANGUAGES {
            let db = seeded();
            run(
                &db,
                language,
                &format!("{NODE} SET {items}"),
                HashMap::new(),
            );
            assert_eq!(held(&db, NODE).get("a"), Some(&a), "{language}: {items}");
        }
    }
}

/// A null removes the property where it stands: also the one a map before it
/// gave, and not the one a later item gives.
#[test]
fn a_null_removes_the_property_where_it_stands() {
    let rows: [(&str, &[(&str, i64)]); 3] = [
        ("n = {a: 1, b: 1}, n.a = null", &[("b", 1)]),
        ("n += {a: null}, n.a = 5", &[("id", 0), ("a", 5)]),
        ("n.a = null, n += {a: 5}", &[("id", 0), ("a", 5)]),
    ];
    for (items, expected) in rows {
        let expected: BTreeMap<String, i64> = expected
            .iter()
            .map(|(key, value)| ((*key).to_string(), *value))
            .collect();
        for language in LANGUAGES {
            let db = seeded();
            run(
                &db,
                language,
                &format!("{NODE} SET {items}"),
                HashMap::new(),
            );
            assert_eq!(held(&db, NODE), expected, "{language}: {items}");
        }
    }
}

/// What a value reads beside a map item. `a` starts with `v = 1`, `b` with
/// `v = 2`; the expected values are GQL's, then Cypher's.
#[test]
fn what_a_value_beside_a_map_item_reads() {
    let rows: [(&str, &str, [Option<i64>; 2]); 8] = [
        // On its own variable: one item after the other, in both languages.
        ("a += {v: 7}, a.w = a.v", "a.w", [Some(7), Some(7)]),
        ("a = {v: 7}, a.w = a.v", "a.w", [Some(7), Some(7)]),
        // On another variable GQL's value is the one before the map item.
        ("a = {v: 7}, b.w = a.v", "b.w", [Some(1), Some(7)]),
        ("a += {v: 7}, b.w = a.v", "b.w", [Some(1), Some(7)]),
        // A property item on the map's own variable orders the whole clause.
        ("a = {v: 7}, b.w = a.v, a.x = 1", "b.w", [Some(7), Some(7)]),
        ("b.w = a.v, a = {v: 7}", "b.w", [Some(1), Some(1)]),
        // A map item does not read what a later item sets.
        ("a = properties(b), b.w = 5", "a.w", [None, None]),
        ("a = properties(b), b.w = 5", "b.w", [Some(5), Some(5)]),
    ];
    for (items, read, expected) in rows {
        for (language, expected) in LANGUAGES.into_iter().zip(expected) {
            let db = GrafeoDB::new_in_memory();
            db.execute("INSERT (:A {v: 1}), (:B {v: 2})").unwrap();
            let query = format!("MATCH (a:A), (b:B) SET {items}");
            run(&db, language, &query, HashMap::new());
            let result = db
                .execute(&format!("MATCH (a:A), (b:B) RETURN {read}"))
                .unwrap();
            assert_eq!(
                result.rows()[0][0],
                expected.map_or(Value::Null, Value::Int64),
                "{language}: {query}: {read}"
            );
        }
    }
}

/// Each row runs all of its items before the next row starts, also where the
/// rows reach one node, and over more rows than a chunk holds.
#[test]
fn each_row_runs_its_items_in_turn() {
    const ROWS: i64 = 2100;
    for (language, rows) in [("gql", "FOR i IN"), ("cypher", "UNWIND")] {
        let db = seeded();
        let list = match language {
            "gql" => format!("{rows} range(1, {ROWS})"),
            _ => format!("{rows} range(1, {ROWS}) AS i"),
        };
        let query =
            format!("{list} {NODE} SET n = {{a: i, sum: n.sum}}, n.sum = coalesce(n.sum, 0) + i");
        run(&db, language, &query, HashMap::new());
        assert_eq!(
            held(&db, NODE),
            BTreeMap::from([
                ("a".to_string(), ROWS),
                ("sum".to_string(), ROWS * (ROWS + 1) / 2),
            ]),
            "{language}"
        );
    }
}

/// A duplicate is found when the value is written, so the order written decides
/// it: a value that a later item frees is still taken, one that an earlier item
/// freed is not.
#[test]
fn a_duplicate_is_found_in_the_order_written() {
    for language in LANGUAGES {
        for (items, expected) in [
            ("a = {i: 1, key: 1}, b.key = 2", None),
            ("b.key = 2, a = {i: 1, key: 1}", Some([1, 2])),
            ("a = {i: 1, key: 3}, b.key = 0", Some([3, 0])),
            ("b.key = 0, a = {i: 1, key: 3}", None),
        ] {
            let db = GrafeoDB::new_in_memory();
            for statement in [
                "CREATE CONSTRAINT FOR (n:U) ON (n.key) UNIQUE",
                "INSERT (:U {i: 1, key: 0}), (:U {i: 2, key: 1})",
            ] {
                db.execute(statement).unwrap();
            }
            let query = format!("MATCH (a:U {{i: 1}}), (b:U {{i: 2}}) SET {items}");
            let outcome = db.execute_language(&query, language, None);
            match (&outcome, expected) {
                (Err(error), None) => {
                    let error = error.to_string();
                    assert!(
                        error.contains("GRAFEO-V001"),
                        "{language}: {query}: {error}"
                    );
                }
                (Ok(_), Some(_)) => {}
                _ => panic!("{language}: {query}: {outcome:?}"),
            }
            let result = db.execute("MATCH (n:U) RETURN n.key ORDER BY n.i").unwrap();
            let keys: Vec<_> = result.rows().iter().map(|row| row[0].clone()).collect();
            assert_eq!(
                keys,
                expected.unwrap_or([0, 1]).map(Value::Int64),
                "{language}: {query}"
            );
        }
    }
}

/// A `CALL` body and the `SET` after a MERGE follow the same rule.
#[test]
fn in_a_call_body_and_after_a_merge() {
    let expected = BTreeMap::from([("k".to_string(), 9), ("w".to_string(), 1)]);
    for language in LANGUAGES {
        for query in [
            "MATCH (n:P) CALL (n) { SET n = {k: 9}, n.w = 1 }",
            "MERGE (n:P {id: 0}) SET n = {k: 9}, n.w = 1",
        ] {
            let db = seeded();
            run(&db, language, query, HashMap::new());
            assert_eq!(held(&db, NODE), expected, "{language}: {query}");
        }
    }
}

/// What the items leave is what the file holds.
#[cfg(feature = "grafeo-file")]
#[test]
fn the_order_holds_after_a_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let order = [ITEMS[2], ITEMS[0], ITEMS[3], ITEMS[1]];
    let (clause, _) = clause(&order, false);
    for language in LANGUAGES {
        let path = dir.path().join(format!("{language}.grafeo"));
        let db = GrafeoDB::open(&path).unwrap();
        seed(&db);
        for pattern in [NODE, EDGE] {
            run(
                &db,
                language,
                &format!("{pattern} {clause}"),
                HashMap::new(),
            );
        }
        db.close().unwrap();
        drop(db);
        let db = GrafeoDB::open(&path).unwrap();
        for pattern in [NODE, EDGE] {
            assert_eq!(held(&db, pattern), model(&order), "{language}: {pattern}");
        }
    }
}
