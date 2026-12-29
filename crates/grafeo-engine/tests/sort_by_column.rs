//! A sort key `p.k` where a new column `p` hides the variable `p` (`WITH p.name AS p ORDER BY
//! p.k`): the key reads the column, by the value in each row. Until 0.6.4 a text, a number or a
//! list there left the rows unsorted without a word, and a `LIMIT` with a `DELETE` behind it took
//! any row. Now the query fails, after a `RETURN` as after a `WITH`.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main sort_by_column::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::cell::RefCell;
use std::sync::Arc;

use grafeo_common::types::Value;
use grafeo_engine::{GrafeoDB, Session};

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// By `k`: Mia, Gus, Alix. The `k` of the map `m`, the date `d` and the edge of each are the other
/// way around, and `o` names another person: Gus has himself, Alix has Mia and Mia has Alix.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:P {name: 'Gus', k: 30, o: 'Gus', m: {k: -30}, d: date('2020-01-01')}), \
         (:P {name: 'Alix', k: 41, o: 'Mia', m: {k: -41}, d: date('2010-01-01')}), \
         (:P {name: 'Mia', k: 25, o: 'Alix', m: {k: -25}, d: date('2024-01-01')})",
    )
    .unwrap();
    db.execute("MATCH (p:P) INSERT (p)-[:R {k: 0 - p.k}]->(p)")
        .unwrap();
    db
}

fn first_column(db: &GrafeoDB, language: &str, query: &str) -> Vec<Value> {
    let result = db
        .execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
    result.rows().iter().map(|row| row[0].clone()).collect()
}

/// [`first_column`] in `session`.
fn column_in(session: &RefCell<Session>, language: &str, query: &str) -> Vec<Value> {
    let result = session.borrow().execute_language(query, language, None);
    let result = result.unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
    result.rows().iter().map(|row| row[0].clone()).collect()
}

#[track_caller]
fn sorts(language: &str, query: &str, expected: &[&str]) {
    let expected: Vec<Value> = expected.iter().copied().map(Value::from).collect();
    let found = first_column(&people(), language, query);
    assert_eq!(found, expected, "{language} `{query}`");
}

/// `query` fails with the error of the column `p`, which says `way_out`, and changes nothing.
#[track_caller]
fn fails(language: &str, query: &str, way_out: &str) {
    let db = people();
    let error = match db.execute_language(query, language, None) {
        Ok(result) => panic!("{language} `{query}` gave {:?}", result.rows()),
        Err(error) => error.to_string(),
    };
    for part in ["reads the column p", "hides the variable p", way_out] {
        assert!(error.contains(part), "{language} `{query}`: {error}");
    }
    let left = first_column(&db, "gql", "MATCH (x) RETURN x.name");
    assert_eq!(left.len(), 3, "{language} `{query}`");
}

const ANOTHER_NAME: &str = "give the column another name";
const ITS_OWN_COLUMN: &str = "under a name of its own and sort by that name";
const BY_KEY: [&str; 3] = ["Mia", "Gus", "Alix"];
const BY_COLUMN: [&str; 3] = ["Alix", "Gus", "Mia"];

/// Each key that reads a property, a label or an id of a value that has none.
#[test]
fn a_key_with_nothing_to_read_is_an_error() {
    let keys = [
        "p.k",
        "p.k DESC",
        "p.k + 0",
        "abs(p.k)",
        "coalesce(p.k, 0)",
        "p.k IS NULL",
        "CASE WHEN p.k > 28 THEN 0 ELSE 1 END",
        "[x IN [1] | p.k][0]",
        "id(p)",
        "labels(p)",
        "type(p)",
        "keys(p)",
        "properties(p)",
        "n, p.k",
    ];
    for language in LANGUAGES {
        for key in keys {
            for value in ["p.name", "1", "[p.name]", "true"] {
                let with = format!("MATCH (p:P) WITH p.name AS n, {value} AS p ORDER BY {key}");
                fails(language, &format!("{with} RETURN n"), ANOTHER_NAME);
                fails(
                    language,
                    &format!("{with} LIMIT 1 MATCH (x:P {{name: n}}) DETACH DELETE x"),
                    ANOTHER_NAME,
                );
            }
        }
    }
    for key in ["p {.k}", "p {.*}", "p {.name, x: p.k}"] {
        let query = format!("MATCH (p:P) WITH p.name AS p ORDER BY {key} RETURN p");
        fails("cypher", &query, ANOTHER_NAME);
    }
    // A map has no id
    for language in LANGUAGES {
        let query = "MATCH (p:P) WITH p.m AS p ORDER BY id(p) RETURN 1 AS one";
        fails(language, query, ANOTHER_NAME);
    }
}

/// After DISTINCT and after an aggregate another name leads nowhere: the key becomes a column.
#[test]
fn the_error_after_distinct_and_an_aggregate_names_another_way_out() {
    for language in LANGUAGES {
        for query in [
            "MATCH (p:P) WITH DISTINCT p.name AS p ORDER BY p.k RETURN p",
            "MATCH (p:P) WITH p.name AS p, count(*) AS c ORDER BY p.k RETURN p",
            "MATCH (p:P) RETURN p.name AS p, count(*) AS c ORDER BY p.k",
            "MATCH (p:P) RETURN p.name AS p, count(*) AS c ORDER BY p.k + 0",
            "MATCH (p:P) RETURN DISTINCT p.name AS p ORDER BY p.k + 0",
        ] {
            fails(language, query, ITS_OWN_COLUMN);
        }
    }
}

/// An aggregate with the name of a variable is a new column too, though its item reads as the
/// variable does.
#[test]
fn an_aggregate_hides_the_variable_of_its_name() {
    for language in LANGUAGES {
        for query in [
            "MATCH (p:P) RETURN count(*) AS p ORDER BY p.k",
            "MATCH (p:P) RETURN DISTINCT count(*) AS p ORDER BY p.k",
            "MATCH (p:P) RETURN p.name AS n, count(*) AS p ORDER BY p.k",
            "MATCH (p:P) RETURN DISTINCT p.name AS n, count(*) AS p ORDER BY p.k",
            "MATCH (p:P) RETURN p.name AS n, count(*) AS p ORDER BY p.k + 0 LIMIT 1",
            "MATCH (p:P) RETURN p.name AS n, sum(p.k) AS p ORDER BY p.k",
            "MATCH (p:P) RETURN p.name AS n, collect(p) AS p ORDER BY p.k",
            "MATCH (p:P) WITH p.name AS n, count(*) AS p ORDER BY p.k RETURN n",
            "MATCH (p:P) WITH p.name AS n, count(*) AS p ORDER BY p.k LIMIT 1 \
             MATCH (q:P {name: n}) DETACH DELETE q",
        ] {
            fails(language, query, ITS_OWN_COLUMN);
        }
        for (clause, expected) in [
            // The key repeats an item
            (
                "RETURN p.name AS n, p.k AS m, count(*) AS p ORDER BY p.k",
                BY_KEY,
            ),
            (
                "RETURN DISTINCT p.name AS n, p.k AS m, count(*) AS p ORDER BY p.k",
                BY_KEY,
            ),
            (
                "RETURN p.name AS n, count(*) AS p ORDER BY p.name",
                BY_COLUMN,
            ),
            // The value itself
            ("RETURN p.name AS n, sum(p.k) AS p ORDER BY p", BY_KEY),
            // The largest map of each group has a `k`
            ("RETURN p.name AS n, max(p.m) AS p ORDER BY p.k", BY_COLUMN),
            // The variable is a grouping key and stays what it is
            (
                "WITH p, count(*) AS c ORDER BY p.k RETURN p.name AS n",
                BY_KEY,
            ),
            (
                "WITH p, p.name AS n, count(*) AS c ORDER BY p.k + 0 RETURN n",
                BY_KEY,
            ),
        ] {
            sorts(language, &format!("MATCH (p:P) {clause}"), &expected);
        }
        // No group, no row that the key could not read
        let query = "MATCH (p:Nobody) RETURN p.name AS n, count(*) AS p ORDER BY p.k";
        sorts(language, query, &[]);
        // The aggregate hides no variable
        let query = "MATCH (q:P) RETURN q.name AS n, count(*) AS p ORDER BY p.k, n";
        sorts(language, query, &BY_COLUMN);
    }
}

/// A node, an edge, a map and a date have what the key reads, or null for a map without it.
#[test]
fn a_key_reads_the_value_in_each_row() {
    for language in LANGUAGES {
        for (value, key, expected) in [
            ("p.m", "p.k", &BY_COLUMN),
            ("p.m", "p.k + 0", &BY_COLUMN),
            ("p.m", "p.k DESC", &BY_KEY),
            ("p.m", "keys(p), n", &BY_COLUMN),
            ("p.d", "p.year", &BY_COLUMN),
            ("e", "p.k", &BY_COLUMN),
            ("e", "id(p) * 0, n", &BY_COLUMN),
            ("{x: 1}", "p.k, n", &BY_COLUMN),
            ("null", "p.k, n", &BY_COLUMN),
            ("null", "id(p), n", &BY_COLUMN),
        ] {
            let with = format!("MATCH (p:P)-[e:R]->() WITH p.name AS n, {value} AS p");
            sorts(
                language,
                &format!("{with} ORDER BY {key} RETURN n"),
                expected,
            );
            sorts(
                language,
                &format!("{with} ORDER BY {key} LIMIT 1 RETURN n"),
                &expected[..1],
            );
        }
        // The other node: its `k` is 30 beside Gus, 25 beside Alix and 41 beside Mia
        let other = "MATCH (p:P), (q:P) WHERE q.name = p.o WITH p.name AS n, q AS p";
        for key in ["p.k", "p.k + 0", "properties(p).k", "size(labels(p)), p.k"] {
            let query = format!("{other} ORDER BY {key} RETURN n");
            sorts(language, &query, &["Alix", "Gus", "Mia"]);
        }
        // Maps, dates and nulls in one column: nothing is read of a value that is not in the row
        let mixed = "CASE p.name WHEN 'Gus' THEN p.m WHEN 'Mia' THEN p.d END";
        let query = format!("MATCH (p:P) WITH p.name AS n, {mixed} AS p");
        let query = format!("{query} ORDER BY p.year IS NULL, n RETURN n");
        sorts(language, &query, &["Mia", "Alix", "Gus"]);
        for query in [
            "MATCH (p:P) WITH CASE WHEN p.k > 28 THEN p.m END AS p, p.name AS n \
             ORDER BY p.k, n RETURN n",
            "MATCH (p:P) WITH p.name AS n, CASE WHEN p.k > 28 THEN p.m END AS p \
             ORDER BY p.k + 0, n RETURN n",
        ] {
            sorts(language, query, &["Alix", "Gus", "Mia"]);
        }
    }
}

/// A key, or a part of one, that repeats an item reads the item where the column has nothing.
#[test]
fn a_key_that_repeats_an_item_reads_it() {
    for language in LANGUAGES {
        for clause in [
            "WITH p.name AS p, p.k AS m ORDER BY p.k RETURN p",
            "WITH p.name AS p, p.k AS m ORDER BY p.k + 0 RETURN p",
            "WITH p.name AS p, p.k AS m ORDER BY abs(p.k) RETURN p",
            "WITH p.name AS p, p.k + 1 AS m ORDER BY p.k + 1 RETURN p",
            "WITH DISTINCT p.name AS p, p.k AS m ORDER BY abs(p.k) RETURN p",
            "WITH p.name AS p, p.k AS m, count(*) AS c ORDER BY abs(p.k) RETURN p",
            "WITH p.name AS p, p.k + 1 AS m, count(*) AS c ORDER BY abs(p.k + 1) RETURN p",
            "RETURN p.name AS p, p.k AS m ORDER BY p.k + 0",
            "RETURN DISTINCT p.name AS p, p.k AS m ORDER BY abs(p.k)",
            "RETURN p.name AS p, p.k AS m, count(*) AS c ORDER BY abs(p.k)",
        ] {
            sorts(language, &format!("MATCH (p:P) {clause}"), &BY_KEY);
        }
        // An item made of a group's key
        let query = "MATCH (p:P) RETURN p.name AS p, p.k + 1 AS m, count(*) AS c \
                     GROUP BY p.name, p.k ORDER BY abs(p.k + 1)";
        if language == "gql" {
            sorts(language, query, &BY_KEY);
        }
        // The item is the column itself
        let query = "MATCH (p:P) WITH p.k AS p ORDER BY p.k RETURN p";
        let expected = [25, 30, 41].map(Value::Int64);
        assert_eq!(first_column(&people(), language, query), expected);
        // The column comes first where it has the key
        let query = "MATCH (p:P) WITH p.name AS n, p.m AS p, p.k AS m ORDER BY p.k RETURN n";
        sorts(language, query, &BY_COLUMN);
    }
}

/// A variable called `p.k` in backquotes has the text of the property, and is another value.
#[test]
fn a_quoted_name_is_not_the_property_it_reads_like() {
    let quoted = "MATCH (p:P) WITH p, 0 - p.k AS `p.k`";
    for language in LANGUAGES {
        for clause in [
            "WITH p.name AS p, `p.k` AS z ORDER BY p.k RETURN p",
            "WITH p.name AS p, `p.k` AS z ORDER BY p.k + 0 RETURN p",
            "WITH p.name AS p, `p.k` + 1 AS z ORDER BY p.k + 1 RETURN p",
            "WITH DISTINCT p.name AS p, `p.k` AS z ORDER BY p.k RETURN p",
            "WITH DISTINCT p.name AS p, `p.k` AS z ORDER BY abs(p.k) RETURN p",
            "WITH p.name AS p, `p.k` AS z, count(*) AS c ORDER BY p.k RETURN p",
            "WITH p.name AS p, `p.k` AS z, count(*) AS c ORDER BY abs(p.k) RETURN p",
            "WITH p AS n, p.name AS p, `p.k` AS z ORDER BY p.k LIMIT 1 DETACH DELETE n",
            "WITH DISTINCT p AS n, p.name AS p, `p.k` AS z ORDER BY p.k LIMIT 1 DETACH DELETE n",
            "WITH p AS n, p.name AS p, `p.k` AS z, count(*) AS c ORDER BY p.k LIMIT 1 \
             DETACH DELETE n",
            "RETURN DISTINCT p.name AS p, `p.k` AS z ORDER BY p.k + 0",
            "RETURN p.name AS p, `p.k` AS z, count(*) AS c ORDER BY p.k",
        ] {
            fails(language, &format!("{quoted} {clause}"), "a value in it");
        }
        for item in ["`p.k` AS z", "`p.k`"] {
            for (distinct, key) in [("", "p.k"), ("", "p.k + 0"), ("DISTINCT ", "p.k")] {
                let body = format!("{quoted} RETURN {distinct}p.name AS p, {item} ORDER BY {key}");
                for query in [body.clone(), format!("CALL {{ {body} }} RETURN p")] {
                    fails(language, &query, "a value in it");
                }
            }
        }
        // The key repeats the item that is the property, beside the one that reads like it
        for clause in [
            "WITH p.name AS p, `p.k` AS z, p.k AS m ORDER BY p.k RETURN p",
            "WITH p.name AS p, `p.k` AS z, p.k AS m ORDER BY abs(p.k) RETURN p",
            "WITH DISTINCT p.name AS p, `p.k` AS z, p.k AS m ORDER BY p.k RETURN p",
            "WITH p.name AS p, `p.k` AS z, p.k AS m, count(*) AS c ORDER BY p.k RETURN p",
            "WITH p.name AS p, `p.k` AS z, p.k AS m, count(*) AS c ORDER BY abs(p.k) RETURN p",
            "RETURN p.name AS p, `p.k` AS z, p.k AS m ORDER BY p.k + 0",
            "RETURN p.name AS p, `p.k` AS z, p.k AS m, count(*) AS c ORDER BY p.k",
        ] {
            sorts(language, &format!("{quoted} {clause}"), &BY_KEY);
        }
        // The key is the variable, beside an item that reads like it
        for clause in [
            "WITH p.name AS p, p.k AS m, `p.k` AS z ORDER BY `p.k` RETURN p",
            "WITH p.name AS p, p.k AS m, `p.k` AS z ORDER BY `p.k` + 0 RETURN p",
            "WITH DISTINCT p.name AS p, p.k AS m, `p.k` AS z ORDER BY `p.k` RETURN p",
            "WITH p.name AS p, p.k AS m, `p.k` AS z, count(*) AS c ORDER BY `p.k` RETURN p",
        ] {
            sorts(language, &format!("{quoted} {clause}"), &BY_COLUMN);
        }
    }
}

/// The plain key of a RETURN is the column's: null where a null, a map or a node has none, and an
/// error over a value.
#[test]
fn the_plain_key_of_a_return_reads_the_column() {
    let one = "MATCH (p:P) RETURN p.name AS n,";
    let two = "MATCH (p:P), (q:P) WHERE q.name = p.o RETURN p.name AS n,";
    // Alix alone has a key; the others come after it, by name from the back
    let alix: &[&str] = &["Alix", "Mia", "Gus"];
    let none: &[&str] = &["Mia", "Gus", "Alix"];
    for (language, start, column, expected) in [
        ("both", one, "p.m", &BY_COLUMN[..]),
        ("both", one, "{x: 1}", none),
        ("both", one, "null", none),
        ("both", one, "{k: null}", none),
        ("both", one, "CASE WHEN p.k > 100 THEN {k: 0} END", none),
        ("both", one, "coalesce({x: 1}, {k: -p.k})", none),
        ("both", one, "CASE WHEN p.k > 40 THEN p.m END", alix),
        ("both", one, "CASE WHEN p.k > 40 THEN {k: 0} END", alix),
        ("both", one, "{k: CASE WHEN p.k > 40 THEN 0 END}", alix),
        (
            "both",
            one,
            "CASE WHEN p.k > 40 THEN CASE WHEN true THEN {k: 0} END END",
            alix,
        ),
        (
            "both",
            "MATCH (p:P) WITH p, CASE WHEN p.k > 40 THEN {k: 0, who: p} END AS x \
             RETURN p.name AS n,",
            "x",
            alix,
        ),
        (
            "both",
            two,
            "CASE WHEN p.k > 40 THEN {k: 0} ELSE q END",
            &BY_COLUMN,
        ),
        ("both", one, "coalesce({k: 0 - p.k}, null)", &BY_COLUMN),
        ("both", one, "coalesce(null, {k: 0 - p.k})", &BY_COLUMN),
        // Mia has Alix
        (
            "both",
            "MATCH (p:P) OPTIONAL MATCH (q:P {name: p.o, k: 41}) RETURN p.name AS n,",
            "q",
            &["Mia", "Gus", "Alix"],
        ),
        ("cypher", two, "[q {.k, me: q}][0]", &BY_COLUMN),
        ("cypher", two, "[q {.*, me: q}][0]", &BY_COLUMN),
        (
            "cypher",
            "MATCH (p:P), (q:P) WHERE q.name = p.o WITH p, q {.k, me: q} AS x RETURN p.name AS n,",
            "x",
            &BY_COLUMN,
        ),
        ("both", one, "1", &[]),
        ("both", one, "CASE WHEN p.k > 28 THEN p.name END", &[]),
        (
            "both",
            one,
            "CASE WHEN p.k > 40 THEN {k: 0} ELSE [1] END",
            &[],
        ),
        (
            "both",
            one,
            "CASE WHEN p.k > 40 THEN {k: 0} ELSE 1 END",
            &[],
        ),
    ] {
        for each in LANGUAGES {
            if language != "both" && language != each {
                continue;
            }
            let query = format!("{start} {column} AS p ORDER BY p.k, n DESC");
            if expected.is_empty() {
                fails(each, &query, ANOTHER_NAME);
                fails(each, &format!("{query} LIMIT 1"), ANOTHER_NAME);
            } else {
                sorts(each, &query, expected);
                sorts(each, &format!("{query} LIMIT 1"), &expected[..1]);
            }
        }
    }
}

/// The keys of a RETURN that read the column itself, or repeat an item, with a LIMIT too.
#[test]
fn a_return_keeps_the_keys_that_sorted() {
    for language in LANGUAGES {
        for (clause, expected) in [
            ("p.name AS p ORDER BY toLower(p)", BY_COLUMN),
            ("p.name AS n, p AS p ORDER BY -p.k", BY_COLUMN),
            ("p.name AS n, p.k AS p ORDER BY -p", BY_COLUMN),
            // The key has an item in it
            ("p.name AS p ORDER BY toLower(p.name)", BY_COLUMN),
            ("p.name AS p, p.k AS k ORDER BY p.k", BY_KEY),
            ("p.name AS p, p.k AS k ORDER BY -p.k", BY_COLUMN),
            ("p.name AS p, p.k AS k ORDER BY coalesce(p.k, 0)", BY_KEY),
        ] {
            let query = format!("MATCH (p:P) RETURN {clause}");
            sorts(language, &query, &expected);
            sorts(language, &format!("{query} LIMIT 2"), &expected[..2]);
        }
        for limit in ["", " LIMIT 3"] {
            let db = people();
            let numbers = format!("MATCH (p:P) RETURN p.k AS p ORDER BY -p{limit}");
            let found = first_column(&db, language, &numbers);
            assert_eq!(
                found,
                [41, 30, 25].map(Value::Int64),
                "{language} `{numbers}`"
            );
            let nodes = format!("MATCH (p:P) RETURN p AS p ORDER BY -p.k{limit}");
            let found = first_column(&db, language, &nodes);
            let found: Vec<String> = found.iter().map(|node| format!("{node:?}")).collect();
            for (node, name) in found.iter().zip(BY_COLUMN) {
                assert!(node.contains(name), "{language} `{nodes}`: {found:?}");
            }
        }
    }
}

/// Four `P` whose names come as d, a, c, b, and by age as a, b, d, c; `q`, which `T` leads to, sorts
/// them as b, c, d, a by its `k`, and as c, a, b, d by its `age`.
fn hidden_people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (d:P {k: 1, name: 'd', age: 30, m: {name: 'd'}}), \
         (a:P {k: 2, name: 'a', age: 10, m: {name: 'a'}}), \
         (c:P {k: 3, name: 'c', age: 40, m: {name: 'c'}}), \
         (b:P {k: 4, name: 'b', age: 20, m: {name: 'b'}}), \
         (d)-[:T]->(c), (a)-[:T]->(b), (c)-[:T]->(a), (b)-[:T]->(d)",
    )
    .unwrap();
    db
}

/// `query`, which gives the names of [`hidden_people`] in its first column, in one text.
#[track_caller]
fn order(db: &GrafeoDB, language: &str, query: &str) -> String {
    let names = first_column(db, language, query);
    names.iter().filter_map(Value::as_str).collect()
}

/// Six `P` from a to f, whose `k` goes up and whose `h` goes down. Each has a `T` with the same `k`
/// and `h` to one of two `Q`: c and e to the one with an `h`. The `U` between those has none.
fn some_without_the_property() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Q {k: 7})-[:U {k: 7}]->(:Q {k: 8, h: 9})")
        .unwrap();
    for (k, name, to) in [
        (1, "a", 7),
        (2, "b", 7),
        (3, "c", 8),
        (4, "d", 7),
        (5, "e", 8),
        (6, "f", 7),
    ] {
        let both = format!("k: {k}, h: {}", 7 - k);
        db.execute(&format!(
            "MATCH (q:Q {{k: {to}}}) INSERT (:P {{name: '{name}', {both}}})-[:T {{{both}}}]->(q)"
        ))
        .unwrap();
    }
    db
}

/// A returned node, edge or map whose property is null or missing gives the key a null, in a
/// subquery beside it too.
#[test]
fn a_returned_node_or_map_without_the_property_is_null_in_the_key() {
    let db = some_without_the_property();
    let start = "MATCH (p:P)-[e:T]->(q:Q) MATCH ()-[u:U]->() RETURN p.name AS t,";
    let count = "COUNT { MATCH (p)-[:U]->() }";
    for (only, columns, key, expected) in [
        ("", "q AS p", "p.h, t", "ceabdf"),
        ("", "q AS p", "p.h + 0, t", "ceabdf"),
        ("", "q AS p", "-p.h, t DESC", "ecfdba"),
        ("", "q AS p", "p['h'], t", "ceabdf"),
        ("", "q AS p", "coalesce(p.h, 20), t", "ceabdf"),
        ("gql", "q AS p", "p.h DESC, t", "ceabdf"),
        // A null is the largest value there
        ("cypher", "q AS p", "p.h DESC, t", "abdfce"),
        ("", "coalesce(q, null) AS p", "p.h, t", "ceabdf"),
        ("", "head([q]) AS p", "p.h, t", "ceabdf"),
        ("", "properties(q) AS p", "p.h, t", "ceabdf"),
        ("", "{h: q.h} AS p", "p.h, t", "ceabdf"),
        ("", "{h: q.h} AS p", "-p.h, t DESC", "ecfdba"),
        ("", "u AS e", "e.h, t DESC", "fedcba"),
        ("", "u AS e", "e.h + 0, t DESC", "fedcba"),
        ("", "{h: null} AS p", "p.h, t DESC", "fedcba"),
        ("", "{h: null} AS p", "coalesce(p.h, 20), t DESC", "fedcba"),
        ("", "q AS p, q.k AS q", "coalesce(p.h, q), t", "abdfce"),
        ("", "q AS p", &format!("{count} + p.h, t"), "ceabdf"),
        (
            "",
            "q AS p",
            &format!("coalesce(p.h, {count} * 10), t"),
            "ceabdf",
        ),
        ("", "q AS p", &format!("{count} * 0 + p.k, t"), "abdfce"),
    ] {
        for language in LANGUAGES {
            if !only.is_empty() && only != language {
                continue;
            }
            let query = format!("{start} {columns} ORDER BY {key}");
            let found = everywhere(&db, language, &query);
            let names: String = found.iter().filter_map(Value::as_str).collect();
            assert_eq!(names, expected, "{language} `{query}`");
            let four = order(&db, language, &format!("{query} LIMIT 4"));
            assert_eq!(four, expected[..4], "{language} `{query} LIMIT 4`");
        }
    }
}

/// A label, an element id and an end of an edge are read as a property is: of a returned node or
/// edge, and an error over a value.
#[test]
fn a_key_reads_a_label_or_an_end_of_the_returned_element() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (d:P {k: 1, name: 'd'}), (a:P:M {k: 2, name: 'a'}), (c:P:M {k: 3, name: 'c'}), \
         (b:P {k: 4, name: 'b'}), (d)-[:T {w: 3}]->(c), (a)-[:T {w: 1}]->(b), \
         (c)-[:T {w: 4}]->(a), (b)-[:T {w: 2}]->(d)",
    )
    .unwrap();
    let of_a_node = [
        ("p:M, t", "abcd"),
        ("p:M, q.k", "bacd"),
        ("elementId(p)", "bcda"),
        ("elementId(p) DESC, t", "adcb"),
        ("elementId(p) DESC, q.k", "adcb"),
    ];
    let of_an_edge = [
        ("startNode(e).k", "bcda"),
        ("startNode(e).k DESC, t", "adcb"),
        ("startNode(e).k DESC, q.k", "adcb"),
        ("id(startNode(e)) DESC, q.k", "adcb"),
        ("endNode(e).k, t", "adbc"),
        ("endNode(e).k, q.k", "adbc"),
        ("id(endNode(e)), q.k", "adbc"),
    ];
    let start = "MATCH (p:P)-[e:T]->(q:P)-[f:T]->(:P) RETURN p.name AS t,";
    let cases = (of_a_node.iter().map(|case| ("p", "q", case)))
        .chain(of_an_edge.iter().map(|case| ("e", "f", case)));
    for (name, element, &(key, returned)) in cases {
        for (column, expected) in [
            ("p.name", "GRAFEO-V001"),
            ("p.k", "GRAFEO-V001"),
            ("[p.k]", "GRAFEO-V001"),
            (element, returned),
        ] {
            for language in LANGUAGES {
                let mut keys = vec![key.to_string()];
                if language == "gql" && key.starts_with("p:M") {
                    keys.push(key.replace("p:M", "p IS LABELED M"));
                }
                for key in keys {
                    let sorted = format!("{start} {column} AS {name} ORDER BY {key}");
                    for query in [sorted.clone(), format!("CALL {{ {sorted} }} RETURN t")] {
                        let found = order_or_code(&db, language, &query);
                        assert_eq!(found, expected, "{language} `{query}`");
                    }
                    if column == element {
                        let query = format!("{sorted} LIMIT 2");
                        let found = order(&db, language, &query);
                        assert_eq!(found, expected[..2], "{language} `{query}`");
                    }
                }
            }
        }
    }
    for language in LANGUAGES {
        for key in ["p:M", "elementId(p)", "startNode(p).k", "endNode(p).k"] {
            let query = format!("MATCH (p:P) WITH p.name AS p ORDER BY {key} RETURN p");
            fails(language, &query, "a value in it");
        }
    }
}

/// By `k` d, a, c, b. The stored maps `m` have two values of `k` for four nodes, and `x` is on two.
fn a_ring() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (d:P:M {k: 0, name: 'd', m: {k: 1}, x: 1}), (a:P {k: 1, name: 'a', m: {k: 1}}), \
         (c:P:M {k: 3, name: 'c', m: {k: 2}, x: 1}), (b:P {k: 4, name: 'b', m: {k: 2}, y: 7}), \
         (d)-[:T {k: 2}]->(c), (a)-[:U {k: 4}]->(b), (c)-[:U {k: 1}]->(a), (b)-[:T {k: 3}]->(d)",
    )
    .unwrap();
    db
}

/// The rows of `query` at the end of a statement, which are the same in a CALL body and before a
/// NEXT, and the first of which a `LIMIT 1` keeps.
#[track_caller]
fn everywhere(db: &GrafeoDB, language: &str, query: &str) -> Vec<Value> {
    let found = first_column(db, language, query);
    let one = first_column(db, language, &format!("{query} LIMIT 1"));
    assert_eq!(one, found[..1], "{language} `{query} LIMIT 1`");
    let mut around = vec![format!("CALL {{ {query} }} RETURN t")];
    if language == "gql" {
        around.push(format!("{query} NEXT RETURN t"));
    }
    for query in around {
        assert_eq!(
            first_column(db, language, &query),
            found,
            "{language} `{query}`"
        );
    }
    found
}

/// What takes a node, an edge or a path alone, or two of them, reads the column as `labels(p)`
/// does: an error over a text, and else what it is after a WITH.
#[test]
fn a_function_of_an_element_reads_the_column() {
    let db = a_ring();
    let node = "MATCH (p:P)-[e]->(q:P) MATCH (r:P {name: 'c'})-[f]->()";
    let paths = [
        "MATCH w = (p:P)-[e]->{1,2}(q:P)",
        "MATCH w = (p:P)-[*1..2]->(q:P)",
    ];
    for (language, path) in LANGUAGES.into_iter().zip(paths) {
        // The name that the column hides, and a key
        for (name, key) in [
            ("p", "property_exists(p, 'x')"),
            ("p", "NOT property_exists(p, 'x')"),
            ("p", "size(property_values(p))"),
            ("e", "property_values(e)"),
            ("e", "type(e)"),
            ("w", "path_length(w)"),
            ("w", "size(nodes(w))"),
            ("w", "nodes(w)[0].k"),
            ("w", "size(relationships(w))"),
            ("p", "isSource(p, f)"),
            ("p", "isSource(p, g)"),
            ("p", "isDestination(p, f)"),
            ("p", "same(p, r)"),
            ("p", "same(r, p)"),
            ("p", "all_different(p, r)"),
            ("e", "isSource(r, e)"),
            ("e", "same(e, f)"),
            ("p", "any(x IN [r] WHERE same(p, x))"),
            ("p", "size([x IN [r] WHERE same(x, p)])"),
            (
                "p",
                "EXISTS { MATCH ()-[x:U]->({k: 4}) WHERE isSource(p, x) }",
            ),
            ("p", "COUNT { MATCH (x:P {k: 1}) WHERE same(p, x) }"),
        ] {
            let (start, beside) = if name == "w" {
                (path, "")
            } else {
                (node, "r AS r, f AS f, f AS g, ")
            };
            for column in ["q.name", "q.k", "null", "[q.k]", "{x: 1}", "q"] {
                let items = format!("p.name + q.name AS t, {beside}{column} AS {name}");
                let with = format!("{start} WITH {items} ORDER BY {key}, t RETURN t");
                let expected = order_or_code(&db, language, &with);
                if column == "q.name" {
                    assert_eq!(expected, "GRAFEO-V001", "{language} `{with}`");
                }
                let query = format!("{start} RETURN {items} ORDER BY {key}, t");
                for query in [query.clone(), format!("CALL {{ {query} }} RETURN t")] {
                    let found = order_or_code(&db, language, &query);
                    assert_eq!(found, expected, "{language} `{query}` and `{with}`");
                }
            }
        }
        // The name of a property is a value, and that of the column
        for columns in ["'y' AS n", "1 AS z, 'y' AS n"] {
            let query = format!(
                "MATCH (p:P) WITH p, 'x' AS n RETURN p.name AS t, {columns} \
                 ORDER BY CASE WHEN property_exists(p, n) THEN 2 ELSE 1 END, t"
            );
            let found = order(&db, language, &query);
            assert_eq!(found, "acdb", "{language} `{query}`");
        }
    }
    for key in [
        "p IS SOURCE OF f",
        "p IS DESTINATION OF f",
        "ALL_DIFFERENT(p, r)",
    ] {
        let query = format!("{node} RETURN p.name AS t, q.name AS p ORDER BY {key}, q.k DESC");
        assert_eq!(
            order_or_code(&db, "gql", &query),
            "GRAFEO-V001",
            "`{query}`"
        );
    }
}

/// `isSource(p, f)` is null for a null `f` too, which says nothing about the node in `p`, and a
/// pattern of a subquery can have the `f`. A `#` is the name of the column.
#[test]
fn a_function_of_two_names_is_no_error_after_a_with() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (d:P {k: 1, name: 'd'}), (a:P {k: 2, name: 'a'}), (c:P {k: 3, name: 'c'}), \
         (b:P {k: 4, name: 'b'}), (d)-[:T]->(c), (a)-[:T]->(b), (c)-[:T]->(a), (a)-[:S]->(d)",
    )
    .unwrap();
    for language in LANGUAGES {
        for (rest, expected) in [
            (
                "OPTIONAL MATCH (q)-[f:S]->() WITH p.name AS t, q AS #, f ORDER BY isSource(#, f), t",
                "cad",
            ),
            (
                "OPTIONAL MATCH (q)-[:S]->(r) WITH p.name AS t, q AS #, r ORDER BY same(#, r), t",
                "cad",
            ),
            (
                "WITH p.name AS t, q AS # \
                 ORDER BY COUNT { MATCH (x:P)-[e]->(y) WHERE isSource(#, e) }, t",
                "adc",
            ),
        ] {
            for name in ["p", "z"] {
                let rest = rest.replace('#', name);
                let query = format!("MATCH (p:P)-[:T]->(q:P) {rest} RETURN t");
                assert_eq!(
                    order(&db, language, &query),
                    expected,
                    "{language} `{query}`"
                );
            }
        }
    }
}

/// After a WITH only the columns are left: a node and a text are an error, whichever comes first, and
/// a null is null.
#[test]
fn a_function_of_two_hidden_names_after_a_with_needs_a_node_in_both() {
    let start = "MATCH (p:P) MATCH (r:P) MATCH (q:P) WITH";
    for language in LANGUAGES {
        for key in ["same(p, r)", "all_different(p, r)"] {
            for columns in ["q.name AS p, q AS r", "q AS p, q.name AS r"] {
                let query = format!("{start} {columns} ORDER BY {key} RETURN r");
                fails(language, &query, "a value in it");
            }
            for columns in ["q AS p, null AS r", "null AS p, q AS r"] {
                let query =
                    format!("{start} DISTINCT {columns}, q.name AS t ORDER BY {key}, t RETURN t");
                let found = order(&a_ring(), language, &query);
                assert_eq!(found, "abcd", "{language} `{query}`");
            }
        }
    }
}

/// What the variable held says nothing about the column of its name: a pattern and a condition of a
/// subquery read the returned node, beside a number, a map or a path that it hides. A `#` is
/// `FOR p IN` with a list.
#[test]
fn a_subquery_reads_the_returned_node_whatever_it_hides() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {k: 1, t: 'a', g: 5}), (b:P {k: 2, t: 'b'}), (c:P {k: 3, t: 'c', g: 1}), \
         (a)-[:S]->(b), (a)-[:S]->(c), (c)-[:S]->(a)",
    )
    .unwrap();
    let count = "COUNT { MATCH (p)-[:S]->() }";
    let above = "COUNT { MATCH (y:P) WHERE y.k > p.k }";
    for language in LANGUAGES {
        for start in [
            "#[3, 1, 2] MATCH (q:P {k: p})",
            "#[{k: 1, g: 5, m: 2}, {k: 2, g: 4, m: 1}, {k: 3, g: 6, m: 3}] MATCH (q:P {k: p.k})",
            "MATCH p = (:P)-[:S]->(q:P)",
            "MATCH (q:P) MATCH (p:P {k: 2})",
        ] {
            for (key, expected) in [
                (format!("{count}, t"), "bca"),
                (format!("{count} - p.k, t"), "bca"),
                (format!("{count} - p.g, t"), "acb"),
                (format!("{above}, t"), "cba"),
                (format!("{above} * 0 + p.z, p.g, t"), "cab"),
                (format!("{above} * 0 + p.g, t"), "cab"),
                (format!("{above} * 0 + p.m, t DESC"), "cba"),
            ] {
                let query = format!("{start} RETURN q.t AS t, q AS p ORDER BY {key}");
                let query = match language {
                    "gql" => query.replace('#', "FOR p IN "),
                    _ => query
                        .replace("] MATCH", "] AS p MATCH")
                        .replace('#', "UNWIND "),
                };
                let found = order(&db, language, &query);
                assert_eq!(found, expected, "{language} `{query}`");
            }
        }
    }
}

/// A map under the name of a variable sorts as under a name of its own, and what the variable would
/// fail with (`10 / 0`) is not computed. A `#` is the name of the column.
#[test]
fn a_map_sorts_as_under_another_name() {
    let db = a_ring();
    let start = "MATCH (p:P)-[e]->(q:P) RETURN p.name AS t,";
    for language in LANGUAGES {
        for key in [
            "#.k, t",
            "#.k, t DESC",
            "#.k + 0, t",
            "-#.k, q.name",
            "#['k'], t DESC",
            "10 / #.k, t",
            "#.k IS NULL, t",
            "size(keys(#)), t",
            "properties(#).k, q.name",
        ] {
            for map in ["q.m", "CASE WHEN q.k >= 0 THEN q.m END", "{k: 1}"] {
                let of = |name: &str| {
                    let query = format!("{start} {map} AS # ORDER BY {key}").replace('#', name);
                    everywhere(&db, language, &query)
                };
                assert_eq!(of("p"), of("z"), "{language} {map} by `{key}`");
            }
        }
        // d and a have maps, c and b have a text
        for key in ["p.k, t", "p.k + 0, t DESC"] {
            let query =
                format!("{start} CASE WHEN q.k > 2 THEN q.m ELSE q.name END AS p ORDER BY {key}");
            let found = order_or_code(&db, language, &query);
            assert_eq!(found, "GRAFEO-V001", "{language} `{query}`");
        }
    }
}

/// The length of a path under the path's own name: a text and a list have one of their own, a key
/// that repeats an item is that item, and a number or a boolean is an error.
#[test]
fn a_length_over_a_path_that_a_value_hides_is_an_error() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (b:P {k: 2, n: 'bbbb'})-[:T]->(c:P {k: 3, n: 'cc'}), \
         (d:P {k: 9, n: 'd'})-[:T]->(a:P {k: 1, n: 'aaa'}), (a)-[:T]->(b)",
    )
    .unwrap();
    let paths = [
        "MATCH w = (p:P {k: 9})-[:T]->{1,3}(q:P)",
        "MATCH w = (p:P {k: 9})-[:T*1..3]->(q:P)",
    ];
    let error = "GRAFEO-V001";
    for (language, start) in LANGUAGES.into_iter().zip(paths) {
        for (column, key, expected) in [
            ("1 AS z", "length(w)", "ccbbbbaaa"),
            ("length(w) AS w", "length(w)", "ccbbbbaaa"),
            ("length(w) AS w", "size(w)", error),
            ("1 AS w", "length(w)", error),
            ("true AS w", "size(w)", error),
            ("q.k * 10 AS w", "size(w) + 0", error),
            ("null AS w", "length(w)", "aaabbbbcc"),
            ("q.n AS w", "length(w)", "bbbbaaacc"),
            ("q.n AS w", "size(w)", "bbbbaaacc"),
            ("[q.k] AS w", "size(w)", "aaabbbbcc"),
        ] {
            for clause in ["RETURN", "RETURN DISTINCT", "WITH"] {
                // DISTINCT leaves nothing but the columns
                if clause.ends_with("DISTINCT") && column.ends_with('z') {
                    continue;
                }
                let end = if clause == "WITH" { " RETURN t" } else { "" };
                let query = format!(
                    "{start} {clause} q.n AS t, {column}, q.k AS k ORDER BY {key} DESC, k{end}"
                );
                let found = order_or_code(&db, language, &query);
                assert_eq!(found, expected, "{language} `{query}`");
            }
        }
    }
}

/// Over a node that a column hides a value without a length is null, as under another name.
#[test]
fn a_length_over_a_hidden_node_is_no_error() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:P {k: 1, tags: [1, 2]}), (:P {k: 2, tags: 7}), (:P {k: 3, tags: [1, 2, 3]}), \
         (:P {k: 4, tags: 'four'})",
    )
    .unwrap();
    for language in LANGUAGES {
        for key in ["size(#)", "length(#)", "size(#) + 0"] {
            for query in [
                "WITH q.k AS k, q.tags AS # ORDER BY {key} RETURN k",
                "WITH DISTINCT q.k AS k, q.tags AS # ORDER BY {key} RETURN k",
                "WITH q.k AS k, q.tags AS #, count(*) AS c ORDER BY {key} RETURN k",
                "RETURN DISTINCT q.k AS k, q.tags AS # ORDER BY {key}",
                "RETURN q.k AS k, q.tags AS #, count(*) AS c ORDER BY {key}",
            ] {
                let query = format!("MATCH (q:P) {}", query.replace("{key}", key));
                let found = first_column(&db, language, &query.replace('#', "q"));
                assert_eq!(found, [1, 3, 4, 2].map(Value::from), "{language} `{query}`");
                let renamed = first_column(&db, language, &query.replace('#', "tags"));
                assert_eq!(found, renamed, "{language} `{query}` under another name");
            }
        }
    }
}

/// A node has no type and no ends, and an edge no labels: an error over a returned one of the other
/// kind.
#[test]
fn a_key_of_the_other_kind_of_element_is_an_error() {
    let db = a_ring();
    for language in LANGUAGES {
        for (column, key) in [
            ("q AS e", "type(e)"),
            ("q AS e", "startNode(e).k"),
            ("q AS e", "endNode(e).name"),
            ("q AS e", "id(startNode(e))"),
            ("e AS p", "size(labels(p))"),
        ] {
            let items = format!("p.name AS t, {column} ORDER BY {key} DESC");
            for clause in [
                format!("RETURN {items}"),
                format!("RETURN DISTINCT {items}"),
                format!("WITH {items} RETURN t"),
            ] {
                let query = format!("MATCH (p:P)-[e]->(q:P) {clause}");
                let found = order_or_code(&db, language, &query);
                assert_eq!(found, "GRAFEO-V001", "{language} `{query}`");
            }
        }
    }
}

/// DISTINCT and an aggregate leave a key nothing but their columns, as a WITH does: every read is an
/// error over a text.
#[test]
fn a_key_after_distinct_or_an_aggregate_reads_no_variable() {
    for language in LANGUAGES {
        for items in ["DISTINCT p.name AS p", "p AS o, p.name AS p, count(*) AS c"] {
            for key in ["p.k", "p.k + 0", "p['k']", "id(p)", "keys(p)"] {
                for limit in ["", " LIMIT 1"] {
                    let query = format!("MATCH (p:P) RETURN {items} ORDER BY {key}{limit}");
                    fails(language, &query, ITS_OWN_COLUMN);
                    fails(
                        language,
                        &format!("CALL {{ {query} }} RETURN p"),
                        ITS_OWN_COLUMN,
                    );
                }
            }
        }
    }
}

/// With a LIMIT, a property beside the key is read after the top-k, whose plan has no RETURN: the
/// key still reads what it reads without the LIMIT, and the limit keeps the first of those rows.
#[test]
fn a_limit_keeps_the_first_rows_of_the_same_order() {
    let db = GrafeoDB::new_in_memory();
    // By the `age` of the person: Gus, Mia, Alix. By that of the friend: Alix, Gus, Mia
    db.execute(
        "INSERT (:P {name: 'Alix', text: 'a', age: 30, m: {age: 1}})-[:R]->(:Q {age: 10}), \
         (:P {name: 'Gus', text: 'g', age: 10, m: {age: 2}})-[:R]->(:Q {age: 20}), \
         (:P {name: 'Mia', text: 'm', age: 20, m: {age: 3}})-[:R]->(:Q {age: 30})",
    )
    .unwrap();
    let start = "MATCH (q:P)-[:R]->(p:Q) RETURN";
    let rows = |language: &str, query: &str, limit: i64| {
        let params = [("k".to_string(), Value::Int64(limit))].into();
        let result = db.execute_language(query, language, Some(params));
        let result = result.unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
        let texts = result.rows().iter().map(|row| row[1].clone());
        texts.collect::<Vec<Value>>()
    };
    let limits = [
        (" LIMIT 0", 0),
        (" LIMIT 1", 1),
        (" LIMIT 2", 2),
        (" LIMIT 9", 9),
    ];
    let limits = limits
        .into_iter()
        .chain((0..5).map(|limit| (" LIMIT $k", limit)));
    let limits: Vec<(&str, i64)> = limits.collect();
    for language in LANGUAGES {
        for (value, key, expected) in [
            // The column has an `age`
            ("q", "p.age", ["g", "m", "a"]),
            ("q", "-p.age", ["a", "m", "g"]),
            ("q.m", "p.age DESC", ["m", "g", "a"]),
            ("q.m", "-p.age", ["m", "g", "a"]),
            ("q", "p {.age}", ["g", "m", "a"]),
            ("q.m", "p {.*} DESC", ["m", "g", "a"]),
            // It has none
            ("null", "p.age, t DESC", ["m", "g", "a"]),
            ("null", "-p.age, t", ["a", "g", "m"]),
            ("{x: 1}", "p.age, t DESC", ["m", "g", "a"]),
            // The key repeats the item
            ("p.age", "p.age DESC", ["m", "g", "a"]),
            ("p.age", "-p.age", ["m", "g", "a"]),
            // The column itself
            ("q.age", "p", ["g", "m", "a"]),
            ("q.name", "toLower(p) DESC", ["m", "g", "a"]),
        ] {
            // GQL has no map projection
            if language == "gql" && key.contains('{') {
                continue;
            }
            let query = format!("{start} {value} AS p, q.text AS t ORDER BY {key}");
            let expected = expected.map(Value::from);
            assert_eq!(rows(language, &query, 0), expected, "{language} `{query}`");
            for &(limit, count) in &limits {
                let kept = expected.len().min(usize::try_from(count).unwrap());
                let query = format!("{query}{limit}");
                let found = rows(language, &query, count);
                assert_eq!(found, expected[..kept], "{language} `{query}` {count}");
            }
        }
    }
}

/// The people of [`stored`]: the name, the key of the variable, and the property `v` as written with
/// the key that `v` has.
type Stored<'a> = [(&'a str, i64, &'a str, Option<i64>)];

/// A person for each of `rows`, with a `v` where it has one, and an edge to itself with the same.
fn insert(db: &GrafeoDB, rows: &Stored) {
    for (name, k, v, _) in rows {
        let v = if v.is_empty() {
            String::new()
        } else {
            format!(", v: {v}")
        };
        let properties = format!("{{name: '{name}', k: {k}{v}}}");
        db.execute(&format!(
            "INSERT (p:P {properties}), (p)-[:R {properties}]->(p)"
        ))
        .unwrap();
    }
}

/// The names by the key of `v`, by the item `p.k` where `v` is no map, and last where it is a map
/// without the key: what `RETURN p.v AS p, p.k AS k ORDER BY p.k` sorts by, whatever the plan knows
/// of `v`.
fn by_v_or_k(rows: &Stored) -> Vec<Value> {
    let mut rows: Vec<_> = rows.to_vec();
    rows.sort_by_key(|(_, k, v, of_v)| of_v.unwrap_or(if v.starts_with('{') { 99 } else { *k }));
    rows.iter().map(|(name, ..)| Value::from(*name)).collect()
}

const OVER_V: [&str; 2] = [
    "MATCH (p:P) RETURN p.name AS n, p.v AS p, p.k AS k ORDER BY p.k",
    "MATCH ()-[p:R]->() RETURN p.name AS n, p.v AS p, p.k AS k ORDER BY p.k",
];

/// Gives every `v` another type: each value goes before the first new one comes, so the column
/// starts anew as one of texts, or takes them one by one.
fn set_texts(db: &GrafeoDB, removes_first: bool) {
    for of in ["(p:P)", "()-[p:R]->()"] {
        if removes_first {
            db.execute(&format!("MATCH {of} REMOVE p.v")).unwrap();
        }
        db.execute(&format!("MATCH {of} SET p.v = 'x'")).unwrap();
    }
}

/// Both queries of [`OVER_V`] give `expected` through `run`, with a LIMIT and before a NEXT too.
#[track_caller]
fn gives_over_v(what: &str, expected: &[Value], run: impl Fn(&str, &str) -> Vec<Value>) {
    for language in LANGUAGES {
        for query in OVER_V {
            assert_eq!(
                run(language, query),
                expected,
                "{what}, {language}: {query}"
            );
            let first = format!("{query} LIMIT 2");
            assert_eq!(
                run(language, &first),
                expected[..2],
                "{what}, {language}: {first}"
            );
            if language == "gql" {
                for (query, count) in [(query, expected.len()), (first.as_str(), 2)] {
                    let next = format!("{query} NEXT RETURN n");
                    assert_eq!(run(language, &next), expected[..count], "{what}: {next}");
                }
            }
        }
    }
}

const TEXTS: &Stored = &[
    ("Alix", 3, "'a'", None),
    ("Gus", 1, "'c'", None),
    ("Mia", 2, "'b'", None),
];
const MAPS: &Stored = &[
    ("Alix", 3, "{k: 7}", Some(7)),
    ("Gus", 1, "{k: 9}", Some(9)),
    ("Mia", 2, "{k: 8}", Some(8)),
];

/// The item that the key repeats sorts the rows whose returned property is a value, whichever kinds
/// of value the property has in the graph: the plan asks the store for them.
#[test]
fn a_returned_property_of_any_kind_sorts_by_the_same_keys() {
    let kinds: [(&str, &Stored); 12] = [
        ("texts", TEXTS),
        ("maps", MAPS),
        (
            "numbers",
            &[
                ("Alix", 3, "1", None),
                ("Gus", 1, "2.5", None),
                ("Mia", 2, "-4", None),
            ],
        ),
        (
            "booleans",
            &[
                ("Alix", 3, "true", None),
                ("Gus", 1, "false", None),
                ("Mia", 2, "true", None),
            ],
        ),
        (
            "dates",
            &[
                ("Alix", 3, "date('2020-01-01')", None),
                ("Gus", 1, "date('2024-01-01')", None),
                ("Mia", 2, "date('2010-01-01')", None),
            ],
        ),
        (
            "lists",
            &[
                ("Alix", 3, "[1]", None),
                ("Gus", 1, "[3]", None),
                ("Mia", 2, "[2]", None),
            ],
        ),
        (
            "texts and numbers",
            &[
                ("Alix", 3, "1", None),
                ("Gus", 1, "'b'", None),
                ("Mia", 2, "'a'", None),
            ],
        ),
        (
            "texts and maps",
            &[
                ("Alix", 3, "{k: 7}", Some(7)),
                ("Gus", 1, "'z'", None),
                ("Mia", 2, "'a'", None),
                ("Hans", 4, "{k: 5}", Some(5)),
            ],
        ),
        (
            "a map between numbers",
            &[
                ("Alix", 3, "1", None),
                ("Gus", 1, "{x: 1}", None),
                ("Mia", 2, "{k: 5}", Some(5)),
                ("Hans", 4, "9", None),
            ],
        ),
        (
            "texts and none",
            &[
                ("Alix", 3, "", None),
                ("Gus", 1, "'z'", None),
                ("Mia", 2, "null", None),
            ],
        ),
        (
            "maps and none",
            &[
                ("Alix", 3, "{k: 7}", Some(7)),
                ("Gus", 1, "", None),
                ("Mia", 2, "null", None),
            ],
        ),
        (
            "no such property",
            &[
                ("Alix", 3, "", None),
                ("Gus", 1, "", None),
                ("Mia", 2, "", None),
            ],
        ),
    ];
    let dir = tempfile::tempdir().unwrap();
    for (index, (what, rows)) in kinds.into_iter().enumerate() {
        let expected = by_v_or_k(rows);
        let path = dir.path().join(format!("{index}.grafeo"));
        let db = GrafeoDB::open(&path).unwrap();
        insert(&db, rows);
        gives_over_v(what, &expected, |l, q| first_column(&db, l, q));
        db.close().unwrap();
        drop(db);
        let db = GrafeoDB::open(&path).unwrap();
        gives_over_v(&format!("{what}, reopened"), &expected, |l, q| {
            first_column(&db, l, q)
        });
    }
}

/// What an expression makes of the variable's own values leaves the key to the item it repeats,
/// unless it is a map with the key: `x` is `{k: 10 - p.k}` for all but Mia.
#[test]
fn a_computed_column_sorts_by_the_repeated_item_unless_it_is_a_map() {
    let db = people();
    db.execute("MATCH (p:P) WHERE p.name <> 'Mia' SET p.x = {k: 10 - p.k}")
        .unwrap();
    db.execute("MATCH (p:P) SET p.day = date({year: 2050 - p.k, month: 1, day: 1})")
        .unwrap();
    for (item, key, expected) in [
        ("p.k + 1", "k", BY_KEY),
        ("-p.k", "k", BY_KEY),
        ("abs(p.k)", "k", BY_KEY),
        ("p.name + '!'", "k", BY_KEY),
        ("p.k > 26", "k", BY_KEY),
        ("p.x IS NULL", "k", BY_KEY),
        ("coalesce(p.none, p.name)", "k", BY_KEY),
        ("CASE WHEN p.k > 26 THEN p.name END", "k", BY_KEY),
        // Alix's map has the least k, and Mia has none
        ("coalesce(p.x, p.name)", "k", ["Alix", "Gus", "Mia"]),
        (
            "CASE WHEN p.k > 26 THEN p.x ELSE p.name END",
            "k",
            ["Alix", "Gus", "Mia"],
        ),
        ("coalesce(p.name, p.x)", "k", BY_KEY),
        // A date has a year of its own, and no node has one
        ("p.day", "year", BY_COLUMN),
        ("p.day + duration('P1D')", "year", BY_COLUMN),
        ("coalesce(p.none, p.day)", "year", BY_COLUMN),
        ("p.day", "k", BY_KEY),
    ] {
        for language in LANGUAGES {
            for cut in ["", " LIMIT 3", " LIMIT 1"] {
                let query = format!(
                    "MATCH (p:P) RETURN p.name AS n, {item} AS p, p.{key} AS x ORDER BY p.{key}{cut}"
                );
                let found = first_column(&db, language, &query);
                let count = if cut == " LIMIT 1" { 1 } else { 3 };
                assert_eq!(
                    found,
                    expected[..count]
                        .iter()
                        .copied()
                        .map(Value::from)
                        .collect::<Vec<_>>(),
                    "{language}: {query}"
                );
            }
        }
    }
}

/// What the nodes have under the name of a property says nothing about the edges, nor the other way
/// around.
#[test]
fn the_kinds_of_the_nodes_and_of_the_edges_are_apart() {
    for [nodes, edges] in [[TEXTS, MAPS], [MAPS, TEXTS]] {
        let db = GrafeoDB::new_in_memory();
        insert(&db, nodes);
        db.execute("MATCH ()-[r:R]->() DELETE r").unwrap();
        for (name, k, v, _) in edges {
            db.execute(&format!(
                "MATCH (p:P {{name: '{name}'}}) INSERT (p)-[:R {{name: '{name}', k: {k}, v: {v}}}]->(p)"
            ))
            .unwrap();
        }
        for language in LANGUAGES {
            for (query, rows) in OVER_V.into_iter().zip([nodes, edges]) {
                let expected = by_v_or_k(rows);
                assert_eq!(first_column(&db, language, query), expected, "{query}");
                let first = format!("{query} LIMIT 2");
                let kept = first_column(&db, language, &first);
                assert_eq!(kept, expected[..2], "{language}: {first}");
            }
        }
    }
}

/// `DISTINCT` and further columns and keys beside such a property.
#[test]
fn a_returned_text_beside_other_columns_and_keys() {
    let db = GrafeoDB::new_in_memory();
    insert(&db, TEXTS);
    insert(&db, &[("Hans", 1, "'d'", None)]);
    for language in LANGUAGES {
        for (query, expected) in [
            (
                "RETURN DISTINCT p.v AS p, p.k AS k ORDER BY p.k, p",
                &["c", "d", "b", "a"][..],
            ),
            (
                "RETURN DISTINCT p.v AS p, p.k AS k ORDER BY p.k DESC, p DESC LIMIT 3",
                &["a", "b", "d"],
            ),
            (
                "RETURN p.v AS p, p.k AS k ORDER BY p.k, p DESC",
                &["d", "c", "b", "a"],
            ),
            (
                "RETURN p.v AS p, p AS q, p.k AS k ORDER BY p.k, p",
                &["c", "d", "b", "a"],
            ),
            (
                "RETURN p.v AS p, p.k AS k, p.name AS m ORDER BY p.k, p.name DESC",
                &["d", "c", "b", "a"],
            ),
        ] {
            let query = format!("MATCH (p:P) {query}");
            assert_eq!(
                first_column(&db, language, &query),
                expected
                    .iter()
                    .copied()
                    .map(Value::from)
                    .collect::<Vec<_>>(),
                "{language}: {query}"
            );
        }
    }
}

/// Maps written after a run of the same statement count: another transaction's once they are
/// committed, the own one's at once, and no longer after its rollback.
#[test]
fn maps_written_later_sort_the_same_statement() {
    const TO_MAPS: &str = "MATCH (p:P) SET p.v = {k: 10 - p.k}";
    const EDGES_TO_MAPS: &str = "MATCH ()-[p:R]->() SET p.v = {k: 10 - p.k}";
    let db = GrafeoDB::new_in_memory();
    insert(&db, TEXTS);
    let (texts, maps) = (by_v_or_k(TEXTS), by_v_or_k(MAPS));
    let main = |l: &str, q: &str| first_column(&db, l, q);
    gives_over_v("texts", &texts, main);

    let writer = RefCell::new(db.session());
    let in_writer = |l: &str, q: &str| column_in(&writer, l, q);
    for commits in [false, true] {
        let reader = RefCell::new(db.session());
        let in_reader = |l: &str, q: &str| column_in(&reader, l, q);
        reader.borrow_mut().begin_transaction().unwrap();
        gives_over_v("the older reader before", &texts, in_reader);
        writer.borrow_mut().begin_transaction().unwrap();
        in_writer("gql", TO_MAPS);
        in_writer("gql", EDGES_TO_MAPS);
        gives_over_v("the own uncommitted maps", &maps, in_writer);
        gives_over_v("another's uncommitted maps", &texts, main);
        if commits {
            writer.borrow_mut().commit().unwrap();
        } else {
            writer.borrow_mut().rollback().unwrap();
        }
        gives_over_v("the older reader after", &texts, in_reader);
        reader.borrow_mut().rollback().unwrap();
        gives_over_v("after the end", if commits { &maps } else { &texts }, main);
    }

    // And texts over the maps, which an older reader still has
    for removes_first in [false, true] {
        let db = GrafeoDB::new_in_memory();
        insert(&db, MAPS);
        let reader = RefCell::new(db.session());
        reader.borrow_mut().begin_transaction().unwrap();
        let in_reader = |l: &str, q: &str| column_in(&reader, l, q);
        gives_over_v("maps, before the texts", &maps, in_reader);
        set_texts(&db, removes_first);
        gives_over_v("texts over the maps", &texts, |l, q| {
            first_column(&db, l, q)
        });
        gives_over_v("maps under the texts", &maps, in_reader);
    }
}

/// A map in a version that the history keeps sorts a read as of then, after a reopen too.
#[test]
fn a_map_of_an_older_version_sorts_a_read_as_of_then() {
    let dir = tempfile::tempdir().unwrap();
    let open = |name: &str| {
        let config = grafeo_engine::Config::persistent(dir.path().join(name));
        GrafeoDB::with_config(
            config.with_history_retention(grafeo_engine::HistoryRetention::Forever),
        )
        .unwrap()
    };
    let (texts, maps) = (by_v_or_k(TEXTS), by_v_or_k(MAPS));
    let check = |db: &GrafeoDB, then| {
        gives_over_v("now", &texts, |l, q| first_column(db, l, q));
        for query in OVER_V {
            for (query, count) in [
                (query.to_string(), 3),
                (format!("{query} LIMIT 2"), 2),
                (format!("{query} LIMIT 2 NEXT RETURN n"), 2),
            ] {
                let result = db.execute_at_epoch(&query, then).unwrap();
                let names: Vec<Value> = result.rows().iter().map(|row| row[0].clone()).collect();
                assert_eq!(names, maps[..count], "{query}");
            }
        }
    };
    for (name, removes_first) in [("one by one.grafeo", false), ("anew.grafeo", true)] {
        let db = open(name);
        insert(&db, MAPS);
        let then = db.current_epoch();
        set_texts(&db, removes_first);
        check(&db, then);
        db.close().unwrap();
        drop(db);
        check(&open(name), then);
    }
}

/// A variable that holds a map and no node: what the nodes have under the name of its property says
/// nothing about it.
#[test]
fn a_property_of_a_map_is_not_the_nodes_property_of_that_name() {
    let db = GrafeoDB::new_in_memory();
    insert(&db, TEXTS);
    let two = "[{v: {k: -1}, name: 'Hans'}, {v: {k: -2}, name: 'Jules'}]";
    for language in LANGUAGES {
        for (start, expected) in [
            (format!("UNWIND {two} AS p"), &["Jules", "Hans"][..]),
            (
                format!("CALL {{ MATCH (p:P) RETURN p UNION ALL UNWIND {two} AS p RETURN p }}"),
                &["Jules", "Hans", "Gus", "Mia", "Alix"],
            ),
            (
                format!("CALL {{ UNWIND {two} AS p RETURN p UNION ALL MATCH (p:P) RETURN p }}"),
                &["Jules", "Hans", "Gus", "Mia", "Alix"],
            ),
            (
                "MATCH (p:P) WITH {v: {k: 10 - p.k}, name: p.name} AS p".to_string(),
                &["Alix", "Mia", "Gus"],
            ),
            (
                "MATCH (p:P) WITH collect({v: {k: 10 - p.k}, name: p.name}) AS l UNWIND l AS p"
                    .to_string(),
                &["Alix", "Mia", "Gus"],
            ),
        ] {
            let query = format!("{start} RETURN p.name AS n, p.v AS p, p.k AS k ORDER BY p.k");
            assert_eq!(
                first_column(&db, language, &query),
                expected
                    .iter()
                    .copied()
                    .map(Value::from)
                    .collect::<Vec<_>>(),
                "{language}: {query}"
            );
        }
    }
}

/// Each way to give a map a name: the plan knows of none of them that they hold no node.
#[test]
fn a_map_under_any_name_is_no_node() {
    let db = GrafeoDB::new_in_memory();
    insert(&db, TEXTS);
    let two = "[{v: {k: 2}, name: 'Hans'}, {v: {k: 1}, name: 'Jules'}]";
    let map = |k: i64, name: &str| {
        let v = Value::Map(Arc::new([("k".into(), Value::Int64(k))].into()));
        Value::Map(Arc::new(
            [("v".into(), v), ("name".into(), Value::from(name))].into(),
        ))
    };
    let ps = Value::List(vec![map(2, "Hans"), map(1, "Jules")].into());
    for (language, start) in [
        ("gql", "FOR p IN $ps".to_string()),
        ("gql", format!("FOR i IN [0, 1] LET p = {two}[i]")),
        (
            "gql",
            "FOR i IN [2, 1] LET p = {v: {k: i}, name: CASE WHEN i = 2 THEN 'Hans' ELSE 'Jules' \
             END}"
                .to_string(),
        ),
        ("gql", format!("FOR q IN {two} LET p = coalesce(null, q)")),
        (
            "gql",
            format!("FOR q IN {two} LET p = CASE WHEN true THEN q END"),
        ),
        ("gql", format!("FOR q IN {two} RETURN q AS p NEXT")),
        ("cypher", "UNWIND $ps AS p".to_string()),
        ("cypher", format!("UNWIND [0, 1] AS i WITH {two}[i] AS p")),
        (
            "cypher",
            format!("UNWIND {two} AS q CALL (q) {{ RETURN q AS p }}"),
        ),
    ] {
        let query = format!("{start} RETURN p.name AS n, p.v AS p ORDER BY p.k");
        let params = [("ps".to_string(), ps.clone())].into();
        let result = db.execute_language(&query, language, Some(params));
        let result = result.unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
        let names: Vec<Value> = result.rows().iter().map(|row| row[0].clone()).collect();
        assert_eq!(names, ["Jules", "Hans"].map(Value::from), "{query}");
    }
}

/// The maps that the statement itself writes before its RETURN.
#[test]
fn a_map_written_by_the_statement_sorts_its_rows() {
    for language in LANGUAGES {
        for before in [
            "MATCH (p:P) SET p.v = {k: 10 - p.k}",
            "MATCH (p:P) SET p.v = {k: 10 - p.k} WITH p",
            "MATCH ()-[p:R]->() SET p.v = {k: 10 - p.k}",
            "MATCH (q:P) SET q.v = {k: 10 - q.k} WITH count(*) AS c MATCH (p:P)",
            "MATCH (q:P) SET q.v = {k: 10 - q.k} WITH q MATCH (q)-[:R]->(p)",
        ] {
            let db = GrafeoDB::new_in_memory();
            insert(&db, TEXTS);
            let query = format!("{before} RETURN p.name AS n, p.v AS p ORDER BY p.k");
            assert_eq!(
                first_column(&db, language, &query),
                by_v_or_k(MAPS),
                "{language}: {query}"
            );
        }
    }
}

/// The body of a `CALL` sorts as a statement does, so a delete takes the row that comes first.
#[test]
fn a_call_body_sorts_as_a_statement() {
    for language in LANGUAGES {
        for (key, left) in [
            // The key repeats an item
            ("p.k", ["Alix", "Gus"]),
            ("p.k + 0", ["Alix", "Gus"]),
            ("-p.k", ["Gus", "Mia"]),
            ("p.name", ["Gus", "Mia"]),
        ] {
            let db = people();
            let body = format!("MATCH (p:P) RETURN p.name AS p, p.k AS k ORDER BY {key} LIMIT 1");
            let query = format!("CALL {{ {body} }} MATCH (x:P {{name: p}}) DETACH DELETE x");
            db.execute_language(&query, language, None).unwrap();
            let found = first_column(&db, "gql", "MATCH (x:P) RETURN x.name AS n ORDER BY n");
            assert_eq!(found, left.map(Value::from), "{language} `{query}`");
        }
    }
}

/// A LET and a FOR give a name anew as a WITH does.
#[test]
fn a_let_and_a_for_hide_a_variable_too() {
    for clause in [
        "LET p = p.name ORDER BY p.k",
        "LET p = p.name, m = p.k ORDER BY p.k",
        "WITH p, count(*) AS c LET p = p.name ORDER BY p.k",
        "FOR p IN [p.name] ORDER BY p.k",
        "FOR x IN [p.name] WITH ORDINALITY p ORDER BY p.k",
    ] {
        let query = format!("MATCH (p:P) {clause} LIMIT 1 MATCH (x:P) DETACH DELETE x");
        fails("gql", &query, ANOTHER_NAME);
    }
    for clause in [
        "LET n = p.name LET p = p.m ORDER BY p.k RETURN n",
        "LET n = p.name FOR p IN [p.m] ORDER BY p.k RETURN n",
    ] {
        sorts("gql", &format!("MATCH (p:P) {clause}"), &BY_COLUMN);
    }
    let query = "MATCH (p:P) LET m = p.k, p = p.name ORDER BY p.k RETURN p";
    sorts("gql", query, &BY_KEY);
    // The WITH has dropped the variable, so the LET hides none
    for clause in [
        "MATCH (p:P) WITH p.name AS n LET p = 9 ORDER BY p.k, n RETURN n",
        "MATCH (p:P) WITH p.name AS n, count(*) AS c LET p = 9 ORDER BY p.k, n RETURN n",
        "MATCH (p:P)-[e:R]->() WITH p.name AS n, count(*) AS c LET e = 9 \
         ORDER BY e.k, type(e), n RETURN n",
    ] {
        sorts("gql", clause, &BY_COLUMN);
    }
}

/// The lists of a repeated pattern are no new columns of a clause: a key reads them, and beside
/// them a column that hides a variable is still one.
#[test]
fn the_lists_of_a_repeated_pattern_hide_nothing() {
    let pattern = "MATCH (p:P) ((x)-[e:R]->(y)){1,2} (b)";
    for between in ["", "LET z = 1 ", "FILTER p.k > 0 "] {
        for (key, expected) in [
            ("size(x), p.k", [BY_KEY, BY_KEY].concat()),
            ("size(e) DESC, p.k DESC", [BY_COLUMN, BY_COLUMN].concat()),
        ] {
            let query = format!("{pattern} {between}ORDER BY {key} RETURN p.name");
            sorts("gql", &query, &expected);
        }
    }
    fails(
        "gql",
        &format!("{pattern} LET p = 1 ORDER BY p.k RETURN p"),
        ANOTHER_NAME,
    );
}

/// Without a row there is nothing that the key could not read, and a column that hides nothing
/// keeps its null.
#[test]
fn no_error_without_a_row_or_a_hidden_variable() {
    for language in LANGUAGES {
        for query in [
            "MATCH (p:Nobody) WITH p.name AS p ORDER BY p.k RETURN p",
            "MATCH (p:P) WITH p.name AS p WHERE p = 'x' ORDER BY p.k RETURN p",
        ] {
            sorts(language, query, &[]);
        }
        let query = "MATCH (p:P) WITH p.name AS n ORDER BY n.k, n RETURN n";
        sorts(language, query, &BY_COLUMN);
        // A name that is the item of a list is not the column
        let query = "MATCH (p:P) WITH p.name AS n, 1 AS p ORDER BY [p IN [{k: 1}] | p.k][0], n \
                     RETURN n";
        sorts(language, query, &BY_COLUMN);
    }
}

/// Over more rows than one batch, and after a write: only a row without anything to read fails.
#[test]
fn the_error_comes_only_from_a_row_that_has_nothing_to_read() {
    let values = "CASE i % 3 WHEN 0 THEN {k: i} WHEN 1 THEN date('2024-03-01') END";
    for (language, rows) in [
        ("gql", "FOR i IN range(1, 5000)"),
        ("cypher", "UNWIND range(1, 5000) AS i"),
    ] {
        let create = if language == "gql" {
            "INSERT"
        } else {
            "CREATE"
        };
        let create = format!("{create} (:Q {{i: i}})");
        for write in ["", &create, "MERGE (:Q {i: i % 7})"] {
            let start = format!("MATCH (p:P {{name: 'Mia'}}) {rows} {write}");
            let sorted = |values: &str, key: &str| {
                format!("{start} WITH p, i, {values} AS v WITH i, v AS p ORDER BY {key} RETURN i")
            };
            let db = people();
            let found = first_column(&db, language, &sorted(values, "p.year, i"));
            assert_eq!(found.len(), 5000, "{language} {write}");
            assert_eq!(found[0], Value::Int64(1), "{language} {write}");
            let maps = "CASE i % 3 WHEN 0 THEN {k: 0 - i} END";
            let found = first_column(&db, language, &sorted(maps, "p.k, i"));
            assert_eq!(found.len(), 5000, "{language} {write}");
            assert_eq!(found[0], Value::Int64(4998), "{language} {write}");
            // One text, in the last batch
            let text = "CASE WHEN i = 4999 THEN 'x' WHEN i % 3 = 0 THEN {k: i} END";
            fails(language, &sorted(text, "p.k, i"), ANOTHER_NAME);
        }
    }
}

/// The function that raises the error is no function of a query.
#[test]
fn no_query_calls_the_error() {
    let db = people();
    for language in LANGUAGES {
        for name in ["`sort key error`", "SortKeyError", "sort_key_error"] {
            let query = format!("RETURN {name}('x') AS x");
            let error = db.execute_language(&query, language, None).unwrap_err();
            assert!(
                error.to_string().contains("Unknown function"),
                "{language} `{query}`: {error}"
            );
        }
    }
}

/// The names in the column `n` of `query`, or its error.
fn names(db: &GrafeoDB, language: &str, query: &str) -> Result<Vec<Value>, String> {
    match db.execute_language(query, language, None) {
        Ok(result) => Ok(result.rows().iter().map(|row| row[0].clone()).collect()),
        Err(error) => Err(error.to_string()),
    }
}

/// An ORDER BY before NEXT sorts as at the end of a statement, and a DELETE after it takes the row
/// that the LIMIT keeps.
#[test]
fn a_sort_before_next_reads_as_at_the_end() {
    let start = "MATCH (p:P), (q:P) WHERE q.name = p.o RETURN";
    let db = people();
    for column in [
        "p.name AS p",
        "p.k AS p",
        "p.m AS p",
        "{z: 1} AS p",
        "null AS p",
        "q AS p",
        "coalesce(q, null) AS p",
        "CASE WHEN true THEN q ELSE null END AS p",
        "{k: q.k} AS p",
        "q AS z",
        "p AS z",
        "p AS p",
        "p",
        "p.name AS p, count(*) AS c",
        "p.m AS p, count(*) AS c",
        "q AS p, count(*) AS c",
        "q AS z, count(*) AS c",
    ] {
        for key in [
            "p.k",
            "p.k + 0",
            "-p.k DESC",
            "toInteger(p.k)",
            "properties(p).k",
            "CASE WHEN p.k > 28 THEN p.k ELSE 0 END, n",
            "p.k, q.k",
            "abs(p.k), q.k",
            "COUNT { MATCH (p)-[:R]->() }, n",
            "CASE WHEN n = 'Gus' THEN 0 ELSE 1 END, p.k",
            "CASE WHEN n = 'Gus' THEN 0 ELSE 1 END, q.k",
            "p.name",
            "n",
            "p._id DESC",
            "z._id DESC",
        ] {
            for distinct in ["", "DISTINCT "] {
                for limit in ["", " LIMIT 1"] {
                    let query =
                        format!("{start} {distinct}p.name AS n, {column} ORDER BY {key}{limit}");
                    let at_the_end = names(&db, "gql", &query);
                    for next in ["NEXT RETURN n", "NEXT RETURN n NEXT RETURN n"] {
                        let before = names(&db, "gql", &format!("{query} {next}"));
                        assert_eq!(before, at_the_end, "`{query} {next}`");
                    }
                    let (Ok(kept), " LIMIT 1") = (at_the_end, limit) else {
                        continue;
                    };
                    let changed = people();
                    let delete = format!("{query} NEXT MATCH (x:P {{name: n}}) DETACH DELETE x");
                    changed.execute(&delete).unwrap();
                    let left = first_column(&changed, "gql", "MATCH (x:P) RETURN x.name");
                    assert_eq!(left.len(), 2, "`{delete}`");
                    assert!(!left.contains(&kept[0]), "`{delete}` left {left:?}");
                }
            }
        }
    }
}

/// The columns before a NEXT, by hand.
#[test]
fn a_column_before_next_hides_the_variable() {
    let start = "MATCH (p:P) RETURN p.name AS n,";
    for (items, expected) in [
        ("p.name AS p, p.k AS k ORDER BY p.k", BY_KEY),
        ("p.m AS p ORDER BY p.k", BY_COLUMN),
        ("p.name AS p, p.k AS k ORDER BY p.k + 0", BY_KEY),
        ("p.m AS p ORDER BY p.k + 0", BY_COLUMN),
        ("p.m AS q ORDER BY p.k + 0", BY_KEY),
    ] {
        sorts("gql", &format!("{start} {items} NEXT RETURN n"), &expected);
    }
    // A sorted side of a set operation keeps the row it gives alone
    let side = format!("{start} p.m AS p ORDER BY p.k + 0 LIMIT 1");
    sorts(
        "gql",
        &format!("{start} p.m AS p INTERSECT {side}"),
        &["Alix"],
    );
    // A sort before each of two NEXTs: the first keeps Alix and Gus, the second turns them around
    let query = "MATCH (p:P) RETURN p.name AS n, p.m AS p ORDER BY p.k + 0 LIMIT 2 \
                 NEXT RETURN n, {k: 0 - p.k} AS p ORDER BY p.k + 0 NEXT RETURN n";
    sorts("gql", query, &["Gus", "Alix"]);
    // The node itself goes on: Alix has Mia, who has the lowest k
    for column in ["q", "coalesce(q, null)", "CASE WHEN true THEN q END"] {
        for key in ["p.k", "p.k + 0", "-p.k DESC"] {
            for write in ["DETACH DELETE p", "FILTER true SET p.name = 'Vincent'"] {
                let db = people();
                let query = format!(
                    "MATCH (p:P), (q:P) WHERE q.name = p.o RETURN {column} AS p ORDER BY {key} \
                     LIMIT 1 NEXT {write}"
                );
                db.execute(&query).unwrap();
                let left = "MATCH (x:P) WHERE x.name <> 'Vincent' RETURN x.name AS n ORDER BY n";
                assert_eq!(
                    first_column(&db, "gql", left),
                    ["Alix", "Gus"].map(Value::from),
                    "`{query}`"
                );
            }
        }
    }
}

/// Before NEXT an item without an alias is a column named after it, and the key reads the column of
/// the variable's name; at the end of a statement the key is that item. Both are 0.6.4's orders.
#[test]
fn an_unnamed_item_like_the_key_sorts_as_in_0_6_4() {
    let query =
        "MATCH (p:P), (q:P) WHERE q.name = p.o RETURN p.name AS n, q AS p, p.k ORDER BY p.k";
    sorts("gql", query, &BY_KEY);
    sorts("gql", &format!("{query} NEXT RETURN n"), &BY_COLUMN);
}

/// A key may read what only the record of a returned node or edge has (#882), before NEXT too.
#[test]
fn a_record_is_read_before_next() {
    let db = people();
    db.execute("MATCH (p:P {name: 'Gus'}) INSERT (p)-[:Z]->(p)")
        .unwrap();
    for (query, expected) in [
        (
            "MATCH (p:P) RETURN p.name AS n, p AS m ORDER BY m._id DESC",
            &["Mia", "Alix", "Gus"][..],
        ),
        (
            "MATCH (p:P) RETURN p.name AS n, p AS m ORDER BY m._labels, m._id DESC",
            &["Mia", "Alix", "Gus"],
        ),
        (
            "MATCH (p:P)-[e]->() RETURN p.name AS n, e AS f ORDER BY f._type DESC, f._source DESC",
            &["Gus", "Mia", "Alix", "Gus"],
        ),
    ] {
        let expected: Vec<Value> = expected.iter().copied().map(Value::from).collect();
        for next in ["", " NEXT RETURN n"] {
            let query = format!("{query}{next}");
            assert_eq!(first_column(&db, "gql", &query), expected, "`{query}`");
        }
    }
}

/// A key reads the value that a volatile item gave its row, not another one.
#[test]
fn a_volatile_item_is_read_once_before_next() {
    let db = GrafeoDB::new_in_memory();
    for (key, factor) in [("r", 1.0), ("-r", -1.0), ("r * 1000 + rand()", 1.0)] {
        let query =
            format!("UNWIND range(1, 50) AS i RETURN rand() AS r ORDER BY {key} NEXT RETURN r");
        let values: Vec<f64> = (first_column(&db, "gql", &query).iter())
            .map(|value| value.as_float64().unwrap() * factor)
            .collect();
        assert_eq!(values.len(), 50);
        // The third key moves a value by less than 0.001
        assert!(
            values.windows(2).all(|pair| pair[0] <= pair[1] + 0.001),
            "`{query}` gave {values:?}"
        );
    }
}

/// What the RETURN leaves out is gone after NEXT, also where its sort read it.
#[test]
fn a_name_left_out_before_next_is_gone() {
    let db = people();
    for after in [
        "RETURN q.name",
        "DETACH DELETE q",
        "FILTER true SET q.k = 0",
    ] {
        let query = format!(
            "MATCH (p:P), (q:P) WHERE q.name = p.o RETURN p.m AS p ORDER BY p.k + 0, q.k \
             NEXT {after}"
        );
        let error = names(&db, "gql", &query).unwrap_err();
        assert!(
            error.contains("Undefined variable 'q'"),
            "`{query}`: {error}"
        );
    }
    // A pattern may take the name again: every person, for each of the three rows
    let query = "MATCH (p:P), (q:P) WHERE q.name = p.o RETURN p.m AS p ORDER BY p.k + 0, q.k \
                 NEXT MATCH (q:P) RETURN count(*) AS c";
    assert_eq!(first_column(&db, "gql", query), [Value::Int64(9)]);
}

/// A LIMIT before NEXT is a top-k where the sort keeps its RETURN, and the nodes go on as nodes.
#[test]
fn a_limit_before_next_is_right_over_a_sorted_return() {
    let db = people();
    for query in [
        "MATCH (p:P) RETURN DISTINCT p.name AS n, p.k AS k ORDER BY k LIMIT 1",
        "MATCH (p:P) RETURN p.name AS n, p.m AS p ORDER BY p.k LIMIT 1",
        "MATCH (p:P) RETURN p.name AS n, p.m AS p ORDER BY p.k SKIP 1 LIMIT 1",
    ] {
        let explain = format!("EXPLAIN {query} NEXT RETURN n");
        let plan = format!("{:?}", first_column(&db, "gql", &explain));
        let mut from = 0;
        for operator in ["Project (", "Limit (", "Sort (", "Return "] {
            let place = plan[from..].find(operator);
            from += place.unwrap_or_else(|| panic!("no {operator} from {from} on in {plan}"));
        }
    }
    // The item p.o alone could be read after the LIMIT
    let query = "MATCH (p:P) RETURN p AS q, p.o AS o, p.name AS n \
                 ORDER BY CASE WHEN n = 'Gus' THEN 0 ELSE 1 END, q.k LIMIT 1";
    for (next, expected) in [("labels(q)[0]", "P"), ("q.name", "Gus"), ("o", "Gus")] {
        sorts("gql", &format!("{query} NEXT RETURN {next}"), &[expected]);
    }
}

/// A LIMIT's items are made of the rows it keeps where none of them can raise: they are those that
/// a RETURN with an item computed for every row gives, ties in their order, at the end and before
/// NEXT, beside a node, an edge's property and a null, and for a string function of a property.
#[test]
fn the_items_of_the_kept_rows_are_those_of_every_row() {
    let db = people();
    // As many as Gus, and without an edge
    db.execute("INSERT (:P {name: 'Zed', k: 30, o: 'Gus'})")
        .unwrap();
    let rows = |query: &str| {
        let result = db.execute(query);
        let result = result.unwrap_or_else(|error| panic!("`{query}`: {error}"));
        result.rows().to_vec()
    };
    let keys = ["p.k", "p.k DESC", "p.o, p.k DESC", "p.k, p.none"];
    let limits = [("", 4), (" LIMIT 1", 1), (" LIMIT 3", 3), (" LIMIT 9", 4)];
    for item in [
        "p.name",
        "upper(p.name)",
        "left(toLower(p.name), 2)",
        "upper(p.k)",
    ] {
        for (key, (limit, count)) in keys.iter().flat_map(|key| limits.map(|l| (key, l))) {
            for next in ["", " NEXT RETURN n, w, q.name, one"] {
                let query = |one: &str| {
                    format!(
                        "MATCH (p:P) OPTIONAL MATCH (p)-[e:R]->(q) \
                         RETURN {item} AS n, e.k AS w, q AS q, {one} AS one \
                         ORDER BY {key}{limit}{next}"
                    )
                };
                let kept = rows(&query("1"));
                assert_eq!(kept.len(), count, "`{}`", query("1"));
                let every = rows(&query("size(p.name) - size(p.name) + 1"));
                assert_eq!(kept, every, "`{}`", query("1"));
            }
        }
    }
    // Alix comes last and its item raises, which the LIMIT does not hide
    for next in ["", " NEXT RETURN one"] {
        let query = format!(
            "MATCH (p:P) RETURN p.name AS n, 1 / (p.k - 41) AS one ORDER BY p.k LIMIT 1{next}"
        );
        assert!(db.execute(&query).is_err(), "`{query}`");
    }
}

/// A write after NEXT takes the rows as they were before it, also past one batch of rows (2,048),
/// whether it is a clause, in a CALL body or in a procedure, and when the plan is used again: the
/// same as where no column hides the variable.
#[test]
fn a_write_after_next_takes_the_rows_as_they_were() {
    let after = |column: &str, write: &str, limit: &str| {
        let db = GrafeoDB::new_in_memory();
        db.execute("INSERT (:P {name: 'Alix', k: 1}), (:P {name: 'Gus', k: 2})")
            .unwrap();
        db.execute(
            "CREATE PROCEDURE rename() RETURNS (n INT64) AS \
             { MATCH (z:P) SET z.name = z.name || '?' RETURN count(*) AS n }",
        )
        .unwrap();
        let query = format!(
            "MATCH (p:P) FOR i IN RANGE(1, 1500) RETURN p AS q, p.name AS {column}, p.k AS k, i AS i \
             ORDER BY p.k{limit} NEXT {}",
            write.replace("$p", column)
        );
        let rows = |query: &str| {
            let params = [("n".to_string(), Value::Int64(2_990))].into();
            let result = db.execute_language(query, "gql", Some(params));
            let result = result.unwrap_or_else(|error| panic!("`{query}`: {error}"));
            result.rows().to_vec()
        };
        // Twice: the second call uses the plan of the first
        let results = [rows(&query), rows(&query)];
        let people = rows("MATCH (p:P) RETURN p.name AS n, p.k AS k ORDER BY k");
        let logs = rows("MATCH (l:Log) RETURN l.n AS n, count(*) AS c ORDER BY n");
        (results, people, logs)
    };
    for write in [
        "FILTER i >= 0 SET q.name = $p || '!'",
        "LET y = $p || '!' SET q.name = y",
        "FILTER i >= 0 SET q.name = 'z' RETURN $p AS n, count(*) AS c ORDER BY n",
        "INSERT (:Log {n: $p}) SET q.name = 'z'",
        "INSERT (:Log {n: $p}) REMOVE q.name",
        "CALL (q, $p) { SET q.name = $p || '!' } RETURN count(*) AS c",
        "RETURN q AS q, $p AS n NEXT INSERT (:Log {n: n}) SET q.name = 'z'",
        "CALL rename() YIELD n RETURN $p AS n, count(*) AS c ORDER BY n",
        "CALL rename() YIELD n INSERT (:Log {n: $p})",
    ] {
        for limit in ["", " LIMIT 2990", " LIMIT $n", " SKIP 5 LIMIT 2990"] {
            assert_eq!(
                after("p", write, limit),
                after("t", write, limit),
                "`{write}`{limit}"
            );
        }
    }
}

/// A node beside the text that hides its variable goes on as a node: Mia, the lowest, is deleted,
/// and an edge likewise.
#[test]
fn a_node_beside_a_hiding_text_before_next_is_the_one_that_is_deleted() {
    for (item, left, count) in [
        (
            "p AS q, p.name AS p, p.k AS k ORDER BY p.k LIMIT 1 NEXT DETACH DELETE q",
            "(x:P)",
            2,
        ),
        (
            "p AS q, upper(p.name) AS p, p.k AS k ORDER BY p.k LIMIT 2 NEXT DETACH DELETE q",
            "(x:P)",
            1,
        ),
        (
            "e AS q, p.name AS p, p.k AS k ORDER BY p.k LIMIT 1 NEXT DELETE q",
            "()-[x:R]->()",
            2,
        ),
    ] {
        let db = people();
        let query = format!("MATCH (p:P)-[e:R]->() RETURN {item}");
        db.execute(&query).unwrap();
        let left = first_column(
            &db,
            "gql",
            &format!("MATCH {left} RETURN x.k AS k ORDER BY abs(k) DESC"),
        );
        let all = if item.starts_with("e ") {
            [-41, -30]
        } else {
            [41, 30]
        };
        assert_eq!(
            left,
            all[..count]
                .iter()
                .copied()
                .map(Value::Int64)
                .collect::<Vec<_>>(),
            "`{query}`"
        );
    }
}

/// An edge goes on as an edge: Alix has the one with the lowest k, and Mia is the lowest node.
#[test]
fn an_edge_before_next_is_the_one_that_is_deleted() {
    for key in ["p.k", "p.k + 0", "-p.k DESC"] {
        let db = people();
        let query =
            format!("MATCH (p:P)-[e:R]->() RETURN e AS p ORDER BY {key} LIMIT 1 NEXT DELETE p");
        db.execute(&query).unwrap();
        let left = "MATCH (x:P)-[:R]->() RETURN x.name AS n ORDER BY n";
        assert_eq!(
            first_column(&db, "gql", left),
            ["Gus", "Mia"].map(Value::from),
            "`{query}`"
        );
    }
}

/// A key that no column hides sorts before the items are read, so a LIMIT reads the kept rows'.
#[test]
fn an_ordinary_key_before_next_sorts_below_the_items() {
    let db = people();
    let explain = "EXPLAIN MATCH (p:P) RETURN p.name AS n, p.o AS o ORDER BY p.k LIMIT 1 \
                   NEXT MATCH (x:P {name: n}) RETURN x.name";
    let plan = format!("{:?}", first_column(&db, "gql", explain));
    let place = |operator: &str| plan.find(operator).unwrap_or_else(|| panic!("{plan}"));
    assert!(place("Project (p.name AS n") < place("Sort (p.k"), "{plan}");
}

/// An aggregating WITH in a CALL body hides a variable whether it names the import or not.
#[test]
fn an_aggregate_beside_an_import_hides_the_variable() {
    for language in LANGUAGES {
        for import in ["(z)", "()", ""] {
            for (column, key) in [("p.name", "p.k"), ("p.name", "p.k + 0"), ("p.k", "p.o")] {
                for after in ["RETURN n", "WITH n MATCH (x:P {name: n}) DETACH DELETE x"] {
                    let query = format!(
                        "UNWIND [1] AS z CALL {import} {{ MATCH (p:P) \
                         WITH p.name AS n, {column} AS p, count(*) AS c ORDER BY {key} LIMIT 1 \
                         RETURN n }} {after}"
                    );
                    fails(language, &query, ITS_OWN_COLUMN);
                }
            }
            let query = format!(
                "UNWIND [1] AS z CALL {import} {{ MATCH (p:P) \
                 WITH p.name AS n, p.m AS p, count(*) AS c ORDER BY p.k RETURN n }} RETURN n"
            );
            sorts(language, &query, &BY_COLUMN);
            // The key repeats the item n
            let query = query
                .replace("p.m AS p", "p.k AS p")
                .replace("ORDER BY p.k", "ORDER BY p.name");
            sorts(language, &query, &BY_COLUMN);
        }
    }
}

/// A text function looks up the property itself, so a key keeps the node that it reads and not the
/// property's value: `ORDER BY text_score(n.s, 'harbour')` sorted nothing, and a LIMIT with a DELETE
/// behind it took another node. `#` stands for the name of the column, which `n` hides.
#[cfg(feature = "text-index")]
#[test]
fn a_text_function_reads_the_property_of_the_node() {
    let garden = || {
        let db = GrafeoDB::new_in_memory();
        for statement in [
            "INSERT (:D {k: 1, s: 'garden', w: 'harbour'})-[:R]->(:X {k: 9, s: 'garden'}), \
             (:D {k: 2, s: 'harbour', w: 'harbour'})-[:R]->(:X {k: 8, s: 'garden'}), \
             (:D {k: 3, s: 'garden', w: 'harbour'})-[:R]->(:X {k: 7, s: 'harbour'})",
            "CREATE INDEX d_s FOR (n:D) ON (n.s) USING TEXT",
            "CREATE INDEX x_s FOR (n:X) ON (n.s) USING TEXT",
        ] {
            db.execute(statement).unwrap();
        }
        db
    };
    let db = garden();
    // The 2 has the word itself, the 3 in the node that it leads to
    let of_the_variable = [
        "RETURN n.k AS t, m.k AS # ORDER BY {n}, t",
        "RETURN n.k AS t, 'a' AS # ORDER BY {n}, t",
        "RETURN n.k AS t, n.s AS s, m.k AS # ORDER BY {n}, t",
        "RETURN n.k AS t, 'harbour' AS w, m.k AS # ORDER BY {w}, t",
    ];
    let of_the_column = [
        "RETURN n.k AS t, m AS # ORDER BY {#}, t",
        "RETURN DISTINCT n.k AS t, m AS # ORDER BY {#}, t",
        "RETURN n.k AS t, m AS #, count(*) AS c ORDER BY {#}, t",
        "WITH n.k AS t, m AS # ORDER BY {#}, t LIMIT 3 RETURN t",
        "WITH n.k AS t, m AS #, m.s AS s ORDER BY {#}, t LIMIT 3 RETURN t",
        "WITH n.k AS t, m AS #, count(*) AS c ORDER BY {#}, t LIMIT 3 RETURN t",
        "WITH n.k AS t, m AS #, 'harbour' AS w ORDER BY {#w}, t LIMIT 3 RETURN t",
        "LET t = n.k LET # = m ORDER BY {#}, t LIMIT 3 RETURN t",
    ];
    let keys = [
        "text_score(#.s, 'harbour') DESC",
        "text_match(#.s, 'harbour') DESC",
        "CASE WHEN text_match(#.s, 'harbour') THEN 0 ELSE 1 END",
        "coalesce(text_score(#.s, 'harbour'), 0) DESC",
        "[x IN ['harbour'] | text_score(#.s, x)][0] DESC",
    ];
    let forms = (of_the_variable.iter().map(|form| (form, [2, 1, 3])))
        .chain(of_the_column.iter().map(|form| (form, [3, 1, 2])));
    for (form, expected) in forms {
        for language in LANGUAGES {
            if language == "cypher" && form.starts_with("LET") {
                continue;
            }
            for key in keys {
                for column in ["j", "n"] {
                    // A value in `n` hides the node of the key
                    let of_a_value = column == "n" && expected == [2, 1, 3];
                    let query = format!("MATCH (n:D)-[:R]->(m:X) {form}")
                        .replace("{n}", &key.replace('#', "n"))
                        .replace("{w}", &key.replace('#', "n").replace("'harbour'", "w"))
                        .replace("{#}", key)
                        .replace("{#w}", &key.replace("'harbour'", "w"))
                        .replace('#', column);
                    if of_a_value {
                        let found = order_or_code(&db, language, &query);
                        assert_eq!(found, "GRAFEO-V001", "{language} `{query}`");
                        continue;
                    }
                    let found = if form.ends_with("RETURN t") {
                        first_column(&db, language, &query)
                    } else {
                        everywhere(&db, language, &query)
                    };
                    assert_eq!(found, expected.map(Value::Int64), "{language} `{query}`");
                }
            }
            let without = format!("MATCH (n:D)-[:R]->(m:X) {form}")
                .replace("{n}", "text_score(n.k, 'a')")
                .replace("{w}", "text_score(n.k, w)")
                .replace("{#}", "text_score(n.k, 'a')")
                .replace("{#w}", "text_score(n.k, w)")
                .replace('#', "n");
            let error = db.execute_language(&without, language, None).unwrap_err();
            let error = error.to_string();
            let hint = "text_score(n.k, ...) needs a text index on 'k'";
            assert!(error.contains(hint), "{language} `{without}`: {error}");
        }
    }
    // A value that is no node is an error, and null or a node without the index is not
    db.execute("INSERT (:Y {s: 'harbour'})").unwrap();
    let start = "MATCH (n:D), (y:Y) WITH n.k AS t,";
    let end = "AS n ORDER BY text_score(n.s, 'harbour') DESC, t LIMIT 3 RETURN t";
    for language in LANGUAGES {
        for column in ["n.k", "'a'", "[1]", "{s: 'harbour'}"] {
            let query = format!("{start} {column} {end}");
            let error = db.execute_language(&query, language, None).unwrap_err();
            let error = error.to_string();
            assert!(
                error.contains("GRAFEO-V001"),
                "{language} `{query}`: {error}"
            );
        }
        for column in ["y", "null"] {
            let query = format!("{start} {column} {end}");
            let found = first_column(&db, language, &query);
            assert_eq!(found, [1, 2, 3].map(Value::Int64), "{language} `{query}`");
        }
        // In a RETURN too
        for key in ["#", "coalesce(#, 0)"] {
            let key = key.replace('#', "text_score(n.s, 'harbour')");
            let query =
                format!("MATCH (n:D), (y:Y) RETURN n.k AS t, y AS n ORDER BY {key} DESC, t");
            let found = everywhere(&db, language, &query);
            assert_eq!(found, [1, 2, 3].map(Value::Int64), "{language} `{query}`");
        }
        for (query, expected) in [
            // A name alone is the column, also for the words
            (
                "MATCH (n:D) RETURN n.k AS t, 'harbour' AS w ORDER BY text_score(n.s, w) DESC, t",
                "[Int64(2), Int64(1), Int64(3)]",
            ),
            (
                "MATCH (n:D) RETURN n.k AS t, 'harbour' AS n ORDER BY text_score(n.s, n) DESC, t",
                "GRAFEO-V001",
            ),
            (
                "MATCH (n:D)-[:R]->(m:X) RETURN n.k AS t, 1 AS n, 2 AS m ORDER BY \
                 text_score(n.s, 'harbour') + 2 * text_score(m.s, 'harbour') DESC, t",
                "GRAFEO-V001",
            ),
        ] {
            let found = match db.execute_language(query, language, None) {
                Ok(_) => format!("{:?}", first_column(&db, language, query)),
                Err(_) => order_or_code(&db, language, query),
            };
            assert_eq!(found, expected, "{language} `{query}`");
        }
    }
    for (query, left) in [
        ("m.k AS j ORDER BY text_score(n.s, 'harbour') DESC", [1, 3]),
        ("m AS n ORDER BY text_score(n.s, 'harbour') DESC", [1, 2]),
    ] {
        for (language, start, end) in [
            ("gql", "", "NEXT DETACH DELETE a"),
            ("gql", "CALL {", "} DETACH DELETE a"),
            ("cypher", "CALL {", "} DETACH DELETE a"),
        ] {
            let db = garden();
            let query =
                format!("{start} MATCH (n:D)-[:R]->(m:X) RETURN n AS a, {query} LIMIT 1 {end}");
            db.execute_language(&query, language, None).unwrap();
            let found = first_column(&db, "gql", "MATCH (n:D) RETURN n.k ORDER BY n.k");
            assert_eq!(found, left.map(Value::Int64), "{language} `{query}`");
        }
    }
}

/// By `k` a, b, c, d; by `r` and by the `k` of the map `m` b, c, a, d. Of `F` edges a has one, b and
/// c have two, and d has none. Only a and c have a `v`.
fn four() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {name: 'a', k: 1, r: 3, m: {k: 3}, v: 5}), \
         (b:P {name: 'b', k: 2, r: 1, m: {k: 1}}), \
         (c:P {name: 'c', k: 3, r: 2, m: {k: 2}, v: 1}), (d:P {name: 'd', k: 4, r: 4, m: {k: 4}}), \
         (a)-[:F]->(b), (b)-[:F]->(c), (b)-[:F]->(a), (c)-[:F]->(d), (c)-[:F]->(a)",
    )
    .unwrap();
    db
}

/// The names that `query` gives in one text, or the code of its error.
fn order_or_code(db: &GrafeoDB, language: &str, query: &str) -> String {
    match db.execute_language(query, language, None) {
        Ok(result) => (result.rows().iter())
            .filter_map(|row| row[0].as_str())
            .collect(),
        Err(error) => {
            let error = error.to_string();
            let at = error.find("GRAFEO-").expect("an error has a code");
            error[at..].chars().take("GRAFEO-V001".len()).collect()
        }
    }
}

/// `RETURN t, .. ORDER BY key` in every place a RETURN stands in, by `LANGUAGES`.
fn returns_in_every_place(items: &str, key: &str) -> Vec<(&'static str, String)> {
    let query = format!("MATCH (c:P), (o:P) WHERE o.k = 5 - c.k RETURN {items} ORDER BY {key}");
    let mut places = Vec::new();
    for language in LANGUAGES {
        places.push((language, query.clone()));
        places.push((language, format!("CALL {{ {query} }} RETURN t")));
    }
    places.push(("gql", format!("{query} NEXT RETURN t")));
    places
}

/// A returned name is the column in a sort key, as it is after a WITH: by each kind of value the
/// column can hold, each read of it, and in every place a RETURN stands in.
#[test]
fn a_key_of_a_return_reads_what_it_reads_after_a_with() {
    let db = four();
    let columns = [
        "c.k",
        "c.name",
        "c.k > 2",
        "[c.k]",
        "c.m",
        "{k: c.r}",
        "{j: c.r}",
        "c.v",
        "c.nope",
        "o",
        "coalesce(o, null)",
        "coalesce(c.v, o)",
    ];
    let keys = [
        "c",
        "c.k",
        "c.k + 0",
        "coalesce(c.k, 0)",
        "c.k IS NULL",
        "c['k']",
        "id(c)",
        "labels(c)",
        "keys(c)",
        "properties(c).k",
        "size(c)",
        "[x IN [1] | c.k][0]",
        "c.k, t DESC",
        "COUNT { MATCH (z:P) WHERE z.k > c }",
        "COUNT { MATCH (z:P) WHERE z.k > c.k }",
        "COUNT { MATCH (c)-[:F]->() }",
        "COUNT { MATCH (z:P)-[:F]->() WHERE z = c }",
        "COUNT { MATCH ()-[c]->(z) WHERE z.k < 3 }",
        "COUNT { MATCH (y:P) WHERE EXISTS { MATCH (c)-[:F]->(y) } }",
        "elementId(c)",
        "c:P",
        "CASE WHEN c.k > 2 THEN 0 ELSE 1 END",
        "size(keys(c)) + c.k",
        "c {.k}",
        "c {.*}",
        "c {.k, x: t}",
        "c {.*, x: t}",
        "[x IN [1] | c {.*, z: x}]",
    ];
    for (distinct, aggregate) in [("", ""), ("DISTINCT ", ""), ("", ", count(*) AS n")] {
        for column in columns {
            for key in keys {
                let items = format!("{distinct}c.name AS t, {column} AS c{aggregate}");
                let key = if key.contains("t DESC") {
                    key.to_string()
                } else {
                    format!("{key}, t")
                };
                let paged = format!("{key} LIMIT 2");
                let paged = returns_in_every_place(&items, &paged).into_iter();
                for (language, query) in returns_in_every_place(&items, &key)
                    .into_iter()
                    .chain(paged)
                {
                    // GQL has no map projection
                    if language == "gql" && key.contains("c {") {
                        continue;
                    }
                    let key = if query.contains("LIMIT") {
                        format!("{key} LIMIT 2")
                    } else {
                        key.clone()
                    };
                    let with = format!(
                        "MATCH (c:P), (o:P) WHERE o.k = 5 - c.k WITH {items} ORDER BY {key} RETURN t"
                    );
                    assert_eq!(
                        order_or_code(&db, language, &query),
                        order_or_code(&db, language, &with),
                        "{language} `{query}` and `{with}`"
                    );
                }
            }
        }
    }
}

/// What the key finds in the column: a property where the value has one, null in a null, a map or a
/// node without it, and an error in a text, a number, a truth value or a list.
#[test]
fn a_returned_name_is_the_column_in_a_sort_key() {
    let db = four();
    for distinct in ["", "DISTINCT "] {
        for (column, expected) in [
            ("c.r", "GRAFEO-V001"),
            ("c.name", "GRAFEO-V001"),
            ("c.k > 2", "GRAFEO-V001"),
            ("[c.k]", "GRAFEO-V001"),
            // a's v is a number, b's a null
            ("c.v", "GRAFEO-V001"),
            ("c.nope", "dcba"),
            ("{j: c.r}", "dcba"),
            ("c.m", "bcad"),
            ("{k: c.r}", "bcad"),
            ("o", "dcba"),
        ] {
            for key in ["c.k", "c.k + 0", "abs(c.k)"] {
                let items = format!("{distinct}c.name AS t, {column} AS c");
                for (language, query) in returns_in_every_place(&items, &format!("{key}, t DESC")) {
                    let found = order_or_code(&db, language, &query);
                    assert_eq!(found, expected, "{language} `{query}`");
                }
            }
        }
    }
}

/// A key that repeats an item is that item, also in the rows where the column of its name is null:
/// a LIMIT behind it takes the same rows as under another name.
#[test]
fn a_repeated_item_sorts_where_the_column_is_null() {
    for language in LANGUAGES {
        for (page, left) in [
            ("ORDER BY c.k LIMIT 1", "bcd"),
            ("ORDER BY c.k SKIP 1 LIMIT 1", "acd"),
            ("ORDER BY c.k SKIP 2 LIMIT 1", "abd"),
            ("ORDER BY c.k DESC LIMIT 1", "abc"),
            ("ORDER BY c.k + 0 DESC SKIP 1 LIMIT 1", "abd"),
        ] {
            for distinct in ["", "DISTINCT "] {
                for column in ["c.v", "c.nope", "c.name"] {
                    let items = format!("{distinct}c.name AS n, {column} AS c, c.k AS k");
                    for sorted in [
                        format!("MATCH (c:P) WITH {items} {page}"),
                        format!("CALL {{ MATCH (c:P) RETURN {items} {page} }}"),
                    ] {
                        let db = four();
                        let query = format!("{sorted} MATCH (x:P {{name: n}}) DETACH DELETE x");
                        db.execute_language(&query, language, None)
                            .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
                        let rest =
                            order_or_code(&db, "gql", "MATCH (n:P) RETURN n.name ORDER BY n.name");
                        assert_eq!(rest, left, "{language} `{query}`");
                    }
                }
            }
        }
        // The name that some rows miss is the item itself (#218)
        let db = four();
        db.execute("MATCH (p:P {k: 2}) REMOVE p.name").unwrap();
        let query = "MATCH (c:P) RETURN toString(c.k) AS t, c.name AS c ORDER BY c.name DESC, t";
        let names = "MATCH (c:P) RETURN toString(c.k) AS t, c.name AS n ORDER BY n DESC, t";
        assert_eq!(
            order_or_code(&db, language, query),
            order_or_code(&db, language, names),
            "{language}"
        );
    }
}

/// A key that repeats an item is that item without an alias too.
#[test]
fn a_repeated_item_needs_no_alias() {
    let db = four();
    for language in LANGUAGES {
        for items in [
            "c.name AS c, c.r",
            "DISTINCT c.name AS c, c.r",
            "c.name AS c, c.r, count(*) AS n",
        ] {
            for (key, expected) in [("c.r", "bcad"), ("c.r + 0", "bcad"), ("c.r DESC", "dacb")] {
                let query = format!("MATCH (c:P) RETURN {items} ORDER BY {key}");
                assert_eq!(
                    order_or_code(&db, language, &query),
                    expected,
                    "{language} `{query}`"
                );
                let query = query.replace("c.r", "abs(c.r)");
                assert_eq!(
                    order_or_code(&db, language, &query),
                    expected,
                    "{language} `{query}`"
                );
            }
        }
    }
}

/// In the body of a CALL and before a NEXT a key is the new column's also where an item without an
/// alias has its text, and where the clause is DISTINCT or aggregates: a LIMIT with a DELETE behind
/// it took another node. At the end of a statement such a key is the item.
#[test]
fn a_key_in_a_body_reads_the_column_beside_an_item_of_its_text() {
    let pairs = || {
        let db = GrafeoDB::new_in_memory();
        for (k, other) in [(2, 30), (3, 10), (1, 40), (4, 20)] {
            db.execute(&format!(
                "INSERT (:P {{k: {k}}})-[:F]->(:Q {{k: {other}, m: {{k: {other}}}, t: 'n{other}'}})"
            ))
            .unwrap();
        }
        db
    };
    let left = |db: &GrafeoDB| {
        let rows = db.execute("MATCH (n:Q) RETURN n.k ORDER BY n.k").unwrap();
        rows.rows()
            .iter()
            .map(|row| row[0].as_int64().unwrap())
            .collect::<Vec<_>>()
    };
    let start = "MATCH (p:P)-[:F]->(q:Q)";
    for (distinct, aggregate) in [("", ""), ("DISTINCT ", ""), ("", ", count(*) AS c")] {
        for item in ["p.k", "p.k AS x"] {
            for key in ["p.k", "p.k + 0"] {
                // Of the column the row (3, 10) is first, of the item (1, 40)
                for (column, rest) in [
                    ("q", [20, 30, 40]),
                    ("q.m", [20, 30, 40]),
                    // A text has no k of its own
                    ("q.t", [10, 20, 30]),
                ] {
                    let sorted = format!(
                        "{start} RETURN {distinct}{column} AS p, {item}, q AS o{aggregate} \
                         ORDER BY {key} LIMIT 1"
                    );
                    for (language, query) in [
                        ("gql", format!("CALL {{ {sorted} }} DETACH DELETE o")),
                        ("cypher", format!("CALL {{ {sorted} }} DETACH DELETE o")),
                        ("gql", format!("{sorted} NEXT DETACH DELETE o")),
                    ] {
                        let db = pairs();
                        if let Err(error) = db.execute_language(&query, language, None) {
                            panic!("{language} `{query}`: {error}");
                        }
                        assert_eq!(left(&db), rest, "{language} `{query}`");
                    }
                }
            }
        }
    }
    let db = pairs();
    for language in LANGUAGES {
        for (items, key) in [
            ("q AS p, p.k", "p.k"),
            ("q.m AS p, p.k", "p.k"),
            ("DISTINCT q AS p, p.k", "p.k"),
            ("DISTINCT q.m AS p, p.k", "p.k"),
            ("q.m AS p, p.k, count(*) AS c", "p.k"),
            ("q AS p, p.k, count(*) AS c", "p.k"),
            ("q AS p, p.k, count(*) AS c", "p.k + 0"),
        ] {
            let query = format!("{start} RETURN {items} ORDER BY {key} LIMIT 1");
            let rows = db.execute_language(&query, language, None).unwrap();
            assert_eq!(rows.rows()[0][1], Value::Int64(1), "{language} `{query}`");
        }
    }
}

/// Before a NEXT the groups are sorted before the RETURN names its columns, and only a key that reads
/// a column which hides a variable is sorted after it.
#[test]
fn groups_before_a_next_are_sorted_below_their_columns() {
    let db = four();
    for (items, key, below) in [
        ("p.name AS n", "n", true),
        ("p.name AS n", "c DESC", true),
        ("p.name AS p", "c", true),
        ("p.name AS p, p.k", "c + 1", true),
        ("q AS p, p.k", "c", true),
        ("q AS p, p.k", "p.k", false),
        ("q AS p, p.k", "c, p.k + 0", false),
    ] {
        let query = format!(
            "EXPLAIN MATCH (p:P)-[:F]->(q) RETURN {items}, count(*) AS c ORDER BY {key} LIMIT 10 \
             NEXT RETURN c"
        );
        let plan = db.execute(&query).unwrap();
        let plan = plan.rows()[0][0].as_str().unwrap();
        let (_, sorted) = plan.split_once("Sort (").expect(plan);
        assert_eq!(!sorted.contains("Return ("), below, "`{query}`:\n{plan}");
    }
}

/// After DISTINCT or an aggregate a key that reads like an item is the column's too, where the
/// column has something of its own: a LIMIT with a DELETE behind it took another node.
#[test]
fn a_repeated_item_after_distinct_or_an_aggregate_reads_the_column_first() {
    // The node o has the k of 5 - c.k: a's is d, and its r and its map are the c.r and c.m of o
    let start = "MATCH (c:P), (o:P) WHERE o.k = 5 - c.k";
    for language in LANGUAGES {
        for (items, key, left) in [
            // The column is o: the least k is a's
            ("o AS c, c.k AS x", "c.k", "bcd"),
            ("o AS c, c.k AS x", "c.k + 0", "bcd"),
            ("o AS c, c.k + 0 AS x", "c.k + 0", "bcd"),
            ("o AS c, abs(c.k) AS x", "abs(c.k) DESC", "abc"),
            (
                "o AS c, COUNT { MATCH (c)-[:F]->() } AS x",
                "COUNT { MATCH (c)-[:F]->() }",
                "abc",
            ),
            // A map has its own k: that of b is the least
            ("o AS q, o.m AS c, c.k AS x", "c.k", "acd"),
            // A value has none, so the key is the item: d has the greatest
            ("o AS q, c.name AS c, c.k AS x", "c.k DESC", "bcd"),
            ("o AS q, c.v AS c, c.k AS x", "c.k DESC", "bcd"),
            // The column is the variable itself
            ("c AS c, c.k AS x", "c.k", "bcd"),
        ] {
            for (distinct, aggregate) in [("", ""), ("DISTINCT ", ""), ("", ", count(*) AS n")] {
                let node = if items.contains(" AS q") { "q" } else { "c" };
                let sorted = format!("{distinct}{items}{aggregate} ORDER BY {key} LIMIT 1");
                for query in [
                    format!("{start} WITH {sorted} DETACH DELETE {node}"),
                    format!("CALL {{ {start} RETURN {sorted} }} DETACH DELETE {node}"),
                ] {
                    let db = four();
                    if let Err(error) = db.execute_language(&query, language, None) {
                        panic!("{language} `{query}`: {error}");
                    }
                    let rest =
                        order_or_code(&db, "gql", "MATCH (n:P) RETURN n.name ORDER BY n.name");
                    assert_eq!(rest, left, "{language} `{query}`");
                }
            }
        }
    }
}

/// Where the column is a node, a key that reads like an item is still the node's: null for no node.
#[test]
fn a_missing_node_has_no_value_of_a_repeated_item() {
    let db = four();
    let rows = "MATCH (c:P) OPTIONAL MATCH (c)-[:F]->(o:P {k: 1})";
    for language in LANGUAGES {
        for (clause, end) in [("RETURN", ""), ("WITH", " RETURN t")] {
            let query =
                format!("{rows} {clause} c.name AS t, o AS c, c.k AS k ORDER BY c.k, t DESC{end}");
            assert_eq!(
                order_or_code(&db, language, &query),
                "cbda",
                "{language} `{query}`"
            );
        }
    }
}

/// In the pattern of a subquery a returned name is the column too: an error over a value. A name
/// that no variable had is the pattern's own there, since it hides nothing.
#[test]
fn a_pattern_in_a_key_reads_the_column() {
    let db = four();
    for (language, query) in ["", "DISTINCT "].into_iter().flat_map(|distinct| {
        // A value, and an edge
        ["c.k AS c", "f AS c"].into_iter().flat_map(move |column| {
            returns_in_every_place(
                &format!("{distinct}c.name AS t, {column}"),
                "COUNT { MATCH (c)-[:F]->() }, t",
            )
        })
    }) {
        let query = query.replace("(o:P) WHERE", "(o:P)-[f:F]->() WHERE");
        let found = order_or_code(&db, language, &query);
        assert!(
            found.starts_with("GRAFEO-"),
            "{language} `{query}` gave {found}"
        );
    }
    for (language, query) in returns_in_every_place(
        "c.name AS t, c.k AS c, count(*) AS n",
        "COUNT { MATCH (c)-[:F]->() }, t",
    ) {
        let found = order_or_code(&db, language, &query);
        assert!(
            found.starts_with("GRAFEO-"),
            "{language} `{query}` gave {found}"
        );
    }
    for items in ["c.name AS t, 1 AS b", "c.name AS t, o AS z, 1 AS b"] {
        for (language, query) in returns_in_every_place(items, "COUNT { MATCH (c)-[:F]->(b) }, t") {
            let found = order_or_code(&db, language, &query);
            assert_eq!(found, "dabc", "{language} `{query}`");
        }
    }
}

/// A returned value is no node of a subquery's pattern: `z = c` would be false in every row, and
/// leave the rows unsorted without a word. With a value it compares as the column does.
#[test]
fn a_value_compared_with_a_node_in_a_key_is_an_error() {
    let db = four();
    for clause in ["RETURN", "RETURN DISTINCT", "WITH"] {
        let end = if clause == "WITH" { " RETURN t" } else { "" };
        for language in LANGUAGES {
            for (condition, expected) in [
                ("z = c", "GRAFEO-V001"),
                ("c = z", "GRAFEO-V001"),
                ("NOT z <> c", "GRAFEO-V001"),
                ("c IN [z]", "GRAFEO-V001"),
                ("z IN [c]", "GRAFEO-V001"),
                ("e = c", "GRAFEO-V001"),
                ("z.k > c", "cdba"),
                ("z.k = c", "dabc"),
                ("z.k IN [c, 9]", "dabc"),
            ] {
                let query = format!(
                    "MATCH (c:P) {clause} c.name AS t, c.k AS c \
                     ORDER BY COUNT {{ MATCH (z:P)-[e:F]->() WHERE {condition} }}, t{end}"
                );
                let found = order_or_code(&db, language, &query);
                assert_eq!(found, expected, "{language} `{query}`");
            }
            // Over a node it compares nodes: o is d, c, b, a
            let query = format!(
                "MATCH (c:P), (o:P) WHERE o.k = 5 - c.k {clause} c.name AS t, o AS c \
                 ORDER BY COUNT {{ MATCH (z:P)-[:F]->() WHERE z = c }}, t{end}"
            );
            assert_eq!(
                order_or_code(&db, language, &query),
                "adbc",
                "{language} `{query}`"
            );
        }
    }
}

/// A name that a subquery of a key reads as a value is the column, in each subquery by itself.
#[test]
fn a_subquery_of_a_key_reads_a_returned_value() {
    let db = four();
    for (column, key, expected) in [
        ("c.k", "COUNT { MATCH (z:P) WHERE z.k > c }", "dcba"),
        ("c.k", "COUNT { MATCH (z:P) WHERE z.k > c + 1 }", "cdba"),
        ("c.k", "EXISTS { MATCH (z:P) WHERE z.k = c + 2 }", "cdab"),
        ("c.k", "VALUE { MATCH (z:P {k: 1}) RETURN 0 - c }", "dcba"),
        (
            "c.k",
            "COUNT { MATCH (z:P {k: c}) WHERE z.v = 1 } DESC",
            "cabd",
        ),
        (
            "c.k",
            "COUNT { MATCH (z:P) WHERE z.k > c } * 10 - c",
            "dcba",
        ),
        ("c.v", "COUNT { MATCH (z:P) WHERE c IS NULL }", "acbd"),
        (
            "c.k",
            "COUNT { MATCH (z:P) WHERE z.k > c AND z.k > r }",
            "dacb",
        ),
        ("c.name", "COUNT { MATCH (z:P) WHERE z.name > c }", "dcba"),
    ] {
        for distinct in ["", "DISTINCT "] {
            let items = format!("{distinct}c.name AS t, c.r AS r, {column} AS c");
            for (language, query) in returns_in_every_place(&items, &format!("{key}, t")) {
                // Cypher has no VALUE
                if language == "cypher" && key.contains("VALUE") {
                    continue;
                }
                let found = order_or_code(&db, language, &query);
                assert_eq!(found, expected, "{language} `{query}`");
            }
        }
    }
}

/// No row leaves for a DELETE by an order that a key did not give.
#[test]
fn a_delete_behind_a_key_that_fails_takes_nothing() {
    for key in [
        "c.k",
        "c.k + 0",
        "COUNT { MATCH (c)-[:F]->() }",
        "COUNT { MATCH (z:P)-[:F]->() WHERE z = c }",
    ] {
        for distinct in ["", "DISTINCT "] {
            let sorted = format!(
                "MATCH (c:P) RETURN {distinct}c.r AS t, c.name AS c ORDER BY {key} LIMIT 1"
            );
            for (language, sorted) in [
                ("gql", format!("CALL {{ {sorted} }}")),
                ("cypher", format!("CALL {{ {sorted} }}")),
                ("gql", format!("{sorted} NEXT")),
            ] {
                let db = four();
                let query = format!("{sorted} MATCH (x:P {{r: t}}) DETACH DELETE x");
                let failed = db.execute_language(&query, language, None);
                assert!(failed.is_err(), "{language} `{query}`");
                assert_eq!(db.node_count().unwrap(), 4, "{language} `{query}`");
            }
        }
    }
}

/// The columns of a `GRAPH_TABLE` hide its variables in the same way.
#[cfg(feature = "sql-pgq")]
#[test]
fn a_key_over_a_graph_table_reads_its_columns() {
    let db = four();
    let sorted = |columns: &str, key: &str| {
        let query = format!(
            "SELECT * FROM GRAPH_TABLE (MATCH (c:P) COLUMNS (c.name AS t, {columns})) ORDER BY {key}"
        );
        order_or_code(&db, "sql-pgq", &query)
    };
    for (columns, key, expected) in [
        ("c.name AS c", "c.k", "GRAFEO-V001"),
        ("c.r AS c", "c.k + 0", "GRAFEO-V001"),
        ("c.r AS c", "c.k LIMIT 1", "GRAFEO-V001"),
        ("c.nope AS c", "c.k, t DESC", "dcba"),
        ("c.m AS c", "c.k", "bcad"),
        ("c.m AS c", "c.k LIMIT 2", "bc"),
        // The key is the column, or the item that it repeats
        ("c.r AS c", "c", "bcad"),
        ("c.r AS c", "c.r DESC", "dacb"),
        ("c.k AS k, c.name AS c", "c.k DESC", "dcba"),
        // The column hides nothing
        ("c.r AS q", "c.k DESC", "dcba"),
        ("c.k AS k", "c.k DESC", "dcba"),
    ] {
        assert_eq!(sorted(columns, key), expected, "{columns} by {key}");
    }
    // The name of the table is no variable, with a WHERE too
    for (rest, expected) in [
        ("AS c ORDER BY c.k", "dcba"),
        ("AS c ORDER BY k", "dcba"),
        ("AS c WHERE c.k < -1 ORDER BY c.k", "dcb"),
        ("AS g ORDER BY g.k", "dcba"),
        ("AS g ORDER BY g.c DESC", "dacb"),
        ("AS g ORDER BY c.k + 0", "GRAFEO-V001"),
    ] {
        for list in ["*", "t"] {
            let query = format!(
                "SELECT {list} FROM GRAPH_TABLE (MATCH (c:P) \
                 COLUMNS (c.name AS t, c.r AS c, -c.k AS k)) {rest}"
            );
            let found = order_or_code(&db, "sql-pgq", &query);
            assert_eq!(found, expected, "`{query}`");
        }
    }
    // A node in a column goes on as one, and the list of the SELECT reads the columns
    let query = "SELECT DISTINCT t, k + 1 AS more FROM GRAPH_TABLE (MATCH (c:P), (o:P) \
                 WHERE o.k = 5 - c.k COLUMNS (c.name AS t, o AS c, c.k AS k)) ORDER BY c.k";
    assert_eq!(order_or_code(&db, "sql-pgq", query), "dcba", "`{query}`");
}

/// A GraphQL alias hides nothing: a key of `orderBy` is a property of the root field's node.
#[cfg(feature = "graphql")]
#[test]
fn an_alias_like_a_made_up_name_hides_no_node() {
    let db = four();
    for alias in ["_v0", "_v1", "t"] {
        let query = format!("{{ p(orderBy: {{k: DESC}}) {{ {alias}: name }} }}");
        assert_eq!(order_or_code(&db, "graphql", &query), "dcba", "`{query}`");
    }
}

/// A node or an edge that an earlier clause deleted, under a name that hides a variable, has nothing
/// to read and is no mistake: each such key is null, and the next one sorts.
#[test]
fn a_deleted_node_or_edge_sorts_as_null() {
    let hop = "MATCH (a:P)-[e:T]->(c:P) WITH a, e, c, c.name AS n";
    let both = [
        "c.k",
        "c['k']",
        "c.k + 0",
        "coalesce(c.k, 0)",
        "keys(c)",
        "size(keys(c))",
        "properties(c)",
        "c {.k}",
        "c {.*}",
    ];
    let of_a_node = ["labels(c)", "size(labels(c))"];
    let of_an_edge = ["type(c)", "startNode(c)", "id(endNode(c))"];
    for (delete, column, own) in [
        ("DETACH DELETE a", "a", &of_a_node[..]),
        ("DETACH DELETE a", "[a][0]", &of_a_node[..]),
        ("DELETE e", "e", &of_an_edge[..]),
        ("DELETE e", "[e][0]", &of_an_edge[..]),
    ] {
        for key in both.iter().chain(own) {
            // GQL has no map projection
            let languages = if key.contains('{') {
                &LANGUAGES[1..]
            } else {
                &LANGUAGES[..]
            };
            for language in languages {
                for (limit, expected) in [("", "abcd"), (" LIMIT 2", "ab")] {
                    let items = format!("n, {column} AS c ORDER BY {key}, n{limit}");
                    for rest in [format!("WITH {items} RETURN n"), format!("RETURN {items}")] {
                        let query = format!("{hop} {delete} {rest}");
                        let found = order(&hidden_people(), language, &query);
                        assert_eq!(found, expected, "{language} `{query}`");
                    }
                }
            }
        }
    }
}

/// Deleted and other values in one column: the key is null for the deleted node, and a number or a
/// text beside it is still an error, as is the label of an edge that is there.
#[test]
fn a_value_beside_a_deleted_node_is_still_an_error() {
    let hop = "MATCH (p:P) WITH p, p.name AS n DETACH DELETE p";
    for language in LANGUAGES {
        for key in ["p.k", "keys(p)", "labels(p)", "properties(p)"] {
            let column = "CASE n WHEN 'Gus' THEN 1 ELSE p END";
            let items = format!("{column} AS p, n ORDER BY {key}, n");
            for rest in [format!("WITH {items} RETURN n"), format!("RETURN {items}")] {
                let query = format!("{hop} {rest}");
                let result = people().execute_language(&query, language, None);
                let error = result.map(|result| result.rows().to_vec()).unwrap_err();
                let error = error.to_string();
                assert!(
                    error.contains("reads the column p"),
                    "{language} `{query}`: {error}"
                );
            }
        }
        fails(
            language,
            "MATCH (p:P)-[e:R]->() WITH e AS p ORDER BY labels(p) RETURN 1 AS x",
            "",
        );
        fails(
            language,
            "MATCH (p:P) WITH p AS q, 1 AS p WITH q AS p, p AS r ORDER BY type(p) RETURN r",
            "",
        );
    }
}

/// After a WITH a node or an edge without the property sorts as null, also one that a clause before
/// deleted (an error only while 0.6.5 was made) and the null of an OPTIONAL MATCH.
#[test]
fn a_key_of_a_node_or_an_edge_after_a_with_is_never_an_error() {
    let hop = "MATCH (a:P)-[e:T]->(c:P) WITH a, e, c, c.name AS n";
    for language in LANGUAGES {
        for (rest, expected) in [
            ("WITH a AS c, n ORDER BY c.k", "cbad"),
            ("WITH a AS c, n ORDER BY c.k + 0 DESC LIMIT 2", "da"),
            ("WITH DISTINCT a AS c, n ORDER BY c.k", "cbad"),
            ("WITH a AS c, n ORDER BY c.gone, c.k", "cbad"),
            ("WITH a AS c, n ORDER BY c['k']", "cbad"),
            ("WITH e AS c, n ORDER BY c.gone, n", "abcd"),
            (
                "OPTIONAL MATCH (a)-[:T]->(z:P {k: 4}) WITH z AS c, n ORDER BY c.k, n",
                "bacd",
            ),
            (
                "OPTIONAL MATCH (a)-[z:T]->(:P {k: 4}) WITH z AS c, n ORDER BY c.k, n",
                "abcd",
            ),
            ("DETACH DELETE a WITH a AS c, n ORDER BY c.k, n", "abcd"),
            (
                "DETACH DELETE a WITH a AS c, n ORDER BY c.k + 0, n LIMIT 2",
                "ab",
            ),
            ("DELETE e WITH e AS c, n ORDER BY c.k, n", "abcd"),
        ] {
            let query = format!("{hop} {rest} RETURN n");
            assert_eq!(
                order(&hidden_people(), language, &query),
                expected,
                "{language} `{query}`"
            );
        }
    }
}

/// The check for a value with nothing to read stays wherever the column is not certain to be a node
/// or an edge, by whatever way the value came there.
#[test]
fn a_value_from_anywhere_is_still_checked_after_a_with() {
    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("values.csv");
    std::fs::write(&file, "q\n1\n2\n").unwrap();
    let file = file.display().to_string().replace('\\', "/");
    let loaded = format!("LOAD CSV WITH HEADERS FROM '{file}' AS row WITH row.q AS p");
    let line = format!("LOAD CSV FROM '{file}' AS row WITH row AS p");
    for (start, both) in [
        (&*loaded, true),
        (&*line, true),
        ("WITH p, count(*) AS c WITH c AS p", true),
        (
            "CALL (p) { RETURN p.name AS q UNION RETURN p AS q } WITH q AS p",
            true,
        ),
        (
            "CALL (p) { RETURN 1 AS q UNION ALL RETURN p AS q } WITH q AS p",
            true,
        ),
        ("RETURN p.k AS q NEXT MATCH (p:P) WITH q AS p", false),
        ("WITH [p] AS p", true),
        ("WITH coalesce(p.k, p) AS p", true),
        ("WITH CASE WHEN p.k > 28 THEN p.k ELSE p END AS p", true),
        ("WITH [p, 1][1] AS p", true),
        ("WITH {x: p, y: 1}.y AS p", true),
        ("WITH p.k AS q, p WITH q AS p", true),
        ("WITH p, min(p.k) AS q WITH q AS p", true),
        ("WITH p, collect(p.k) AS q WITH q AS p", true),
        ("UNWIND [1] AS p", true),
        ("UNWIND [1] AS q WITH q AS p", true),
        ("UNWIND [p, 1] AS q WITH q AS p", true),
        ("UNWIND [[p, 1]] AS q WITH q[1] AS p", true),
        ("CALL (p) { RETURN p.k AS q } WITH q AS p", true),
        (
            "CALL (p) { RETURN p.k AS q UNION RETURN p.name AS q } WITH q AS p",
            true,
        ),
        (
            "CALL (p) { RETURN p AS q UNION RETURN p.name AS q } WITH q AS p",
            true,
        ),
        ("CALL db.labels() YIELD label WITH label AS p", true),
        ("OPTIONAL MATCH (z:Z) WITH coalesce(z, 1) AS p", true),
        (
            "WITH VALUE { MATCH (x:P) RETURN count(x) AS c } AS p",
            false,
        ),
        ("FOR q IN [1, 2] WITH q AS p", false),
        ("LET q = p.k WITH q AS p", false),
    ] {
        for language in if both {
            &LANGUAGES[..]
        } else {
            &LANGUAGES[..1]
        } {
            for key in ["p.k", "p.k + 0"] {
                let query = format!("MATCH (p:P) {start} ORDER BY {key} RETURN 1 AS one");
                fails(language, &query, "");
            }
        }
    }
    // A parameter, and the edges of a star in Cypher
    for language in LANGUAGES {
        for start in ["WITH $x AS p", "UNWIND [$x] AS q WITH q AS p"] {
            let query = format!("MATCH (p:P) {start} ORDER BY p.k RETURN 1 AS one");
            let given = std::collections::HashMap::from([("x".to_string(), Value::Int64(7))]);
            let result = people().execute_language(&query, language, Some(given));
            let error = result
                .map(|result| result.rows().to_vec())
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("reads the column p"),
                "{language} `{query}`: {error}"
            );
        }
    }
    let star = "MATCH (p:P)-[e:R*1..1]->() WITH e AS p ORDER BY p.k RETURN 1 AS one";
    fails("cypher", star, "");
    // A path and the edges of a quantified pattern are refused before a row comes
    for (query, why) in [
        (
            "MATCH q = (p:P)-[:R]->() WITH q AS p ORDER BY p.k RETURN 1 AS one",
            "is a path",
        ),
        (
            "MATCH (p:P)-[e:R]->{1,2}() WITH e AS p ORDER BY p.k RETURN 1 AS one",
            "is a list here",
        ),
    ] {
        let error = people().execute_language(query, "gql", None);
        let error = error
            .map(|result| result.rows().to_vec())
            .unwrap_err()
            .to_string();
        assert!(error.contains(why), "`{query}`: {error}");
    }
}
