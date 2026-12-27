//! A sort key `p.k` where a new column `p` hides the variable `p` (`WITH p.name AS p ORDER BY
//! p.k`): the key reads the column, by the value in each row. Until 0.6.4 a text, a number or a
//! list there left the rows unsorted without a word, and a `LIMIT` with a `DELETE` behind it took
//! any row. Now the query fails, and the plain key of a `RETURN` falls back on the variable.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main sort_by_column::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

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
            // Only the plain key of a RETURN has the variable to fall back on
            if !["p.k", "p.k DESC", "n, p.k"].contains(&key) {
                let query = format!("MATCH (p:P) RETURN p.name AS n, 1 AS p ORDER BY {key}");
                fails(language, &query, ANOTHER_NAME);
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
            // The item has no name that the key can read
            "MATCH (p:P) RETURN DISTINCT p.k, p.name AS p ORDER BY p.k + 0",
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
            "RETURN p.name AS p, `p.k` AS z ORDER BY p.k + 0",
            "RETURN DISTINCT p.name AS p, `p.k` AS z ORDER BY p.k + 0",
            "RETURN p.name AS p, `p.k` AS z, count(*) AS c ORDER BY p.k",
        ] {
            fails(language, &format!("{quoted} {clause}"), "a value in it");
        }
        for item in ["`p.k` AS z", "`p.k`"] {
            for distinct in ["", "DISTINCT "] {
                let body = format!("RETURN {distinct}p.name AS p, {item} ORDER BY p.k");
                let query = format!("CALL {{ {quoted} {body} }} RETURN p");
                fails(language, &query, "a value in it");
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

/// The plain key of a RETURN: the column's, and the variable's where that ties.
#[test]
fn the_plain_key_of_a_return_reads_the_column_and_then_the_variable() {
    let one = "MATCH (p:P) RETURN p.name AS n,";
    let two = "MATCH (p:P), (q:P) WHERE q.name = p.o RETURN p.name AS n,";
    for (language, start, items, expected) in [
        ("both", one, "p.m AS p ORDER BY p.k", BY_COLUMN),
        ("both", one, "1 AS p ORDER BY p.k", BY_KEY),
        ("both", one, "{x: 1} AS p ORDER BY p.k", BY_KEY),
        ("both", one, "null AS p ORDER BY p.k", BY_KEY),
        // Alix has a map; the others have none and sort by the variable, after it
        (
            "both",
            one,
            "CASE WHEN p.k > 40 THEN p.m END AS p ORDER BY p.k",
            ["Alix", "Mia", "Gus"],
        ),
        (
            "both",
            one,
            "CASE WHEN p.k > 28 THEN p.name END AS p ORDER BY p.k",
            BY_KEY,
        ),
        // Certain to be a map with the key, or null: the column alone, so the next key sorts the rest
        (
            "both",
            one,
            "CASE WHEN p.k > 40 THEN {k: 0} END AS p ORDER BY p.k, n",
            BY_COLUMN,
        ),
        (
            "both",
            "MATCH (p:P) WITH p, CASE WHEN p.k > 40 THEN {k: 0, who: p} END AS x \
             RETURN p.name AS n,",
            "x AS p ORDER BY p.k, n",
            BY_COLUMN,
        ),
        // A branch without the key: the variable sorts its rows
        (
            "both",
            one,
            "CASE WHEN p.k > 40 THEN {k: 0} ELSE [1] END AS p ORDER BY p.k",
            ["Alix", "Mia", "Gus"],
        ),
        (
            "both",
            one,
            "CASE WHEN p.k > 40 THEN {k: 0} ELSE 1 END AS p ORDER BY p.k",
            ["Alix", "Mia", "Gus"],
        ),
        // Each branch has the key, or is null
        (
            "both",
            two,
            "CASE WHEN p.k > 40 THEN {k: 0} ELSE q END AS p ORDER BY p.k, n",
            BY_COLUMN,
        ),
        (
            "both",
            one,
            "CASE WHEN p.k > 40 THEN {k: 0} ELSE null END AS p ORDER BY p.k, n",
            BY_COLUMN,
        ),
        (
            "both",
            one,
            "CASE WHEN p.k > 40 THEN CASE WHEN true THEN {k: 0} END END AS p ORDER BY p.k, n",
            BY_COLUMN,
        ),
        (
            "both",
            one,
            "CASE WHEN p.k > 100 THEN {k: 0} END AS p ORDER BY p.k, n",
            BY_COLUMN,
        ),
        (
            "both",
            one,
            "coalesce({k: 0 - p.k}, null) AS p ORDER BY p.k",
            BY_COLUMN,
        ),
        (
            "both",
            one,
            "coalesce(null, {k: 0 - p.k}) AS p ORDER BY p.k",
            BY_COLUMN,
        ),
        (
            "both",
            "MATCH (p:P) OPTIONAL MATCH (q:P {name: p.o, k: 41}) RETURN p.name AS n,",
            "q AS p ORDER BY p.k, n",
            ["Mia", "Alix", "Gus"],
        ),
        (
            "both",
            one,
            "coalesce({x: 1}, {k: -p.k}) AS p ORDER BY p.k",
            BY_KEY,
        ),
        // The kind of the column does not name the `k` that a projection takes over
        (
            "cypher",
            two,
            "[q {.k, me: q}][0] AS p ORDER BY p.k",
            BY_COLUMN,
        ),
        (
            "cypher",
            two,
            "[q {.*, me: q}][0] AS p ORDER BY p.k",
            BY_COLUMN,
        ),
        (
            "cypher",
            "MATCH (p:P), (q:P) WHERE q.name = p.o WITH p, q {.k, me: q} AS x RETURN p.name AS n,",
            "x AS p ORDER BY p.k",
            BY_COLUMN,
        ),
    ] {
        for each in LANGUAGES {
            if language != "both" && language != each {
                continue;
            }
            sorts(each, &format!("{start} {items}"), &expected);
            sorts(each, &format!("{start} {items} LIMIT 1"), &expected[..1]);
        }
    }
    let query = "MATCH (p:P) RETURN p.name AS p ORDER BY p.k LIMIT 1 \
                 NEXT MATCH (x:P {name: p}) DETACH DELETE x";
    let db = people();
    db.execute(query).unwrap();
    let left = first_column(&db, "gql", "MATCH (x:P) RETURN x.name AS n ORDER BY n");
    assert_eq!(left, ["Alix", "Gus"].map(Value::from));
}

/// The keys of a RETURN that sorted before still do, with a LIMIT too: they read the column itself,
/// or a variable that no new column hides. A computed key that found nothing to read is the error.
#[test]
fn a_return_keeps_the_keys_that_sorted() {
    for language in LANGUAGES {
        for (clause, expected) in [
            ("p.name AS p ORDER BY toLower(p)", BY_COLUMN),
            ("p.name AS p ORDER BY p.k", BY_KEY),
            ("p.name AS n, p AS p ORDER BY -p.k", BY_COLUMN),
            ("p.name AS n, p.k AS p ORDER BY -p", BY_COLUMN),
            // The key has the item in it, which it did not find before
            ("p.name AS p ORDER BY toLower(p.name)", BY_COLUMN),
        ] {
            let query = format!("MATCH (p:P) RETURN {clause}");
            sorts(language, &query, &expected);
            sorts(language, &format!("{query} LIMIT 2"), &expected[..2]);
        }
        for key in ["-p.k", "p.k + 1", "coalesce(p.k, 0)"] {
            for limit in ["", " LIMIT 1"] {
                let query = format!("MATCH (p:P) RETURN p.name AS p ORDER BY {key}{limit}");
                fails(language, &query, ANOTHER_NAME);
            }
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
            // The plain key falls back on the friend where the column has no `age`
            ("q.name", "p.age", ["a", "g", "m"]),
            ("q.name", "p.age DESC", ["m", "g", "a"]),
            ("{x: 1}", "p.age", ["a", "g", "m"]),
            ("null", "p.age", ["a", "g", "m"]),
            // The column has an `age`
            ("q", "p.age", ["g", "m", "a"]),
            ("q", "-p.age", ["a", "m", "g"]),
            ("q.m", "p.age DESC", ["m", "g", "a"]),
            ("q.m", "-p.age", ["m", "g", "a"]),
            // A column of null has none, and is no error
            ("null", "-p.age, t", ["a", "g", "m"]),
            // The column itself
            ("q.age", "p", ["g", "m", "a"]),
            ("q.name", "toLower(p) DESC", ["m", "g", "a"]),
        ] {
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
        // A computed key has nothing to read in a text or a number, with a LIMIT as without
        for value in ["q.name", "q.age"] {
            for limit in ["", " LIMIT 1", " LIMIT 9"] {
                let query = format!("{start} {value} AS p, q.text AS t ORDER BY -p.age{limit}");
                let error = db.execute_language(&query, language, None).unwrap_err();
                let error = error.to_string();
                assert!(
                    error.contains("reads the column p"),
                    "{language} `{query}`: {error}"
                );
            }
        }
    }
}

/// The body of a `CALL` passes its rows on as a WITH does, so its plain key reads the column.
#[test]
fn a_call_body_reads_the_column() {
    for language in LANGUAGES {
        for body in [
            "MATCH (p:P) RETURN p.name AS p ORDER BY p.k LIMIT 1",
            "MATCH (p:P) RETURN p.name AS p ORDER BY p.k + 0 LIMIT 1",
        ] {
            let query = format!("CALL {{ {body} }} MATCH (x:P {{name: p}}) DETACH DELETE x");
            fails(language, &query, ANOTHER_NAME);
        }
        // The key is the item
        let db = people();
        let body = "MATCH (p:P) RETURN p.name AS p ORDER BY p.name LIMIT 1";
        let query = format!("CALL {{ {body} }} MATCH (x:P {{name: p}}) DETACH DELETE x");
        db.execute_language(&query, language, None).unwrap();
        let left = first_column(&db, "gql", "MATCH (x:P) RETURN x.name AS n ORDER BY n");
        assert_eq!(left, ["Gus", "Mia"].map(Value::from), "{language}");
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

/// An ORDER BY before NEXT sorts as at the end of a statement, whatever its key reads, and a
/// DELETE after it takes the row that the LIMIT keeps.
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

/// The columns before a NEXT, by hand: a text falls back on the variable for the plain key only.
#[test]
fn a_column_before_next_hides_the_variable() {
    let start = "MATCH (p:P) RETURN p.name AS n,";
    for (items, expected) in [
        ("p.name AS p ORDER BY p.k", BY_KEY),
        ("p.m AS p ORDER BY p.k", BY_COLUMN),
        ("p.m AS p ORDER BY p.k + 0", BY_COLUMN),
        ("p.m AS q ORDER BY p.k + 0", BY_KEY),
    ] {
        sorts("gql", &format!("{start} {items} NEXT RETURN n"), &expected);
    }
    for tail in ["RETURN n", "MATCH (x:P {name: n}) DETACH DELETE x"] {
        let query = format!("{start} p.name AS p ORDER BY p.k + 0 LIMIT 1 NEXT {tail}");
        fails("gql", &query, ANOTHER_NAME);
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
