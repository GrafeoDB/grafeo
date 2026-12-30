//! What an ORDER BY reads after a WITH or an aggregating RETURN, in GQL as
//! in Cypher (openCypher 9, ORDER BY). After a WITH that neither aggregates
//! nor is DISTINCT it reads the WITH's input as well (`WITH a.name AS name
//! ORDER BY a.age`; GQL failed with "Undefined variable"). After an
//! aggregating RETURN or WITH a key that repeats a returned expression reads
//! its column (GQL refused `ORDER BY max(a.age)` and failed on `ORDER BY
//! a.name` with an internal error), and a key that reads a variable the
//! clause drops is "Undefined variable" (an internal error in GQL). With
//! DISTINCT, ORDER BY reads only what the clause returns (it returned
//! duplicates). A name that is a returned column's alias reads that column,
//! also where another item reads a variable of the same name. After a RETURN
//! that neither aggregates nor is DISTINCT it reads the variables of its input
//! too, also one the RETURN gives another name (#857: `RETURN x AS y ORDER BY
//! -x` left the rows unsorted). A subquery in a key reads the same names, with
//! a LIMIT too (#868: the sort had dropped the variable the subquery reads).
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main order_by_scope::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::collections::HashMap;
use std::sync::Arc;

use grafeo_common::types::Value;
use grafeo_common::utils::error::{Error, QueryErrorKind};
use grafeo_engine::GrafeoDB;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// Alix 30, Gus 25, Mia 41 and a second Gus, 19.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:P {name: 'Alix', age: 30}), (:P {name: 'Gus', age: 25}), \
         (:P {name: 'Mia', age: 41}), (:P {name: 'Gus', age: 19})",
    )
    .unwrap();
    db
}

fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<Value>> {
    db.execute_language(query, language, None)
        .unwrap_or_else(|e| panic!("{language} `{query}`: {e}"))
        .rows()
        .to_vec()
}

fn names(values: &[&str]) -> Vec<Vec<Value>> {
    values.iter().map(|name| vec![Value::from(*name)]).collect()
}

/// Asserts an invalid reference (GQLSTATUS 42002) whose message holds
/// `says`: the variable the ORDER BY reads is out of its scope.
fn refused(db: &GrafeoDB, language: &str, query: &str, says: &str) {
    refused_as(db, language, query, says, QueryErrorKind::InvalidReference);
}

/// Asserts a query error of `kind` whose message holds `says`.
fn refused_as(db: &GrafeoDB, language: &str, query: &str, says: &str, kind: QueryErrorKind) {
    match db.execute_language(query, language, None) {
        Err(Error::Query(error)) => {
            assert_eq!(error.kind, kind, "{language} `{query}`");
            assert!(
                error.message.contains(says),
                "{language} `{query}`: {}",
                error.message
            );
        }
        other => panic!("{language} `{query}`: expected a semantic error, got {other:?}"),
    }
}

/// An alias that a variable of the input has too is the column in ORDER BY,
/// whichever item reads the variable: after DISTINCT and after an aggregate
/// it sorted by that other item, and a LIMIT kept the wrong row.
#[test]
fn an_order_by_reads_the_column_of_an_alias_a_variable_has_too() {
    let db = GrafeoDB::new_in_memory();
    let row = |m: i64| vec![Value::Int64(-m), Value::Int64(m)];
    let ascending = vec![row(3), row(2), row(1)];
    let descending = vec![row(1), row(2), row(3)];
    for projection in [
        "-m AS m, m AS o",
        "DISTINCT -m AS m, m AS o",
        "DISTINCT m AS o, -m AS m",
        "-m AS m, m AS o, count(*) AS c",
        "m AS o, count(*) AS c, -m AS m",
        "DISTINCT -m AS m, m AS o, count(*) AS c",
    ] {
        for (key, expected) in [
            ("m", &ascending),
            ("m DESC", &descending),
            ("m + 0", &ascending),
            ("o", &descending),
        ] {
            for language in LANGUAGES {
                for limit in ["", " LIMIT 1"] {
                    let expected = &expected[..if limit.is_empty() { 3 } else { 1 }];
                    let input = "UNWIND [2, 1, 3] AS m";
                    let with =
                        format!("{input} WITH {projection} ORDER BY {key}{limit} RETURN m, o");
                    assert_eq!(rows(&db, language, &with), expected, "{language} `{with}`");
                    let query = format!("{input} RETURN {projection} ORDER BY {key}{limit}");
                    let result = db.execute_language(&query, language, None).unwrap();
                    let column = |name: &str| {
                        result
                            .columns
                            .iter()
                            .position(|column| column == name)
                            .unwrap()
                    };
                    let (m, o) = (column("m"), column("o"));
                    let returned: Vec<Vec<Value>> = result
                        .rows()
                        .iter()
                        .map(|row| vec![row[m].clone(), row[o].clone()])
                        .collect();
                    assert_eq!(returned, expected, "{language} `{query}`");
                }
            }
        }
    }
}

/// `RETURN x AS y` leaves `x` readable: an ORDER BY reads it alone (it was an
/// internal error), in an expression (the rows stayed unsorted, and a LIMIT
/// kept the wrong ones), and beside a column or a variable the RETURN drops.
/// Reported by Meehai in #857.
#[test]
fn an_order_by_reads_a_variable_the_return_renames() {
    let db = GrafeoDB::new_in_memory();
    let numbers = |values: [i64; 3]| values.map(|value| vec![Value::Int64(value)]);
    let ascending = numbers([1, 2, 3]);
    let descending = numbers([3, 2, 1]);
    for language in LANGUAGES {
        for (key, expected) in [
            ("x", &ascending),
            ("x DESC", &descending),
            ("-x", &descending),
            ("abs(x - 4)", &descending),
            ("CASE WHEN x > 0 THEN -x END", &descending),
            ("[x][0]", &ascending),
            ("y", &ascending),
            ("-y", &descending),
            ("x + y", &ascending),
            ("-(x + y)", &descending),
            ("x + z", &descending),
            ("y + z", &descending),
            ("z", &descending),
        ] {
            for limit in ["", " LIMIT 1", " LIMIT 2"] {
                let kept = limit
                    .trim()
                    .strip_prefix("LIMIT ")
                    .map_or(3, |n| n.parse().unwrap());
                let query = format!(
                    "UNWIND [1, 3, 2] AS x WITH x, -10 * x AS z RETURN x AS y ORDER BY {key}{limit}"
                );
                assert_eq!(
                    rows(&db, language, &query),
                    expected[..kept],
                    "{language} `{query}`"
                );
            }
        }
    }
}

/// The same for a node, an edge and a path, whose properties, labels, type
/// and length a key reads through the name the RETURN replaces.
#[test]
fn an_order_by_reads_an_element_the_return_renames() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {name: 'Gus'}), (b:P:Lead {name: 'alix'}), (c:P {name: 'Vincent'}), \
         (a)-[:KNOWS {since: 2}]->(b), (b)-[:LIKES {since: 3}]->(c), (c)-[:SEES {since: 1}]->(a)",
    )
    .unwrap();
    let ordered = |language: &str, query: &str, property: &str| -> Vec<Value> {
        let key = grafeo_common::types::PropertyKey::new(property);
        rows(&db, language, query)
            .into_iter()
            .map(|row| match &row[0] {
                Value::Map(record) => record[&key].clone(),
                other => panic!("{language} `{query}`: {other:?} is no node or edge"),
            })
            .collect()
    };
    let by_name = ["alix", "Gus", "Vincent"].map(Value::from);
    for language in LANGUAGES {
        for key in [
            "toLower(p.name)",
            "toLower(p.name) + ''",
            "toLower(person.name)",
            "toLower(p.name) + toLower(person.name)",
        ] {
            let query = format!("MATCH (p:P) RETURN p AS person ORDER BY {key}");
            assert_eq!(
                ordered(language, &query, "name"),
                by_name,
                "{language} `{query}`"
            );
        }
        let query = "MATCH (p:P) RETURN p AS person ORDER BY size(labels(p)) DESC LIMIT 1";
        assert_eq!(
            ordered(language, query, "name"),
            [Value::from("alix")],
            "{language} `{query}`"
        );
        for (key, expected) in [
            ("type(r)", [2, 3, 1]),
            ("-r.since", [3, 2, 1]),
            ("r.since + e.since", [1, 2, 3]),
        ] {
            let query = format!("MATCH ()-[r]->() RETURN r AS e ORDER BY {key}");
            assert_eq!(
                ordered(language, &query, "since"),
                expected.map(Value::Int64),
                "{language} `{query}`"
            );
        }
        let query = "MATCH p = (a:P {name: 'Gus'})-[*1..3]->(b) RETURN p AS way, length(p) AS hops \
                     ORDER BY -length(p)";
        let query = if language == "gql" {
            "MATCH p = (a:P {name: 'Gus'})-[]->{1,3}(b) RETURN p AS way, length(p) AS hops \
             ORDER BY -length(p)"
        } else {
            query
        };
        let hops: Vec<Value> = rows(&db, language, query)
            .into_iter()
            .map(|row| row[1].clone())
            .collect();
        assert_eq!(hops, [3, 2, 1].map(Value::Int64), "{language} `{query}`");
    }
}

/// A name that is a column is that column in every part of a key, also where
/// the input has a variable of that name or the key reads one the RETURN
/// drops: `RETURN b AS a ORDER BY a.name` sorts by `b`'s name.
#[test]
fn an_order_by_reads_the_column_before_the_variable_of_its_name() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:P {name: 'Mia'})-[:KNOWS]->(:P {name: 'Alix'}), \
         (:P {name: 'Beatrix'})-[:KNOWS]->(:P {name: 'Gus'}), \
         (:P {name: 'Django'})-[:KNOWS]->(:P {name: 'Butch'})",
    )
    .unwrap();
    for language in LANGUAGES {
        for (query, expected) in [
            (
                "MATCH (a:P)-[:KNOWS]->(b:P) WITH a, b RETURN b AS a, b.name AS n ORDER BY a.name",
                ["Alix", "Butch", "Gus"],
            ),
            (
                "MATCH (a:P)-[:KNOWS]->(b:P) WITH a, b RETURN b AS a, b.name AS n \
                 ORDER BY toLower(a.name)",
                ["Alix", "Butch", "Gus"],
            ),
            (
                "MATCH (a:P)-[:KNOWS]->(b:P) WITH a, b, '' AS e RETURN b AS a, b.name AS n \
                 ORDER BY a.name + e",
                ["Alix", "Butch", "Gus"],
            ),
            // A returned `a.name` is that column by its name, not by the variable's
            (
                "MATCH (a:P)-[:KNOWS]->(b:P) RETURN a.name AS x, b.name AS n, b AS a ORDER BY a.name",
                ["Alix", "Butch", "Gus"],
            ),
            (
                "MATCH (a:P)-[:KNOWS]->(b:P) RETURN a.name, b.name AS n, b AS a ORDER BY a.name",
                ["Gus", "Butch", "Alix"],
            ),
            (
                "MATCH (a:P)-[:KNOWS]->(b:P) WITH a, b RETURN b AS c, b.name AS n ORDER BY a.name",
                ["Gus", "Butch", "Alix"],
            ),
        ] {
            let names: Vec<Value> = rows(&db, language, query)
                .into_iter()
                .map(|row| row[1].clone())
                .collect();
            assert_eq!(names, expected.map(Value::from), "{language} `{query}`");
        }
        for (key, first) in [("m + z", -3), ("-m + z", -1), ("k + z", -1)] {
            let query = format!(
                "UNWIND [2, 1, 3] AS m WITH m, m * 0 AS z RETURN -m AS m, m AS k ORDER BY {key} LIMIT 1"
            );
            let first_row = rows(&db, language, &query)[0][0].clone();
            assert_eq!(first_row, Value::Int64(first), "{language} `{query}`");
        }
        // Two names swapped, one variable under two names, and a clause whose
        // columns are all an ORDER BY may read
        for (query, first) in [
            (
                "WITH x, -x AS z RETURN x AS z, z AS x ORDER BY x LIMIT 1",
                [3, -3],
            ),
            (
                "WITH x, -x AS z RETURN x AS z, z AS x ORDER BY z LIMIT 1",
                [1, -1],
            ),
            ("RETURN x AS y, -x AS x ORDER BY x LIMIT 1", [3, -3]),
            ("RETURN x AS y, x AS z ORDER BY x LIMIT 1", [1, 1]),
            ("RETURN x AS y, x AS z ORDER BY -x LIMIT 1", [3, 3]),
            ("RETURN x AS y, count(*) AS c ORDER BY -x LIMIT 1", [3, 1]),
            ("RETURN DISTINCT x AS y, 1 AS c ORDER BY -x LIMIT 1", [3, 1]),
            ("WITH x AS y ORDER BY x LIMIT 1 RETURN y, y AS z", [1, 1]),
            ("WITH x AS y ORDER BY -x LIMIT 1 RETURN y, y AS z", [3, 3]),
        ] {
            let query = format!("UNWIND [2, 1, 3] AS x {query}");
            assert_eq!(
                rows(&db, language, &query),
                [first.map(Value::Int64)],
                "{language} `{query}`"
            );
        }
    }
}

/// `p.age` beside a column `p` is the column's, wherever its value comes from: an error over a text,
/// a number or a list, null over a map without an `age`. A key that repeats an item is that item,
/// unless the column has an `age` of its own.
#[test]
fn a_key_beside_a_column_of_its_name_reads_the_column() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:P {name: 'Gus', age: 30, o: 'Gus'}), (:P {name: 'Alix', age: 41, o: 'Mia'}), \
         (:P {name: 'Mia', age: 25, o: 'Alix'})",
    )
    .unwrap();
    db.execute("MATCH (p:P) INSERT (p)-[:R {s: p.age}]->(p)")
        .unwrap();
    db.execute("CREATE PROCEDURE one() RETURNS (x INT64) AS { RETURN 1 AS x }")
        .unwrap();
    let by_name = ["Alix", "Gus", "Mia"];
    let by_age = ["Mia", "Gus", "Alix"];
    let person = |name: &str, age: i64| {
        let fields = [("name", Value::from(name)), ("age", Value::Int64(age))];
        Value::Map(Arc::new(
            fields.map(|(key, value)| (key.into(), value)).into(),
        ))
    };
    let people = [person("Gus", 30), person("Alix", 41), person("Mia", 25)];
    let people = HashMap::from([("people".to_string(), Value::List(people.to_vec().into()))]);
    let one = "MATCH (p:P) RETURN";
    let two = "MATCH (p:P), (q:P) WHERE q.name = p.o RETURN p.name AS n,";
    let distinct = "MATCH (p:P), (q:P) WHERE q.name = p.o RETURN DISTINCT p.name AS n,";
    let edges =
        "MATCH (p:P)-[e:R]->() MATCH (q:P)-[f:R]->() WHERE q.name = p.o RETURN p.name AS n,";
    let edge = "MATCH (p:P)-[e:R]->() RETURN p.name AS n,";
    let with = "MATCH (p:P) WITH p, p.name AS x RETURN";
    let unwind = "MATCH (p:P) UNWIND [p.name] AS x RETURN";
    let call = "MATCH (p:P) CALL (p) { RETURN p.name AS x } RETURN";
    let labels = "MATCH (p:P) CALL grafeo.labels() YIELD label AS x RETURN p.name AS n,";
    let stored = "MATCH (p:P) CALL one() YIELD x RETURN p.name AS n,";
    let counted = "MATCH (p:P) WITH p, count(*) AS x RETURN p.name AS n,";
    let file = std::env::temp_dir().join(format!("grafeo-sort-{}.csv", std::process::id()));
    std::fs::write(&file, "c\none\n").unwrap();
    let path = file.to_string_lossy().replace('\\', "/");
    let loaded =
        format!("LOAD CSV WITH HEADERS FROM '{path}' AS x MATCH (p:P) RETURN p.name AS n,");
    // The variable may be a map too, also one of a parameter
    let map = "UNWIND [{name: 'Gus', age: 30}, {name: 'Alix', age: 41}, {name: 'Mia', age: 25}] \
               AS p RETURN";
    let given = "UNWIND $people AS p RETURN";
    let check = |language: &str, query: &str, expected: &[&str]| {
        let parameters = query.contains('$').then(|| people.clone());
        let result = db
            .execute_language(query, language, parameters)
            .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
        let names: Vec<Value> = result.rows().iter().map(|row| row[0].clone()).collect();
        let expected: Vec<Value> = expected.iter().copied().map(Value::from).collect();
        assert_eq!(names, expected, "{language} `{query}`");
    };
    let refused = |language: &str, query: &str| {
        let parameters = query.contains('$').then(|| people.clone());
        let result = db.execute_language(query, language, parameters);
        let error = result.map(|result| result.rows().to_vec()).unwrap_err();
        assert!(
            error.to_string().contains("reads the column p"),
            "{language} `{query}`: {error}"
        );
    };
    for (start, items, expected) in [
        (map, "p.name AS p ORDER BY p.name", &by_name[..]),
        (given, "p.name AS p ORDER BY p.name", &by_name),
        (one, "p.name AS p ORDER BY p.name", &by_name),
        (one, "p.name AS p, p.age AS age ORDER BY p.age", &by_age),
        (
            one,
            "p.name AS p, p.age AS age ORDER BY p.age DESC LIMIT 2",
            &["Alix", "Gus"],
        ),
        (with, "x AS p, p.age AS age ORDER BY p.age", &by_age),
        (
            one,
            "p.name AS n, $people[0] AS p ORDER BY p.age, n",
            &by_name,
        ),
        (one, "p.name AS n, null AS p ORDER BY p.age, n", &by_name),
        (
            one,
            "p.name AS n, properties('x') AS p ORDER BY p.age, n",
            &by_name,
        ),
        (
            one,
            "p.name AS n, {name: p.name} AS p ORDER BY p.age, n",
            &by_name,
        ),
        (
            one,
            "DISTINCT p.name AS n, {name: p.name} AS p ORDER BY p.age, n",
            &by_name,
        ),
        (
            one,
            "p.name AS n, [{name: p}][0] AS p ORDER BY p.age, n",
            &by_name,
        ),
        (
            one,
            "p.name AS n, {name: p.name} AS p ORDER BY p.age DESC, n",
            &by_name,
        ),
        (
            one,
            "p.name AS n, {name: p.name} AS p ORDER BY p.name",
            &by_name,
        ),
        (
            one,
            "p.name AS n, CASE WHEN p.age > 28 THEN {name: p.name} ELSE {o: p.o} END AS p \
             ORDER BY p.age, n",
            &by_name,
        ),
        (
            one,
            "p.name AS n, {name: p.name} AS p ORDER BY p.age DESC, n LIMIT 1",
            &["Alix"],
        ),
        (one, "p.name AS n, {} AS p ORDER BY p.age, n", &by_name),
        (
            one,
            "p.name AS n, coalesce({name: p.name}, {o: p.o}) AS p ORDER BY p.age, n",
            &by_name,
        ),
        (
            one,
            "p.name AS n, coalesce({age: -p.age}, {name: p.name}) AS p ORDER BY p.age",
            &by_name,
        ),
        // One result with the key is enough: -41, -30 and null
        (
            one,
            "p.name AS n, CASE WHEN p.age > 28 THEN {age: -p.age} ELSE {name: p.name} END AS p \
             ORDER BY p.age",
            &by_name,
        ),
        (
            one,
            "p.name AS n, [{a: p, age: -p.age}][0] AS p ORDER BY p.age",
            &by_name,
        ),
        (one, "p.name AS p, count(*) AS c ORDER BY p.name", &by_name),
        // The other node's age: 30 beside Gus, 25 beside Alix and 41 beside Mia
        (two, "q AS p ORDER BY p.age", &by_name),
        (two, "p.age AS age, q AS p ORDER BY p.age", &by_name),
        // After DISTINCT and after an aggregate too, though the key repeats an item
        (distinct, "p.age AS age, q AS p ORDER BY p.age", &by_name),
        (
            two,
            "p.age AS age, q AS p, count(*) AS c ORDER BY p.age",
            &by_name,
        ),
        (two, "properties(q) AS p ORDER BY p.age", &by_name),
        (two, "{a: q}.a AS p ORDER BY p.age", &by_name),
        (
            two,
            "CASE WHEN q.age > 0 THEN {age: q.age} ELSE q END AS p ORDER BY p.age",
            &by_name,
        ),
        (edges, "f AS e ORDER BY e.s", &by_name),
        // An edge without an age: null in every row, so the next key decides
        (edge, "e AS p ORDER BY p.age, n", &by_name),
        (two, "head([q]) AS p ORDER BY p.age", &by_name),
        (two, "[q][0] AS p ORDER BY p.age", &by_name),
        (two, "coalesce(q, p) AS p ORDER BY p.age", &by_name),
        (
            two,
            "CASE WHEN q.age > 0 THEN q END AS p ORDER BY p.age",
            &by_name,
        ),
        (
            one,
            "p.name AS n, {age: -p.age} AS p ORDER BY p.age",
            &by_name,
        ),
    ] {
        for language in LANGUAGES {
            check(language, &format!("{start} {items}"), expected);
            if !items.contains("LIMIT") {
                let first = format!("{start} {items} LIMIT 1");
                check(language, &first, &expected[..1]);
            }
        }
    }
    // A row of a file is a map without an `age`
    for language in LANGUAGES {
        let query = format!("{loaded} x AS p ORDER BY p.age, n");
        check(language, &query, &by_name);
    }
    // A text, a number or a list has no properties
    for (start, items) in [
        (map, "p.name AS p ORDER BY p.age"),
        (given, "p.name AS p ORDER BY p.age"),
        (one, "p.name AS p ORDER BY p.age"),
        (one, "trim(p.name) AS p ORDER BY p.age"),
        (one, "p.name + '' AS p ORDER BY p.age"),
        (one, "coalesce(p.name, '?') AS p ORDER BY p.age"),
        (
            one,
            "CASE WHEN p.age > 28 THEN p.name ELSE 'Mia' END AS p ORDER BY p.age",
        ),
        (one, "split(p.name, ' ')[0] AS p ORDER BY p.age"),
        (with, "x AS p ORDER BY p.age"),
        (with, "coalesce(x, '?') AS p ORDER BY p.age"),
        (with, "CASE WHEN p.age > 0 THEN x END AS p ORDER BY p.age"),
        (
            with,
            "CASE WHEN p.age > 0 THEN x ELSE p END AS p ORDER BY p.age",
        ),
        (unwind, "x AS p ORDER BY p.age"),
        (call, "x AS p ORDER BY p.age"),
        (labels, "x AS p ORDER BY p.age"),
        (stored, "x AS p ORDER BY p.age"),
        (counted, "x AS p ORDER BY p.age"),
        (one, "[x IN [p.name] WHERE true | x][0] AS p ORDER BY p.age"),
        (one, "head([x IN [p.name] | x]) AS p ORDER BY p.age"),
        (one, "p.name AS n, [x IN [p.name] | x] AS p ORDER BY p.age"),
        (one, "p.name AS n, COUNT { MATCH (p) } AS p ORDER BY p.age"),
        (one, "p.name AS n, $people AS p ORDER BY p.age"),
        (one, "p.name AS n, date('2024-03-01') AS p ORDER BY p.age"),
        (one, "p.name AS n, 1 AS p ORDER BY p.age"),
        (one, "p.name AS n, [p.age] AS p ORDER BY p.age"),
        (one, "DISTINCT p.name AS p ORDER BY p.age"),
    ] {
        for language in LANGUAGES {
            for limit in ["", " LIMIT 1"] {
                refused(language, &format!("{start} {items}{limit}"));
            }
        }
    }
    for query in [
        "MATCH (p:P) LET x = p.name RETURN x AS p ORDER BY p.age",
        "MATCH (p:P) RETURN p.name AS n, VALUE { MATCH (q:P) RETURN count(*) AS c } AS p \
         ORDER BY p.age",
        "MATCH (p:P) RETURN p.name AS p ORDER BY p.age NEXT RETURN p",
    ] {
        refused("gql", query);
    }
    // What only Cypher has
    for (language, query, expected) in [
        (
            "cypher",
            "MATCH (p:P) RETURN p.name AS n, p {.name} AS p ORDER BY p.age, n",
            by_name,
        ),
        (
            "cypher",
            "MATCH (p:P) RETURN DISTINCT p.name AS n, p {.name} AS p ORDER BY p.age, n",
            by_name,
        ),
        (
            "cypher",
            "MATCH (p:P) RETURN p.name AS n, p {.name, age: -p.age} AS p ORDER BY p.age",
            by_name,
        ),
        (
            "cypher",
            "MATCH (p:P), (q:P) WHERE q.name = p.o RETURN p.name AS n, q {.age} AS p \
             ORDER BY p.age",
            by_name,
        ),
        (
            "cypher",
            "MATCH (p:P), (q:P) WHERE q.name = p.o RETURN p.name AS n, q {.*} AS p ORDER BY p.age",
            by_name,
        ),
    ] {
        check(language, query, &expected);
    }
    // The row that a LIMIT keeps is the one a write takes
    db.execute(
        "MATCH (p:P) RETURN {name: p.name, age: 0 - p.age} AS p ORDER BY p.age LIMIT 1 \
         NEXT MATCH (x:P) WHERE x.name = p.name DETACH DELETE x",
    )
    .unwrap();
    check(
        "gql",
        "MATCH (p:P) RETURN p.name AS n ORDER BY n",
        &["Gus", "Mia"],
    );
    std::fs::remove_file(file).unwrap();
}

/// A subquery in a key reads what the rest of the key does: the variable the
/// RETURN renames and the name it gives.
#[test]
fn a_subquery_in_an_order_by_reads_a_renamed_variable() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {name: 'Alix'}), (g:P {name: 'Gus'}), (m:P {name: 'Mia'}), \
         (m)-[:KNOWS]->(a), (m)-[:KNOWS]->(g), (g)-[:KNOWS]->(a)",
    )
    .unwrap();
    for language in LANGUAGES {
        for (query, expected) in [
            // The variable, its new name, and both
            (
                "MATCH (p:P) RETURN p AS person, p.name AS name \
                 ORDER BY COUNT { MATCH (p)-[:KNOWS]->() } DESC",
                ["Mia", "Gus", "Alix"],
            ),
            (
                "MATCH (p:P) RETURN p AS person, p.name AS name \
                 ORDER BY COUNT { MATCH (person)-[:KNOWS]->() } DESC",
                ["Mia", "Gus", "Alix"],
            ),
            (
                "MATCH (p:P) RETURN p AS person, p.name AS name \
                 ORDER BY COUNT { MATCH (person)-[:KNOWS]->(x:P) WHERE x.name < p.name } DESC",
                ["Mia", "Gus", "Alix"],
            ),
            // A column the RETURN computes
            (
                "MATCH (p:P) RETURN 0 AS k, p.name AS name \
                 ORDER BY COUNT { MATCH (x:P) WHERE x.name < name } + k DESC",
                ["Mia", "Gus", "Alix"],
            ),
            (
                "MATCH (p:P) RETURN p AS person, p.name AS name \
                 ORDER BY EXISTS { MATCH (person)<-[:KNOWS]-(x:P {name: 'Gus'}) } DESC, name DESC",
                ["Alix", "Mia", "Gus"],
            ),
            // A column that only the subquery reads
            (
                "MATCH (p:P) RETURN p AS person, p.name AS name \
                 ORDER BY COUNT { MATCH () WHERE name = 'Gus' } DESC, name",
                ["Gus", "Alix", "Mia"],
            ),
            // And one that only a subquery in it reads
            (
                "MATCH (p:P) RETURN p AS person, p.name AS name ORDER BY COUNT { MATCH (x:P) \
                 WHERE EXISTS { MATCH (y:P) WHERE y.name = x.name AND y.name < name } } DESC",
                ["Mia", "Gus", "Alix"],
            ),
            // Beside an aggregate, the grouping key by either name
            (
                "MATCH (p:P) RETURN p AS person, p.name AS name, count(*) AS c \
                 ORDER BY COUNT { MATCH (p)-[:KNOWS]->() } DESC",
                ["Mia", "Gus", "Alix"],
            ),
            (
                "MATCH (p:P) RETURN p AS person, p.name AS name, count(*) AS c \
                 ORDER BY COUNT { MATCH (person)-[:KNOWS]->() } DESC",
                ["Mia", "Gus", "Alix"],
            ),
            // `q` is the subquery's own node, not the column
            (
                "MATCH (p:P) RETURN p.name AS q, p.name AS name \
                 ORDER BY EXISTS { MATCH (q:P {name: 'Mia'}) }, name DESC",
                ["Mia", "Gus", "Alix"],
            ),
        ] {
            let names: Vec<Value> = rows(&db, language, query)
                .into_iter()
                .map(|row| {
                    // The columns the sort adds are gone
                    let columns = if query.contains("count(*)") { 3 } else { 2 };
                    assert_eq!(row.len(), columns, "{language} `{query}`");
                    row[1].clone()
                })
                .collect();
            assert_eq!(names, expected.map(Value::from), "{language} `{query}`");
        }
    }
}

/// A name that a pattern comprehension in the subquery binds is its own, not the column of that
/// name. Of those they know, two of Mia's and one of Alix's know somebody.
#[test]
fn a_pattern_comprehension_in_an_order_by_keeps_its_own_names() {
    let db = known();
    let count = "COUNT { MATCH (p)-[:KNOWS]->(m) WHERE size([(m)-[:KNOWS]->(b) | b.name]) > 0 }";
    for (query, expected) in [
        (
            format!("MATCH (p:P) RETURN p.name AS b ORDER BY {count} DESC, p.name"),
            &["Mia", "Alix", "Gus", "Vincent"][..],
        ),
        (
            format!("MATCH (p:P) RETURN p.name AS b ORDER BY {count} DESC, p.name LIMIT 1"),
            &["Mia"],
        ),
        (
            format!("MATCH (p:P) RETURN p.name AS b ORDER BY 0 - {count}, b DESC"),
            &["Mia", "Alix", "Vincent", "Gus"],
        ),
    ] {
        assert_eq!(rows(&db, "cypher", &query), names(expected), "`{query}`");
    }
}

/// Beside an aggregate and grouped by the variable, which only GQL can write out.
#[test]
fn a_subquery_in_an_order_by_reads_the_variable_of_a_group_by() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:P {name: 'Gus'}), (:P {name: 'Alix'})-[:KNOWS]->(:P {name: 'Mia'})")
        .unwrap();
    let query = "MATCH (p:P) RETURN p.name AS name, count(*) AS c GROUP BY p \
                 ORDER BY COUNT { MATCH (p)-[:KNOWS]->() } DESC, name";
    assert_eq!(
        rows(&db, "gql", query),
        ["Alix", "Gus", "Mia"].map(|name| vec![Value::from(name), Value::Int64(1)])
    );
}

/// Persons with an edge each, `r.n` 1 to 4, that know two, none, three and one of the others.
fn known() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {name: 'Alix', age: 30}), (g:P {name: 'Gus', age: 25}), \
         (m:P {name: 'Mia', age: 41}), (v:P {name: 'Vincent', age: 19}), \
         (a)-[:KNOWS]->(g), (a)-[:KNOWS]->(v), (m)-[:KNOWS]->(a), (m)-[:KNOWS]->(g), \
         (m)-[:KNOWS]->(v), (v)-[:KNOWS]->(g), (:T)-[:ON {n: 1, j: 10}]->(a), \
         (:T)-[:ON {n: 2, j: 20}]->(g), (:T)-[:ON {n: 3, j: 30}]->(m), \
         (:T)-[:ON {n: 4, j: 40}]->(v)",
    )
    .unwrap();
    db
}

/// Any key with a subquery sorts as the same key does as a column of a WITH before it: after a
/// RETURN and after a WITH, whether they give the variable the subquery reads, give it another
/// name or leave it out, and with a LIMIT, under which the RETURN's other properties are read.
/// Reported by weeksie in #857 and #868.
#[test]
fn a_subquery_in_an_order_by_sorts_as_its_column_does() {
    let db = known();
    let count = "COUNT { MATCH (p)-[:KNOWS]->() }";
    let exists = "EXISTS { MATCH (p)-[:KNOWS]->(:P {name: 'Alix'}) }";
    let edge = "EXISTS { MATCH (p)-[:KNOWS]->() }";
    let value = "VALUE { MATCH (p)-[:KNOWS]->(q) RETURN count(q) AS c }".to_string();
    let keys = [
        count.to_string(),
        exists.to_string(),
        edge.to_string(),
        format!("NOT {exists}"),
        format!("NOT {edge}"),
        format!("abs({count} - 2)"),
        format!("CASE WHEN {exists} THEN 1 ELSE 0 END"),
        format!("{count} > 1"),
        format!("any(z IN [0, 2] WHERE {count} = z)"),
        "COUNT { MATCH (x:P) WHERE x.age > p.age }".to_string(),
        "COUNT { MATCH (p)-[:KNOWS]->(x), (x)-[:KNOWS]->(y) }".to_string(),
        value.clone(),
    ];
    let start = "MATCH ()-[r:ON]->(p:P)";
    for language in LANGUAGES {
        for key in keys
            .iter()
            .filter(|key| language == "gql" || **key != value)
        {
            for order in ["", " DESC"] {
                let sorted = rows(
                    &db,
                    language,
                    &format!("{start} WITH r.n AS n, {key} AS k RETURN n ORDER BY k{order}, n"),
                );
                assert_eq!(sorted.len(), 4);
                for (page, expected) in [
                    ("", &sorted[..]),
                    (" LIMIT 1", &sorted[..1]),
                    (" SKIP 1 LIMIT 1", &sorted[1..2]),
                ] {
                    for person in ["", ", p", ", p AS who", ", p.name AS name"] {
                        let clause = format!("r.n AS n, r.j AS j{person}");
                        let sort = format!("ORDER BY {key}{order}, n{page}");
                        for query in [
                            format!("{start} RETURN {clause} {sort}"),
                            format!("{start} WITH {clause} {sort} RETURN n"),
                        ] {
                            let given: Vec<Vec<Value>> = rows(&db, language, &query)
                                .into_iter()
                                .map(|row| vec![row[0].clone()])
                                .collect();
                            assert_eq!(given, expected, "{language} `{query}`");
                        }
                    }
                }
            }
        }
    }
}

/// A name the clause gives is the new value in a key's subquery too, also where two swap, and a
/// WITH whose input has names not known before the plan keeps all of them for the sort.
#[test]
fn a_subquery_in_an_order_by_reads_the_new_value_of_a_name() {
    let db = known();
    for language in LANGUAGES {
        for (clauses, expected) in [
            // The new `a` is the one who is known: Gus knows nobody, Vincent one, Alix two
            (
                "MATCH (a:P)-[:KNOWS]->(b:P) WITH a AS b, b AS a \
                 ORDER BY COUNT { MATCH (a)-[:KNOWS]->() }, b.name RETURN a.name",
                &["Gus", "Gus", "Gus", "Vincent", "Vincent", "Alix"][..],
            ),
            (
                "MATCH (p:P) CALL { MATCH (t:T) RETURN * LIMIT 1 } WITH p.name AS name \
                 ORDER BY COUNT { MATCH (p)-[:KNOWS]->() } DESC RETURN name",
                &["Mia", "Alix", "Vincent", "Gus"],
            ),
            // The sort's own columns do not leave the WITH
            (
                "MATCH (p:P) WITH p.name AS name ORDER BY COUNT { MATCH (p)-[:KNOWS]->() } DESC \
                 RETURN *",
                &["Mia", "Alix", "Vincent", "Gus"],
            ),
            // Only the subquery in the list expression reads `p`
            (
                "MATCH (p:P) WITH p.name AS name ORDER BY \
                 size([y IN [1] WHERE EXISTS { MATCH (p)-[:KNOWS]->() } | y]) DESC, name DESC \
                 LIMIT 3 RETURN name",
                &["Vincent", "Mia", "Alix"],
            ),
            // The key is a subquery of its own, not the one the WITH returns
            (
                "MATCH (p:P) WITH DISTINCT p, COUNT { MATCH (p)-[:KNOWS]->() } AS c \
                 ORDER BY COUNT { MATCH (p)<-[:KNOWS]-() } LIMIT 3 RETURN p.name",
                &["Mia", "Alix", "Vincent"],
            ),
        ] {
            assert_eq!(
                rows(&db, language, clauses),
                names(expected),
                "{language} `{clauses}`"
            );
        }
        // The rows a LIMIT keeps are the ones a DELETE removes
        for (statement, left) in [
            (
                "MATCH (p:P) WITH p AS who ORDER BY COUNT { MATCH (p)-[:KNOWS]->() } DESC LIMIT 1 \
                 DETACH DELETE who",
                &["Alix", "Gus", "Vincent"][..],
            ),
            (
                "MATCH ()-[r:ON]->(p:P) WITH r ORDER BY COUNT { MATCH (p)-[:KNOWS]->() } LIMIT 1 \
                 MATCH ()-[r]->(x) DETACH DELETE x",
                &["Alix", "Mia", "Vincent"],
            ),
        ] {
            let written = known();
            written.execute_language(statement, language, None).unwrap();
            assert_eq!(
                rows(
                    &written,
                    language,
                    "MATCH (p:P) RETURN p.name ORDER BY p.name"
                ),
                names(left),
                "{language} `{statement}`"
            );
        }
    }
}

/// Where the WHERE of a WITH uses the name of a variable the WITH drops, both it and an ORDER BY
/// after it read that variable, also in a subquery alone.
#[test]
fn an_order_by_and_the_where_before_it_read_the_same_variable() {
    let db = known();
    let count = "COUNT { MATCH (p)-[:KNOWS]->() }";
    for condition in [
        "EXISTS { MATCH (p:P) }",
        "NOT EXISTS { MATCH (p:T) }",
        "any(z IN [''] WHERE p.name > z)",
        "p.name > ''",
    ] {
        for (key, first) in [
            (format!("{count} DESC"), "Mia"),
            (format!("0 - {count}"), "Mia"),
            ("p.name".to_string(), "Alix"),
            (format!("{count} DESC, p.name"), "Mia"),
        ] {
            let sorted =
                format!("MATCH (p:P) WITH p AS who WHERE {condition} ORDER BY {key} LIMIT 1");
            let read = format!("{sorted} RETURN who.name");
            let delete = format!("{sorted} DETACH DELETE who");
            for language in LANGUAGES {
                assert_eq!(
                    rows(&db, language, &read),
                    names(&[first]),
                    "{language} `{read}`"
                );
                let written = known();
                written.execute_language(&delete, language, None).unwrap();
                let gone = format!("MATCH (p:P {{name: '{first}'}}) RETURN p.name");
                assert_eq!(
                    rows(&written, language, &gone),
                    names(&[]),
                    "{language} `{delete}`"
                );
                let left = rows(&written, language, "MATCH (p:P) RETURN count(*) AS c");
                assert_eq!(left, [[Value::Int64(3)]], "{language} `{delete}`");
            }
        }
    }
    let people = rows(&db, "gql", "MATCH (p:P) RETURN count(*) AS c");
    assert_eq!(people, [[Value::Int64(4)]]);
    // A name of the WHERE's own is in nobody's way
    for language in LANGUAGES {
        let query = format!(
            "MATCH (p:P) WITH p AS who WHERE EXISTS {{ MATCH (x)-[:KNOWS]->(who) }} \
             ORDER BY {count} DESC LIMIT 1 RETURN who.name"
        );
        assert_eq!(
            rows(&db, language, &query),
            names(&["Alix"]),
            "{language} `{query}`"
        );
    }
}

/// A `LET` right after such a `WITH` changes nothing in that.
#[test]
fn an_order_by_after_a_let_reads_the_column_of_an_alias() {
    let db = GrafeoDB::new_in_memory();
    for projection in [
        "-m AS m, m AS o, count(*) AS c",
        "m AS o, count(*) AS c, -m AS m",
        "DISTINCT -m AS m, m AS o",
        "DISTINCT m AS o, -m AS m",
    ] {
        for (binding, o) in [("y = 1", 3), ("o = 0 - o", -3)] {
            let query = format!(
                "UNWIND [2, 1, 3] AS m WITH {projection} LET {binding} ORDER BY m LIMIT 1 RETURN m, o"
            );
            let expected = [[Value::Int64(-3), Value::Int64(o)]];
            assert_eq!(rows(&db, "gql", &query), expected, "`{query}`");
        }
    }
}

/// A WITH that neither aggregates nor is DISTINCT lets its ORDER BY read its
/// input, also with a WHERE and a LIMIT after it; the variable is gone
/// again after the sort.
#[test]
fn an_order_by_after_a_plain_with_reads_its_input() {
    let db = people();
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) WITH a.name AS name ORDER BY a.age RETURN name"
            ),
            names(&["Gus", "Gus", "Alix", "Mia"]),
            "{language}"
        );
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) WITH a.name AS name ORDER BY a.age DESC LIMIT 2 RETURN name"
            ),
            names(&["Mia", "Alix"]),
            "{language}: with a LIMIT"
        );
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) WITH a.name AS name WHERE name <> 'Mia' ORDER BY a.age RETURN name"
            ),
            names(&["Gus", "Gus", "Alix"]),
            "{language}: with a WHERE"
        );
        refused(
            &db,
            language,
            "MATCH (a:P) WITH a.name AS name ORDER BY a.age RETURN a.age AS age",
            "'a'",
        );
    }
}

/// After an aggregating RETURN a key that repeats a returned expression, a
/// grouping key or an aggregate, also inside a larger key, reads its column.
#[test]
fn an_order_by_after_an_aggregating_return_reads_its_columns() {
    let db = people();
    for language in LANGUAGES {
        let by_max = [
            [Value::from("Gus"), Value::Int64(25)],
            [Value::from("Alix"), Value::Int64(30)],
            [Value::from("Mia"), Value::Int64(41)],
        ];
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) RETURN a.name, max(a.age) ORDER BY max(a.age)"
            ),
            by_max,
            "{language}: unaliased"
        );
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) RETURN a.name AS name, max(a.age) AS m ORDER BY -max(a.age) DESC"
            ),
            by_max,
            "{language}: inside a key"
        );
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) RETURN a.name AS name, count(*) AS c ORDER BY a.name DESC"
            ),
            [
                [Value::from("Mia"), Value::Int64(1)],
                [Value::from("Gus"), Value::Int64(2)],
                [Value::from("Alix"), Value::Int64(1)],
            ],
            "{language}: a grouping key"
        );
        refused(
            &db,
            language,
            "MATCH (a:P) RETURN count(*) AS c ORDER BY a.age",
            "Undefined variable 'a': after an aggregating RETURN",
        );
        // A rule of the RETURN, not an unknown name (GQLSTATUS 42000).
        refused_as(
            &db,
            language,
            "MATCH (a:P) RETURN a.name AS name, count(*) AS c ORDER BY min(a.age)",
            "is not an aggregate the RETURN returns",
            QueryErrorKind::Semantic,
        );
    }
}

/// The ORDER BY of an aggregating WITH reads its columns, and of a DISTINCT
/// one too.
#[test]
fn an_order_by_after_an_aggregating_or_distinct_with_reads_its_columns() {
    let db = people();
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) WITH a.name AS name, max(a.age) AS m ORDER BY max(a.age) DESC \
                 RETURN name"
            ),
            names(&["Mia", "Alix", "Gus"]),
            "{language}"
        );
        refused(
            &db,
            language,
            "MATCH (a:P) WITH a.name AS name, count(*) AS c ORDER BY a.age RETURN name",
            "Undefined variable 'a': after an aggregating WITH",
        );
        refused(
            &db,
            language,
            "MATCH (a:P) WITH DISTINCT a.name AS name ORDER BY a.age RETURN name",
            "ORDER BY reads 'a', which the WITH DISTINCT does not return",
        );
    }
}

/// With DISTINCT, ORDER BY reads only what the RETURN returns: the two
/// Guses are one row, with two ages, so sorting by the age is refused (it
/// returned both, openCypher TCK ReturnOrderBy2 [13]). A key that repeats a
/// returned expression reads its column.
#[test]
fn an_order_by_after_return_distinct_reads_its_columns() {
    let db = people();
    for language in LANGUAGES {
        refused(
            &db,
            language,
            "MATCH (a:P) RETURN DISTINCT a.name AS name ORDER BY a.age",
            "ORDER BY reads 'a', which the RETURN DISTINCT does not return",
        );
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) RETURN DISTINCT a.name AS name ORDER BY a.name DESC"
            ),
            names(&["Mia", "Gus", "Alix"]),
            "{language}: a returned expression"
        );
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) RETURN DISTINCT a.name AS name ORDER BY name"
            ),
            names(&["Alix", "Gus", "Mia"]),
            "{language}: an alias"
        );
    }
}

/// A subquery in a key may read a variable that the RETURN DISTINCT does not return. Each result
/// comes once then, at its first place in the order: it came once for each value of the key, so a
/// CALL body wrote it twice and a LIMIT counted it twice. 1 knows 2 and 3, 2 knows 3.
#[test]
fn a_distinct_result_comes_once_whatever_the_order_by_reads() {
    let graph = || {
        let db = GrafeoDB::new_in_memory();
        db.execute(
            "INSERT (a:P {k: 1})-[:R]->(b:P {k: 2}), (a)-[:R]->(c:P {k: 3}), (b)-[:R]->(c), \
             (c)-[:S]->(:Q)",
        )
        .unwrap();
        db
    };
    let db = graph();
    let numbers = |values: &[i64]| -> Vec<Vec<Value>> {
        (values.iter())
            .map(|value| vec![Value::Int64(*value)])
            .collect()
    };
    let count = "COUNT { MATCH (p)-[:R]->() }";
    let distinct = "MATCH (p:P)-[:R]->(q:P) RETURN DISTINCT";
    for language in LANGUAGES {
        for (order, expected) in [
            (count.to_string(), &[3, 2][..]),
            (format!("{count}, k"), &[3, 2]),
            (format!("{count} DESC, k"), &[2, 3]),
            (format!("{count} DESC, k DESC"), &[3, 2]),
            // 3 is there with 4 and 5, 2 with 4
            (format!("{count} + k, k DESC"), &[3, 2]),
            (format!("0 - {count} - k"), &[3, 2]),
            (format!("k, {count}"), &[2, 3]),
            // The two rows of 3 come first
            (format!("k DESC, {count} LIMIT 1"), &[3]),
            (format!("k DESC, {count} LIMIT 2"), &[3, 2]),
            (format!("k DESC, {count} LIMIT 3"), &[3, 2]),
            (format!("k DESC, {count} SKIP 1 LIMIT 1"), &[2]),
            (format!("k DESC, {count} SKIP 2"), &[]),
            // One row for each `k` already
            ("COUNT { MATCH (q)-[:S]->() } DESC, k".to_string(), &[3, 2]),
        ] {
            let query = format!("{distinct} q.k AS k ORDER BY {order}");
            assert_eq!(
                rows(&db, language, &query),
                numbers(expected),
                "{language} `{query}`"
            );
        }
        let limited = format!("{distinct} q.k AS k ORDER BY k DESC, {count} LIMIT $n");
        let two = std::collections::HashMap::from([("n".to_string(), Value::Int64(2))]);
        let result = db.execute_language(&limited, language, Some(two)).unwrap();
        assert_eq!(result.rows(), numbers(&[3, 2]), "{language} `{limited}`");

        // One count for the three groups
        let mut grouped = vec![
            format!("MATCH (p:P) WITH p, count(*) AS c RETURN DISTINCT c ORDER BY {count}"),
            format!("MATCH (p:P) WITH p, count(*) AS c RETURN DISTINCT c ORDER BY {count} LIMIT 2"),
        ];
        if language == "gql" {
            grouped.push(format!(
                "MATCH (p:P) RETURN DISTINCT count(*) AS c GROUP BY p ORDER BY {count} DESC"
            ));
        }
        for query in grouped {
            assert_eq!(
                rows(&db, language, &query),
                numbers(&[1]),
                "{language} `{query}`"
            );
        }

        // A node, and a node beside a value
        for (items, column) in [("q", 0), ("1 AS one, q", 1)] {
            let query = format!("{distinct} {items} ORDER BY {count}, q.k LIMIT 3");
            let nodes: Vec<Value> = (rows(&db, language, &query).iter())
                .map(|row| match &row[column] {
                    Value::Map(node) => node[&grafeo_common::types::PropertyKey::new("k")].clone(),
                    other => panic!("{language} `{query}`: {other:?} is no node"),
                })
                .collect();
            assert_eq!(nodes, [3, 2].map(Value::Int64), "{language} `{query}`");
        }

        // A key with a value of its own in every row, beside one of the result
        for items in ["q ORDER BY q.k, rand()", "q AS x ORDER BY x.k, rand()"] {
            let query = format!("{distinct} {items}");
            assert_eq!(rows(&db, language, &query).len(), 2, "{language} `{query}`");
        }

        // Values that DISTINCT takes as one, and the key does not
        let equal = "MATCH (p:P {k: 1}) UNWIND [1, 1.0] AS x RETURN DISTINCT p, x \
                     ORDER BY p.k, toString(x)";
        assert_eq!(rows(&db, language, equal).len(), 1, "{language} `{equal}`");

        // More rows than a chunk holds, two for each result
        let many = "UNWIND range(1, 3000) AS i UNWIND [0, 1] AS j RETURN DISTINCT i AS k \
                    ORDER BY COUNT { MATCH (x:P) WHERE x.k > j }, k";
        let expected: Vec<i64> = (1..=3000).collect();
        assert_eq!(rows(&db, language, many), numbers(&expected), "{language}");

        // What a write after it gets
        let body = format!("CALL {{ {distinct} q.k AS k ORDER BY {count} }}");
        let create = if language == "gql" {
            "INSERT"
        } else {
            "CREATE"
        };
        let written = graph();
        for statement in [
            format!("{body} MATCH (x:P {{k: k}}) SET x.n = coalesce(x.n, 0) + 1"),
            format!("{body} {create} (:Made {{k: k}})"),
            format!("CALL {{ {distinct} q ORDER BY q.k, rand() }} {create} (:Drawn {{k: q.k}})"),
        ] {
            (written.execute_language(&statement, language, None))
                .unwrap_or_else(|e| panic!("{language} `{statement}`: {e}"));
        }
        assert_eq!(
            rows(
                &written,
                language,
                "MATCH (x:P) RETURN x.n AS n ORDER BY x.k"
            ),
            [[Value::Null], [Value::Int64(1)], [Value::Int64(1)]],
            "{language}"
        );
        for label in ["Made", "Drawn"] {
            let query = format!("MATCH (x:{label}) RETURN x.k AS k ORDER BY k");
            assert_eq!(
                rows(&written, language, &query),
                numbers(&[2, 3]),
                "{language} {label}"
            );
        }
    }
}

/// In a CALL body too: an aggregating RETURN, and a WITH whose import a key
/// reads.
#[test]
fn an_order_by_in_a_call_body() {
    let db = people();
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "CALL { MATCH (a:P) RETURN a.name AS name, max(a.age) AS m ORDER BY max(a.age) \
                 LIMIT 1 } RETURN name"
            ),
            names(&["Gus"]),
            "{language}"
        );
    }
    assert_eq!(
        rows(
            &db,
            "gql",
            "MATCH (a:P) CALL (a) { WITH a.name AS name ORDER BY a.age RETURN name } \
             RETURN name ORDER BY name"
        ),
        names(&["Alix", "Gus", "Gus", "Mia"]),
        "an import the WITH passes on"
    );
}

/// The keys of the nodes left when `query` ran on four nodes, of which the second has the most
/// edges: `1->2`, `2->3`, `2->4`, `3->2`.
fn left_after(language: &str, query: &str) -> Vec<Vec<Value>> {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:P {k: 1})-[:F]->(b:P {k: 2})-[:F]->(c:P {k: 3}), (b)-[:F]->(:P {k: 4}), \
         (c)-[:F]->(b)",
    )
    .unwrap();
    rows(&db, language, query);
    rows(&db, "gql", "MATCH (p:P) RETURN p.k ORDER BY p.k")
}

/// A subquery in the ORDER BY of a RETURN whose rows go on, before a NEXT and in a CALL body,
/// reads a node the RETURN gives under a new name, however it is written: the DELETE after a
/// LIMIT 1 takes the node with the most edges. After `RETURN DISTINCT coalesce(p, null) AS a` it
/// took the first one, which 0.6.4 did not before a NEXT.
#[test]
fn a_subquery_in_an_order_by_whose_rows_go_on_reads_the_new_node() {
    let left = [1, 3, 4].map(|k| vec![Value::Int64(k)]);
    let count = "ORDER BY COUNT { MATCH (a)-[:F]->() } DESC LIMIT 1";
    for item in [
        "p AS a",
        "coalesce(p, null) AS a",
        "CASE WHEN true THEN p END AS a",
        "[p][0] AS a",
        "head([p]) AS a",
        "coalesce(p, null) AS a, p.k AS k",
    ] {
        for distinct in ["", "DISTINCT "] {
            let sorted = format!("MATCH (p:P) RETURN {distinct}{item} {count}");
            let next = format!("{sorted} NEXT DETACH DELETE a");
            assert_eq!(left_after("gql", &next), left, "{next}");
            for language in LANGUAGES {
                let call = format!("CALL {{ {sorted} }} DETACH DELETE a");
                assert_eq!(left_after(language, &call), left, "{language}: {call}");
            }
        }
    }
}

/// Before a NEXT, a name that RETURN DISTINCT does not give is a new variable in the subquery of
/// a key: with one count for every row, the second key decides. In a CALL body it is the
/// variable, as at the end of a statement.
#[test]
fn a_subquery_after_return_distinct_reads_no_variable_the_return_drops() {
    let keep = "MATCH (n:P)-[:F]->(x) RETURN DISTINCT n ORDER BY COUNT { MATCH (n)-[:F]->(x) }";
    let query = format!("{keep} DESC LIMIT 1 NEXT DETACH DELETE n");
    let left = [1, 3, 4].map(|k| vec![Value::Int64(k)]);
    assert_eq!(left_after("gql", &query), left, "{query}");
    let key = "ORDER BY COUNT { MATCH (n)-[:F]->() } DESC, k LIMIT 1";
    let query = format!(
        "MATCH (n:P) RETURN DISTINCT n.k AS k {key} NEXT MATCH (p:P {{k: k}}) DETACH DELETE p"
    );
    let after_next = [2, 3, 4].map(|k| vec![Value::Int64(k)]);
    assert_eq!(left_after("gql", &query), after_next, "{query}");
    for language in LANGUAGES {
        let body = format!("CALL {{ MATCH (n:P) RETURN DISTINCT n.k AS k {key} }}");
        let query = format!("{body} MATCH (p:P {{k: k}}) DETACH DELETE p");
        assert_eq!(left_after(language, &query), left, "{language}: {query}");
    }
    // A key that repeats an item is that item, whatever it reads.
    let count = "COUNT { MATCH (n)-[:F]->() }";
    let query = format!(
        "MATCH (n:P) RETURN DISTINCT n.k AS k, {count} AS c ORDER BY {count} DESC LIMIT 1 \
         NEXT MATCH (p:P {{k: k}}) DETACH DELETE p"
    );
    assert_eq!(left_after("gql", &query), left, "{query}");
}

/// `(Alix)-[:R]->(Gus)`, and both to `Mia`; `N` leads from each to the next, around.
fn ring() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for statement in [
        "INSERT (a:P {name: 'Alix', k: 1})-[:R]->(b:P {name: 'Gus', k: 2}), \
         (a)-[:R]->(c:P {name: 'Mia', k: 3}), (b)-[:R]->(c), \
         (a)-[:N]->(b), (b)-[:N]->(c), (c)-[:N]->(a)",
        "CREATE PROCEDURE mia() RETURNS (q NODE) AS { MATCH (q:P {name: 'Mia'}) RETURN q }",
    ] {
        db.execute(statement).unwrap();
    }
    db
}

/// The pattern of a subquery in an ORDER BY reads the column of its name, wherever its node comes
/// from: a null has no edges, and a value is an error.
#[test]
fn a_pattern_in_an_order_by_reads_the_column_of_its_name() {
    let next = "MATCH (p)-[:N]->(x)";
    let both = ["gql", "cypher"].as_slice();
    let (gql, cypher) = (&both[..1], &both[1..]);
    for (languages, start, item, wanted) in [
        (both, "", "null", "Alix"),
        (gql, "LET q = null", "q", "Alix"),
        (gql, "LET q = p.k", "q", ""),
        (gql, "LET q = CASE WHEN p.k > 9 THEN 1 END", "q", "Alix"),
        (cypher, "WITH p, p.k AS q", "q", ""),
        (cypher, "WITH p, null AS q", "q", "Alix"),
        (both, "MATCH (p)-[:N]->(q)", "q", "Gus"),
        (both, "OPTIONAL MATCH (p)-[:N]->(q)", "q", "Gus"),
        (both, &format!("{next} WITH p, x AS q"), "q", "Gus"),
        (
            both,
            &format!("{next} WITH p, head(collect(x)) AS q"),
            "q",
            "Gus",
        ),
        (
            gql,
            &format!("{next} LET q = coalesce(x, null)"),
            "q",
            "Gus",
        ),
        (gql, &format!("{next} LET xs = [x] FOR q IN xs"), "q", "Gus"),
        (
            gql,
            &format!("{next} LET m = {{n: x}} LET q = m.n"),
            "q",
            "Gus",
        ),
        (
            gql,
            "LET q = VALUE { MATCH (p)-[:N]->(x) RETURN x }",
            "q",
            "Gus",
        ),
        (
            gql,
            &format!("CALL {{ {next} RETURN x AS q ORDER BY x.k LIMIT 1 }}"),
            "q",
            "Gus",
        ),
        (
            cypher,
            &format!("{next} WITH p, collect(x) AS xs UNWIND xs AS q"),
            "q",
            "Gus",
        ),
        // One node for every row
        (both, "CALL mia() YIELD q", "q", "Alix"),
    ] {
        for language in languages {
            for distinct in ["", "DISTINCT "] {
                let query = format!(
                    "MATCH (p:P) {start} RETURN {distinct}p.name AS n, {item} AS p \
                     ORDER BY COUNT {{ MATCH (p)-[:R]->() }}, n LIMIT 1"
                );
                let result = ring().execute_language(&query, language, None);
                if wanted.is_empty() {
                    let error = result.map(|result| result.rows().to_vec()).unwrap_err();
                    assert!(
                        error.to_string().contains("a node is needed here"),
                        "{language} `{query}`: {error}"
                    );
                    continue;
                }
                let result = result.unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
                assert_eq!(
                    result.rows()[0][0],
                    Value::from(wanted),
                    "{language} `{query}`"
                );
            }
        }
    }
}

/// Alix and Gus, each with an `:M` of their own behind an `R` and a `:T` behind an `S`.
fn people_with_things() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {name: 'Alix'})-[:R]->(:M {name: 'm1', k: 1}), (a)-[:S]->(:T {name: 't1'}), \
         (g:P {name: 'Gus'})-[:R]->(:M {name: 'm2', k: 2}), (g)-[:S]->(:T {name: 't2'})",
    )
    .unwrap();
    db
}

/// The start of a CALL body that imports `a`, as `language` writes it.
fn call_with_a(language: &str) -> &'static str {
    match language {
        "cypher" => "CALL { WITH a",
        _ => "CALL (a) {",
    }
}

/// An ORDER BY by a variable the WITH drops keeps the imports of the CALL body: the `a` of the
/// clause after it is the outer row's. It was any node, so the counts were 2.
#[test]
fn a_sort_by_a_dropped_variable_keeps_the_imports_of_a_call() {
    for language in LANGUAGES {
        let db = people_with_things();
        let call = call_with_a(language);

        let counts = rows(
            &db,
            language,
            &format!(
                "MATCH (a:P) {call} MATCH (a)-[:R]->(m) WITH m.name AS mn ORDER BY m.k LIMIT 1 \
                 MATCH (a)-[:S]->(x) RETURN count(x) AS c }} RETURN a.name AS n, c ORDER BY n"
            ),
        );

        assert_eq!(
            counts,
            [
                vec![Value::from("Alix"), Value::Int64(1)],
                vec![Value::from("Gus"), Value::Int64(1)]
            ],
            "{language}"
        );
    }
}

/// A DELETE after such a sort takes the nodes of the imported one only. It took those of every
/// other person too.
#[test]
fn a_delete_after_a_sort_in_a_call_reads_the_imported_node() {
    for language in LANGUAGES {
        let db = people_with_things();
        let call = call_with_a(language);

        rows(
            &db,
            language,
            &format!(
                "MATCH (a:P {{name: 'Alix'}}) {call} MATCH (a)-[:R]->(m) \
                 WITH m.name AS mn ORDER BY m.k LIMIT 1 \
                 MATCH (a)-[:S]->(x) DETACH DELETE x RETURN count(*) AS c }} RETURN c"
            ),
        );

        assert_eq!(
            rows(&db, language, "MATCH (t:T) RETURN t.name AS name"),
            names(&["t2"]),
            "{language}"
        );
    }
}

/// The RETURN of the body reads the import after such a sort, also where the WHERE of the WITH
/// reads the dropped variable too. Both were "Undefined variable".
#[test]
fn a_return_after_a_sort_in_a_call_reads_the_import() {
    for language in LANGUAGES {
        for condition in ["", "WHERE m.k > 0"] {
            let db = people_with_things();
            let call = call_with_a(language);

            let found = rows(
                &db,
                language,
                &format!(
                    "MATCH (a:P) {call} MATCH (a)-[:R]->(m) \
                     WITH m.name AS mn {condition} ORDER BY m.k LIMIT 1 \
                     RETURN a.name AS name, mn }} RETURN name, mn ORDER BY name"
                ),
            );

            assert_eq!(
                found,
                [
                    vec![Value::from("Alix"), Value::from("m1")],
                    vec![Value::from("Gus"), Value::from("m2")]
                ],
                "{language} `{condition}`"
            );
        }
    }
}

/// An ORDER BY that starts the part after a NEXT reads the columns of the RETURN before it, not
/// what an earlier WITH projected: it lost columns, or was "Undefined variable".
#[test]
fn an_order_by_after_next_reads_the_columns_of_the_return() {
    let db = people();

    for with in [
        "WITH p.name AS n, p.age AS a",
        "WITH DISTINCT p.name AS n, p.age AS a",
    ] {
        let query =
            format!("MATCH (p:P) {with} RETURN a AS x, 5 AS c NEXT ORDER BY x LIMIT 1 RETURN *");
        let result = db.execute(&query).unwrap();

        assert_eq!(result.columns, ["x", "c"], "{query}");
        assert_eq!(
            result.rows(),
            [vec![Value::Int64(19), Value::Int64(5)]],
            "{query}"
        );
    }
}
