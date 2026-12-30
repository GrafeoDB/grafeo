//! What an item of a RETURN, WITH, SELECT or COLUMNS reads: the variables its
//! clause gets, never an alias of the clause itself (#859). `RETURN 1 AS a,
//! a + 1 AS b` gave null for `b`, a `WITH` item of that kind filtered every
//! row out, and `a AS b` was an internal error; each is now "Undefined
//! variable", as with the two items the other way round. ORDER BY, the WHERE
//! of a WITH, GROUP BY, a later definition of a LET and a later item of a
//! SPARQL SELECT do read the aliases.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main item_scope::
//! ```

#![cfg(all(
    feature = "gql",
    feature = "cypher",
    feature = "sql-pgq",
    feature = "sparql",
    feature = "triple-store"
))]

use grafeo_common::types::Value;
use grafeo_common::utils::error::{Error, QueryErrorKind};
use grafeo_engine::{Config, GrafeoDB, GraphModel};

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// Alix 30 and Gus 25 in Amsterdam, Mia 41 in Berlin.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:P {name: 'Alix', age: 30, city: 'Amsterdam'}), \
         (:P {name: 'Gus', age: 25, city: 'Amsterdam'}), (:P {name: 'Mia', age: 41, city: 'Berlin'})",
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

/// Asserts that `query` fails because `name` is no variable where it is read.
fn undefined(db: &GrafeoDB, language: &str, query: &str, name: &str) {
    match db.execute_language(query, language, None) {
        Err(Error::Query(error)) => {
            assert_eq!(
                error.kind,
                QueryErrorKind::InvalidReference,
                "{language} `{query}`: {}",
                error.message
            );
            assert!(
                error
                    .message
                    .contains(&format!("Undefined variable '{name}'")),
                "{language} `{query}`: {}",
                error.message
            );
        }
        other => panic!("{language} `{query}`: expected an undefined variable, got {other:?}"),
    }
}

/// Reported by Meehai in #859.
#[test]
fn an_item_does_not_read_an_alias_of_its_clause() {
    let db = people();
    for language in LANGUAGES {
        for (query, name) in [
            ("RETURN 1 AS a, a + 1 AS b", "a"),
            ("RETURN 1 AS a, a AS b", "a"),
            ("RETURN a + 1 AS b, 1 AS a", "a"),
            ("RETURN DISTINCT 1 AS a, a + 1 AS b", "a"),
            ("RETURN 1 AS a, coalesce(a, 5) AS b", "a"),
            ("RETURN 1 AS a, a IS NULL AS b", "a"),
            ("RETURN 1 AS a, CASE WHEN a = 1 THEN 2 END AS b", "a"),
            ("RETURN 1 AS a, [a, 2] AS b", "a"),
            ("RETURN [1] AS a, a[0] AS b", "a"),
            ("RETURN {k: 1} AS a, a.k AS b", "a"),
            ("RETURN 1 AS a, a + 1 AS b ORDER BY b", "a"),
            ("RETURN 1 AS a, [x IN [1] | x + a] AS b", "a"),
            ("RETURN 1 AS a, [x IN [1] WHERE x = a] AS b", "a"),
            ("RETURN [1] AS a, [x IN a | x] AS b", "a"),
            ("RETURN 1 AS a, any(x IN [1] WHERE x = a) AS b", "a"),
            (
                "RETURN 1 AS a, reduce(s = 0, x IN [1] | s + x + a) AS b",
                "a",
            ),
            (
                "MATCH (p:P) RETURN p.name AS name, toUpper(name) AS shout",
                "name",
            ),
            ("MATCH (p:P) RETURN p AS q, q.name AS name", "q"),
            (
                "MATCH (p:P) WITH p.age AS age, age > 18 AS adult WHERE adult RETURN count(*) AS c",
                "age",
            ),
            ("UNWIND [0] AS u WITH 1 AS a, a AS b RETURN b", "a"),
            (
                "MATCH (p:P) WITH DISTINCT p.city AS city, city AS c RETURN c",
                "city",
            ),
            // Beside an aggregate the item is a grouping key, or its argument
            (
                "MATCH (p:P) RETURN p.city AS city, toUpper(city) AS c, count(*) AS n",
                "city",
            ),
            ("MATCH (p:P) WITH count(*) AS n, n + 1 AS m RETURN m", "n"),
            ("MATCH (p:P) RETURN count(*) AS n, sum(n) AS s", "n"),
            (
                "MATCH (p:P) RETURN count(*) AS n, covar_pop(p.age, n) AS s",
                "n",
            ),
            ("CALL { RETURN 1 AS a, a + 1 AS b } RETURN b", "a"),
        ] {
            undefined(&db, language, query, name);
        }
    }
    for (query, name) in [
        ("UNWIND [1] AS x WITH *, x AS y, y + 1 AS z RETURN z", "y"),
        ("UNWIND [1] AS x RETURN *, x AS y, y + 1 AS z", "y"),
    ] {
        undefined(&db, "cypher", query, name);
    }
    undefined(&db, "gql", "RETURN 1 AS a, a + 1 AS b NEXT RETURN b", "a");
    for query in [
        "SELECT * FROM GRAPH_TABLE (MATCH (p:P) COLUMNS (p.age AS a, a + 1 AS b))",
        "SELECT * FROM GRAPH_TABLE (MATCH (p:P) COLUMNS (p.age AS a, a AS b))",
    ] {
        undefined(&db, "sql-pgq", query, "a");
    }
    undefined(
        &db,
        "sql-pgq",
        "SELECT a AS x, x + 1 AS b FROM GRAPH_TABLE (MATCH (p:P) COLUMNS (p.age AS a))",
        "x",
    );
}

/// The body of a list expression reads its own variables, the ones in scope,
/// and its own before one of the same name; no other name.
#[test]
fn the_body_of_a_list_expression_reads_its_variables_and_the_scope() {
    let db = people();
    let list = |values: &[i64]| Value::List(values.iter().map(|v| Value::Int64(*v)).collect());
    for language in LANGUAGES {
        for (query, expected) in [
            (
                "UNWIND [10] AS a RETURN [x IN [1, 2] | x + a] AS b",
                list(&[11, 12]),
            ),
            (
                "UNWIND [10] AS a RETURN [x IN [1, 20] WHERE x > a] AS b",
                list(&[20]),
            ),
            (
                "UNWIND [10] AS a RETURN [a IN [1, 2] | a + 1] AS b",
                list(&[2, 3]),
            ),
            (
                "UNWIND [2] AS a RETURN any(x IN [1, 2] WHERE x = a) AS b",
                Value::Bool(true),
            ),
            (
                "UNWIND [2] AS a RETURN reduce(s = 0, x IN [1, 2] | s + x * a) AS b",
                Value::Int64(6),
            ),
            (
                "RETURN [x IN [1, 2] | reduce(s = x, y IN [x] | s + y)] AS b",
                list(&[2, 4]),
            ),
            // The name of a path is a number inside the list expression
            (
                "MATCH way = (p:P {name: 'Mia'}) RETURN [way IN [{k: 7}] | way.k] AS b",
                list(&[7]),
            ),
        ] {
            assert_eq!(
                rows(&db, language, query),
                [[expected]],
                "{language} `{query}`"
            );
        }
        for query in [
            "RETURN [x IN [1] | x + missing] AS b",
            "RETURN [x IN [1] WHERE missing] AS b",
            "RETURN all(x IN [1] WHERE x = missing) AS b",
        ] {
            undefined(&db, language, query, "missing");
        }
        undefined(&db, language, "RETURN [x IN [1] | x] AS a, x AS b", "x");
    }
}

/// The body of a list expression reads the variables its place does: the
/// input's in a WHERE or an ORDER BY after the items, and an aggregate's value
/// beside a grouping key.
#[test]
fn the_body_of_a_list_expression_reads_what_its_place_does() {
    let db = people();
    let int = |value: i64| Value::Int64(value);
    let text = |value: &str| Value::from(value);
    let list = |value: Value| Value::List(vec![value].into());
    for language in LANGUAGES {
        for (query, expected) in [
            (
                "MATCH (p:P) WITH p.name AS n WHERE any(x IN [40] WHERE p.age > x) RETURN n",
                vec![vec![text("Mia")]],
            ),
            (
                "MATCH (p:P) WITH p.name AS n WHERE size([x IN [40] WHERE p.age > x | x]) = 1 \
                 RETURN n",
                vec![vec![text("Mia")]],
            ),
            (
                "MATCH (p:P) WITH p.name AS n ORDER BY [x IN [1] | x + p.age][0] LIMIT 1 RETURN n",
                vec![vec![text("Gus")]],
            ),
            (
                "MATCH (p:P) RETURN p.name AS n ORDER BY [x IN [1] | x + p.age][0] LIMIT 1",
                vec![vec![text("Gus")]],
            ),
            (
                "MATCH (p:P) RETURN p.city AS city, [x IN [1] | x + count(*)] AS l ORDER BY city",
                vec![
                    vec![text("Amsterdam"), list(int(3))],
                    vec![text("Berlin"), list(int(2))],
                ],
            ),
        ] {
            assert_eq!(rows(&db, language, query), expected, "{language} `{query}`");
        }
    }
}

/// A subquery of an item reads what the item does: an alias of the clause was
/// null there, so `COUNT` counted nothing. A name the subquery binds itself is
/// its own, whatever the clause calls its columns.
#[test]
fn a_subquery_of_an_item_does_not_read_an_alias_of_the_clause() {
    let db = people();
    let int = |value: i64| Value::Int64(value);
    for language in LANGUAGES {
        // In the body of a list expression it reads the list's variable before
        // an alias of that name, so only `a` is undefined
        undefined(
            &db,
            language,
            "RETURN 26 AS a, [x IN [1] | COUNT { MATCH (n:P) WHERE n.age > a + x }] AS c",
            "a",
        );
        // A subquery in a list expression has no plan yet, so the error is that one
        for (query, expected) in [
            (
                "RETURN 1 AS x, [x IN [20, 30] | COUNT { MATCH (n:P) WHERE n.age > x }] AS c",
                Value::List(vec![int(3), int(1)].into()),
            ),
            (
                "UNWIND [26] AS a RETURN 1 AS b, EXISTS { MATCH (n:P) WHERE \
                 any(x IN [1] WHERE EXISTS { MATCH (m:P) WHERE m.age > a }) } AS c",
                Value::Bool(true),
            ),
        ] {
            match db.execute_language(query, language, None) {
                Ok(result) => {
                    assert_eq!(result.rows(), [[int(1), expected]], "{language} `{query}`");
                }
                Err(error) => assert!(
                    error
                        .to_string()
                        .contains("an EXISTS or COUNT subquery is supported here only when"),
                    "{language} `{query}`: {error}"
                ),
            }
        }
        for body in [
            "COUNT { MATCH (n:P) WHERE n.age > a }",
            "EXISTS { MATCH (n:P) WHERE n.age > a }",
            "NOT EXISTS { MATCH (n:P) WHERE n.age > a }",
            "COUNT { MATCH (n:P {age: a}) } + 1",
            "COUNT { MATCH (n:P) WHERE any(x IN [1] WHERE x < a) }",
            "EXISTS { MATCH (n:P) WHERE any(x IN [1] WHERE EXISTS { MATCH (m:P) WHERE m.age > a }) }",
        ] {
            undefined(&db, language, &format!("RETURN 26 AS a, {body} AS b"), "a");
            undefined(
                &db,
                language,
                &format!("UNWIND [0] AS u WITH 26 AS a, {body} AS b RETURN b"),
                "a",
            );
        }
        for (query, expected) in [
            (
                "UNWIND [26] AS a RETURN 1 AS b, COUNT { MATCH (n:P) WHERE n.age > a } AS c",
                [1, 2],
            ),
            // `a` is the input's, not the alias
            (
                "UNWIND [26] AS a RETURN 1 AS a, COUNT { MATCH (n:P) WHERE n.age > a } AS c",
                [1, 2],
            ),
            // The subquery's own node, list variable, inner node and column
            (
                "RETURN 1 AS n, COUNT { MATCH (n:P) WHERE n.age > 26 } AS c",
                [1, 2],
            ),
            (
                "RETURN 1 AS x, COUNT { MATCH (n:P) WHERE any(x IN [25] WHERE x = n.age) } AS c",
                [1, 1],
            ),
            (
                "RETURN 1 AS m, COUNT { MATCH (n:P) WHERE EXISTS { MATCH (m:P) WHERE m.age > n.age } } AS c",
                [1, 2],
            ),
        ] {
            assert_eq!(
                rows(&db, language, query),
                [expected.map(int)],
                "{language} `{query}`"
            );
        }
    }
    // An EXISTS that looks for an edge does have one, from the list's node
    db.execute("MATCH (a:P {name: 'Alix'}), (b:P {name: 'Gus'}) INSERT (a)-[:K]->(b)")
        .unwrap();
    for language in LANGUAGES {
        let query = "MATCH (q:P) WITH collect(q) AS ps \
                     RETURN 1 AS p, [p IN ps WHERE EXISTS { MATCH (p)-[:K]->() } | p.name] AS l";
        assert_eq!(
            rows(&db, language, query),
            [[int(1), Value::List(vec![Value::from("Alix")].into())]],
            "{language} `{query}`"
        );
    }
    undefined(
        &db,
        "gql",
        "RETURN 26 AS a, VALUE { MATCH (n:P) WHERE n.age > a RETURN count(*) AS c } AS b",
        "a",
    );
    let query = "RETURN 1 AS c, VALUE { MATCH (n:P) RETURN n.age AS c ORDER BY c LIMIT 1 } AS b";
    assert_eq!(rows(&db, "gql", query), [[int(1), int(25)]], "`{query}`");
}

/// A name that a pattern comprehension in a subquery binds is its own too, also where a subquery in
/// the comprehension reads it. Any other name of its projection comes from outside.
#[test]
fn a_pattern_comprehension_in_a_subquery_keeps_its_own_names() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {k: 1}), (b:P {k: 2}), (c:P {k: 3}), (d:P {k: 4}), (a)-[:R]->(b), \
         (a)-[:R]->(c), (b)-[:R]->(c), (b)-[:R]->(d), (d)-[:R]->(a)",
    )
    .unwrap();
    let body = "{ MATCH (n)-->(m) WHERE size([(m)-->(b) | b.k]) > 0 }";
    let counted = [1, 1, 0, 1].map(Value::Int64);
    let found = [true, true, false, true].map(Value::Bool);
    let inner = "COUNT { MATCH (x:P) WHERE size([(x)-->(b) \
                 WHERE EXISTS { MATCH (q:P) WHERE q.k = b.k } | b]) > 0 }";
    for (query, expected) in [
        (
            format!("MATCH (n:P) RETURN n.k AS b, COUNT {body} AS c ORDER BY b"),
            &counted,
        ),
        (
            format!("MATCH (n:P) RETURN n.k AS b, EXISTS {body} AS c ORDER BY b"),
            &found,
        ),
        (
            format!("MATCH (n:P) WITH n.k AS b, COUNT {body} AS c RETURN b, c ORDER BY b"),
            &counted,
        ),
        (
            format!("MATCH (n:P) RETURN n.k AS b, {inner} AS c ORDER BY b"),
            &[3; 4].map(Value::Int64),
        ),
    ] {
        let expected: Vec<Vec<Value>> = (1..)
            .zip(expected)
            .map(|(k, value)| vec![Value::Int64(k), value.clone()])
            .collect();
        assert_eq!(rows(&db, "cypher", &query), expected, "`{query}`");
    }
    undefined(
        &db,
        "cypher",
        "MATCH (n:P) RETURN n.k AS b, \
         COUNT { MATCH (n)-->(m) WHERE size([(m)-->(x) | x.k + b]) > 0 } AS c",
        "b",
    );
}

/// A name that is an alias of the clause and a variable it gets is the
/// variable, whichever item comes first.
#[test]
fn an_item_reads_the_variable_an_alias_of_its_clause_hides() {
    let db = people();
    let pair = |a: i64, b: i64| vec![vec![Value::Int64(a), Value::Int64(b)]];
    for language in LANGUAGES {
        for (query, expected) in [
            ("UNWIND [5] AS a RETURN 1 AS a, a + 1 AS b", pair(1, 6)),
            ("UNWIND [5] AS a RETURN a + 1 AS b, 1 AS a", pair(6, 1)),
            (
                "UNWIND [5] AS a WITH 1 AS a, a + 1 AS b RETURN a, b",
                pair(1, 6),
            ),
            (
                "UNWIND [1] AS a UNWIND [2] AS b RETURN b AS a, a AS b",
                pair(2, 1),
            ),
            (
                "UNWIND [1] AS a UNWIND [2] AS b WITH b AS a, a AS b RETURN a, b",
                pair(2, 1),
            ),
        ] {
            assert_eq!(rows(&db, language, query), expected, "{language} `{query}`");
        }
        // The node keeps its kind under the swapped name: `p` is a number and
        // `n` the node, so a pattern may start from `n` only
        let query = "MATCH (p:P {name: 'Mia'}) WITH p, 1 AS n WITH n AS p, p AS n \
                     MATCH (n) RETURN p, n.age AS age";
        assert_eq!(
            rows(&db, language, query),
            pair(1, 41),
            "{language} `{query}`"
        );
    }
}

/// The places that do read the aliases of a clause.
#[test]
fn what_follows_the_items_reads_their_aliases() {
    let db = people();
    let int = |value: i64| Value::Int64(value);
    for language in LANGUAGES {
        for (query, expected) in [
            (
                "MATCH (p:P) RETURN p.age AS age ORDER BY -age LIMIT 1",
                vec![vec![int(41)]],
            ),
            (
                "MATCH (p:P) WITH p.age AS age WHERE age > 40 RETURN age",
                vec![vec![int(41)]],
            ),
            (
                "MATCH (p:P) WITH p.city AS city, count(*) AS n WHERE n > 1 RETURN city, n",
                vec![vec![Value::from("Amsterdam"), int(2)]],
            ),
            (
                "UNWIND [1] AS a WITH a, a + 1 AS b RETURN b, a + b AS c",
                vec![vec![int(2), int(3)]],
            ),
            // An aggregate's column, which an item over the groups may read
            (
                "MATCH (p:P) RETURN count(*) AS c, c + count(*) AS d",
                vec![vec![int(3), int(6)]],
            ),
        ] {
            assert_eq!(rows(&db, language, query), expected, "{language} `{query}`");
        }
    }
    for (query, expected) in [
        ("LET a = 1, b = a + 1 RETURN b", vec![vec![int(2)]]),
        (
            "LET a = 1, b = a + 1, c = a + b RETURN c",
            vec![vec![int(3)]],
        ),
        ("RETURN 1 AS a NEXT RETURN a + 1 AS b", vec![vec![int(2)]]),
        (
            "MATCH (p:P) RETURN p.city AS city, count(*) AS n GROUP BY city HAVING n > 1",
            vec![vec![Value::from("Amsterdam"), int(2)]],
        ),
        // The grouped rows have the column `c` by the time `d` reads it
        (
            "MATCH (p:P) RETURN p.city AS city, count(*) AS c, c + 1 AS d GROUP BY city \
             ORDER BY city LIMIT 1",
            vec![vec![Value::from("Amsterdam"), int(2), int(3)]],
        ),
    ] {
        assert_eq!(rows(&db, "gql", query), expected, "`{query}`");
    }
    let query = "MATCH (p:P) WITH p.age AS years WHERE p.age > 40 RETURN years";
    assert_eq!(rows(&db, "cypher", query), [[int(41)]], "`{query}`");
    let query = "SELECT a AS x, a + 1 AS b FROM GRAPH_TABLE (MATCH (p:P) COLUMNS (p.age AS a)) \
                 ORDER BY x LIMIT 1";
    assert_eq!(
        rows(&db, "sql-pgq", query),
        [[int(25), int(26)]],
        "`{query}`"
    );
}

/// SPARQL 1.1 18.2.4.4 extends the solutions item by item, so a later item
/// of a SELECT reads an earlier one.
#[test]
fn a_sparql_select_expression_reads_an_earlier_one() {
    let db = GrafeoDB::with_config(Config::in_memory().with_graph_model(GraphModel::Rdf)).unwrap();
    for query in [
        "SELECT (1 AS ?a) (?a + 1 AS ?b) WHERE {}",
        "SELECT (COUNT(*) AS ?a) (?a + 1 AS ?b) WHERE {}",
    ] {
        let integer =
            |text: &str| format!("RdfTerm(\"{text}\"^^<http://www.w3.org/2001/XMLSchema#integer>)");
        assert_eq!(
            format!("{:?}", rows(&db, "sparql", query)),
            format!("[[{}, {}]]", integer("1"), integer("2")),
            "`{query}`"
        );
    }
}
