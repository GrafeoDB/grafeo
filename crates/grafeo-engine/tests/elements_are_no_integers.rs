//! A node or an edge equals only itself, never the integer its id is: not
//! where the integer is written out (`c = 1`), and not where a variable holds
//! it (`c = x`), which once found the node with that id, and deleted it in a
//! statement that ends in `DELETE c`. ISO/IEC 39075 19.3 General Rule 2 a i
//! (with universal comparison) and openCypher: `=` of values of two kinds is
//! false, `<>` true.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main elements_are_no_integers::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// Alix, Gus and Mia (nodes 0 to 2) and two edges (0 and 1), each with its id
/// as the property `k`, so every integer here is the id of some element.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:Person {name: 'Alix', k: 0})-[:KNOWS {k: 0}]->(:Person {name: 'Gus', k: 1})\
         -[:KNOWS {k: 1}]->(:Person {name: 'Mia', k: 2})",
    )
    .unwrap();
    db
}

/// The rows of `query`, each value written out, sorted.
fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<String> {
    let result = db
        .execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
    let mut rows: Vec<String> = result.rows().iter().map(|row| format!("{row:?}")).collect();
    rows.sort();
    rows
}

/// Clauses that bind `x` to the integers 0, 1 and 2, one row each, with the
/// languages that have them.
const INTEGERS: &[(&str, &str)] = &[
    ("gql cypher", "UNWIND [0, 1, 2] AS x"),
    ("gql cypher", "UNWIND range(0, 2) AS x"),
    ("gql cypher", "MATCH (p:Person) WITH p.k AS x"),
    (
        "gql cypher",
        "MATCH (p:Person) WITH collect(p.k) AS ks UNWIND ks AS x",
    ),
    ("gql cypher", "MATCH (p:Person) WITH id(p) AS x"),
    ("gql cypher", "CALL { MATCH (p:Person) RETURN p.k AS x }"),
    ("gql", "MATCH (p:Person) LET x = p.k"),
    ("gql", "FOR x IN [0, 1, 2]"),
];

/// Patterns that bind `e` to a node or an edge after `x` is bound.
const ELEMENTS: &[&str] = &["MATCH (e:Person)", "MATCH ()-[e:KNOWS]->()"];

/// Each language with each clause of [`INTEGERS`] it has and each pattern of
/// [`ELEMENTS`].
fn pairs() -> impl Iterator<Item = (&'static str, String)> {
    ["gql", "cypher"].into_iter().flat_map(|language| {
        INTEGERS
            .iter()
            .filter(move |(languages, _)| languages.contains(language))
            .flat_map(move |(_, integers)| {
                ELEMENTS
                    .iter()
                    .map(move |element| (language, format!("{integers} {element}")))
            })
    })
}

#[test]
fn an_element_equals_no_integer_a_variable_holds() {
    let db = people();
    for (language, pair) in pairs() {
        for condition in [
            "e = x",
            "x = e",
            "e IN [x]",
            "x IN [e]",
            "NOT e <> x",
            "CASE WHEN e = x THEN true ELSE false END",
            "CASE e WHEN x THEN true ELSE false END",
            "CASE x WHEN e THEN true ELSE false END",
            "nullif(e, x) IS NULL",
            "e = coalesce(null, x)",
            "e = CASE WHEN true THEN x ELSE null END",
            "e = reduce(sum = 0, y IN [x] | sum + y)",
            "any(y IN [0, 1, 2] WHERE y = e)",
            "EXISTS { MATCH (m:Person) WHERE m = x }",
        ] {
            let query = format!("{pair} WHERE {condition} RETURN x");
            assert_eq!(
                rows(&db, language, &query),
                Vec::<String>::new(),
                "{language}: {query}"
            );
        }
        let all = rows(&db, language, &format!("{pair} RETURN x"));
        for condition in ["e <> x", "NOT e = x", "NOT e IN [x]", "NOT x IN [e]"] {
            let query = format!("{pair} WHERE {condition} RETURN x");
            assert_eq!(rows(&db, language, &query), all, "{language}: {query}");
        }
    }
}

/// A list's nodes are not the integers beside them, and equal themselves.
#[test]
fn an_item_of_a_list_with_both_equals_only_its_own_kind() {
    let db = people();
    for language in ["gql", "cypher"] {
        let items = "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->() UNWIND [a, r, 0, 1, 2] AS x";
        for (pattern, read) in [
            ("MATCH (e:Person) WHERE e = x", "RETURN e.name AS n"),
            ("MATCH ()-[e:KNOWS]->(b) WHERE e = x", "RETURN b.name AS n"),
        ] {
            let query = format!("{items} {pattern} {read}");
            assert_eq!(rows(&db, language, &query).len(), 1, "{language}: {query}");
        }
    }
}

/// The statement that lost a node, and its forms for an edge and a SET.
#[test]
fn a_write_after_a_comparison_with_an_integer_writes_nothing() {
    let graph = |db: &GrafeoDB| {
        [
            rows(db, "cypher", "MATCH (n) RETURN properties(n) AS p"),
            rows(db, "cypher", "MATCH ()-[r]->() RETURN properties(r) AS p"),
        ]
    };
    for (language, pair) in pairs() {
        for write in ["DETACH DELETE e", "SET e.seen = 1", "REMOVE e.k"] {
            let db = people();
            let before = graph(&db);
            let query = format!("{pair} WHERE e = x {write}");
            rows(&db, language, &query);
            assert_eq!(graph(&db), before, "{language}: {query}");
        }
    }
}

/// DISTINCT, grouping and the set operations keep an element and the integer
/// of its id apart.
#[test]
fn an_element_and_the_integer_of_its_id_are_two_values() {
    let db = people();
    let mixed = "MATCH (a:Person {name: 'Alix'}) UNWIND [a, 0, a, 0] AS x";
    for (language, query, count) in [
        ("gql cypher", format!("{mixed} RETURN DISTINCT x"), 2),
        ("gql cypher", format!("{mixed} WITH DISTINCT x RETURN x"), 2),
        ("gql cypher", format!("{mixed} RETURN x, count(*) AS n"), 2),
        (
            "gql cypher",
            "MATCH (a:Person) RETURN a AS x UNION UNWIND [0, 1, 2] AS x RETURN x".into(),
            6,
        ),
        (
            "gql cypher",
            "CALL { MATCH (a:Person) RETURN a AS x UNION UNWIND [0, 1, 2] AS x RETURN x } RETURN x"
                .into(),
            6,
        ),
        (
            "gql cypher",
            "CALL { MATCH ()-[r]->() RETURN r AS x UNION MATCH (a:Person) RETURN a AS x } RETURN x"
                .into(),
            5,
        ),
        (
            "gql",
            "MATCH (a:Person) RETURN a AS x INTERSECT FOR x IN [0, 1, 2] RETURN x".into(),
            0,
        ),
        (
            "gql",
            "MATCH (a:Person) RETURN a AS x EXCEPT FOR x IN [0, 1, 2] RETURN x".into(),
            3,
        ),
        (
            "gql",
            "CALL { MATCH (a:Person) RETURN a AS x INTERSECT FOR x IN [0, 1, 2] RETURN x } RETURN x"
                .into(),
            0,
        ),
        (
            "gql",
            "CALL { MATCH (a:Person) RETURN a AS x EXCEPT FOR x IN [0, 1, 2] RETURN x } RETURN x"
                .into(),
            3,
        ),
    ] {
        for language in language.split(' ') {
            assert_eq!(rows(&db, language, &query).len(), count, "{language}: {query}");
        }
    }
}

/// A form that picks one of its parts gives the node it picked, which equals
/// that node and no edge of its id.
#[test]
fn a_picked_element_equals_only_itself() {
    let db = people();
    let pattern = "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b)";
    for language in ["gql", "cypher"] {
        for picked in ["coalesce(null, a)", "CASE WHEN b.k = 1 THEN a ELSE b END"] {
            for (condition, count) in [
                (format!("a = {picked}"), 1),
                (format!("b = {picked}"), 0),
                (format!("r = {picked}"), 0),
                (format!("r <> {picked}"), 1),
                (format!("{picked} IN [0, 1, 2]"), 0),
            ] {
                let query = format!("{pattern} WHERE {condition} RETURN a.name");
                assert_eq!(
                    rows(&db, language, &query).len(),
                    count,
                    "{language}: {query}"
                );
            }
        }
    }
}

/// A node kept inside a list of a mixed list is still that node: a write to
/// every other node leaves it.
#[test]
fn a_write_to_all_but_a_listed_node_keeps_it() {
    for language in ["gql", "cypher"] {
        for condition in [
            "c <> l[0]",
            "NOT c = l[0]",
            "NOT c IN l",
            "NOT any(x IN l WHERE x = c)",
        ] {
            let db = people();
            let query = format!(
                "MATCH (s:Person {{name: 'Gus'}}) UNWIND [[s], 'y'] AS l WITH l LIMIT 1 \
                 MATCH (c:Person) WHERE {condition} DETACH DELETE c"
            );
            rows(&db, language, &query);
            assert_eq!(
                rows(&db, language, "MATCH (n) RETURN n.name AS name"),
                rows(&db, language, "UNWIND ['Gus'] AS name RETURN name"),
                "{language}: {query}"
            );
        }
    }
}

/// An integer in a list of a mixed list is no node, so the delete finds none.
#[test]
fn an_integer_in_a_listed_list_meets_no_node() {
    for language in ["gql", "cypher"] {
        let db = people();
        rows(
            &db,
            language,
            "UNWIND [[1], 'y'] AS l WITH l LIMIT 1 MATCH (c:Person) WHERE c = l[0] DETACH DELETE c",
        );
        assert_eq!(
            rows(&db, language, "MATCH (n) RETURN n.name AS name").len(),
            3,
            "{language}"
        );
    }
}

/// `<` between a node or an edge and an integer is null in Cypher and, in
/// GQL, answers by the order across kinds, where every node and edge is below
/// every number (ISO/IEC 39075 19.3 General Rule 2 with GA04), also where a
/// variable holds the integer or a list the node: never by the id.
#[test]
fn an_element_is_below_every_integer_in_gql_and_unordered_in_cypher() {
    let db = people();
    for (language, pair) in pairs() {
        for operator in ["<", "<=", ">", ">="] {
            for (left, right) in [("e", "x"), ("x", "e"), ("head([e])", "x"), ("e", "1")] {
                let query = format!("{pair} RETURN DISTINCT {left} {operator} {right} AS v");
                let found = db
                    .execute_language(&query, language, None)
                    .unwrap_or_else(|error| panic!("{query}: {error}"));
                let expected = if language == "cypher" {
                    Value::Null
                } else {
                    Value::Bool((left == "x") == operator.starts_with('>'))
                };
                assert_eq!(found.rows(), [[expected]], "{query}");
            }
        }
    }
}

/// Two forms that take the node or edge `e` of a row, or a plain 1 where the
/// row has none: 1 is also the id of a node and of an edge.
const PICKED: &[&str] = &["coalesce(e, 1)", "CASE WHEN e IS NULL THEN 1 ELSE e END"];

/// The one column `form` gives for Alix, Gus and Mia, where `e` is the next
/// person (Gus, Mia, none) or, with `edges`, the edge to them (0, 1, none).
fn picked_column(language: &str, edges: bool, form: &str) -> Vec<Value> {
    let pattern = if edges {
        "-[e:KNOWS]->()"
    } else {
        "-[:KNOWS]->(e)"
    };
    let query = format!(
        "MATCH (s:Person) OPTIONAL MATCH (s){pattern} \
         WITH s.k AS k, e RETURN k, {form} AS v ORDER BY k"
    );
    let result = people()
        .execute_language(&query, language, None)
        .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
    result.rows().iter().map(|row| row[1].clone()).collect()
}

/// What reads a picked part reads the part the row took: the node or the edge
/// where it took one, and the plain 1, which is no node and no edge, where it
/// took that.
#[test]
fn a_picked_part_is_read_as_what_the_row_took() {
    let no = || Value::Null;
    let yes = |answer: bool| Value::Bool(answer);
    let person = || Value::List(vec![Value::from("Person")].into());
    let keys = |names: &[&str]| Value::List(names.iter().map(|&name| name.into()).collect());
    for picked in PICKED {
        for (languages, edges, form, expected) in [
            (
                "gql cypher",
                false,
                format!("id({picked})"),
                [1.into(), 2.into(), no()],
            ),
            (
                "gql cypher",
                true,
                format!("id({picked})"),
                [0.into(), 1.into(), no()],
            ),
            (
                "gql cypher",
                false,
                format!("elementId({picked})"),
                ["n:1".into(), "n:2".into(), no()],
            ),
            (
                "gql cypher",
                false,
                format!("labels({picked})"),
                [person(), person(), no()],
            ),
            (
                "gql cypher",
                true,
                format!("type({picked})"),
                ["KNOWS".into(), "KNOWS".into(), no()],
            ),
            (
                "gql cypher",
                false,
                format!("keys(properties({picked}))"),
                [keys(&["k", "name"]), keys(&["k", "name"]), no()],
            ),
            (
                "gql cypher",
                false,
                format!("({picked})['name']"),
                ["Gus".into(), "Mia".into(), no()],
            ),
            (
                "gql",
                false,
                format!("{picked} IS TYPED NODE"),
                [yes(true), yes(true), yes(false)],
            ),
            (
                "gql",
                true,
                format!("{picked} IS TYPED EDGE"),
                [yes(true), yes(true), yes(false)],
            ),
            (
                "gql",
                false,
                format!("{picked} IS TYPED INT64"),
                [yes(false), yes(false), yes(true)],
            ),
            (
                "gql cypher",
                false,
                format!("{picked} IN [0, 1]"),
                [yes(false), yes(false), yes(true)],
            ),
            (
                "gql cypher",
                false,
                format!("1 IN [{picked}]"),
                [yes(false), yes(false), yes(true)],
            ),
            (
                "gql cypher",
                true,
                format!("{picked} = 1"),
                [yes(false), yes(false), yes(true)],
            ),
            (
                "gql cypher",
                true,
                format!("{picked} <> 1"),
                [yes(true), yes(true), yes(false)],
            ),
            (
                "gql cypher",
                false,
                format!("nullif({picked}, 1) IS NULL"),
                [yes(false), yes(false), yes(true)],
            ),
        ] {
            for language in languages.split(' ') {
                assert_eq!(
                    picked_column(language, edges, &form),
                    expected,
                    "{language}: {form}, edges: {edges}"
                );
            }
        }
    }
}

/// A picked part keeps its kind in a list: a plain 1 in it is no node.
#[test]
fn a_picked_part_in_a_list_is_read_as_what_the_row_took() {
    for picked in PICKED {
        for language in ["gql", "cypher"] {
            let form = format!("[x IN [{picked}] | x.name]");
            assert_eq!(
                picked_column(language, false, &form),
                ["Gus".into(), "Mia".into(), Value::Null]
                    .map(|name| Value::List(vec![name].into())),
                "{language}: {form}"
            );
        }
    }
}

/// Beside a string the part the row took decides: a name is joined, a node is
/// refused, and a CASE that takes no part is a null.
#[test]
fn a_picked_part_beside_a_string_is_what_the_row_took() {
    let db = people();
    for (language, operator) in [("gql", "||"), ("gql", "+"), ("cypher", "+")] {
        for (form, expected) in [
            ("coalesce(n.name, n)", Value::from("Alixx")),
            ("CASE WHEN n.k = 0 THEN n.name ELSE n END", "Alixx".into()),
            ("CASE WHEN n.k = 1 THEN n END", Value::Null),
        ] {
            let query = format!("MATCH (n:Person {{k: 0}}) RETURN {form} {operator} 'x' AS v");
            let result = db.execute_language(&query, language, None).unwrap();
            assert_eq!(result.rows()[0][0], expected, "{language}: {query}");
        }
        for form in [
            "coalesce(n.nick, n)",
            "CASE WHEN n.k = 1 THEN n.name ELSE n END",
        ] {
            let query = format!("MATCH (n:Person {{k: 0}}) RETURN {form} {operator} 'x' AS v");
            let error = db.execute_language(&query, language, None).unwrap_err();
            assert!(
                error.to_string().contains("of a node and a string"),
                "{language}: {query}: {error}"
            );
        }
    }
}
