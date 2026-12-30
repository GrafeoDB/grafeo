//! A list of numbers equals the vector it would be stored as: `=`, `<>`, `IN`, a property map in
//! a pattern, `MERGE`, a join and the direct lookup find a value written either way. A program may
//! hold an embedding as a list while the graph holds the vector, because a vector index converts
//! what is written, or because an earlier release of the Python package stored lists of floats as
//! vectors.
//!
//! Each case is asked with the property stored as a list and as a vector, with and without a
//! property index, since each of those reads takes its own route to the comparison.
//! The last section asks a file the released Python package 0.6.4 wrote, which holds vectors where
//! the program wrote lists.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main list_equals_vector::
//! ```

use std::collections::HashMap;

use std::path::Path;

use grafeo_common::types::{Decimal, NodeId, PropertyKey, Value};
use grafeo_common::utils::error::{ConstraintKind, Error};
use grafeo_engine::GrafeoDB;

/// 19.99 and 0.1 have other digits in 32 bits, 5.25 has the same.
const NUMBERS: [f64; 3] = [19.99, 5.25, 0.1];

fn list(numbers: &[f64]) -> Value {
    Value::List(numbers.iter().map(|n| Value::Float64(*n)).collect())
}

fn decimals(digits: &[&str]) -> Value {
    let decimal = |digits: &&str| Value::Decimal(Decimal::parse(digits).unwrap());
    Value::List(digits.iter().map(decimal).collect())
}

fn vector(numbers: &[f32]) -> Value {
    Value::Vector(numbers.into())
}

/// The two forms of `NUMBERS`, with a name for a failure.
fn forms() -> [(&'static str, Value); 2] {
    [
        ("list", list(&NUMBERS)),
        ("vector", vector(&[19.99, 5.25, 0.1])),
    ]
}

/// The lists and vectors that `NUMBERS` does not equal: another number, one too few and one too
/// many, in both forms.
fn others() -> Vec<Value> {
    vec![
        list(&[19.99, 5.25, 0.2]),
        list(&[19.99, 5.25]),
        list(&[19.99, 5.25, 0.1, 0.0]),
        vector(&[19.99, 5.25, 0.2]),
        vector(&[19.99, 5.25]),
    ]
}

fn with(name: &str, value: &Value) -> HashMap<String, Value> {
    HashMap::from([(name.to_string(), value.clone())])
}

/// A graph with `:Doc {name: 'Alix'}` holding `stored`, and `:Doc {name: 'Gus'}` holding another
/// vector.
fn graph(stored: &Value, indexed: bool) -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    if indexed {
        db.create_property_index("emb").unwrap();
    }
    db.execute_with_params("INSERT (:Doc {name: 'Alix', emb: $v})", with("v", stored))
        .unwrap();
    db.execute("INSERT (:Doc {name: 'Gus', emb: vector([1.0, 2.0, 3.0])})")
        .unwrap();
    db
}

/// The names a query returns, sorted.
fn names(db: &GrafeoDB, query: &str, value: &Value) -> Vec<String> {
    let result = db
        .execute_with_params(query, with("v", value))
        .unwrap_or_else(|error| panic!("`{query}` with {value:?}: {error}"));
    let mut names: Vec<String> = result
        .rows()
        .iter()
        .map(|row| match &row[0] {
            Value::String(name) => name.to_string(),
            other => panic!("a name, not {other:?}"),
        })
        .collect();
    names.sort();
    names
}

/// Runs `check` for each stored form, with and without a property index.
fn each_graph(check: impl Fn(&GrafeoDB, &str)) {
    for (form, stored) in forms() {
        for indexed in [false, true] {
            let what = format!("stored as a {form}, indexed: {indexed}");
            check(&graph(&stored, indexed), &what);
        }
    }
}

#[test]
fn equality_finds_either_form() {
    each_graph(|db, what| {
        for query in [
            "MATCH (d:Doc) WHERE d.emb = $v RETURN d.name",
            "MATCH (d:Doc) WHERE $v = d.emb RETURN d.name",
            "MATCH (d:Doc {emb: $v}) RETURN d.name",
            "MATCH (d:Doc) WHERE d.emb IN [$v] RETURN d.name",
            "MATCH (d:Doc) WHERE d.name = 'Alix' AND NOT d.emb <> $v RETURN d.name",
        ] {
            for (form, value) in forms() {
                assert_eq!(
                    names(db, query, &value),
                    ["Alix"],
                    "{what}: `{query}`, {form}"
                );
            }
            for value in others() {
                assert_eq!(
                    names(db, query, &value),
                    Vec::<String>::new(),
                    "{what}: `{query}`, {value:?}"
                );
            }
        }
    });
}

#[test]
fn inequality_leaves_out_either_form() {
    each_graph(|db, what| {
        let query = "MATCH (d:Doc) WHERE d.emb <> $v RETURN d.name";
        for (form, value) in forms() {
            assert_eq!(names(db, query, &value), ["Gus"], "{what}: {form}");
        }
        assert_eq!(names(db, query, &list(&[0.5])), ["Alix", "Gus"], "{what}");
    });
}

/// A list literal in the query is the same value as the parameter.
#[test]
fn a_literal_finds_either_form() {
    each_graph(|db, what| {
        for query in [
            "MATCH (d:Doc) WHERE d.emb = [19.99, 5.25, 0.1] RETURN d.name",
            "MATCH (d:Doc {emb: [19.99e0, 5.25, 0.1]}) RETURN d.name",
            "MATCH (d:Doc) WHERE d.emb = vector([19.99, 5.25, 0.1]) RETURN d.name",
        ] {
            assert_eq!(
                names(db, query, &Value::Null),
                ["Alix"],
                "{what}: `{query}`"
            );
        }
    });
}

/// A long `IN` list, where a list of numbers or texts would be asked as a set.
#[test]
fn a_long_in_list_finds_either_form() {
    each_graph(|db, what| {
        for (form, value) in forms() {
            let mut items: Vec<Value> = (0..200).map(|n| list(&[f64::from(n), 0.5])).collect();
            items.push(value);
            assert_eq!(
                names(
                    db,
                    "MATCH (d:Doc) WHERE d.emb IN $v RETURN d.name",
                    &Value::List(items.into())
                ),
                ["Alix"],
                "{what}: {form}"
            );
        }
    });
}

/// Integers and decimals count as the 32-bit float they are stored as.
#[test]
fn numbers_of_every_kind_equal_the_vector() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Doc {name: 'Mia', emb: vector([1.0, 2.5, 0.0])})")
        .unwrap();
    for query in [
        "MATCH (d:Doc) WHERE d.emb = [1, 2.5, 0] RETURN d.name",
        "MATCH (d:Doc) WHERE d.emb = [1e0, 2.5e0, 0e0] RETURN d.name",
        "MATCH (d:Doc {emb: [1, 2.5e0, 0.0]}) RETURN d.name",
    ] {
        assert_eq!(names(&db, query, &Value::Null), ["Mia"], "`{query}`");
    }
    for query in [
        "MATCH (d:Doc) WHERE d.emb = [1, 2.5, 'Prague'] RETURN d.name",
        "MATCH (d:Doc) WHERE d.emb = [] RETURN d.name",
        "MATCH (d:Doc) WHERE d.emb = '[1.0, 2.5, 0.0]' RETURN d.name",
    ] {
        assert!(names(&db, query, &Value::Null).is_empty(), "`{query}`");
    }
}

/// Two lists compare by their 64-bit numbers, although each equals the same vector.
#[test]
fn two_lists_still_compare_by_their_own_digits() {
    let db = graph(&list(&NUMBERS), false);
    let near = list(&[f64::from(19.99_f32), 5.25, f64::from(0.1_f32)]);
    let query = "MATCH (d:Doc) WHERE d.emb = $v RETURN d.name";
    assert_eq!(names(&db, query, &near), Vec::<String>::new());
    let db = graph(&vector(&[19.99, 5.25, 0.1]), false);
    assert_eq!(names(&db, query, &near), ["Alix"]);
}

#[test]
fn merge_finds_either_form() {
    each_graph(|db, what| {
        for (form, value) in forms() {
            db.execute_with_params("MERGE (:Doc {emb: $v})", with("v", &value))
                .unwrap();
            assert_eq!(db.node_count().unwrap(), 2, "{what}: MERGE with the {form}");
        }
        // Another value makes a node, once.
        for _ in 0..2 {
            db.execute_with_params("MERGE (:Doc {emb: $v})", with("v", &list(&[19.99, 5.25])))
                .unwrap();
            assert_eq!(
                db.node_count().unwrap(),
                3,
                "{what}: MERGE with another list"
            );
        }
    });
}

/// One statement that merges a value in both forms makes one node.
#[test]
fn merge_of_both_forms_in_one_statement_makes_one_node() {
    for indexed in [false, true] {
        let db = GrafeoDB::new_in_memory();
        if indexed {
            db.create_property_index("emb").unwrap();
        }
        let rows = Value::List(forms().into_iter().map(|(_, value)| value).collect());
        db.execute_with_params("UNWIND $v AS v MERGE (:Doc {emb: v})", with("v", &rows))
            .unwrap();
        assert_eq!(db.node_count().unwrap(), 1, "indexed: {indexed}");
    }
}

#[test]
fn a_join_pairs_a_list_with_its_vector() {
    let db = GrafeoDB::new_in_memory();
    for (name, value) in forms() {
        db.execute_with_params(
            &format!("INSERT (:Left {{name: '{name}', emb: $v}}), (:Right {{emb: $v}})"),
            with("v", &value),
        )
        .unwrap();
    }
    db.execute("INSERT (:Left {name: 'other', emb: [1.0, 2.0]}), (:Right {emb: [2.0, 1.0]})")
        .unwrap();
    assert_eq!(
        names(
            &db,
            "MATCH (l:Left), (r:Right) WHERE l.emb = r.emb RETURN l.name",
            &Value::Null
        ),
        ["list", "list", "vector", "vector"]
    );
}

/// `<`, `<=`, `>` and `>=` between a list and a vector are null, for equal ones, others, an empty
/// list and a list of strings; inside two lists the first two items that are not equal decide.
#[test]
fn a_list_and_a_vector_have_no_order() {
    let db = GrafeoDB::new_in_memory();
    let truth = |language: &str, query: &str, parameters: HashMap<String, Value>| {
        db.execute_language(query, language, Some(parameters))
            .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
            .rows()[0][0]
            .clone()
    };
    let nested = |first: i64, second: Value| {
        Value::List(vec![Value::Int64(first), Value::List(vec![second].into())].into())
    };
    let strings = Value::List(vec![Value::from("m")].into());
    let mut lists = vec![list(&NUMBERS), list(&[]), strings];
    lists.extend(others().into_iter().filter(|v| matches!(v, Value::List(_))));
    for language in ["gql", "cypher"] {
        for op in ["<", "<=", ">", ">="] {
            for a in &lists {
                for (left, right) in [("$a", "$b"), ("$b", "$a")] {
                    let query = format!("RETURN {left} {op} {right} AS r");
                    let mut parameters = with("a", a);
                    parameters.extend(with("b", &vector(&[19.99, 5.25, 0.1])));
                    assert_eq!(
                        truth(language, &query, parameters),
                        Value::Null,
                        "{language} `{query}` with {a:?}"
                    );
                }
            }
        }
        for (a, b, less) in [
            (1, 2, Value::Bool(true)),
            (2, 1, Value::Bool(false)),
            (1, 1, Value::Null),
        ] {
            let mut parameters = with("a", &nested(a, list(&[5.0])));
            parameters.extend(with("b", &nested(b, vector(&[1.0]))));
            assert_eq!(
                truth(language, "RETURN $a < $b AS r", parameters),
                less,
                "{language}: [{a}, [[5.0]]] < [{b}, [vector([1.0])]]"
            );
        }
    }
}

/// A range over a column of both forms finds those of the bound's form only, and so does its `NOT`.
#[test]
fn a_range_finds_the_form_of_its_bound() {
    for indexed in [false, true] {
        let db = GrafeoDB::new_in_memory();
        if indexed {
            db.create_property_index("emb").unwrap();
        }
        db.execute("INSERT (:Doc {name: 'Alix', emb: [2, 3]}), (:Doc {name: 'Gus', emb: [0]})")
            .unwrap();
        db.execute("INSERT (:Doc {name: 'Mia', emb: vector([2.0, 3.0])})")
            .unwrap();
        let bound = Value::List(vec![Value::Int64(1)].into());
        for (condition, found) in [
            ("d.emb > $v", "Alix"),
            ("d.emb >= $v", "Alix"),
            ("d.emb < $v", "Gus"),
            ("d.emb <= $v", "Gus"),
            ("NOT d.emb > $v", "Gus"),
            ("NOT d.emb < $v", "Alix"),
        ] {
            let query = format!("MATCH (d:Doc) WHERE {condition} RETURN d.name");
            assert_eq!(
                names(&db, &query, &bound),
                [found],
                "indexed: {indexed}: `{query}`"
            );
        }
    }
}

/// `ORDER BY`, `min`, `max`, `DISTINCT` and grouping keep the two forms apart: lists first.
#[test]
fn sorting_and_grouping_keep_the_two_forms_apart() {
    let db = GrafeoDB::new_in_memory();
    for (name, value) in [
        ("Alix", vector(&[1.0, 2.0])),
        ("Gus", list(&[9.0])),
        ("Mia", vector(&[0.5])),
        ("Jules", list(&[1.0, 2.0])),
    ] {
        db.execute_with_params(
            &format!("INSERT (:Doc {{name: '{name}', emb: $v}})"),
            with("v", &value),
        )
        .unwrap();
    }
    for language in ["gql", "cypher"] {
        let rows = |query: &str| {
            db.execute_language(query, language, None)
                .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
                .rows()
                .to_vec()
        };
        let sorted = |order: &str| {
            rows(&format!(
                "MATCH (d:Doc) RETURN d.name ORDER BY d.emb{order}"
            ))
            .into_iter()
            .map(|row| row[0].clone())
            .collect::<Vec<_>>()
        };
        let up = ["Jules", "Gus", "Mia", "Alix"].map(Value::from);
        assert_eq!(sorted(""), up, "{language}");
        let down = ["Alix", "Mia", "Gus", "Jules"].map(Value::from);
        assert_eq!(sorted(" DESC"), down, "{language}");
        assert_eq!(
            rows("MATCH (d:Doc) RETURN min(d.emb), max(d.emb)"),
            [[list(&[1.0, 2.0]), vector(&[1.0, 2.0])]],
            "{language}"
        );
        for query in [
            "MATCH (d:Doc) RETURN DISTINCT d.emb",
            "MATCH (d:Doc) RETURN d.emb, count(*)",
        ] {
            assert_eq!(rows(query).len(), 4, "{language} `{query}`");
        }
    }
}

#[test]
fn a_direct_lookup_finds_either_form() {
    each_graph(|db, what| {
        for (form, value) in forms() {
            let found = db.find_nodes_by_property("emb", &value).unwrap();
            assert_eq!(found.len(), 1, "{what}: {form}: {found:?}");
        }
        for value in others() {
            let found = db.find_nodes_by_property("emb", &value).unwrap();
            assert!(found.is_empty(), "{what}: {value:?}: {found:?}");
        }
    });
}

/// A list of lists, where each inner one may be the vector, of integers too: `=` and the direct
/// lookup find the same nodes.
#[test]
fn a_direct_lookup_finds_a_list_or_a_vector_inside_a_list() {
    let whole = |numbers: [i64; 2]| Value::List(numbers.map(Value::Int64).to_vec().into());
    let of = |items: &[Value]| Value::List(items.to_vec().into());
    let forms = [
        of(&[whole([1, 2]), whole([3, 4])]),
        of(&[list(&[1.0, 2.0]), list(&[3.0, 4.0])]),
        of(&[vector(&[1.0, 2.0]), vector(&[3.0, 4.0])]),
        of(&[vector(&[1.0, 2.0]), whole([3, 4])]),
        of(&[list(&[1.0, 2.0]), vector(&[3.0, 4.0])]),
    ];
    let others = [
        of(&[whole([1, 2])]),
        of(&[vector(&[1.0, 2.0])]),
        of(&[vector(&[1.0, 2.0]), vector(&[3.0, 5.0])]),
        of(&[whole([1, 2]), whole([3, 5])]),
    ];
    let holds_vector = |value: &Value| format!("{value:?}").contains("Vector");
    for stored in &forms {
        for indexed in [false, true] {
            let db = graph(stored, indexed);
            for value in &forms {
                // Two lists without a vector are one value only when their numbers are
                if !holds_vector(stored) && !holds_vector(value) && stored != value {
                    continue;
                }
                let what = format!("stored {stored:?}, indexed: {indexed}, {value:?}");
                assert_eq!(
                    db.find_nodes_by_property("emb", value).unwrap().len(),
                    1,
                    "{what}"
                );
                let query = "MATCH (d:Doc) WHERE d.emb = $v RETURN d.name";
                assert_eq!(names(&db, query, value), ["Alix"], "{what}");
            }
            for value in &others {
                let found = db.find_nodes_by_property("emb", value).unwrap();
                assert!(found.is_empty(), "stored {stored:?}: {value:?}: {found:?}");
            }
        }
    }
}

/// A value stored, one looked up, and whether `=` finds them equal: two lists are compared as they
/// are, also beside a list that stands opposite a vector (0.1 and 0.10000000149011612 are one
/// number only in 32 bits), and a null stays a null.
fn beside_a_vector() -> [(Value, Value, bool); 5] {
    let map = |a: &Value, b: &Value| {
        let entries =
            [("a", a), ("b", b)].map(|(key, value)| (PropertyKey::new(key), value.clone()));
        Value::Map(std::sync::Arc::new(entries.into_iter().collect()))
    };
    let (one, in_a_vector) = (list(&[1.0]), vector(&[1.0]));
    let (exact, rounded) = (list(&[0.1]), list(&[0.100_000_001_490_116_12]));
    let with_null = |value: &Value| Value::List(vec![Value::Null, value.clone()].into());
    [
        (map(&exact, &in_a_vector), map(&rounded, &one), false),
        (map(&rounded, &one), map(&exact, &in_a_vector), false),
        (map(&exact, &in_a_vector), map(&exact, &one), true),
        (map(&exact, &one), map(&exact, &in_a_vector), true),
        (with_null(&in_a_vector), with_null(&one), true),
    ]
}

#[test]
fn a_direct_lookup_compares_the_other_lists_of_a_map_exactly() {
    for (stored, value, equal) in beside_a_vector() {
        for indexed in [false, true] {
            let db = graph(&stored, indexed);
            let found = db.find_nodes_by_property("emb", &value).unwrap();
            assert_eq!(
                found.len(),
                usize::from(equal),
                "stored {stored:?}, indexed: {indexed}, {value:?}"
            );
        }
    }
}

/// A UNIQUE rule takes two maps as one value where `=` does, written under it or before it.
#[test]
fn a_unique_rule_compares_the_other_lists_of_a_map_exactly() {
    const RULE: &str = "CREATE CONSTRAINT one_emb FOR (d:Doc) ON (d.emb) UNIQUE";
    let write = "INSERT (:Doc {name: 'Mia', emb: $v})";
    // To a rule every NaN is one, in one form; between the two forms it is equal to nothing.
    let (listed, in_a_vector) = (list(&[f64::NAN]), vector(&[f32::NAN]));
    let not_a_number = [
        (listed.clone(), listed.clone(), true),
        (in_a_vector.clone(), in_a_vector.clone(), true),
        (listed.clone(), in_a_vector.clone(), false),
        (in_a_vector, listed, false),
    ];
    for (stored, value, equal) in beside_a_vector().into_iter().chain(not_a_number) {
        let what = format!("stored {stored:?}, {value:?}");
        let db = graph(&stored, false);
        db.execute(RULE).unwrap();
        assert_eq!(
            db.execute_with_params(write, with("v", &value)).is_err(),
            equal,
            "{what}"
        );
        let db = graph(&stored, false);
        db.execute_with_params(write, with("v", &value)).unwrap();
        assert_eq!(db.execute(RULE).is_err(), equal, "{what}, the rule after");
    }
}

/// SQL/PGQ refuses to compare two kinds (22G04); a list and a vector are comparable.
#[cfg(feature = "sql-pgq")]
#[test]
fn sql_pgq_compares_a_list_with_a_vector() {
    each_graph(|db, what| {
        for (form, value) in forms() {
            let result = db
                .execute_sql_with_params(
                    "SELECT * FROM GRAPH_TABLE (MATCH (d:Doc) WHERE d.emb = $v COLUMNS (d.name AS name))",
                    with("v", &value),
                )
                .unwrap_or_else(|error| panic!("{what}: {form}: {error}"));
            assert_eq!(result.rows().len(), 1, "{what}: {form}");
        }
    });
}

#[cfg(feature = "cypher")]
#[test]
fn cypher_finds_either_form() {
    each_graph(|db, what| {
        for (form, value) in forms() {
            for query in [
                "MATCH (d:Doc) WHERE d.emb = $v RETURN d.name",
                "MATCH (d:Doc {emb: $v}) RETURN d.name",
            ] {
                let result = db
                    .execute_cypher_with_params(query, with("v", &value))
                    .unwrap();
                assert_eq!(result.rows().len(), 1, "{what}: `{query}`, {form}");
            }
        }
    });
}

/// A distance function takes a list as the vector, as a constant and per row.
#[test]
fn distances_are_the_same_for_a_list_and_a_vector() {
    each_graph(|db, what| {
        for function in [
            "cosine_similarity",
            "euclidean_distance",
            "dot_product",
            "manhattan_distance",
        ] {
            let of = |argument: &str, value: &Value| {
                let query =
                    format!("MATCH (d:Doc {{name: 'Alix'}}) RETURN {function}(d.emb, {argument})");
                db.execute_with_params(&query, with("v", value))
                    .unwrap_or_else(|error| panic!("{what}: `{query}`: {error}"))
                    .rows()[0][0]
                    .clone()
            };
            let expected = of("$v", &vector(&[0.3, 0.1, 0.7]));
            assert!(
                matches!(expected, Value::Float64(_)),
                "{what}: {function}: {expected:?}"
            );
            assert_eq!(
                of("$v", &list(&[0.3, 0.1, 0.7])),
                expected,
                "{what}: {function}"
            );
            assert_eq!(
                of("[0.3, 0.1, 0.7]", &Value::Null),
                expected,
                "{what}: {function}"
            );
        }
    });
}

// A file the Python package 0.6.4 wrote (tests/fixtures/released/write_float_lists.py). Its nodes
// by id: :Doc Alix, :Reading Gus, :Event Mia, :Event Jules, :Item Django. `emb`, `row`, `tag` and
// `meta.row` were written as lists of floats and are vectors; `at` is a list of integers.

const ALIX: NodeId = NodeId::new(0);
const GUS: NodeId = NodeId::new(1);
const JULES: NodeId = NodeId::new(3);
const DJANGO: NodeId = NodeId::new(4);

/// Runs `check` on a copy of the file, with and without property indexes.
fn each_copy_of_the_released_file(check: impl Fn(&GrafeoDB, &str)) {
    for indexed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("float-lists.grafeo");
        let released = "tests/fixtures/released/0.6.4/float-lists.grafeo";
        std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join(released), &path).unwrap();
        let db = GrafeoDB::open(&path).unwrap();
        if indexed {
            for property in ["emb", "row", "tag", "meta", "at"] {
                db.create_property_index(property).unwrap();
            }
        }
        check(&db, &format!("the file of 0.6.4, indexed: {indexed}"));
        db.close().unwrap();
    }
}

fn map(entries: &[(&str, Value)]) -> Value {
    Value::Map(std::sync::Arc::new(
        entries
            .iter()
            .map(|(key, value)| (PropertyKey::from(*key), value.clone()))
            .collect(),
    ))
}

fn timestamps(first: i64) -> Value {
    Value::List(vec![Value::Int64(first), Value::Int64(7)].into())
}

/// The constraint refuses the statement, with the list of the row it holds as a vector.
fn assert_refused(db: &GrafeoDB, query: &str, value: &Value, what: &str) {
    let error = db
        .execute_with_params(query, with("v", value))
        .expect_err(&format!("{what}: `{query}`"));
    assert!(
        matches!(
            &error,
            Error::Constraint {
                kind: ConstraintKind::Schema,
                ..
            }
        ),
        "{what}: `{query}`: {error}"
    );
}

/// The list a program wrote with 0.6.4 is not written a second time beside its vector.
#[test]
fn a_unique_value_of_a_released_file_is_not_written_twice() {
    each_copy_of_the_released_file(|db, what| {
        let row = list(&[19.99, 5.25]);
        assert_refused(db, "INSERT (:Reading {name: 'Harm', row: $v})", &row, what);
        db.execute("INSERT (:Reading {name: 'Harm', row: [1.0, 2.0]})")
            .unwrap();
        assert_refused(
            db,
            "MATCH (r:Reading {name: 'Harm'}) SET r.row = $v",
            &row,
            what,
        );
        // MERGE finds the node, and the node may be given its own value again.
        for query in [
            "MERGE (:Reading {row: $v})",
            "MATCH (r:Reading {name: 'Gus'}) SET r.row = $v",
        ] {
            db.execute_with_params(query, with("v", &row))
                .unwrap_or_else(|error| panic!("{what}: `{query}`: {error}"));
        }
        assert_eq!(
            names(db, "MATCH (r:Reading) RETURN r.name", &Value::Null),
            ["Gus", "Harm"],
            "{what}"
        );
        // Now that Gus holds the list, the vector is refused as well.
        let as_vector = vector(&[19.99, 5.25]);
        assert_refused(
            db,
            "INSERT (:Reading {name: 'Mia', row: $v})",
            &as_vector,
            what,
        );
        // Another list is no duplicate, also one that differs only past 32 bits.
        db.execute_with_params(
            "INSERT (:Reading {name: 'Mia', row: $v})",
            with("v", &list(&[19.990_000_01, 5.25])),
        )
        .unwrap_or_else(|error| panic!("{what}: {error}"));
    });
}

/// A new constraint finds the list and the vector that are there as duplicates, and lets lists of
/// large numbers with one 32-bit form be.
#[test]
fn a_new_unique_constraint_sees_a_list_and_its_vector_as_one_value() {
    each_copy_of_the_released_file(|db, what| {
        let constraint = "CREATE CONSTRAINT one_emb FOR (d:Doc) ON (d.emb) UNIQUE";
        db.execute_with_params(
            "INSERT (:Doc {name: 'Harm', emb: $v})",
            with("v", &list(&NUMBERS)),
        )
        .unwrap();
        assert_refused(db, constraint, &Value::Null, what);
        db.execute("MATCH (d:Doc {name: 'Harm'}) DELETE d").unwrap();
        db.execute(constraint)
            .unwrap_or_else(|error| panic!("{what}: {error}"));
        // Beside a vector too, so that both kinds are read.
        db.execute("INSERT (:Event {name: 'Butch', at: vector([1.0, 2.0])})")
            .unwrap();
        db.execute("CREATE CONSTRAINT one_at FOR (e:Event) ON (e.at) UNIQUE")
            .unwrap_or_else(|error| panic!("{what}: {error}"));
    });
}

/// The labels of `float-lists-twice.grafeo`, each under a rule on `row`, of :Seat with `city`. Each
/// has Gus with the vector and Mia with the list it equals: one value to the rule now, and two on
/// 0.6.4, which wrote both.
const RULED: [&str; 3] = ["Reading", "Room", "Seat"];

/// A copy in `dir` of the 0.6.4 file `name`, with its WAL if it has one.
fn copy_of_released(name: &str, dir: &Path) -> std::path::PathBuf {
    let released = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/released/0.6.4");
    let path = dir.join(name);
    std::fs::copy(released.join(name), &path).unwrap();
    let wal = format!("{name}.wal");
    if released.join(&wal).is_dir() {
        std::fs::create_dir(dir.join(&wal)).unwrap();
        for entry in std::fs::read_dir(released.join(&wal)).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), dir.join(&wal).join(entry.file_name())).unwrap();
        }
    }
    path
}

/// Both nodes of each rule are there with the value they were written with, and so are the rules.
fn assert_holds_both_forms(db: &GrafeoDB, what: &str) {
    for label in RULED {
        let found = db
            .execute(&format!(
                "MATCH (n:{label}) RETURN n.name, n.row ORDER BY n.name"
            ))
            .unwrap_or_else(|error| panic!("{what}, :{label}: {error}"));
        assert_eq!(
            found.rows(),
            [
                vec![Value::from("Gus"), vector(&[19.99, 5.25])],
                // The digits of the literals 0.6.4 was given.
                vec![Value::from("Mia"), decimals(&["19.99", "5.25"])],
            ],
            "{what}, :{label}"
        );
    }
    let rules = db.execute("SHOW CONSTRAINTS").unwrap().row_count();
    assert_eq!(rules, 3, "{what}");
}

/// A 0.6.4 file that holds a value in both forms under one rule opens, from its WAL and from a
/// checkpoint of this build, with every value as it was.
#[test]
fn a_released_file_with_both_forms_under_a_rule_opens() {
    for name in [
        "float-lists-twice.grafeo",
        #[cfg(feature = "wal")]
        "float-lists-twice-unflushed.grafeo",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = copy_of_released(name, dir.path());
        let db = GrafeoDB::open(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_holds_both_forms(&db, name);
        db.close().unwrap();
        let db = GrafeoDB::open(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_holds_both_forms(&db, &format!("{name}, reopened"));
        db.close().unwrap();
        let db = GrafeoDB::open_read_only(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_holds_both_forms(&db, &format!("{name}, read-only"));
        db.close().unwrap();
    }
}

/// Such a file stays usable: a write that leaves the value alone goes on, one that writes it again
/// is refused, MERGE finds both nodes, and with one of them gone the rule holds as any other.
#[test]
fn a_released_file_with_both_forms_under_a_rule_refuses_only_the_value_again() {
    let dir = tempfile::tempdir().unwrap();
    let path = copy_of_released("float-lists-twice.grafeo", dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    for label in RULED {
        let run = |query: String, value: &Value| {
            db.execute_with_params(&query, with("v", value))
                .unwrap_or_else(|error| panic!("`{query}`: {error}"))
        };
        for name in ["Gus", "Mia"] {
            let node = format!("MATCH (n:{label} {{name: '{name}'}})");
            run(format!("{node} SET n.note = 'read'"), &Value::Null);
            run(format!("{node} SET n.row = n.row"), &Value::Null);
            run(format!("{node} SET n += {{note: 'again'}}"), &Value::Null);
        }
        for (form, value) in [
            ("a list", list(&[19.99, 5.25])),
            ("a vector", vector(&[19.99, 5.25])),
        ] {
            let what = format!(":{label}, {form}");
            let create = format!("INSERT (:{label} {{name: 'Harm', city: 'Amsterdam', row: $v}})");
            assert_refused(&db, &create, &value, &what);
            let merge = format!("MERGE (n:{label} {{city: 'Amsterdam', row: $v}}) RETURN n.name");
            assert_eq!(run(merge, &value).row_count(), 2, "{what}: MERGE");
        }
        // A change of the value is a write of it: to another one, and back.
        run(
            format!("MATCH (n:{label} {{name: 'Mia'}}) SET n.row = [1.0, 2.0]"),
            &Value::Null,
        );
        let back = format!("MATCH (n:{label} {{name: 'Mia'}}) SET n.row = $v");
        assert_refused(
            &db,
            &back,
            &list(&[19.99, 5.25]),
            &format!(":{label}, back"),
        );
        let own = format!("MATCH (n:{label} {{name: 'Gus'}}) SET n.row = $v");
        run(own, &list(&[19.99, 5.25]));
        let nodes = run(format!("MATCH (n:{label}) RETURN n"), &Value::Null);
        assert_eq!(nodes.row_count(), 2, ":{label}");
    }
    db.close().unwrap();
}

/// A change of the type that adds no rule goes on, as on 0.6.4, by itself and in a transaction. The
/// rule still refuses the value, until the constraint is dropped.
#[test]
fn a_type_with_both_forms_under_its_rule_can_be_changed() {
    for in_transaction in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = copy_of_released("float-lists-twice.grafeo", dir.path());
        let db = GrafeoDB::open(&path).unwrap();
        let mut session = db.session();
        if in_transaction {
            session.begin_transaction().unwrap();
        }
        for label in RULED {
            let alter = format!("ALTER NODE TYPE {label} ADD PROPERTY note STRING");
            session.execute(&alter).unwrap_or_else(|error| {
                panic!("`{alter}`, in a transaction: {in_transaction}: {error}")
            });
        }
        if in_transaction {
            session.commit().unwrap();
        }
        for (label, constraint) in RULED.into_iter().zip(["one_row", "room_key", "seat_key"]) {
            let again = format!("INSERT (:{label} {{name: 'Harm', city: 'Amsterdam', row: $v}})");
            let value = list(&[19.99, 5.25]);
            assert_refused(&db, &again, &value, label);
            db.execute(&format!("DROP CONSTRAINT {constraint}"))
                .unwrap_or_else(|error| panic!("{constraint}: {error}"));
            db.execute_with_params(&again, with("v", &value))
                .unwrap_or_else(|error| panic!("`{again}`: {error}"));
        }
        drop(session);
        db.close().unwrap();
    }
}

/// A commit checks its writes again when a rule was made meanwhile: also then a write that leaves
/// the value alone goes on.
#[test]
fn a_new_rule_beside_a_transaction_leaves_both_forms_of_a_released_file_alone() {
    let dir = tempfile::tempdir().unwrap();
    let path = copy_of_released("float-lists-twice.grafeo", dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let mut writer = db.session();
    writer.begin_transaction().unwrap();
    for label in RULED {
        writer
            .execute(&format!("MATCH (n:{label}) SET n.note = 'read'"))
            .unwrap_or_else(|error| panic!(":{label}: {error}"));
    }
    db.execute("CREATE CONSTRAINT one_name FOR (d:Doc) ON (d.name) UNIQUE")
        .unwrap();
    writer.commit().unwrap();
    db.close().unwrap();
}

#[test]
fn a_direct_lookup_finds_the_values_of_a_released_file() {
    each_copy_of_the_released_file(|db, what| {
        let meta = |row: Value| {
            let counts = Value::List(vec![Value::Int64(1), Value::Int64(2)].into());
            map(&[("row", row), ("counts", counts)])
        };
        let cases = [
            ("emb", list(&NUMBERS), vec![ALIX]),
            ("emb", list(&[19.99, 5.25]), vec![]),
            ("emb", list(&[1.0, 0.5]), vec![DJANGO]),
            ("row", list(&[19.99, 5.25]), vec![GUS]),
            ("tag", list(&[0.1, 0.2]), vec![DJANGO]),
            ("meta", meta(list(&[0.1, 0.2])), vec![ALIX]),
            ("meta", meta(vector(&[0.1, 0.2])), vec![ALIX]),
            ("meta", meta(list(&[0.1, 0.3])), vec![]),
            // One number in 32 bits, two lists.
            ("at", timestamps(1_766_500_000_001), vec![JULES]),
            ("at", timestamps(1_766_500_000_599), vec![]),
        ];
        for (property, value, expected) in cases {
            let found = db.find_nodes_by_property(property, &value).unwrap();
            assert_eq!(found, expected, "{what}: {property} = {value:?}");
            let found = db
                .session()
                .find_nodes_by_property(property, &value)
                .unwrap();
            assert_eq!(found, expected, "{what}, session: {property} = {value:?}");
        }
    });
}

/// A filter of a vector search takes the list for the vector in the file, as a value and in the
/// operators that compare for equality.
#[cfg(feature = "vector-index")]
#[test]
fn a_search_filter_finds_the_values_of_a_released_file() {
    each_copy_of_the_released_file(|db, what| {
        let tag = list(&[0.1, 0.2]);
        let other = list(&[0.1, 0.3]);
        let listed = |value: &Value| Value::List(vec![value.clone()].into());
        let cases = [
            (tag.clone(), true),
            (other.clone(), false),
            (map(&[("$in", listed(&tag))]), true),
            (map(&[("$in", listed(&other))]), false),
            (map(&[("$nin", listed(&tag))]), false),
            (map(&[("$nin", listed(&other))]), true),
            (map(&[("$ne", tag.clone())]), false),
            (map(&[("$ne", other)]), true),
        ];
        for (filter, finds) in cases {
            let filters = with("tag", &filter);
            let expected = if finds { vec![DJANGO] } else { vec![] };
            let ids = |found: Vec<(NodeId, f32)>| -> Vec<NodeId> {
                found.into_iter().map(|(node, _)| node).collect()
            };
            let found = db
                .vector_search("Item", "emb", &[1.0, 0.5], 1, None, Some(&filters))
                .unwrap();
            assert_eq!(ids(found), expected, "{what}: {filter:?}");
            let batch = db
                .batch_vector_search("Item", "emb", &[vec![1.0, 0.5]], 1, None, Some(&filters))
                .unwrap();
            for found in batch {
                assert_eq!(ids(found), expected, "{what}, batch: {filter:?}");
            }
        }
    });
}

/// Lists that are one vector in 32 bits, as large ids in a row are, share an entry of a property
/// index and are still values of their own: a pattern, MERGE, a UNIQUE rule, an upsert and a DELETE
/// take only the equal one, and a vector takes each.
#[test]
fn lists_that_equal_one_vector_stay_apart_in_an_index() {
    let at = |n: i64| Value::List(vec![Value::Int64(1_766_500_000_000 + n)].into());
    let as_vector = at(0).list_as_vector().unwrap();
    assert_eq!(at(3).list_as_vector().unwrap(), as_vector);
    let count = |db: &GrafeoDB, value: &Value| -> i64 {
        db.execute_with_params(
            "MATCH (d:Doc {emb: $v}) RETURN count(*) AS found",
            with("v", value),
        )
        .unwrap()
        .scalar()
        .unwrap()
    };
    for index in [
        None,
        Some("CREATE INDEX doc_emb FOR (d:Doc) ON (d.emb)"),
        Some("CREATE CONSTRAINT one_emb FOR (d:Doc) ON (d.emb) UNIQUE"),
    ] {
        let db = GrafeoDB::new_in_memory();
        if let Some(index) = index {
            db.execute(index).unwrap();
        }
        let what = index.unwrap_or("no index");
        let rows = Value::List((0..4).chain(0..4).map(at).collect());
        db.execute_with_params("UNWIND $v AS v MERGE (:Doc {emb: v})", with("v", &rows))
            .unwrap();
        assert_eq!(db.node_count().unwrap(), 4, "{what}: MERGE");
        for n in 0..4 {
            assert_eq!(count(&db, &at(n)), 1, "{what}: list {n}");
        }
        assert_eq!(count(&db, &at(4)), 0, "{what}: a list no node has");
        assert_eq!(count(&db, &as_vector), 4, "{what}: the vector");

        let insert = |value: &Value| {
            db.execute_with_params("INSERT (:Doc {emb: $v})", with("v", value))
                .is_ok()
        };
        if what.contains("UNIQUE") {
            assert!(!insert(&at(1)), "{what}: a value again");
            assert!(!insert(&as_vector), "{what}: a value again, as the vector");
        }
        assert!(insert(&at(4)), "{what}: a new list");

        let upsert = |n: i64| {
            let row = [
                (PropertyKey::from("emb"), at(n)),
                (PropertyKey::from("n"), n.into()),
            ];
            let done = db
                .upsert_nodes(&["Doc"], "emb", vec![HashMap::from(row)], false)
                .unwrap();
            (done.created, done.updated)
        };
        assert_eq!(upsert(2), (0, 1), "{what}: an upsert of a value there is");
        assert_eq!(upsert(5), (1, 0), "{what}: an upsert of a new one");

        db.execute_with_params("MATCH (d:Doc {emb: $v}) DELETE d", with("v", &at(1)))
            .unwrap();
        let left: Vec<i64> = (0..6).map(|n| count(&db, &at(n))).collect();
        assert_eq!(left, [1, 0, 1, 1, 1, 1], "{what}: after a DELETE of one");
        db.execute_with_params(
            "MATCH (d:Doc {emb: $v}) SET d.emb = $v",
            with("v", &as_vector),
        )
        .map_or_else(
            |_| assert!(what.contains("UNIQUE"), "{what}: only the rule refuses"),
            |_| {
                assert_eq!(count(&db, &at(1)), 5, "{what}: each list equals the vector");
                assert_eq!(count(&db, &as_vector), 5, "{what}: all vectors now");
            },
        );
    }
}

/// The same lists through every way a query looks a value up, in GQL and Cypher, with the vector
/// that equals them all beside it.
#[test]
fn each_form_of_lookup_keeps_lists_of_one_vector_apart() {
    let at = |n: i64| Value::List(vec![Value::Int64(1_766_500_000_000 + n)].into());
    let vector = at(0).list_as_vector().unwrap();
    for language in ["gql", "cypher"] {
        for index in ["none", "on every node", "on a label", "of a rule"] {
            let what = format!("{language}, index {index}");
            let db = GrafeoDB::new_in_memory();
            match index {
                "on every node" => db.create_property_index("emb").unwrap(),
                "on a label" => {
                    db.execute("CREATE INDEX doc_emb FOR (d:Doc) ON (d.emb)")
                        .unwrap();
                }
                "of a rule" => {
                    db.execute("CREATE CONSTRAINT one_emb FOR (d:Doc) ON (d.emb) UNIQUE")
                        .unwrap();
                }
                _ => {}
            }
            let rows = Value::List((0..6).map(at).collect());
            db.execute_with_params(
                "FOR v IN $v WITH OFFSET n INSERT (:Doc {emb: v, n: n}), (:Ref {emb: v, n: n})",
                with("v", &rows),
            )
            .unwrap();
            db.execute("MATCH (r:Ref {n: 0}), (d:Doc) INSERT (r)-[:R]->(d)")
                .unwrap();

            let run = |query: &str, value: &Value| -> Vec<i64> {
                let mut values = with("v", value);
                values.insert("w".to_string(), at(4));
                let result = db
                    .execute_language(query, language, Some(values))
                    .unwrap_or_else(|error| panic!("{what}: `{query}`: {error}"));
                let mut found: Vec<i64> = result
                    .rows()
                    .iter()
                    .map(|row| row[0].as_int64().unwrap())
                    .collect();
                found.sort_unstable();
                found
            };
            for (query, one, by_vector) in [
                ("MATCH (d:Doc) WHERE d.emb = $v RETURN d.n", 2..3, 0..6),
                (
                    "MATCH (:Ref {n: 0})-[:R]->(d:Doc {emb: $v}) RETURN d.n",
                    2..3,
                    0..6,
                ),
                (
                    "MATCH (:Ref {n: 0})-[:R]->(d:Doc) WHERE d.emb = $v RETURN d.n",
                    2..3,
                    0..6,
                ),
            ] {
                let (one, by_vector) = (Vec::from_iter(one), Vec::from_iter(by_vector));
                assert_eq!(run(query, &at(2)), one, "{what}: `{query}`");
                assert_eq!(run(query, &vector), by_vector, "{what}: `{query}`, vector");
            }
            let either = "MATCH (d:Doc) WHERE d.emb IN [$v, $w] RETURN d.n";
            assert_eq!(run(either, &at(2)), [2, 4], "{what}: IN");
            for join in [
                "MATCH (r:Ref), (d:Doc) WHERE d.emb = r.emb RETURN r.n * 10 + d.n",
                "MATCH (r:Ref) MATCH (d:Doc {emb: r.emb}) RETURN r.n * 10 + d.n",
            ] {
                let pairs = [0, 11, 22, 33, 44, 55];
                assert_eq!(run(join, &at(2)), pairs, "{what}: `{join}`");
            }

            run(
                "MATCH (r:Ref) WHERE NOT EXISTS { MATCH (d:Doc {emb: r.emb}) WHERE d.n = 3 } \
                 DETACH DELETE r",
                &at(2),
            );
            let left = |label: &str| run(&format!("MATCH (x:{label}) RETURN x.n"), &at(2));
            assert_eq!(left("Ref"), [3], "{what}: the one with a Doc 3");
            run(
                "MATCH (d:Doc) WHERE NOT EXISTS { MATCH (:Ref {emb: d.emb}) } DELETE d",
                &at(2),
            );
            assert_eq!(left("Doc"), [3], "{what}: the one with a Ref left");
        }
    }
}

/// A list and the vector it equals share an entry, which holds the vector. When the vector's node is
/// deleted or changed, the list's node is found as before, in the transaction, beside it, after a
/// rollback and after the commit.
#[test]
fn an_entry_outlives_the_node_whose_value_it_holds() {
    let [(_, numbers), (_, vector)] = forms();
    for write in [
        "MATCH (d:Doc {name: 'Gus'}) DELETE d",
        "MATCH (d:Doc {name: 'Gus'}) SET d.emb = vector([1.0, 2.0, 3.0])",
        "MATCH (d:Doc {name: 'Gus'}) SET d.emb = 'none'",
        "MATCH (d:Doc {name: 'Gus'}) REMOVE d.emb",
    ] {
        for index in [
            "CREATE INDEX every_emb FOR (d:Doc) ON (d.emb)",
            "CREATE INDEX no_emb FOR (d:Other) ON (d.emb)",
        ] {
            let what = format!("`{write}`, `{index}`");
            let db = GrafeoDB::new_in_memory();
            db.execute(index).unwrap();
            for (name, value) in [("Alix", &numbers), ("Gus", &vector)] {
                let mut values = with("v", value);
                values.insert("name".to_string(), name.into());
                db.execute_with_params("INSERT (:Doc {name: $name, emb: $v})", values)
                    .unwrap();
            }
            let find = "MATCH (d:Doc {emb: $v}) RETURN count(*)";
            let found = |session: &grafeo_engine::Session| {
                [&numbers, &vector].map(|form| {
                    let result = session.execute_with_params(find, with("v", form));
                    result.unwrap().scalar::<i64>().unwrap()
                })
            };
            let beside = db.session();
            let mut session = db.session();
            for commit in [false, true] {
                session.begin_transaction().unwrap();
                session.execute(write).unwrap();
                assert_eq!(found(&session), [1, 1], "{what}: in the transaction");
                assert_eq!(found(&beside), [2, 2], "{what}: beside it");
                if commit {
                    session.commit().unwrap();
                } else {
                    session.rollback().unwrap();
                    assert_eq!(found(&beside), [2, 2], "{what}: rolled back");
                }
            }
            assert_eq!(found(&beside), [1, 1], "{what}: committed");
            db.gc();
            assert_eq!(found(&beside), [1, 1], "{what}: after the cleanup");
            db.execute("MATCH (d:Doc {name: 'Alix'}) DELETE d").unwrap();
            assert_eq!(found(&beside), [0, 0], "{what}: neither is left");
        }
    }
}

/// A new vector index turns the lists on its property into vectors, a tenth of their size. The
/// property indexes on it hold what they would had the vectors been written at once.
#[cfg(feature = "vector-index")]
#[test]
fn a_property_index_holds_no_lists_that_a_vector_index_turned_into_vectors() {
    let numbers = |n: i64| Value::List((0..768).map(|at| Value::Int64(n * 7 + at)).collect());
    let held = |convert: bool| {
        let db = GrafeoDB::new_in_memory();
        db.create_property_index("emb").unwrap();
        db.execute("CREATE INDEX doc_emb FOR (d:Doc) ON (d.emb)")
            .unwrap();
        for n in 0..50 {
            let value = if convert {
                numbers(n)
            } else {
                numbers(n).list_as_vector().unwrap()
            };
            db.execute_with_params("INSERT (:Doc {emb: $v})", with("v", &value))
                .unwrap();
        }
        let before = db.memory_usage().indexes.property_index_bytes;
        db.create_vector_index("Doc", "emb", None, None, None, None, None)
            .unwrap();
        let stored = db.execute("MATCH (d:Doc) RETURN d.emb LIMIT 1").unwrap();
        assert!(matches!(stored.rows()[0][0], Value::Vector(_)));
        (before, db.memory_usage().indexes.property_index_bytes)
    };
    let (lists, converted) = held(true);
    let (vectors, _) = held(false);
    assert!(lists > 9 * vectors, "{lists} bytes of lists, {vectors}");
    assert_eq!(converted, vectors, "bytes after the lists became vectors");
}

#[test]
fn a_join_pairs_new_lists_with_the_vectors_of_a_released_file() {
    each_copy_of_the_released_file(|db, what| {
        db.execute_with_params(
            "INSERT (:Query {name: 'Harm', emb: $v}), (:Query {name: 'Beatrix', emb: [1.0, 2.0]})",
            with("v", &list(&NUMBERS)),
        )
        .unwrap();
        for query in [
            "MATCH (q:Query), (d:Doc) WHERE q.emb = d.emb RETURN q.name",
            "MATCH (d:Doc), (q:Query) WHERE d.emb = q.emb RETURN q.name",
        ] {
            assert_eq!(
                names(db, query, &Value::Null),
                ["Harm"],
                "{what}: `{query}`"
            );
        }
        // Lists with one form in 32 bits pair with themselves only.
        assert_eq!(
            names(
                db,
                "MATCH (a:Event), (b:Event) WHERE a.at = b.at RETURN a.name",
                &Value::Null
            ),
            ["Jules", "Mia"],
            "{what}"
        );
    });
}

/// Rows keyed by a list update the node that holds the vector, and make no second one.
#[test]
fn an_upsert_by_a_list_finds_the_node_of_a_released_file() {
    each_copy_of_the_released_file(|db, what| {
        let rows = |city: &str| {
            vec![HashMap::from([
                (PropertyKey::from("emb"), list(&NUMBERS)),
                (PropertyKey::from("city"), Value::from(city)),
            ])]
        };
        let updated = db.update_nodes(&["Doc"], "emb", rows("Prague")).unwrap();
        assert_eq!(
            (updated.created, updated.updated, updated.skipped),
            (0, 1, 0),
            "{what}"
        );
        let cities = "MATCH (d:Doc) RETURN d.city";
        assert_eq!(names(db, cities, &Value::Null), ["Prague"], "{what}");
        let upserted = db
            .upsert_nodes(&["Doc"], "emb", rows("Berlin"), false)
            .unwrap();
        assert_eq!((upserted.created, upserted.updated), (0, 1), "{what}");
        assert_eq!(names(db, cities, &Value::Null), ["Berlin"], "{what}");
    });
}

/// A column with a vector of the file and a list written since has one type, in either order.
#[cfg(feature = "arrow-export")]
#[test]
fn a_released_file_with_new_lists_exports_lists_of_floats() {
    each_copy_of_the_released_file(|db, what| {
        let schema = |order: &str| {
            let batch = db
                .execute(&format!(
                    "MATCH (d:Doc) RETURN d.emb AS emb ORDER BY d.name {order}"
                ))
                .unwrap()
                .to_record_batch()
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            (
                batch.num_rows(),
                batch.schema().field(0).data_type().clone(),
            )
        };
        let (rows, before) = schema("ASC");
        assert!(
            rows == 1 && matches!(before, arrow_schema::DataType::FixedSizeList(_, 3)),
            "{what}: {before:?}"
        );
        db.execute_with_params(
            "INSERT (:Doc {name: 'Harm', emb: $v})",
            with("v", &list(&NUMBERS)),
        )
        .unwrap();
        for order in ["ASC", "DESC"] {
            let (rows, after) = schema(order);
            let arrow_schema::DataType::List(item) = &after else {
                panic!("{what}, {order}: {after:?}");
            };
            assert_eq!(
                (rows, item.data_type()),
                (2, &arrow_schema::DataType::Float64),
                "{what}, {order}"
            );
        }
    });
}
