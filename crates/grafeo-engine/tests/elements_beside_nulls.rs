//! A column can hold nulls, values or elements of the other kind in one batch
//! of rows and nodes or edges in the next: an OPTIONAL MATCH that finds
//! nothing for its first thousands of rows, or a CALL of a UNION. A sort, a
//! grouping or a join that puts the batches together keeps every node a node
//! and every edge an edge: its properties read, a pattern takes it, a write
//! finds it. Each query runs in GQL and Cypher.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main elements_beside_nulls::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::{PropertyKey, Value};
use grafeo_engine::{Config, GrafeoDB};

/// The rows of a batch.
const BATCH: usize = 2048;
/// More rows than a batch, none of which finds a city.
const HOMELESS: usize = 2100;
const _: () = assert!(HOMELESS > BATCH);
/// The people after them, each with a city. Few: re-matching a bound edge reads every edge for
/// each row.
const HOUSED: usize = 100;
/// As many that a batch of nulls and cities is followed by one of cities alone.
const HOUSED_BATCHES: usize = 2500;

/// `(:Person {i})`, the last `housed` of which `-[:LIVES_IN {i, name}]->
/// (:City {i, name})-[:PART_OF]->(:Country)`.
fn people(housed: usize) -> GrafeoDB {
    // A bound edge is matched by a scan per row, so the query timeout would fire on the null rows.
    let db = GrafeoDB::with_config(Config::in_memory().without_query_timeout()).unwrap();
    for query in [
        format!("UNWIND range(1, {HOMELESS}) AS i CREATE (:Person {{i: i}})"),
        format!(
            "UNWIND range({}, {}) AS i CREATE (:Person {{i: i}})-[:LIVES_IN {{i: i, name: 'road'}}]->\
             (:City {{i: i, name: 'city'}})-[:PART_OF]->(:Country)",
            HOMELESS + 1,
            HOMELESS + housed
        ),
    ] {
        db.execute_language(&query, "cypher", None).unwrap();
    }
    db
}

/// Clauses that bind `x` to the cities or the roads, after thousands of rows
/// in which it holds something else: the name each element has, and the rows.
fn sources() -> Vec<(&'static str, String)> {
    // The COUNT reads the row, so the OPTIONAL MATCH runs row by row.
    let optional = |x: &str, pattern: &str| {
        format!(
            "MATCH (p:Person) OPTIONAL MATCH (p){pattern} \
             WHERE COUNT {{ MATCH ({x})-[:PART_OF]->(k) }} > 0"
        )
    };
    let after = |first: &str, then: &str| format!("CALL {{ {first} UNION ALL {then} }}");
    let nulls = format!("UNWIND range(1, {HOMELESS}) AS i RETURN null AS x");
    let cities = "MATCH (x:City) RETURN x";
    let roads = "MATCH ()-[x:LIVES_IN]->() RETURN x";
    vec![
        ("city", optional("x", "-[:LIVES_IN]->(x)")),
        ("road", optional("c", "-[x:LIVES_IN]->(c)")),
        ("city", after(&nulls, cities)),
        ("road", after(&nulls, roads)),
    ]
}

/// Clauses that put the batches together, `x` being one of their columns.
const STEPS: &[&str] = &[
    "WITH x ORDER BY x.i DESC",
    "WITH x ORDER BY x.i DESC LIMIT 100000",
    "WITH DISTINCT x",
    "WITH x, count(*) AS n",
    "WITH x, count(*) AS n ORDER BY n",
    "WITH collect(x) AS xs UNWIND xs AS x",
];

/// [`HOUSED`], as a count gives it.
fn housed() -> Value {
    Value::Int64(i64::try_from(HOUSED).unwrap())
}

fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<Value>> {
    db.execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language}: {query}: {error}"))
        .rows()
        .to_vec()
}

/// Each source gives more null rows than a batch holds, beside its elements.
#[test]
fn each_source_holds_more_nulls_than_a_batch() {
    let db = people(HOUSED);
    for language in ["gql", "cypher"] {
        for (_, source) in sources() {
            let counted = format!("{source} RETURN count(*) AS rows, count(x) AS elements");
            let counts = rows(&db, language, &counted);
            let [total, elements] = counts[0].as_slice() else {
                panic!("{language}: {counted}: {counts:?}");
            };
            assert_eq!(
                (total, elements),
                (
                    &Value::Int64(i64::try_from(HOMELESS + HOUSED).unwrap()),
                    &housed()
                ),
                "{language}: {counted}"
            );
        }
    }
}

#[test]
fn an_element_after_a_batch_of_nulls_keeps_its_kind() {
    let db = people(HOUSED);
    for language in ["gql", "cypher"] {
        for (name, source) in sources() {
            for step in STEPS {
                let read = format!("{source} {step} RETURN x.name");
                let names = rows(&db, language, &read)
                    .iter()
                    .filter(|row| row[0] == Value::from(name))
                    .count();
                assert_eq!(names, HOUSED, "{language}: {read}");

                let pattern = if name == "city" {
                    "(x)-->()"
                } else {
                    "()-[x]->()"
                };
                let matched = format!("{source} {step} MATCH {pattern} RETURN count(*) AS n");
                assert_eq!(
                    rows(&db, language, &matched),
                    [[housed()]],
                    "{language}: {matched}"
                );
            }
        }
    }
}

#[test]
fn a_write_finds_an_element_after_a_batch_of_nulls() {
    let db = people(HOUSED);
    let mut statement = 0;
    for language in ["gql", "cypher"] {
        for (name, source) in sources() {
            for step in STEPS {
                statement += 1;
                let write = format!("{source} {step} SET x.seen = {statement}");
                rows(&db, language, &write);
                let pattern = if name == "city" {
                    "(x:City)"
                } else {
                    "()-[x:LIVES_IN]->()"
                };
                let seen =
                    format!("MATCH {pattern} WHERE x.seen = {statement} RETURN count(*) AS n");
                assert_eq!(
                    rows(&db, language, &seen),
                    [[housed()]],
                    "{language}: {write}"
                );
            }
        }
    }
}

/// Nodes and edges with the same ids in one column, and the integers of those
/// ids beside nodes: each element stays what it is.
#[test]
fn an_element_beside_another_kind_keeps_its_kind() {
    let db = people(HOUSED);
    for language in ["gql", "cypher"] {
        for (first, then, expected) in [
            (
                "MATCH (x:City) RETURN x",
                "MATCH ()-[x:LIVES_IN]->() RETURN x",
                [HOUSED, HOUSED],
            ),
            (
                "MATCH ()-[x:LIVES_IN]->() RETURN x",
                "MATCH (x:City) RETURN x",
                [HOUSED, HOUSED],
            ),
        ] {
            for step in STEPS {
                let query = format!("CALL {{ {first} UNION ALL {then} }} {step} RETURN x.name");
                let found = rows(&db, language, &query);
                let count = |name: &str| {
                    found
                        .iter()
                        .filter(|row| row[0] == Value::from(name))
                        .count()
                };
                assert_eq!(
                    [count("city"), count("road")],
                    expected,
                    "{language}: {query}"
                );
            }
        }
        for step in [
            "",
            "WITH x, 1 AS one ORDER BY one",
            "WITH DISTINCT x",
            "WITH x, count(*) AS n",
        ] {
            let query = format!(
                "CALL {{ UNWIND range(0, 9999) AS x RETURN x UNION ALL MATCH (x:City) RETURN x }} \
                 {step} RETURN x"
            );
            let elements = rows(&db, language, &query)
                .iter()
                .filter(|row| !matches!(row[0], Value::Int64(_)))
                .count();
            assert_eq!(elements, HOUSED, "{language}: {query}");
        }
    }
}

/// A node that comes as a reference (after the batches of nulls) and the same
/// node read by a scan are one node to `=`, `IN`, a join and DISTINCT.
#[test]
fn an_element_after_a_batch_of_nulls_equals_itself() {
    let db = people(HOUSED);
    let after_nulls = format!(
        "CALL {{ UNWIND range(1, {HOMELESS}) AS i RETURN null AS x UNION ALL MATCH (x:City) RETURN x }}"
    );
    for language in ["gql", "cypher"] {
        for rest in [
            "MATCH (c:City) WHERE c = x RETURN count(*) AS n",
            "WITH x ORDER BY x.i MATCH (c:City) WHERE x = c RETURN count(*) AS n",
            "WITH collect(x) AS xs MATCH (c:City) WHERE c IN xs RETURN count(*) AS n",
            "MATCH (p:Person)-[:LIVES_IN]->(x) RETURN count(*) AS n",
            "MATCH (c:City) WHERE c = x UNWIND [x, c] AS y RETURN count(DISTINCT y) AS n",
            "MATCH (c:City) WHERE c = x UNWIND [x, c] AS y WITH DISTINCT y RETURN count(*) AS n",
            "RETURN count(DISTINCT x) AS n",
        ] {
            let query = format!("{after_nulls} {rest}");
            assert_eq!(
                rows(&db, language, &query),
                [[housed()]],
                "{language}: {query}"
            );
        }
    }
}

/// Nodes 0 to 2 and edges 0 and 1: a node, the edge with its id and the
/// integer of that id are three values to a set operation, DISTINCT and a
/// grouping, and a write after the set operation goes to both kinds.
#[test]
fn a_set_operation_tells_a_node_from_the_edge_and_the_integer_of_its_id() {
    let small = || {
        let db = GrafeoDB::new_in_memory();
        db.execute(
            "INSERT (:Person {name: 'Alix'})-[:KNOWS]->(:Person {name: 'Gus'})\
             -[:LIVES_IN]->(:City {name: 'Amsterdam'})",
        )
        .unwrap();
        db
    };
    let people = "MATCH (x:Person) RETURN x";
    let edges = "MATCH ()-[x]->() RETURN x";
    let integers = "UNWIND [0, 1] AS x RETURN x";
    let db = small();
    for language in ["gql", "cypher"] {
        for (branches, rest, expected) in [
            (format!("{people} UNION {edges}"), "", 4),
            (format!("{edges} UNION {people}"), "", 4),
            (format!("{people} UNION {integers}"), "", 4),
            (format!("{integers} UNION {edges}"), "", 4),
            (format!("{people} UNION {people}"), "", 2),
            (format!("{people} UNION ALL {edges}"), "WITH DISTINCT x", 4),
            (
                format!("{people} UNION ALL {edges}"),
                "WITH x, count(*) AS n",
                4,
            ),
            (
                format!("{people} UNION ALL {integers}"),
                "WITH DISTINCT x",
                4,
            ),
            (format!("{people} UNION ALL {people}"), "WITH DISTINCT x", 2),
        ] {
            let query = format!("CALL {{ {branches} }} {rest} RETURN count(*) AS n");
            assert_eq!(
                rows(&db, language, &query),
                [[Value::Int64(expected)]],
                "{language}: {query}"
            );
        }
        for (branches, expected) in [
            (format!("{people} EXCEPT {edges}"), 2),
            (format!("{people} EXCEPT {integers}"), 2),
            (format!("{people} EXCEPT {people}"), 0),
            (format!("{people} INTERSECT {edges}"), 0),
            (format!("{edges} INTERSECT {integers}"), 0),
            (format!("{people} INTERSECT {people}"), 2),
        ] {
            if language == "gql" {
                assert_eq!(rows(&db, language, &branches).len(), expected, "{branches}");
            }
        }

        let db = small();
        let write = format!("CALL {{ {people} UNION ALL {edges} }} SET x.seen = 1");
        rows(&db, language, &write);
        for (pattern, expected) in [("(x)", 2), ("()-[x]->()", 2)] {
            let seen = format!("MATCH {pattern} WHERE x.seen = 1 RETURN count(*) AS n");
            assert_eq!(
                rows(&db, language, &seen),
                [[Value::Int64(expected)]],
                "{language}: {write}: {seen}"
            );
        }
    }
}

/// Nodes order by id and so do edges, whether a batch holds them by id or,
/// beside nulls, by reference. The rows come out of order: those of the second
/// half first.
#[test]
fn elements_after_a_batch_of_nulls_keep_their_order() {
    let db = people(HOUSED_BATCHES);
    let (first, last) = (HOMELESS + 1, HOMELESS + HOUSED_BATCHES);
    let half = HOMELESS + HOUSED_BATCHES / 2;
    let nulls = format!("UNWIND range(1, {HOMELESS}) AS i RETURN null AS x");
    let homes = |condition: &str| {
        format!(
            "MATCH (p:Person) WHERE {condition} OPTIONAL MATCH (p)-[r:LIVES_IN]->(c) \
             WHERE COUNT {{ MATCH (c)-[:PART_OF]->(k) }} > 0"
        )
    };
    let mut sources = Vec::new();
    for pattern in ["(x:City)", "()-[x:LIVES_IN]->()"] {
        let halves = format!(
            "MATCH {pattern} WHERE x.i > {half} RETURN x UNION ALL \
             MATCH {pattern} WHERE x.i <= {half} RETURN x"
        );
        sources.push(format!("CALL {{ {halves} }}"));
        sources.push(format!("CALL {{ {nulls} UNION ALL {halves} }}"));
        sources.push(format!("CALL {{ {halves} UNION ALL {nulls} }}"));
    }
    for x in ["c", "r"] {
        sources.push(format!(
            "CALL {{ {} RETURN {x} AS x UNION ALL {} RETURN {x} AS x }}",
            homes(&format!("p.i > {half}")),
            homes(&format!("p.i <= {half}")),
        ));
    }
    // Every `i` in order, then the same from the last, or only the ends.
    let numbers = |values: &mut dyn Iterator<Item = usize>| {
        values
            .map(|i| [Value::Int64(i64::try_from(i).unwrap())])
            .collect::<Vec<_>>()
    };
    let up = numbers(&mut (first..=last));
    let down = numbers(&mut (first..=last).rev());
    for source in &sources {
        for (rest, expected) in [
            ("WITH x ORDER BY x RETURN x.i AS i", &up[..]),
            ("WITH x ORDER BY x DESC RETURN x.i AS i", &down[..]),
            ("WITH x ORDER BY x LIMIT 3 RETURN x.i AS i", &up[..3]),
            ("WITH x ORDER BY x DESC LIMIT 3 RETURN x.i AS i", &down[..3]),
            ("WITH min(x) AS m RETURN m.i AS i", &up[..1]),
            ("WITH max(x) AS m RETURN m.i AS i", &down[..1]),
            ("WITH max(DISTINCT x) AS m RETURN m.i AS i", &down[..1]),
            ("WITH x.name AS name, min(x) AS m RETURN m.i AS i", &up[..1]),
        ] {
            for language in ["gql", "cypher"] {
                let query = format!("{source} WITH x WHERE x IS NOT NULL {rest}");
                assert!(
                    rows(&db, language, &query) == expected,
                    "{language}: {query}"
                );
            }
        }
    }
}

/// `min` and `max` give one of the nodes or edges they read, not its id: it
/// has its properties, a pattern and a write take it, and RETURN gives it.
#[test]
fn min_and_max_give_a_node_or_an_edge() {
    let db = people(HOUSED);
    for (name, elements, pattern) in [
        ("city", "MATCH (x:City)", "(m)-[:PART_OF]->()"),
        ("road", "MATCH ()-[x:LIVES_IN]->()", "()-[m]->(:City)"),
    ] {
        for language in ["gql", "cypher"] {
            for (aggregate, i) in [
                ("min(x)", HOMELESS + 1),
                ("max(x)", HOMELESS + HOUSED),
                ("min(DISTINCT x)", HOMELESS + 1),
                ("max(DISTINCT x)", HOMELESS + HOUSED),
            ] {
                let i = Value::Int64(i64::try_from(i).unwrap());
                for with in [
                    format!("WITH {aggregate} AS m"),
                    format!("WITH x.name AS name, {aggregate} AS m"),
                    format!("UNWIND [x, null] AS x2 WITH x2 AS x WITH {aggregate} AS m"),
                ] {
                    for rest in [
                        "RETURN m.name, m.i".to_string(),
                        format!("MATCH {pattern} RETURN m.name, m.i"),
                        "SET m.seen = true RETURN m.name, m.i".to_string(),
                    ] {
                        let query = format!("{elements} {with} {rest}");
                        assert_eq!(
                            rows(&db, language, &query),
                            [[Value::from(name), i.clone()]],
                            "{language}: {query}"
                        );
                    }
                }
                let returned = rows(
                    &db,
                    language,
                    &format!("{elements} RETURN {aggregate} AS m"),
                );
                let Value::Map(element) = &returned[0][0] else {
                    panic!("{language}: {aggregate}: {returned:?}");
                };
                assert_eq!(element.get("i"), Some(&i), "{language}: {aggregate}");
            }
            let none = format!("{elements} WHERE x.i < 0 RETURN max(x) AS m");
            assert_eq!(rows(&db, language, &none), [[Value::Null]], "{none}");
        }
    }
}

/// Per group: the node or edge of that group, and null for a group in which
/// `x` is null alone.
#[test]
fn min_and_max_per_group_give_a_node_or_an_edge_or_null() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:Person {name: 'Alix'})-[:KNOWS {w: 3}]->(b:Person {name: 'Gus'}), \
         (b)-[:KNOWS {w: 19}]->(a), (a)-[:KNOWS {w: 4}]->(:Person {name: 'Vincent'})",
    )
    .unwrap();
    let text = |name: &str| Value::from(name);
    let number = Value::Int64;
    for language in ["gql", "cypher"] {
        let query = "MATCH (p:Person) OPTIONAL MATCH (p)-[r:KNOWS]->(q) \
                     WITH p.name AS name, min(q) AS q1, max(q) AS q2, min(r) AS r1, max(r) AS r2 \
                     ORDER BY name RETURN name, q1.name, q2.name, r1.w, r2.w";
        assert_eq!(
            rows(&db, language, query),
            [
                [
                    text("Alix"),
                    text("Gus"),
                    text("Vincent"),
                    number(3),
                    number(4)
                ],
                [
                    text("Gus"),
                    text("Alix"),
                    text("Alix"),
                    number(19),
                    number(19)
                ],
                [
                    text("Vincent"),
                    Value::Null,
                    Value::Null,
                    Value::Null,
                    Value::Null
                ],
            ],
            "{language}"
        );
        let nulls = "MATCH (p:Person {name: 'Vincent'}) OPTIONAL MATCH (p)-[r:KNOWS]->(q) \
                     WITH p.name AS name, max(q) AS q, max(r) AS r RETURN q, r";
        assert_eq!(rows(&db, language, nulls), [[Value::Null, Value::Null]]);
    }
}

/// Over nodes and edges together, nodes come first whatever their ids: `min`
/// is the lowest node and `max` the highest edge, as `ORDER BY` has them.
#[test]
fn min_and_max_over_nodes_and_edges_are_the_ends_of_their_order() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:Person {name: 'Alix'})-[:KNOWS {name: 'first'}]->(:Person {name: 'Gus'})\
         -[:KNOWS {name: 'second'}]->(:Person {name: 'Vincent'})",
    )
    .unwrap();
    let people = "MATCH (x:Person) RETURN x";
    let edges = "MATCH ()-[x:KNOWS]->() RETURN x";
    for source in [
        format!("CALL {{ {people} UNION ALL {edges} }}"),
        format!("CALL {{ {edges} UNION ALL {people} }}"),
        "MATCH (a)-[r:KNOWS {name: 'first'}]->(b)-[s:KNOWS]->(c) UNWIND [s, c, r, a, b] AS x"
            .to_string(),
    ] {
        for language in ["gql", "cypher"] {
            let ends =
                format!("{source} WITH min(x) AS low, max(x) AS high RETURN low.name, high.name");
            assert_eq!(
                rows(&db, language, &ends),
                [[Value::from("Alix"), Value::from("second")]],
                "{language}: {ends}"
            );
            let order = format!("{source} WITH x ORDER BY x RETURN x.name AS name");
            assert_eq!(
                rows(&db, language, &order),
                ["Alix", "Gus", "Vincent", "first", "second"].map(|name| [Value::from(name)]),
                "{language}: {order}"
            );
        }
    }
}

/// The branches of a union may give one name to a node and to an edge: each
/// row keeps its own, also where the edge has a node's id, whatever reads the
/// rows next.
#[test]
fn a_union_of_nodes_and_edges_keeps_both() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Person {name: 'Alix'})-[:KNOWS {name: 'first'}]->(:Person {name: 'Gus'})")
        .unwrap();
    let (people, edges) = (
        "MATCH (x:Person) RETURN x",
        "MATCH ()-[x:KNOWS]->() RETURN x",
    );
    let name_of = |value: &Value| match value {
        Value::Map(element) => element[&PropertyKey::new("name")].clone(),
        other => other.clone(),
    };
    for (union, names) in [
        (
            format!("CALL {{ {people} UNION ALL {edges} }}"),
            ["Alix", "Gus", "first"],
        ),
        (
            format!("CALL {{ {edges} UNION ALL {people} }}"),
            ["first", "Alix", "Gus"],
        ),
    ] {
        for language in ["gql", "cypher"] {
            for reader in [
                "RETURN x",
                "RETURN x.name",
                "WITH x RETURN x",
                "WITH DISTINCT x RETURN x",
                "WITH x LIMIT 3 RETURN x",
                "WITH x, count(*) AS c RETURN x",
                "WITH collect(x) AS l UNWIND l AS x RETURN x",
                "WITH x WHERE x.name IS NOT NULL RETURN x",
                "MATCH (p:Person {name: 'Alix'}) RETURN x",
            ] {
                let query = format!("{union} {reader}");
                let mut read: Vec<Value> = rows(&db, language, &query)
                    .iter()
                    .map(|row| name_of(&row[0]))
                    .collect();
                let mut expected = names.map(Value::from).to_vec();
                // A group or a join keeps the rows, not their order.
                read.sort_by_key(|name| format!("{name:?}"));
                expected.sort_by_key(|name| format!("{name:?}"));
                assert_eq!(read, expected, "{language}: {query}");
            }
        }
    }
}
