//! Nodes and edges stay nodes and edges inside the values that hold them: a
//! list or map literal, what `collect`, grouping and `UNWIND` make of such a
//! list or map, a whole path and what `startNode` and `endNode` return. A
//! property read through any of them (`x.msg.name`, `l[0].name`,
//! `startNode(r).name`) reads the entity's property, and RETURN gives the
//! node or edge, with its labels or type and its properties. openCypher (a
//! list or map holds values of any kind, a path value holds its nodes and
//! relationships, `startNode` and `endNode` return nodes) and ISO/IEC 39075
//! (list and record values hold node and edge references, 4.4 and 20.21)
//! define it.
//!
//! These values used to hold the bare ID of each entity: `{msg: m}.msg.id`
//! was null (LDBC SNB IC7), `[n, 1]` returned `[0, 1]`, `RETURN p` gave a
//! path of IDs and `startNode(r).name` was an error.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main entity_values::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::{PropertyKey, Value};
use grafeo_engine::GrafeoDB;

/// `(:Person {name: 'Alix', age: 19})-[:KNOWS {w: 3}]->(:Person {name:
/// 'Gus', age: 88})-[:LIVES_IN {w: 19}]->(:City {name: 'Amsterdam'})`.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:Person {name: 'Alix', age: 19})-[:KNOWS {w: 3}]->\
         (:Person {name: 'Gus', age: 88})-[:LIVES_IN {w: 19}]->(:City {name: 'Amsterdam'})",
    )
    .unwrap();
    db
}

/// A short, exact form of a returned value: `(:Person {age: 19, name:
/// 'Alix'})` for a node, `[:KNOWS {w: 3}]` for an edge, `<node, edge,
/// node>` for a path, and maps, lists and plain values written out. An ID
/// where an entity belongs shows as a bare number.
fn describe(value: &Value) -> String {
    match value {
        Value::Map(map) => {
            let get = |key: &str| map.get(&PropertyKey::new(key));
            let properties = || {
                let mut entries: Vec<String> = map
                    .iter()
                    .filter(|(key, _)| !key.as_str().starts_with('_'))
                    .map(|(key, value)| format!("{}: {}", key.as_str(), describe(value)))
                    .collect();
                entries.sort();
                entries.join(", ")
            };
            match (get("_id"), get("_labels"), get("_type")) {
                (Some(Value::Int64(_)), Some(Value::List(labels)), _) => {
                    let labels: Vec<String> = labels.iter().map(text).collect();
                    format!("(:{} {{{}}})", labels.join(":"), properties())
                }
                (Some(Value::Int64(_)), None, Some(edge_type)) => {
                    format!("[:{} {{{}}}]", text(edge_type), properties())
                }
                _ => {
                    let mut entries: Vec<String> = map
                        .iter()
                        .map(|(key, value)| format!("{}: {}", key.as_str(), describe(value)))
                        .collect();
                    entries.sort();
                    format!("{{{}}}", entries.join(", "))
                }
            }
        }
        Value::List(items) => {
            let items: Vec<String> = items.iter().map(describe).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Path { nodes, edges } => {
            let mut parts = Vec::new();
            for (i, node) in nodes.iter().enumerate() {
                parts.push(describe(node));
                if let Some(edge) = edges.get(i) {
                    parts.push(describe(edge));
                }
            }
            format!("<{}>", parts.join(", "))
        }
        Value::String(s) => format!("'{s}'"),
        Value::Int64(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        other => format!("{other:?}"),
    }
}

fn text(value: &Value) -> String {
    match value {
        Value::String(s) => s.to_string(),
        other => format!("{other:?}"),
    }
}

/// The rows of `query` in `language`, each value described.
fn rows_in(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<String>> {
    let result = match language {
        "gql" => db.execute(query),
        _ => db.execute_cypher(query),
    }
    .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
    result
        .rows()
        .iter()
        .map(|row| row.iter().map(describe).collect())
        .collect()
}

/// The rows of `query`, which reads the same in GQL and Cypher: both give
/// the same rows.
fn rows(db: &GrafeoDB, query: &str) -> Vec<Vec<String>> {
    let gql = rows_in(db, "gql", query);
    let cypher = rows_in(db, "cypher", query);
    assert_eq!(gql, cypher, "GQL and Cypher differ for {query}");
    gql
}

/// The one row of `query`, in GQL and Cypher.
fn row(db: &GrafeoDB, query: &str) -> Vec<String> {
    let mut rows = rows(db, query);
    assert_eq!(rows.len(), 1, "{query}: {rows:?}");
    rows.remove(0)
}

const ALIX: &str = "(:Person {age: 19, name: 'Alix'})";
const GUS: &str = "(:Person {age: 88, name: 'Gus'})";
const AMSTERDAM: &str = "(:City {name: 'Amsterdam'})";
const KNOWS: &str = "[:KNOWS {w: 3}]";
const LIVES_IN: &str = "[:LIVES_IN {w: 19}]";

// ---------------------------------------------------------------------------
// List literals
// ---------------------------------------------------------------------------

/// A node in a list literal is the node, next to a plain number that must
/// stay a number (node IDs start at 0, so `3` would read as a node).
#[test]
fn a_node_in_a_list_literal_stays_a_node() {
    let db = people();
    assert_eq!(
        row(&db, "MATCH (n:Person {name: 'Alix'}) RETURN [n, 3] AS l"),
        [format!("[{ALIX}, 3]")]
    );
}

#[test]
fn a_list_literal_of_a_node_an_edge_and_a_node_keeps_each_kind() {
    let db = people();
    assert_eq!(
        row(
            &db,
            "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) RETURN [a, r, b] AS t"
        ),
        [format!("[{ALIX}, {KNOWS}, {GUS}]")]
    );
}

/// The list goes through WITH and keeps its kinds; an item's property is the
/// entity's.
#[test]
fn a_list_literal_keeps_its_kinds_through_with() {
    let db = people();
    assert_eq!(
        row(
            &db,
            "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) WITH [a, r, 3] AS l \
             RETURN l, l[0].name AS a, l[1].w AS w, l[-1] AS last"
        ),
        [
            format!("[{ALIX}, {KNOWS}, 3]"),
            "'Alix'".into(),
            "3".into(),
            "3".into()
        ]
    );
    assert_eq!(
        row(
            &db,
            "MATCH (n:Person {name: 'Gus'}) WITH [n] AS l RETURN l, l[0].age AS age"
        ),
        [format!("[{GUS}]"), "88".into()]
    );
}

/// The list holds the node, not a copy: membership still compares nodes,
/// and a property set later reads its new value.
#[test]
fn a_list_literal_holds_the_node_itself() {
    let db = people();
    assert_eq!(
        rows_in(
            &db,
            "cypher",
            "MATCH (n:Person {name: 'Alix'}) WITH [n] AS l MATCH (m:Person) WHERE m IN l \
             RETURN m.name AS name"
        ),
        [["'Alix'"]]
    );
    assert_eq!(
        row(
            &db,
            "MATCH (n:Person {name: 'Alix'}), (m:Person) WITH m, [n] AS l, {k: n} AS x \
             WHERE m IN l AND x.k = m AND l[0] = m RETURN m.name AS name"
        ),
        ["'Alix'"]
    );
    let set = db
        .execute_cypher(
            "MATCH (n:Person {name: 'Alix'}) WITH n, {p: n} AS x SET n.age = 3 \
             RETURN x.p.age AS age",
        )
        .unwrap();
    assert_eq!(set.rows(), [vec![Value::Int64(3)]]);
}

/// UNWIND of a list literal of nodes gives nodes.
#[test]
fn unwind_of_a_list_literal_of_nodes_gives_nodes() {
    let db = people();
    assert_eq!(
        rows(
            &db,
            "MATCH (a:Person {name: 'Alix'}), (b:City) UNWIND [a, b] AS x \
             RETURN x, x.name AS name ORDER BY name"
        ),
        [
            vec![ALIX.to_string(), "'Alix'".into()],
            vec![AMSTERDAM.to_string(), "'Amsterdam'".into()],
        ]
    );
}

/// UNWIND of a list of nodes and edges gives each item as its own kind: a
/// property read takes that node or edge, never the other kind with the same
/// ID (Alix and KNOWS are both 0, Gus and LIVES_IN both 1), and RETURN gives
/// each as itself.
#[test]
fn unwind_of_a_list_of_nodes_and_edges_keeps_each_kind() {
    let db = people();
    assert_eq!(
        rows(
            &db,
            "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b)-[s:LIVES_IN]->(c) \
             UNWIND [a, r, b, s, c] AS x RETURN x, x.name AS name, x.w AS w"
        ),
        [
            vec![ALIX.to_string(), "'Alix'".into(), "null".into()],
            vec![KNOWS.to_string(), "null".into(), "3".into()],
            vec![GUS.to_string(), "'Gus'".into(), "null".into()],
            vec![LIVES_IN.to_string(), "null".into(), "19".into()],
            vec![AMSTERDAM.to_string(), "'Amsterdam'".into(), "null".into()],
        ]
    );
    // A number beside them stays a number: 1 is Gus's ID.
    assert_eq!(
        rows(
            &db,
            "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->() \
             UNWIND [a, r, 1] AS x RETURN x"
        ),
        [[ALIX], [KNOWS], ["1"]]
    );
    // Over more rows than one list: the kinds alternate within a chunk.
    assert_eq!(
        rows(
            &db,
            "MATCH (a)-[r]->(b) UNWIND [a, r, b] AS x \
             RETURN x.name AS name, x.w AS w ORDER BY w, name"
        ),
        [
            vec!["null".to_string(), "3".into()],
            vec!["null".to_string(), "19".into()],
            vec!["'Alix'".to_string(), "null".into()],
            vec!["'Amsterdam'".to_string(), "null".into()],
            vec!["'Gus'".to_string(), "null".into()],
            vec!["'Gus'".to_string(), "null".into()],
        ]
    );
}

// ---------------------------------------------------------------------------
// The items of a mixed list through operators that hold rows
// ---------------------------------------------------------------------------

/// Alix, the KNOWS edge and Gus as `x`: Alix and KNOWS are both 0.
const MIXED: &str = "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) UNWIND [a, r, b] AS x";

/// `rows` in a fixed order, for a query whose row order is not given.
fn sorted(mut rows: Vec<Vec<String>>) -> Vec<Vec<String>> {
    rows.sort();
    rows
}

/// What `x.name` and `x.w` read for Alix, KNOWS and Gus.
fn name_and_w() -> Vec<Vec<String>> {
    sorted(vec![
        vec!["'Alix'".into(), "null".into()],
        vec!["'Gus'".into(), "null".into()],
        vec!["null".into(), "3".into()],
    ])
}

/// A sort, DISTINCT and grouping hold the rows and give them back: each item
/// is still its own kind.
#[test]
fn items_of_a_mixed_list_keep_their_kind_through_sort_distinct_and_grouping() {
    let db = people();
    for tail in [
        "WITH x ORDER BY x.name RETURN x.name AS name, x.w AS w",
        "WITH x, 1 AS k ORDER BY k RETURN x.name AS name, x.w AS w",
        "WITH DISTINCT x RETURN x.name AS name, x.w AS w",
        "WITH x, count(*) AS n RETURN x.name AS name, x.w AS w",
    ] {
        assert_eq!(
            sorted(rows(&db, &format!("{MIXED} {tail}"))),
            name_and_w(),
            "{tail}"
        );
    }
    assert_eq!(
        sorted(rows(&db, &format!("{MIXED} WITH DISTINCT x RETURN x"))),
        sorted(vec![
            vec![ALIX.into()],
            vec![GUS.into()],
            vec![KNOWS.into()]
        ])
    );
    assert_eq!(
        row(
            &db,
            &format!("{MIXED} RETURN count(x) AS c, count(DISTINCT x) AS d")
        ),
        ["3", "3"]
    );
    assert_eq!(
        sorted(rows(
            &db,
            "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) UNWIND [a, r, b, r] AS x \
             WITH x, count(*) AS n RETURN x.name AS name, x.w AS w, n"
        )),
        sorted(vec![
            vec!["'Alix'".into(), "null".into(), "1".into()],
            vec!["'Gus'".into(), "null".into(), "1".into()],
            vec!["null".into(), "3".into(), "2".into()],
        ])
    );
}

/// `a` (node 0, five properties), `b` (1, none) and `m` (2, two), with the edges `r` (0, three
/// properties) and `s` (1, none): the order by id is no order by size, and a node and an edge
/// share each id.
fn uneven() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:A {p: 1, q: 2, t: 3, u: 4, v: 5})-[:K {w: 1, x: 2, y: 3}]->(:B)\
         -[:L]->(:M {p: 1, q: 2})",
    )
    .unwrap();
    db
}

/// The prefix that binds the variables of [`uneven`].
const UNEVEN: &str = "MATCH p = (a:A)-[r:K]->(b:B)-[s:L]->(m:M)";

/// The values of a one-column result, a node as `n0` and an edge as `e0` by its id.
fn tags(db: &GrafeoDB, language: &str, query: &str) -> Vec<String> {
    fn tag(value: &Value) -> String {
        match value {
            Value::Map(map) => {
                let get = |key: &str| map.get(&PropertyKey::new(key));
                match (get("_id"), get("_labels")) {
                    (Some(Value::Int64(id)), Some(_)) => format!("n{id}"),
                    (Some(Value::Int64(id)), None) => format!("e{id}"),
                    _ => "map".to_string(),
                }
            }
            Value::List(items) => {
                let items: Vec<String> = items.iter().map(tag).collect();
                format!("[{}]", items.join(", "))
            }
            Value::Path { .. } => "path".to_string(),
            other => describe(other),
        }
    }
    db.execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language}: {query}: {error}"))
        .rows()
        .iter()
        .map(|row| row.iter().map(tag).collect::<Vec<_>>().join(" "))
        .collect()
}

/// ORDER BY, with and without a LIMIT, `min` and `max` order the items of a mixed list by the
/// openCypher order: maps, nodes, edges, lists, paths, then the plain kinds (TCK WithOrderBy1
/// \[21\]); nodes and edges by id, whatever order they come in and however many properties they
/// have. DISTINCT and grouping under the sort keep one of each.
#[test]
fn items_of_a_mixed_list_sort_nodes_before_edges_by_id() {
    let db = uneven();
    for (arrivals, sorted) in [
        (
            ["r, b, s, a, m", "m, a, s, b, r", "b, r, m, a, s"],
            vec!["n0", "n1", "n2", "e0", "e1"],
        ),
        (
            [
                "{k: 1}, r, [1], b, 1, 'text', p, a, true",
                "true, a, p, 1, b, [1], 'text', r, {k: 1}",
                "'text', a, r, true, b, {k: 1}, 1, p, [1]",
            ],
            vec![
                "map", "n0", "n1", "e0", "[1]", "path", "'text'", "true", "1",
            ],
        ),
    ] {
        let reversed: Vec<&str> = sorted.iter().rev().copied().collect();
        let (low, high) = (sorted[0], sorted[sorted.len() - 1]);
        for items in arrivals {
            for language in ["gql", "cypher"] {
                let label = format!("{language}: [{items}]");
                let after = |unwind: &str, tail: &str| {
                    tags(
                        &db,
                        language,
                        &format!("{UNEVEN} UNWIND {unwind} AS x {tail}"),
                    )
                };
                let once = format!("[{items}]");
                let twice = format!("[{items}, {items}]");
                assert_eq!(
                    after(&once, "WITH x ORDER BY x RETURN x"),
                    sorted,
                    "{label}"
                );
                assert_eq!(
                    after(&once, "WITH x ORDER BY x DESC RETURN x"),
                    reversed,
                    "{label} DESC"
                );
                for limit in 1..=3 {
                    assert_eq!(
                        after(&once, &format!("WITH x ORDER BY x LIMIT {limit} RETURN x")),
                        sorted[..limit],
                        "{label} LIMIT {limit}"
                    );
                    assert_eq!(
                        after(
                            &once,
                            &format!("WITH x ORDER BY x DESC LIMIT {limit} RETURN x")
                        ),
                        reversed[..limit],
                        "{label} DESC LIMIT {limit}"
                    );
                }
                // In a list: element by element.
                assert_eq!(
                    after(&once, "WITH [x] AS l ORDER BY l RETURN l[0] AS v"),
                    sorted,
                    "{label} in a list"
                );
                assert_eq!(
                    after(&once, "RETURN min(x) AS low, max(x) AS high"),
                    [format!("{low} {high}")],
                    "{label} min and max"
                );
                assert_eq!(
                    after(&twice, "WITH DISTINCT x ORDER BY x RETURN x"),
                    sorted,
                    "{label} DISTINCT"
                );
                let counted: Vec<String> = sorted.iter().map(|item| format!("{item} 2")).collect();
                assert_eq!(
                    after(&twice, "WITH x, count(*) AS n ORDER BY x RETURN x, n"),
                    counted,
                    "{label} grouping"
                );
            }
        }
    }
}

/// A column of only nodes, or only edges, sorts by id too.
#[test]
fn a_column_of_one_kind_sorts_by_id() {
    let db = uneven();
    for (arrivals, sorted) in [
        (["b, a, m", "m, b, a", "a, m, b"], vec!["n0", "n1", "n2"]),
        (["s, r", "r, s", "s, r"], vec!["e0", "e1"]),
    ] {
        for items in arrivals {
            for language in ["gql", "cypher"] {
                let query = format!("{UNEVEN} UNWIND [{items}] AS x");
                assert_eq!(
                    tags(
                        &db,
                        language,
                        &format!("{query} WITH x ORDER BY x RETURN x")
                    ),
                    sorted,
                    "{language}: [{items}]"
                );
                assert_eq!(
                    tags(
                        &db,
                        language,
                        &format!("{query} WITH x ORDER BY x DESC LIMIT 1 RETURN x")
                    ),
                    sorted[sorted.len() - 1..],
                    "{language}: [{items}] DESC LIMIT 1"
                );
            }
        }
    }
}

/// RETURN orders nodes and edges as WITH does. It orders their records instead, which sort by
/// size first, so by how many properties they have.
#[test]
fn return_order_by_sorts_by_properties_until_fixed() {
    let db = uneven();
    for (items, right, wrong) in [
        (
            "r, b, s, a, m",
            ["n0", "n1", "n2", "e0", "e1"].as_slice(),
            ["n1", "n2", "e1", "n0", "e0"].as_slice(),
        ),
        ("m, b, a", &["n0", "n1", "n2"], &["n1", "n2", "n0"]),
        ("r, s", &["e0", "e1"], &["e1", "e0"]),
    ] {
        for language in ["gql", "cypher"] {
            let got = tags(
                &db,
                language,
                &format!("{UNEVEN} UNWIND [{items}] AS x RETURN x ORDER BY x"),
            );
            assert_ne!(
                got, right,
                "XPASS: openCypher orders RETURN as WITH (fix in 0.6.4) holds now; \
                 remove the xfail"
            );
            assert_eq!(
                got, wrong,
                "openCypher orders RETURN as WITH (fix in 0.6.4): \
                 neither the known outcome nor the right one"
            );
        }
    }
}

/// `<`, `=`, `<>` and `IN` on an item of a mixed list give what they give for the node or edge
/// matched by its own variable, the same value or the same error.
#[test]
fn comparisons_of_an_item_of_a_mixed_list_give_what_they_give_for_the_entity() {
    let db = people();
    let matched = "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b)-[s:LIVES_IN]->(c)";
    // `variable` as an item of a mixed list, under the name `alias`.
    let item = |variable: &str, alias: &str| {
        let carried = if alias == "y" {
            "a, r, b, s, c, x, y"
        } else {
            "a, r, b, s, c, x"
        };
        format!("UNWIND [{variable}, 'text'] AS {alias} WITH {carried} LIMIT 1")
    };
    for language in ["gql", "cypher"] {
        for left in ["a", "r", "b"] {
            for right in ["a", "r", "b", "s", "id(a)", "1", "'text'", "a.age", "null"] {
                for op in ["=", "<>", "<", "<=", ">", ">="] {
                    let typed = outcome(
                        &db,
                        language,
                        &format!("{matched} RETURN {left} {op} {right} AS v"),
                    );
                    let x = item(left, "x");
                    let mut forms = vec![
                        (format!("x {op} {right}"), x.clone()),
                        // The item on the right, so the operator turned around.
                        (
                            format!(
                                "{right} {} x",
                                match op {
                                    "<" => ">",
                                    "<=" => ">=",
                                    ">" => "<",
                                    ">=" => "<=",
                                    other => other,
                                }
                            ),
                            x.clone(),
                        ),
                    ];
                    if ["a", "r", "b", "s"].contains(&right) {
                        forms.push((format!("x {op} y"), format!("{x} {}", item(right, "y"))));
                    }
                    for (form, items) in forms {
                        assert_eq!(
                            outcome(
                                &db,
                                language,
                                &format!("{matched} {items} RETURN {form} AS v")
                            ),
                            typed,
                            "{language}: {form} for {left} {op} {right}"
                        );
                    }
                }
            }
            for list in [
                "[a, b]",
                "[r, s]",
                "[a, r]",
                "[1, 'text']",
                "[b, null]",
                "[]",
            ] {
                assert_eq!(
                    outcome(
                        &db,
                        language,
                        &format!("{matched} {} RETURN x IN {list} AS v", item(left, "x"))
                    ),
                    outcome(
                        &db,
                        language,
                        &format!("{matched} RETURN {left} IN {list} AS v")
                    ),
                    "{language}: {left} IN {list}"
                );
            }
        }
    }
}

/// `collect` holds the items in a list; RETURN gives each as its node or
/// edge, also after the list went through WITH and back through UNWIND.
#[test]
fn a_collected_mixed_list_returns_its_nodes_and_edges() {
    let db = people();
    assert_eq!(
        row(&db, &format!("{MIXED} RETURN collect(x) AS l")),
        [format!("[{ALIX}, {KNOWS}, {GUS}]")]
    );
    assert_eq!(
        rows(
            &db,
            &format!(
                "{MIXED} WITH collect(x) AS l UNWIND l AS y \
                 RETURN y, y.name AS name, y.w AS w"
            )
        ),
        [
            vec![ALIX.to_string(), "'Alix'".into(), "null".into()],
            vec![KNOWS.to_string(), "null".into(), "3".into()],
            vec![GUS.to_string(), "'Gus'".into(), "null".into()],
        ]
    );
    assert_eq!(
        row(
            &db,
            &format!("{MIXED} WITH collect(x) AS l RETURN {{k: l[1]}} AS m, [l[0], 1] AS p")
        ),
        [format!("{{k: {KNOWS}}}"), format!("[{ALIX}, 1]")]
    );
}

/// An item compared with a matched node or edge matches only that node or
/// edge, never the other kind with the same ID.
#[test]
fn an_item_of_a_mixed_list_equals_only_its_own_node_or_edge() {
    let db = people();
    assert_eq!(
        rows(
            &db,
            &format!("{MIXED} RETURN x = a AS is_a, x = r AS is_r, x IN [a, b] AS in_nodes")
        ),
        [
            ["true", "false", "true"],
            ["false", "true", "false"],
            ["false", "false", "true"]
        ]
    );
    // A join of the item with a matched node.
    assert_eq!(
        sorted(rows(
            &db,
            &format!("{MIXED} MATCH (y:Person) WHERE y = x RETURN y.name AS name")
        )),
        [["'Alix'"], ["'Gus'"]]
    );
    // A join of the items with each other.
    assert_eq!(
        row(
            &db,
            &format!(
                "{MIXED} WITH collect(x) AS l UNWIND l AS x1 UNWIND l AS x2 \
                 WITH x1, x2 WHERE x1 = x2 RETURN count(*) AS n"
            )
        ),
        ["3"]
    );
}

/// Each row of `query` in `language`, each value described, or the
/// GQLSTATUS of its error.
fn outcome(db: &GrafeoDB, language: &str, query: &str) -> Result<Vec<Vec<String>>, String> {
    db.execute_language(query, language, None)
        .map(|result| {
            result
                .rows()
                .iter()
                .map(|row| row.iter().map(describe).collect())
                .collect()
        })
        .map_err(|error| {
            grafeo_common::utils::gqlstatus::GqlStatus::from(&error)
                .as_str()
                .to_string()
        })
}

/// The functions and operators that take a value give for an item what they
/// give for that node or edge matched by its own variable, the same value or
/// the same error, in GQL and Cypher.
#[test]
fn functions_on_an_item_of_a_mixed_list_give_what_they_give_for_the_entity() {
    let db = people();
    for function in [
        // The entity's own functions
        "labels({})",
        "type({})",
        "keys({})",
        "properties({})",
        "id({})",
        "startNode({})",
        "endNode({})",
        // Its properties
        "{}.name",
        "toString({}.w)",
        "size(keys({}))",
        // Null tests, coalesce and CASE
        "{} IS NULL",
        "{} IS NOT NULL",
        "coalesce({}, 1)",
        "CASE WHEN {}.w IS NULL THEN 'node' ELSE 'edge' END",
        // Lists that hold it
        "size([{}, 1])",
        "head([{}])",
        "[{}, 1][0].name",
        "reverse([{}, 1])",
        // A string function and `||` on what is no string
        "toUpper({})",
        "size({})",
        "{} || 'a'",
    ] {
        for language in ["gql", "cypher"] {
            let item = function.replace("{}", "x");
            let mixed = outcome(&db, language, &format!("{MIXED} RETURN {item} AS v"));
            let typed: Result<Vec<Vec<String>>, String> = ["a", "r", "b"]
                .iter()
                .map(|variable| {
                    let one = function.replace("{}", variable);
                    outcome(
                        &db,
                        language,
                        &format!(
                            "MATCH (a:Person {{name: 'Alix'}})-[r:KNOWS]->(b) RETURN {one} AS v"
                        ),
                    )
                })
                .collect::<Result<Vec<_>, _>>()
                .map(|rows| rows.concat());
            assert_eq!(mixed, typed, "{language}: {function}");
        }
    }
    // A node or an edge is no number and has no text: arithmetic and text
    // of an item are refused as a value of the wrong type (22G12), and a
    // number function gives null. (The matched variable still answers with
    // its ID here, which is no oracle.)
    for (function, want) in [
        ("{} + 1", Err("22G12")),
        ("toString({})", Err("22G12")),
        ("toString([{}])", Err("22G12")),
        ("string_join([{}], ',')", Err("22G12")),
        ("abs({})", Ok("null")),
    ] {
        for language in ["gql", "cypher"] {
            let item = function.replace("{}", "x");
            let want = want.map(|value| vec![vec![value.to_string()]; 3]);
            assert_eq!(
                outcome(&db, language, &format!("{MIXED} RETURN {item} AS v")),
                want.map_err(str::to_string),
                "{language}: {function}"
            );
        }
    }
    assert_eq!(
        outcome(
            &db,
            "gql",
            &format!("{MIXED} RETURN CAST(x AS STRING) AS v")
        ),
        Err("22G12".to_string())
    );
    // The text aggregate refuses them, with the code an aggregate gives any
    // operand of the wrong type (22G03, as `sum` of a string).
    for language in ["gql", "cypher"] {
        assert_eq!(
            outcome(
                &db,
                language,
                &format!("{MIXED} RETURN listagg(x, ',') AS v")
            ),
            Err("22G03".to_string()),
            "{language}: listagg"
        );
    }
}

/// A node or an edge is no property value: a write of an item of a mixed
/// list, or of a list or map that holds one, is refused as a value of the
/// wrong type (22G12), and nothing is written. The direct API refuses it
/// too.
#[test]
fn setting_a_property_to_a_node_or_edge_of_a_mixed_list_is_refused() {
    let db = people();
    let alix = db
        .execute("MATCH (a:Person {name: 'Alix'}) RETURN id(a)")
        .unwrap()
        .rows()[0][0]
        .clone();
    let Value::Int64(alix) = alix else {
        panic!("id: {alix:?}")
    };
    let alix = grafeo_common::types::NodeId::new(u64::try_from(alix).unwrap());
    // The change feed records nothing of a refused write.
    #[cfg(feature = "cdc")]
    let events = || {
        db.cdc_log()
            .history(grafeo_engine::cdc::EntityId::Node(alix))
            .len()
    };
    #[cfg(feature = "cdc")]
    let before = events();
    for (language, write) in [
        ("gql", "SET a.p = x"),
        ("cypher", "SET a.p = x"),
        ("gql", "SET a.p = [x]"),
        ("cypher", "SET a.p = [1, x]"),
        ("cypher", "SET a += {p: x}"),
        ("gql", "INSERT (:Copy {p: x})"),
        ("cypher", "CREATE (:Copy {p: x})"),
        ("cypher", "MERGE (c:Copy {k: 1}) ON CREATE SET c.p = x"),
    ] {
        let query = format!("{MIXED} {write}");
        let result = match language {
            "gql" => db.execute(&query),
            _ => db.execute_cypher(&query),
        };
        let error = result.expect_err(&query);
        assert_eq!(
            grafeo_common::utils::gqlstatus::GqlStatus::from(&error).as_str(),
            "22G12",
            "{query}: {error}"
        );
    }
    assert_eq!(
        row(
            &db,
            "MATCH (n) WHERE n.p IS NOT NULL OR n:Copy RETURN count(n) AS n"
        ),
        ["0"]
    );
    for value in [
        Value::NodeRef(alix),
        Value::List(vec![Value::EdgeRef(grafeo_common::types::EdgeId::new(0))].into()),
    ] {
        assert!(
            db.set_node_property(alix, "p", value.clone()).is_err(),
            "{value:?}"
        );
    }
    assert_eq!(
        row(&db, "MATCH (n) WHERE n.p IS NOT NULL RETURN count(n) AS n"),
        ["0"]
    );
    #[cfg(feature = "cdc")]
    assert_eq!(events(), before);
}

/// No result holds a node or edge reference, at any depth: every query above
/// gives nodes and edges as records.
#[test]
fn no_node_or_edge_reference_reaches_a_query_result() {
    fn holds_reference(value: &Value) -> bool {
        match value {
            Value::NodeRef(_) | Value::EdgeRef(_) => true,
            Value::List(items) => items.iter().any(holds_reference),
            Value::Map(map) => map.values().any(holds_reference),
            Value::Path { nodes, edges } => {
                nodes.iter().any(holds_reference) || edges.iter().any(holds_reference)
            }
            _ => false,
        }
    }
    let db = people();
    for tail in [
        "RETURN x",
        "RETURN collect(x) AS l",
        "RETURN [x, 1] AS l, {k: x} AS m",
        "WITH DISTINCT x RETURN x",
        "WITH x ORDER BY x RETURN x",
        "WITH collect(x) AS l UNWIND l AS y RETURN y, l",
        "RETURN coalesce(x, 1) AS c, CASE WHEN x.w IS NULL THEN x ELSE [x] END AS v",
    ] {
        let query = format!("{MIXED} {tail}");
        for result in [
            db.execute(&query).unwrap(),
            db.execute_cypher(&query).unwrap(),
        ] {
            for row in result.rows() {
                assert!(!row.iter().any(holds_reference), "{query}: {row:?}");
            }
        }
    }
}

/// The prefix that binds the matched variables `a`, `r` and `b`.
const MATCHED: &str = "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b)";

/// The node items of a mixed list, `a` and `b`, as `x`.
const NODE_ITEMS: &str = "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) UNWIND [a, r, b] AS x \
                          WITH x WHERE x:Person";

/// The edge item of a mixed list, `r`, as `x`.
const EDGE_ITEM: &str = "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) UNWIND [a, r, b] AS x \
                         WITH x WHERE type(x) = 'KNOWS'";

/// The outcome of `clause` with `{}` as the item `x` after `items`, and, as
/// the oracle, the outcomes of `clause` with `{}` as each matched variable of
/// `variables` after [`MATCHED`], joined; rows sorted.
fn item_and_oracle(
    db: &GrafeoDB,
    language: &str,
    items: &str,
    variables: &[&str],
    clause: &str,
) -> (
    Result<Vec<Vec<String>>, String>,
    Result<Vec<Vec<String>>, String>,
) {
    let item = outcome(
        db,
        language,
        &format!("{items} {}", clause.replace("{}", "x")),
    )
    .map(sorted);
    let mut oracle = Ok(Vec::new());
    for variable in variables {
        let rows = outcome(
            db,
            language,
            &format!("{MATCHED} {}", clause.replace("{}", variable)),
        );
        oracle = match (oracle, rows) {
            (Ok(mut all), Ok(rows)) => {
                all.extend(rows);
                Ok(all)
            }
            (Err(error), _) | (_, Err(error)) => Err(error),
        };
    }
    (item, oracle.map(sorted))
}

/// The graph as text, to compare what a write left.
const GRAPH: &str = "MATCH (n) OPTIONAL MATCH (n)-[e]->(m) RETURN labels(n) AS l, \
                     properties(n) AS p, type(e) AS t, properties(e) AS q, m.name AS m";

/// Every clause that takes a node or an edge variable does with an item of a
/// mixed list what it does with that node or edge matched by its own variable:
/// the same rows, or the same graph after a write.
#[test]
fn every_clause_on_an_item_of_a_mixed_list_does_what_it_does_on_the_entity() {
    let db = people();
    let reads_on_nodes: &[(&str, &str)] = &[
        (
            "cypher",
            "MATCH ({})-[e]->(y) RETURN {}.name AS n, y.name AS y",
        ),
        (
            "cypher",
            "MATCH ({})<-[e]-(y) RETURN {}.name AS n, y.name AS y",
        ),
        (
            "cypher",
            "OPTIONAL MATCH ({})-[e]->(y) RETURN {}.name AS n, y.name AS y",
        ),
        (
            "cypher",
            "OPTIONAL MATCH ({})<-[e]-(y) RETURN {}.name AS n, y.name AS y",
        ),
        (
            "cypher",
            "MATCH ({})-[*1..2]->(y) RETURN {}.name AS n, y.name AS y",
        ),
        (
            "cypher",
            "MATCH p = shortestPath(({})-[*]-(c:City)) RETURN {}.name AS n, length(p) AS l",
        ),
        ("cypher", "RETURN {}.name AS n, COUNT { ({})-->() } AS c"),
        (
            "gql",
            "MATCH ({})-[e]->(y) RETURN {}.name AS n, y.name AS y",
        ),
        (
            "gql",
            "OPTIONAL MATCH ({})<-[e]-(y) RETURN {}.name AS n, y.name AS y",
        ),
    ];
    for (language, clause) in reads_on_nodes {
        let (item, oracle) = item_and_oracle(&db, language, NODE_ITEMS, &["a", "b"], clause);
        assert_eq!(item, oracle, "{language}: {clause}");
    }
    let reads_on_edges: &[(&str, &str)] = &[
        (
            "cypher",
            "RETURN startNode({}).name AS s, endNode({}).name AS t, {}.w AS w",
        ),
        (
            "cypher",
            "MATCH (s)-[{}]->(t) RETURN s.name AS s, t.name AS t",
        ),
    ];
    for (language, clause) in reads_on_edges {
        let (item, oracle) = item_and_oracle(&db, language, EDGE_ITEM, &["r"], clause);
        assert_eq!(item, oracle, "{language}: {clause}");
    }

    // Writes: each on a fresh graph; the graph after the write on the items
    // equals the graph after it on the matched variables, unwound from a list
    // of one kind (in one statement, as a write on `a` can unmatch `b`).
    let after = |items: &str, variables: &[&str], language: &str, clause: &str| {
        let graph = |prefix: &str| {
            let db = people();
            outcome(
                &db,
                language,
                &format!("{prefix} {}", clause.replace("{}", "x")),
            )
            .unwrap_or_else(|status| panic!("{language}: {clause}: {status}"));
            sorted(rows(&db, GRAPH))
        };
        assert_eq!(
            graph(items),
            graph(&format!("{MATCHED} UNWIND [{}] AS x", variables.join(", "))),
            "{language}: {clause}"
        );
    };
    let writes_on_nodes: &[(&str, &str)] = &[
        ("cypher", "MATCH (c:City) CREATE ({})-[:VISITS]->(c)"),
        ("cypher", "MATCH (c:City) MERGE ({})-[:VISITS]->(c)"),
        ("cypher", "SET {}.p = 1"),
        ("cypher", "SET {}:Tagged"),
        ("cypher", "REMOVE {}.age"),
        ("cypher", "REMOVE {}:Person"),
        ("cypher", "DETACH DELETE {}"),
        ("gql", "SET {}.p = 1"),
        ("gql", "SET {}:Tagged"),
        ("gql", "REMOVE {}.age"),
        ("gql", "DETACH DELETE {}"),
    ];
    for (language, clause) in writes_on_nodes {
        after(NODE_ITEMS, &["a", "b"], language, clause);
    }
    let writes_on_edges: &[(&str, &str)] = &[
        ("cypher", "SET {}.p = 1"),
        ("cypher", "REMOVE {}.w"),
        ("cypher", "DELETE {}"),
        ("gql", "SET {}.p = 1"),
        ("gql", "DELETE {}"),
    ];
    for (language, clause) in writes_on_edges {
        after(EDGE_ITEM, &["r"], language, clause);
    }
}

/// An edge item where a node belongs, or a node item where an edge belongs,
/// is refused as an operand of the wrong kind (22G12: the item is typed only
/// as the statement runs), and nothing is written.
#[test]
fn an_item_of_the_wrong_kind_for_its_place_is_refused() {
    let refused: &[(&str, &str, &str)] = &[
        ("cypher", EDGE_ITEM, "MATCH (x)-[e]->(y) RETURN y"),
        ("cypher", EDGE_ITEM, "MATCH (x)<-[e]-(y) RETURN y"),
        ("cypher", EDGE_ITEM, "OPTIONAL MATCH (x)-[e]->(y) RETURN y"),
        ("cypher", EDGE_ITEM, "MATCH (x)-[*1..2]->(y) RETURN y"),
        ("cypher", EDGE_ITEM, "RETURN COUNT { (x)-->() } AS c"),
        (
            "cypher",
            EDGE_ITEM,
            "MATCH p = shortestPath((x)-[*]-(c:City)) RETURN length(p) AS l",
        ),
        (
            "cypher",
            EDGE_ITEM,
            "MATCH p = shortestPath((c:City)-[*]-(x)) RETURN length(p) AS l",
        ),
        ("cypher", EDGE_ITEM, "MATCH (x)-->() RETURN count(*) AS c"),
        ("gql", EDGE_ITEM, "MATCH (x)-->() RETURN count(*) AS c"),
        ("cypher", NODE_ITEMS, "RETURN COUNT { ()-[x]->() } AS c"),
        ("cypher", NODE_ITEMS, "RETURN EXISTS { ()-[x]->() } AS e"),
        (
            "cypher",
            NODE_ITEMS,
            "MATCH (s) RETURN COUNT { (s)-[x]->() } AS c",
        ),
        ("cypher", EDGE_ITEM, "SET x:Tagged"),
        (
            "cypher",
            EDGE_ITEM,
            "MATCH (c:City) CREATE (x)-[:VISITS]->(c)",
        ),
        ("gql", EDGE_ITEM, "MATCH (x)-[e]->(y) RETURN y"),
        ("cypher", NODE_ITEMS, "MATCH (s)-[x]->(t) RETURN s"),
        ("cypher", NODE_ITEMS, "MATCH (s)<-[x]-(t) RETURN s"),
        ("gql", NODE_ITEMS, "MATCH (s)-[x]->(t) RETURN s"),
        // Patterns that share only the item with the row, joined on it
        (
            "cypher",
            NODE_ITEMS,
            "WITH x WHERE EXISTS { ()-[x]->() } RETURN 1 AS one",
        ),
        (
            "cypher",
            NODE_ITEMS,
            "WITH x WHERE NOT EXISTS { ()-[x]->() } RETURN 1 AS one",
        ),
        (
            "cypher",
            NODE_ITEMS,
            "WITH x WHERE ()-[x]->() RETURN 1 AS one",
        ),
        (
            "cypher",
            NODE_ITEMS,
            "WITH x WHERE x.age > 0 AND EXISTS { ()-[x]->() } RETURN 1 AS one",
        ),
        (
            "cypher",
            EDGE_ITEM,
            "WITH x WHERE EXISTS { (:Person)-->(x) } RETURN 1 AS one",
        ),
        (
            "cypher",
            NODE_ITEMS,
            "MATCH (c:City), ()-[x]->() RETURN 1 AS one",
        ),
        (
            "cypher",
            NODE_ITEMS,
            "OPTIONAL MATCH ()-[x]->() RETURN 1 AS one",
        ),
        (
            "gql",
            NODE_ITEMS,
            "WITH x WHERE EXISTS { MATCH ()-[x]->() } RETURN 1 AS one",
        ),
        (
            "gql",
            NODE_ITEMS,
            "WITH x WHERE NOT EXISTS { MATCH ()-[x]->() } RETURN 1 AS one",
        ),
    ];
    for (language, items, clause) in refused {
        let db = people();
        let before = sorted(rows(&db, GRAPH));
        assert_eq!(
            outcome(&db, language, &format!("{items} {clause}")),
            Err("22G12".to_string()),
            "{language}: {clause}"
        );
        assert_eq!(sorted(rows(&db, GRAPH)), before, "{language}: {clause}");
    }
}

/// The other conditions of a WHERE run before its `EXISTS`, wherever they
/// stand in it: an item they drop is not refused by the pattern.
#[test]
fn a_condition_beside_an_exists_keeps_an_item_of_the_other_kind_out() {
    let db = people();
    let edge = || Ok(vec![vec!["'KNOWS'".to_string()]]);
    let nodes = || Ok(vec![vec!["'Alix'".to_string()], vec!["'Gus'".to_string()]]);
    for (language, exists) in [
        ("cypher", "EXISTS { ()-[x]->() }"),
        ("gql", "EXISTS { MATCH ()-[x]->() }"),
    ] {
        for condition in [
            format!("type(x) = 'KNOWS' AND {exists}"),
            format!("{exists} AND type(x) = 'KNOWS'"),
            format!("{exists} AND {exists} AND type(x) = 'KNOWS'"),
        ] {
            let query = format!(
                "{MATCHED} UNWIND [a, r, b] AS x WITH x WHERE {condition} RETURN type(x) AS t"
            );
            assert_eq!(
                outcome(&db, language, &query),
                edge(),
                "{language}: {query}"
            );
        }
        let query = format!(
            "{MATCHED} UNWIND [a, r, b] AS x WITH x WHERE x:Person AND NOT EXISTS {{ {}(:City)-->(x) }} RETURN x.name AS n",
            if language == "gql" { "MATCH " } else { "" }
        );
        assert_eq!(
            outcome(&db, language, &query).map(sorted),
            nodes(),
            "{language}: {query}"
        );
    }
}

/// Only a place of a pattern refuses an item of the other kind: where an item
/// is compared as a value (`=`, `IN`, EXCEPT, INTERSECT), one of another kind
/// is not equal, however the comparison is joined.
#[test]
fn an_item_compared_as_a_value_is_unequal_to_another_kind() {
    let db = people();
    let items = format!("{MATCHED} UNWIND [a, r, b] AS x");
    let both = || Ok(vec![vec![ALIX.to_string()], vec![GUS.to_string()]]);
    for language in ["gql", "cypher"] {
        for clause in [
            "MATCH (c:Person) WHERE c = x RETURN c",
            "WITH a, b, x WHERE x IN [a, b] RETURN x",
            "WITH x WHERE EXISTS { MATCH (c:Person) WHERE c = x } RETURN x",
            "WITH x WHERE NOT EXISTS { MATCH (c:Person) WHERE c = x } WITH x \
             WHERE x:Person RETURN x",
        ] {
            let expected = if clause.contains("NOT") {
                Ok(Vec::new())
            } else {
                both()
            };
            assert_eq!(
                outcome(&db, language, &format!("{items} {clause}")).map(sorted),
                expected.map(sorted),
                "{language}: {clause}"
            );
        }
    }
    for (operator, expected) in [
        ("EXCEPT", vec![vec![KNOWS.to_string()]]),
        (
            "INTERSECT",
            vec![vec![ALIX.to_string()], vec![GUS.to_string()]],
        ),
    ] {
        let query = format!("{items} RETURN x {operator} MATCH (n:Person) RETURN n AS x");
        assert_eq!(
            outcome(&db, "gql", &query).map(sorted),
            Ok(sorted(expected)),
            "{query}"
        );
    }
}

/// Gremlin: the vertices of an unfolded path expand and drop as vertices.
#[cfg(feature = "gremlin")]
#[test]
fn gremlin_steps_on_an_unfolded_path_take_its_vertices() {
    let db = people();
    let path = "g.V().has('name', 'Alix').outE('KNOWS').inV().path().unfold().hasLabel('Person')";
    assert_eq!(
        sorted(outcome(&db, "gremlin", &format!("{path}.out().values('name')")).unwrap()),
        [["'Amsterdam'"], ["'Gus'"]]
    );
    outcome(&db, "gremlin", &format!("{path}.drop()")).unwrap();
    assert_eq!(rows(&db, "MATCH (n) RETURN n.name AS n"), [["'Amsterdam'"]]);
}

// ---------------------------------------------------------------------------
// Map literals
// ---------------------------------------------------------------------------

#[test]
fn a_node_and_an_edge_in_a_map_literal_keep_their_kind() {
    let db = people();
    assert_eq!(
        row(
            &db,
            "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) RETURN {k: a, e: r, n: 3} AS m"
        ),
        [format!("{{e: {KNOWS}, k: {ALIX}, n: 3}}")]
    );
}

/// The case of LDBC SNB IC7: `{msg: m}.msg.id`, through WITH.
#[test]
fn a_property_of_a_node_in_a_map_reads_the_node() {
    let db = people();
    assert_eq!(
        row(
            &db,
            "MATCH (m:Person {name: 'Gus'}) WITH {msg: m, t: 19} AS x \
             RETURN x.msg.name AS name, x.msg AS msg, x.t AS t, x.msg.age + x.t AS sum"
        ),
        ["'Gus'".to_string(), GUS.into(), "19".into(), "107".into()]
    );
    assert_eq!(
        row(
            &db,
            "MATCH ()-[r:LIVES_IN]->() WITH {e: r} AS x RETURN x.e.w AS w, x.e AS e"
        ),
        ["19".to_string(), LIVES_IN.into()]
    );
}

/// A map inside a map, read in one expression and through WITH.
#[test]
fn a_node_in_a_nested_map_stays_a_node() {
    let db = people();
    assert_eq!(
        row(
            &db,
            "MATCH (n:City) WITH n, {outer: {inner: n}} AS x \
             RETURN x, x.outer.inner.name AS name, {k: n}.k.name AS direct"
        ),
        [
            format!("{{outer: {{inner: {AMSTERDAM}}}}}"),
            "'Amsterdam'".into(),
            "'Amsterdam'".into()
        ]
    );
}

/// A list, a map or a path that is one item of a mixed list holds its nodes and edges as records
/// where the item stands beside a value whose kind is known.
#[test]
fn a_collection_in_a_mixed_list_keeps_its_nodes_and_edges_beside_another_value() {
    let db = people();
    let pair = format!("[{ALIX}, {KNOWS}]");
    let a_and_pair = format!("{MATCHED} UNWIND [a, [a, r]] AS x");
    for (query, expected) in [
        (
            format!("{a_and_pair} RETURN [a, x]"),
            [format!("[{ALIX}, {ALIX}]"), format!("[{ALIX}, {pair}]")],
        ),
        (
            format!("{a_and_pair} RETURN {{n: a, x: x}}"),
            [
                format!("{{n: {ALIX}, x: {ALIX}}}"),
                format!("{{n: {ALIX}, x: {pair}}}"),
            ],
        ),
        (
            format!("{a_and_pair} RETURN coalesce(x, a)"),
            [ALIX.to_string(), pair.clone()],
        ),
        (
            format!("{a_and_pair} RETURN CASE WHEN true THEN x ELSE a END"),
            [ALIX.to_string(), pair.clone()],
        ),
        (
            format!("{MATCHED} UNWIND [a, {{k: r}}] AS x WITH x, a RETURN [a, {{y: x}}]"),
            [
                format!("[{ALIX}, {{y: {ALIX}}}]"),
                format!("[{ALIX}, {{y: {{k: {KNOWS}}}}}]"),
            ],
        ),
        (
            "MATCH p = (a:Person {name: 'Alix'})-[r:KNOWS]->(b) UNWIND [a, [p, 1]] AS x \
             RETURN [a, x]"
                .to_string(),
            [
                format!("[{ALIX}, {ALIX}]"),
                format!("[{ALIX}, [<{ALIX}, {KNOWS}, {GUS}>, 1]]"),
            ],
        ),
        (
            // Without a node or an edge in it, the list is what it was.
            format!("{MATCHED} UNWIND [a, [0, [1]]] AS x RETURN [a, x]"),
            [format!("[{ALIX}, {ALIX}]"), format!("[{ALIX}, [0, [1]]]")],
        ),
    ] {
        assert_eq!(rows(&db, &query), expected.map(|row| vec![row]), "{query}");
    }
    assert_eq!(
        rows_in(
            &db,
            "cypher",
            &format!("{MATCHED} RETURN [z IN [a, [b, r]] | [z, a]]")
        ),
        [[format!("[[{ALIX}, {ALIX}], [[{GUS}, {KNOWS}], {ALIX}]]")]]
    );
}

/// A node deleted in the statement is null in such a list, as it is on its own.
#[test]
fn a_deleted_node_in_a_list_of_a_mixed_list_is_null() {
    for language in ["gql", "cypher"] {
        let db = people();
        let query = format!(
            "{MATCHED} WITH a, b, [1, [b, 2]] AS l DETACH DELETE b WITH a, l UNWIND l AS x \
             RETURN [a, x]"
        );
        assert_eq!(
            rows_in(&db, language, &query),
            [[format!("[{ALIX}, 1]")], [format!("[{ALIX}, [null, 2]]")]],
            "{language}"
        );
    }
}

/// `collect` of maps keeps the nodes in them, also the first one (`head`),
/// as LDBC SNB IC7 reads it.
#[test]
fn collect_of_maps_keeps_their_nodes() {
    let db = people();
    assert_eq!(
        row(
            &db,
            "MATCH (n:Person {name: 'Alix'}) WITH collect({p: n, t: 3}) AS xs \
             RETURN xs, head(xs).p.name AS name, head(xs).t AS t, xs[0].p AS first"
        ),
        [
            format!("[{{p: {ALIX}, t: 3}}]"),
            "'Alix'".into(),
            "3".into(),
            ALIX.into()
        ]
    );
}

/// The IC7 query shape: the latest like per liker as a map of the message
/// and the time, read after grouping.
#[test]
fn the_head_of_collected_maps_per_group_reads_its_node() {
    let db = people();
    let query = "MATCH (a:Person)-[k]->(b) WITH a, b, k.w AS w ORDER BY w DESC \
                 WITH a, head(collect({msg: b, w: w})) AS latest \
                 RETURN a.name AS a, latest.msg.name AS msg, latest.w AS w, latest.msg AS node \
                 ORDER BY a";
    assert_eq!(
        rows_in(&db, "cypher", query),
        [
            vec!["'Alix'".to_string(), "'Gus'".into(), "3".into(), GUS.into()],
            vec![
                "'Gus'".to_string(),
                "'Amsterdam'".into(),
                "19".into(),
                AMSTERDAM.into()
            ],
        ]
    );
}

/// Grouping on a map keeps its node, in the group key and after WITH.
#[test]
fn grouping_on_a_map_keeps_its_node() {
    let db = people();
    assert_eq!(
        rows(
            &db,
            "MATCH (a:Person)-[]->(b) RETURN {p: a} AS x, count(b) AS c ORDER BY c"
        ),
        [
            vec![format!("{{p: {ALIX}}}"), "1".into()],
            vec![format!("{{p: {GUS}}}"), "1".into()],
        ]
    );
    assert_eq!(
        rows(
            &db,
            "MATCH (a:Person)-[]->(b) WITH {p: a} AS x, count(b) AS c \
             RETURN x.p.name AS name, c ORDER BY name"
        ),
        [
            vec!["'Alix'".to_string(), "1".into()],
            vec!["'Gus'".to_string(), "1".into()],
        ]
    );
}

/// UNWIND of a collected list of maps gives maps whose nodes stay nodes.
#[test]
fn unwind_of_collected_maps_keeps_their_nodes() {
    let db = people();
    assert_eq!(
        rows(
            &db,
            "MATCH (n:Person) WITH collect({p: n}) AS xs UNWIND xs AS x \
             RETURN x, x.p.name AS name ORDER BY name"
        ),
        [
            vec![format!("{{p: {ALIX}}}"), "'Alix'".into()],
            vec![format!("{{p: {GUS}}}"), "'Gus'".into()],
        ]
    );
}

// ---------------------------------------------------------------------------
// startNode and endNode
// ---------------------------------------------------------------------------

#[test]
fn startnode_and_endnode_return_nodes() {
    let db = people();
    assert_eq!(
        row(
            &db,
            "MATCH ()-[r:KNOWS]->() RETURN startNode(r) AS s, endNode(r) AS e, \
             startNode(r).name AS sn, endNode(r).age AS ea"
        ),
        [ALIX.to_string(), GUS.into(), "'Alix'".into(), "88".into()]
    );
    assert_eq!(
        row(
            &db,
            "MATCH ()-[r:LIVES_IN]->() WITH endNode(r) AS e RETURN e, e.name AS name"
        ),
        [AMSTERDAM.to_string(), "'Amsterdam'".into()]
    );
}

// ---------------------------------------------------------------------------
// Whole paths
// ---------------------------------------------------------------------------

/// `RETURN p` gives the path's nodes and edges, the same values `nodes(p)`
/// and `relationships(p)` give.
#[test]
fn a_returned_path_holds_its_nodes_and_edges() {
    let db = people();
    let path = format!("<{ALIX}, {KNOWS}, {GUS}>");
    assert_eq!(
        row(
            &db,
            "MATCH p = (:Person {name: 'Alix'})-[:KNOWS]->() \
             RETURN p, nodes(p) AS n, relationships(p) AS r"
        ),
        [
            path.clone(),
            format!("[{ALIX}, {GUS}]"),
            format!("[{KNOWS}]")
        ]
    );
    let two_hops = format!("<{ALIX}, {KNOWS}, {GUS}, {LIVES_IN}, {AMSTERDAM}>");
    assert_eq!(
        row(
            &db,
            "MATCH p = (:Person {name: 'Alix'})-[:KNOWS]->()-[:LIVES_IN]->() RETURN p"
        ),
        std::slice::from_ref(&two_hops)
    );
    assert_eq!(
        rows_in(
            &db,
            "cypher",
            "MATCH p = (:Person {name: 'Alix'})-[*1..2]->() RETURN p ORDER BY length(p)"
        ),
        [vec![path.clone()], vec![two_hops.clone()]]
    );
    assert_eq!(
        rows_in(
            &db,
            "gql",
            "MATCH p = (:Person {name: 'Alix'})-[]->{1,2}() RETURN p ORDER BY length(p)"
        ),
        [vec![path.clone()], vec![two_hops.clone()]]
    );
    assert_eq!(
        rows_in(
            &db,
            "cypher",
            "MATCH p = shortestPath((:Person {name: 'Alix'})-[*]->(:City)) RETURN p"
        ),
        [vec![two_hops.clone()]]
    );
    assert_eq!(
        rows_in(
            &db,
            "gql",
            "MATCH p = ANY SHORTEST (:Person {name: 'Alix'})-[]->*(:City) RETURN p"
        ),
        [vec![two_hops]]
    );
}

/// A path keeps its nodes and edges through WITH, `collect`, UNWIND and
/// grouping (a grouped path used to come back as the text `Path(2 nodes, 1
/// edges)`).
#[test]
fn a_path_keeps_its_nodes_and_edges_through_with_and_collect() {
    let db = people();
    let path = format!("<{ALIX}, {KNOWS}, {GUS}>");
    assert_eq!(
        row(
            &db,
            "MATCH p = (:Person {name: 'Alix'})-[:KNOWS]->() WITH p AS q, collect(p) AS ps \
             RETURN q, ps, [q] AS l, {path: q} AS m"
        ),
        [
            path.clone(),
            format!("[{path}]"),
            format!("[{path}]"),
            format!("{{path: {path}}}")
        ]
    );
    assert_eq!(
        row(
            &db,
            "MATCH p = (:Person {name: 'Alix'})-[:KNOWS]->() WITH collect(p) AS ps \
             UNWIND ps AS u RETURN u"
        ),
        std::slice::from_ref(&path)
    );
    assert_eq!(
        row(
            &db,
            "MATCH p = (:Person {name: 'Alix'})-[:KNOWS]->() RETURN p, count(*) AS c"
        ),
        [path, "1".into()]
    );
}

/// The functions that read a node or an edge read one taken from a list, a
/// map or `startNode`, as they read a pattern variable.
#[test]
fn functions_read_a_node_or_edge_taken_from_a_value() {
    let db = people();
    assert_eq!(
        row(
            &db,
            "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) WITH r, [r] AS rs, {e: r, n: b} AS x \
             RETURN labels(startNode(r)) AS l, type(head(rs)) AS t, type(x.e) AS te, \
             labels(x.n) AS ln, endNode(rs[0]).name AS e"
        ),
        ["['Person']", "'KNOWS'", "'KNOWS'", "['Person']", "'Gus'"]
    );
    assert_eq!(
        rows_in(
            &db,
            "cypher",
            "MATCH p = (:Person {name: 'Alix'})-[*2]->() \
             WITH p, collect(startNode(last(relationships(p)))) AS mids \
             RETURN nodes(p)[0].name AS first, [n IN nodes(p) | n.name] AS names, \
             mids[0].name AS mid, head(mids) AS node, last(nodes(p)).name AS target"
        ),
        [[
            "'Alix'".to_string(),
            "['Alix', 'Gus', 'Amsterdam']".into(),
            "'Gus'".into(),
            GUS.into(),
            "'Amsterdam'".into()
        ]]
    );
}

/// A key read of an aggregate in the same clause (`head(collect(n)).name`)
/// computes the aggregate first, then reads the collected node's property.
#[test]
fn a_key_read_of_an_aggregate_in_the_same_clause_reads_the_collected_node() {
    let db = people();
    for language in ["gql", "cypher"] {
        for query in [
            "MATCH (n:Person) WITH n ORDER BY n.name RETURN head(collect(n)).name AS first",
            "MATCH (n:Person) WITH n ORDER BY n.name RETURN collect(n)[0].name AS first",
        ] {
            assert_eq!(
                rows_in(&db, language, query),
                vec![vec!["'Alix'".to_string()]],
                "{language}: {query}"
            );
        }
    }
    assert_eq!(
        row(
            &db,
            "MATCH (n:Person {name: 'Gus'}) WITH collect(n) AS ns RETURN head(ns).name AS first"
        ),
        ["'Gus'"]
    );
}

// ---------------------------------------------------------------------------
// size() of a string
// ---------------------------------------------------------------------------

/// `size` of a string counts its characters, as `char_length` does
/// (openCypher `size()`, ISO/IEC 39075 20.22 CHAR_LENGTH), not its UTF-8
/// bytes; `octet_length` counts bytes. A negative index into a string
/// counts characters from the end.
#[test]
fn size_of_a_string_counts_characters() {
    let db = people();
    assert_eq!(
        row(
            &db,
            "RETURN size('\u{1F337}') AS tulip, size('Amsterdam') AS city, size('Praha \u{10D}') AS c, \
             char_length('\u{1F337}') AS chars, octet_length('\u{1F337}') AS bytes, \
             '\u{1F337}b'[-1] AS last"
        ),
        ["1", "9", "7", "1", "4", "'b'"]
    );
}

/// What has the property `p` in the graph, by kind: nodes, then edges.
fn with_p(db: &GrafeoDB) -> [i64; 2] {
    [
        "MATCH (x) WHERE x.p IS NOT NULL RETURN count(x) AS n",
        "MATCH ()-[x]->() WHERE x.p IS NOT NULL RETURN count(x) AS n",
    ]
    .map(|query| {
        db.execute_cypher(query).unwrap().rows()[0][0]
            .as_int64()
            .unwrap()
    })
}

/// A property holds no node and no edge, in whatever form the value comes:
/// the variable, a list, a map, an expression, a path. The write is refused
/// (22G12) with the way to store the id, and nothing is written.
#[test]
fn no_form_of_a_write_stores_a_node_or_an_edge() {
    let path = "MATCH p = (a:Person {name: 'Alix'})-[r:KNOWS]->(b:Person {name: 'Gus'}) ";
    let values = [
        "a",
        "r",
        "[a]",
        "[r, a]",
        "[[a]]",
        "{k: a}",
        "[a] + [b]",
        "coalesce(null, a)",
        "CASE WHEN a.age > 0 THEN r END",
        "startNode(r)",
        "endNode(r)",
        "nodes(p)",
        "relationships(p)",
        "p",
        "[p]",
        "head([a])",
        "reduce(l = [], x IN [a, b] | l + [x])",
    ];
    let writes = [
        ("cypher", "SET b.p = @"),
        ("gql", "SET b.p = @"),
        ("cypher", "SET r.p = @"),
        ("gql", "SET r.p = @"),
        ("cypher", "SET b += {p: @}"),
        ("cypher", "WITH b, @ AS v SET b.p = v"),
        ("gql", "WITH b, @ AS v SET b.p = v"),
        ("cypher", "CREATE (:Copy {p: @})"),
        ("gql", "INSERT (:Copy {p: @})"),
        ("cypher", "CREATE (b)-[:COPY {p: @}]->(b)"),
        ("gql", "INSERT (b)-[:COPY {p: @}]->(b)"),
        ("cypher", "MERGE (:Copy {p: @})"),
        ("gql", "MERGE (:Copy {p: @})"),
        ("cypher", "MERGE (c:Copy {k: 1}) ON CREATE SET c.p = @"),
        (
            "cypher",
            "MERGE (c:Person {name: 'Gus'}) ON MATCH SET c.p = @",
        ),
        (
            "cypher",
            "MERGE (b)-[c:COPY {k: 1}]->(b) ON CREATE SET c.p = @",
        ),
    ];
    let db = people();
    let elements = |db: &GrafeoDB| [db.node_count().unwrap(), db.edge_count().unwrap()];
    let before = elements(&db);
    let mut wrong = Vec::new();
    for (language, write) in writes {
        for value in values {
            let query = format!("{path}{}", write.replace('@', value));
            match db.execute_language(&query, language, None) {
                Ok(_) => wrong.push(format!("{language}: {query}: not refused")),
                Err(error) => {
                    let status = grafeo_common::utils::gqlstatus::GqlStatus::from(&error);
                    let text = error.to_string();
                    if status.as_str() != "22G12"
                        || !text.contains("id(x)")
                        || !text.contains("nodes(p)")
                    {
                        wrong.push(format!("{language}: {query}: {error}"));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
    assert_eq!((elements(&db), with_p(&db)), (before, [0, 0]));

    // The ids and the properties are stored when asked for, and a null still
    // takes the property away.
    for value in [
        "id(a)",
        "[x IN [a, b] | id(x)]",
        "[x IN nodes(p) | properties(x)]",
    ] {
        db.execute_cypher(&format!("{path}SET b.p = {value}"))
            .unwrap();
        assert_eq!(with_p(&db), [1, 0], "{value}");
    }
    db.execute_cypher(&format!(
        "{path}OPTIONAL MATCH (b)-[:NONE]->(z) SET b.p = z"
    ))
    .unwrap();
    assert_eq!(with_p(&db), [0, 0]);
}

/// What a property takes in place of `nodes(p)`: the nodes' properties as
/// maps, without `_id` and `_labels`, the same after a reopen.
#[cfg(feature = "grafeo-file")]
#[test]
fn the_properties_of_a_paths_nodes_are_stored_and_read_back() {
    let map = |name: &str, age: i64| {
        Value::Map(std::sync::Arc::new(
            [
                (PropertyKey::new("name"), Value::from(name)),
                (PropertyKey::new("age"), Value::Int64(age)),
            ]
            .into_iter()
            .collect(),
        ))
    };
    let stored = Value::List(vec![map("Alix", 19), map("Gus", 88)].into());
    for language in ["gql", "cypher"] {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("path.grafeo");
        let read = |db: &GrafeoDB| {
            let result = db
                .execute_language("MATCH (c:Copy) RETURN c.p AS p", language, None)
                .unwrap();
            result.rows()[0][0].clone()
        };
        let db = GrafeoDB::open(&file).unwrap();
        db.execute_language(
            "CREATE (:Person {name: 'Alix', age: 19})-[:KNOWS]->\
             (:Person {name: 'Gus', age: 88}), (:Copy)",
            "cypher",
            None,
        )
        .unwrap();
        db.execute_language(
            "MATCH p = (:Person)-[:KNOWS]->(:Person), (c:Copy) \
             SET c.p = [x IN nodes(p) | properties(x)]",
            language,
            None,
        )
        .unwrap();
        assert_eq!(read(&db), stored, "{language}");
        db.close().unwrap();
        drop(db);
        assert_eq!(
            read(&GrafeoDB::open(&file).unwrap()),
            stored,
            "{language}: reopened"
        );
    }
}

/// A node or an edge is no number and no text: where a text is refused it is
/// refused with the same status, and where a text gives null it gives null.
/// `toString` takes a text, and refuses an element.
#[test]
fn computing_with_a_node_or_an_edge_is_computing_with_a_text() {
    let db = people();
    let status = |query: &str, language: &str| {
        db.execute_language(query, language, None)
            .map(|result| result.rows().to_vec())
            .map_err(|error| {
                grafeo_common::utils::gqlstatus::GqlStatus::from(&error)
                    .as_str()
                    .to_string()
            })
    };
    let path = "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b:Person {name: 'Gus'}) RETURN ";
    for language in ["gql", "cypher"] {
        for form in [
            "@ * 2",
            "2 - @",
            "@ / 2",
            "-@",
            "[1, 2, 3][@]",
            "sum(@)",
            "avg(@)",
            "toInteger(@)",
            "toFloat(@)",
            "abs(@)",
            "sqrt(@)",
            "range(0, @)",
            "percentileCont(@, 0.5)",
        ] {
            let text = status(
                &format!("{path}{} AS v", form.replace('@', "'x'")),
                language,
            );
            for element in ["a", "r", "head([a])", "coalesce(null, r)"] {
                let query = format!("{path}{} AS v", form.replace('@', element));
                assert_eq!(status(&query, language), text, "{language}: {query}");
            }
        }
        for element in ["a + 1", "1 + r", "toString(a)", "toString(head([r]))"] {
            assert_eq!(
                status(&format!("{path}{element} AS v"), language),
                Err("22G12".to_string()),
                "{language}: {element}"
            );
        }
    }
}

/// An aggregate of two columns skips a node or an edge, on either side, as it
/// skips a text: over all rows and per group.
#[test]
fn an_aggregate_of_two_columns_skips_a_node_or_an_edge() {
    let db = people();
    for language in ["gql", "cypher"] {
        for (pattern, number) in [("MATCH (x)", "x.age"), ("MATCH ()-[x]->()", "x.w")] {
            for function in [
                "covar_samp",
                "covar_pop",
                "corr",
                "regr_slope",
                "regr_count",
            ] {
                for key in [String::new(), format!("{number} > 2 AS g, ")] {
                    let of = |operands: String| {
                        let query = format!("{pattern} RETURN {key}{function}({operands}) AS v");
                        let mut rows = outcome(&db, language, &query).expect(&query);
                        rows.sort();
                        rows
                    };
                    let computes = of(format!("{number}, {number}"));
                    for side in [format!("@, {number}"), format!("{number}, @")] {
                        let text = of(side.replace('@', "'x'"));
                        assert_ne!(text, computes, "{language}: {function}({side})");
                        assert_eq!(
                            of(side.replace('@', "x")),
                            text,
                            "{language}: {pattern} {key}{function}({side})"
                        );
                    }
                }
            }
        }
    }
}

/// An item of `nodes(p)` and `relationships(p)` is the node or the edge: each
/// function gives what it gives for the variable.
#[test]
fn a_function_of_an_item_of_a_path_reads_the_node_or_the_edge() {
    let db = people();
    for language in ["gql", "cypher"] {
        for (element, item) in [("a", "nodes(p)[0]"), ("r", "relationships(p)[0]")] {
            for function in ["labels", "type", "id", "elementId", "keys", "properties"] {
                let of = |argument: &str| {
                    outcome(
                        &db,
                        language,
                        &format!(
                            "MATCH p = (a:Person {{name: 'Alix'}})-[r:KNOWS]->(b) \
                             RETURN {function}({argument}) AS v"
                        ),
                    )
                };
                let expected = of(element);
                assert!(expected.is_ok(), "{language}: {function}({element})");
                assert_eq!(of(item), expected, "{language}: {function}({item})");
            }
        }
    }
}
