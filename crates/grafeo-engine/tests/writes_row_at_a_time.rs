//! A write sees the writes of the rows before it in the same statement,
//! while what feeds it runs in full chunks (the #677 chunk fix): the input
//! of the lowest write is read whole, then handed to the write one row at a
//! time.
//!
//! - a chain whose second write reads the first write's property of an
//!   earlier row (`SET p.b = p.a, p.a = x`: b ends as 1);
//! - a SET that accumulates over the rows (`coalesce(p.n, 0) + x`), on one
//!   node and on several, and across more rows than a chunk holds;
//! - label changes between property writes;
//! - the items of one `SET` over a node with two names: a row goes through all
//!   of them before the next row starts;
//! - a write above any other write, with rows from a pattern, a file or a
//!   stored procedure that writes;
//! - RETURN after a write keeps the input's row order;
//! - CREATE per row, and a DELETE after a SET.
//!
//! In GQL and Cypher.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main writes_row_at_a_time::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<Value>> {
    db.execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
        .rows()
        .to_vec()
}

fn one(db: &GrafeoDB, language: &str, query: &str) -> Value {
    rows(db, language, query)[0][0].clone()
}

/// One P node with `a: 0`.
fn single() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:P {id: 1, a: 0})").unwrap();
    db
}

/// Row 1 sets b to a (0) and a to 1; row 2 sets b to a, which row 1 wrote
/// (1), and a to 2.
#[test]
fn the_second_write_reads_the_first_writes_value_of_an_earlier_row() {
    for language in LANGUAGES {
        let db = single();
        rows(
            &db,
            language,
            "MATCH (p:P) UNWIND [1, 2] AS x SET p.b = p.a, p.a = x",
        );
        assert_eq!(
            rows(&db, language, "MATCH (p:P) RETURN p.a, p.b"),
            [[Value::Int64(2), Value::Int64(1)]],
            "{language}"
        );
    }
}

#[test]
fn a_set_accumulates_over_the_rows() {
    for language in LANGUAGES {
        let db = single();
        rows(
            &db,
            language,
            "MATCH (p:P) UNWIND [10, 20, 30] AS x SET p.n = coalesce(p.n, 0) + x",
        );
        assert_eq!(
            one(&db, language, "MATCH (p:P) RETURN p.n"),
            Value::Int64(60),
            "{language}"
        );
    }
}

/// Three nodes, each meeting the rows 1 to 4: each sums to 10.
#[test]
fn a_set_accumulates_on_several_nodes() {
    for language in LANGUAGES {
        let db = GrafeoDB::new_in_memory();
        db.execute("UNWIND range(1, 3) AS i INSERT (:P {id: i})")
            .unwrap();
        rows(
            &db,
            language,
            "MATCH (p:P) UNWIND range(1, 4) AS x SET p.n = coalesce(p.n, 0) + x",
        );
        assert_eq!(
            rows(&db, language, "MATCH (p:P) RETURN p.n ORDER BY p.id"),
            [[Value::Int64(10)], [Value::Int64(10)], [Value::Int64(10)]],
            "{language}"
        );
    }
}

/// More rows than one chunk: the sum of 1 to 5000, and a count of the rows.
#[test]
fn across_more_rows_than_a_chunk_holds() {
    for language in LANGUAGES {
        let db = single();
        rows(
            &db,
            language,
            "MATCH (p:P) UNWIND range(1, 5000) AS x SET p.n = coalesce(p.n, 0) + x, \
             p.c = coalesce(p.c, 0) + 1",
        );
        assert_eq!(
            rows(&db, language, "MATCH (p:P) RETURN p.n, p.c"),
            [[Value::Int64(12_502_500), Value::Int64(5000)]],
            "{language}"
        );
    }
}

/// Label changes between property writes see the rows before them.
#[test]
fn label_changes_between_property_writes() {
    for language in LANGUAGES {
        let db = single();
        rows(
            &db,
            language,
            "MATCH (p:P) UNWIND [1, 2, 3] AS x SET p:Seen REMOVE p:Seen \
             SET p.c = coalesce(p.c, 0) + 1",
        );
        assert_eq!(
            rows(&db, language, "MATCH (p:P) RETURN p.c, p:Seen"),
            [[Value::Int64(3), Value::Bool(false)]],
            "{language}"
        );
    }
}

/// RETURN after a write keeps the rows in the input's order, and the last
/// row's value is what stays.
#[test]
fn return_after_a_write_keeps_the_input_order() {
    for language in LANGUAGES {
        let db = single();
        let returned = rows(
            &db,
            language,
            "UNWIND [3, 1, 2, 5, 4] AS x MATCH (p:P {id: 1}) SET p.last = x RETURN x",
        );
        assert_eq!(
            returned,
            [3, 1, 2, 5, 4].map(|x| vec![Value::Int64(x)]),
            "{language}"
        );
        assert_eq!(
            one(&db, language, "MATCH (p:P) RETURN p.last"),
            Value::Int64(4),
            "{language}"
        );
    }
}

/// CREATE per row, then a SET over the rows on what was created.
#[test]
fn create_per_row_then_set_on_it() {
    for (language, create) in [("gql", "INSERT"), ("cypher", "CREATE")] {
        let db = GrafeoDB::new_in_memory();
        rows(
            &db,
            language,
            &format!("UNWIND range(1, 3000) AS x {create} (q:Q {{x: x}}) SET q.y = x * 2"),
        );
        assert_eq!(
            rows(&db, language, "MATCH (q:Q) RETURN count(q), sum(q.y)"),
            [[Value::Int64(3000), Value::Int64(9_003_000)]],
            "{language}"
        );
    }
}

/// A SET then a DETACH DELETE of the same nodes: the nodes are gone.
#[test]
fn a_delete_after_a_set() {
    for language in LANGUAGES {
        let db = GrafeoDB::new_in_memory();
        db.execute("UNWIND range(1, 10) AS i INSERT (:P {id: i})")
            .unwrap();
        rows(
            &db,
            language,
            "MATCH (p:P) WHERE p.id <= 5 SET p.gone = true DETACH DELETE p",
        );
        assert_eq!(
            one(&db, language, "MATCH (p:P) RETURN count(p)"),
            Value::Int64(5),
            "{language}"
        );
    }
}

/// What the statements of [`a_write_above_a_write_adds_to_what_the_rows_before_it_left`] leave
/// on one element, row by row.
#[derive(Default)]
struct Left {
    n: i64,
    count: i64,
    tags: Vec<i64>,
    mark: Option<&'static str>,
    other: Option<i64>,
    own: Option<i64>,
    flag: bool,
    seen: bool,
}

/// A write clause of the variable `V`, and what one row with the value `x` does to it.
type Write = (&'static str, fn(&mut Left, i64));

/// The clauses that read the rows of element `a` with their value `x`: `i` counts the rows from 0,
/// and `KEPT` is what else a row carries. The name the writes use comes first.
const ROWS: [(&str, &str); 7] = [
    (
        "a",
        "UNWIND range(0, LAST) AS i MATCH PATTERN WHERE a.k = i % ELEMENTS WITH aKEPT, i + 1 AS x",
    ),
    (
        "a",
        "MATCH PATTERN UNWIND range(0, LAST) AS i WITH aKEPT, i WHERE a.k = i % ELEMENTS WITH aKEPT, i + 1 AS x",
    ),
    (
        "a",
        "MATCH PATTERN UNWIND range(0, LAST) AS i WITH aKEPT, i, a.n AS before WHERE a.k = i % ELEMENTS WITH aKEPT, i + 1 AS x, before",
    ),
    (
        "a",
        "MATCH PATTERN UNWIND range(0, LAST) AS i WITH aKEPT, i WHERE a.k = i % ELEMENTS AND a.n > -1 WITH aKEPT, i + 1 AS x",
    ),
    (
        "q",
        "MATCH PATTERN UNWIND range(0, LAST) AS i WITH aKEPT, i WHERE a.k = i % ELEMENTS WITH aKEPT, i + 1 AS x UNWIND [a] AS q",
    ),
    (
        "q",
        "UNWIND range(0, LAST) AS i MATCH PATTERN WHERE a.k = i % ELEMENTS WITH aKEPT, i + 1 AS x WITH aKEPT, x, a.n AS before UNWIND [a] AS q",
    ),
    // Of nodes only: the rows come from an aggregate.
    (
        "a",
        "MATCH (a:Acc)-[own:OWNS]->() WITH aKEPT, count(own) AS owned UNWIND range(0, LAST) AS i WITH aKEPT, i, a.n AS before WHERE a.k = i % ELEMENTS WITH aKEPT, i + 1 AS x, before",
    ),
];

/// The writes below: none reads or writes what a write above reads.
const BELOW: [Write; 14] = [
    ("", |_, _| {}),
    ("CREATE (:Log {x: x})", |_, _| {}),
    ("CREATE (:Log {x: x}) CREATE (:Log {x: 0})", |_, _| {}),
    ("CREATE (V)-[:PAID {x: x}]->(:Log)", |_, _| {}),
    ("SET V.other = x", |left, x| {
        left.other = Some(x);
    }),
    ("SET V.own = coalesce(V.own, 0) + x", |left, x| {
        left.own = Some(left.own.unwrap_or(0) + x);
    }),
    ("SET V += {other: x}", |left, x| left.other = Some(x)),
    ("SET V:Seen", |left, _| left.seen = true),
    ("REMOVE V:Seen", |left, _| left.seen = false),
    ("REMOVE V.flag", |left, _| left.flag = false),
    ("DELETE o", |_, _| {}),
    ("MERGE (h:Hub {k: 1}) ON MATCH SET h.c = x", |_, _| {}),
    ("MERGE (V)-[e:SELF]->(V) ON MATCH SET e.c = x", |_, _| {}),
    ("FOREACH (z IN [1] | SET V.other = x)", |left, x| {
        left.other = Some(x);
    }),
];

/// The writes above, whose values read what the rows before wrote.
const ABOVE: [Write; 8] = [
    ("SET V.n = V.n + x", |left, x| left.n += x),
    ("SET V.count = V.count + 1, V.n = V.n + x", |left, x| {
        left.count += 1;
        left.n += x;
    }),
    ("SET V.count = V.n, V.n = V.n + x", |left, x| {
        left.count = left.n;
        left.n += x;
    }),
    ("SET V += {n: V.n + x}", |left, x| left.n += x),
    ("SET V.tags = coalesce(V.tags, []) LIST", |left, x| {
        left.tags.push(x);
    }),
    (
        "SET V.mark = CASE WHEN V.mark IS NULL THEN 'one' ELSE 'more' END",
        |left, _| left.mark = Some(if left.mark.is_none() { "one" } else { "more" }),
    ),
    (
        "MERGE (b:Acc {k: V.k}) ON MATCH SET b.n = b.n + x",
        |left, x| left.n += x,
    ),
    ("FOREACH (z IN [1] | SET V.n = V.n + x)", |left, x| {
        left.n += x;
    }),
];

/// Runs one chain on `elements` nodes or edges and returns what is wrong, if anything.
fn chain(
    db: &GrafeoDB,
    language: &str,
    edges: bool,
    (rows_of, below, above): (&(&str, &str), &Write, &Write),
    (size, elements): (usize, usize),
) -> Option<String> {
    let variable = rows_of.0;
    let deletes = below.0 == "DELETE o";
    let kept = if deletes { ", o" } else { "" };
    let mut query = format!("{} {} {}", rows_of.1, below.0, above.0)
        .replace("KEPT", kept)
        .replace("PATTERN", if edges { "()-[a:OWNS]->()" } else { "(a:Acc)" })
        .replace("(V)", &format!("({variable})"))
        .replace("V.", &format!("{variable}."))
        .replace("V:", &format!("{variable}:"))
        .replace("V +=", &format!("{variable} +="))
        .replace("LAST", &(size - 1).to_string())
        .replace("ELEMENTS", &elements.to_string());
    if deletes {
        query = format!("MATCH (o:Old) {query}")
            .replace(" WHERE a.k = i %", " WHERE o.i = i AND a.k = i %");
    }
    query = if language == "gql" {
        query
            .replace("CREATE (", "INSERT (")
            .replace("LIST", "|| [x]")
    } else {
        query.replace("LIST", "+ x")
    };
    for clear in [
        "MATCH (n) DETACH DELETE n",
        &format!(
            "UNWIND range(0, {}) AS k INSERT (:Acc {{k: k, n: 100, count: 0, flag: true}})\
             -[:OWNS {{k: k, n: 100, count: 0, flag: true}}]->(:End)",
            elements - 1
        ),
    ] {
        rows(db, "gql", clear);
    }
    if deletes {
        let old = format!("UNWIND range(0, {}) AS i INSERT (:Old {{i: i}})", size - 1);
        rows(db, "gql", &old);
    }

    if let Err(error) = db.execute_language(&query, language, None) {
        return Some(format!("{language} `{query}`: {error}"));
    }

    let mut left: Vec<Left> = (0..elements)
        .map(|_| Left {
            n: 100,
            flag: true,
            ..Left::default()
        })
        .collect();
    for row in 0..size {
        let x = i64::try_from(row).unwrap() + 1;
        below.1(&mut left[row % elements], x);
        above.1(&mut left[row % elements], x);
    }
    let number = |value: Option<i64>| value.map_or(Value::Null, Value::Int64);
    let expected: Vec<Vec<Value>> = left
        .iter()
        .map(|left| {
            let tags = left
                .tags
                .iter()
                .copied()
                .map(Value::Int64)
                .collect::<Vec<_>>();
            vec![
                Value::Int64(left.n),
                Value::Int64(left.count),
                if tags.is_empty() {
                    Value::Null
                } else {
                    Value::List(tags.into())
                },
                left.mark.map_or(Value::Null, Value::from),
                number(left.other),
                number(left.own),
                if left.flag {
                    Value::Bool(true)
                } else {
                    Value::Null
                },
                Value::Bool(left.seen),
            ]
        })
        .collect();
    let (pattern, seen) = if edges {
        ("()-[a:OWNS]->()", "false")
    } else {
        ("(a:Acc)", "a:Seen")
    };
    let found = rows(
        db,
        "cypher",
        &format!(
            "MATCH {pattern} RETURN a.n, a.count, a.tags, a.mark, a.other, a.own, a.flag, {seen} \
             ORDER BY a.k"
        ),
    );
    (found != expected).then(|| {
        let text = |rows: &[Vec<Value>]| format!("{rows:?}").chars().take(160).collect::<String>();
        format!(
            "{language}, {size} rows, `{query}`:\n    left {}\n    want {}",
            text(&found),
            text(&expected)
        )
    })
}

/// Every write below every write above, over every way to read the rows (a property read late, a
/// `WHERE` that reads late, a name the scan does not give), on nodes and edges, against a model that
/// applies one row after the other. Rows that are kept before the write must reach it as rows, not
/// as a chunk whose values are all computed first.
fn chains(sizes: &[(usize, usize)], wide: bool, open: impl Fn() -> GrafeoDB) {
    let mut wrong = Vec::new();
    let mut run = 0;
    for edges in [false, true] {
        for language in LANGUAGES {
            let db = open();
            for (rows_of, below, above) in ROWS.iter().flat_map(|rows_of| {
                BELOW
                    .iter()
                    .flat_map(move |below| ABOVE.iter().map(move |above| (rows_of, below, above)))
            }) {
                let text = format!("{} {}", below.0, above.0);
                let cypher_only = text.contains("MERGE") || text.contains("FOREACH");
                let text = format!("{} {text}", rows_of.1);
                let nodes_only = ["(V)", "V:", "MERGE (b", "[own:"]
                    .iter()
                    .any(|part| text.contains(part));
                // Over many rows: the first two writes above, over one write of each kind.
                let many = ABOVE[..2].iter().any(|write| write.0 == above.0)
                    && [
                        "",
                        "CREATE (:Log {x: x})",
                        BELOW[3].0,
                        "SET V.other = x",
                        "SET V:Seen",
                    ]
                    .contains(&below.0);
                if (cypher_only && language == "gql") || (nodes_only && edges) || (!wide && !many) {
                    continue;
                }
                for &size in sizes {
                    wrong.extend(chain(&db, language, edges, (rows_of, below, above), size));
                    run += 1;
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {run} wrong:\n{}",
        wrong.len(),
        wrong
            .iter()
            .take(12)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(run > 500, "only {run} chains ran");
}

#[test]
fn a_write_above_a_write_adds_to_what_the_rows_before_it_left() {
    chains(&[(1, 1), (3, 1), (5, 2)], true, GrafeoDB::new_in_memory);
}

#[test]
fn a_write_above_a_write_adds_across_chunk_borders() {
    chains(
        &[(2047, 1), (2048, 2), (2049, 1)],
        false,
        GrafeoDB::new_in_memory,
    );
}

#[test]
fn a_write_above_a_write_adds_in_a_file() {
    let dir = tempfile::tempdir().unwrap();
    let files = std::cell::Cell::new(0);
    chains(&[(3, 1)], true, || {
        files.set(files.get() + 1);
        GrafeoDB::open(dir.path().join(format!("chains{}.grafeo", files.get()))).unwrap()
    });
}

/// The same inside a `CALL` that runs per row and takes its rows from an `UNWIND`, where the chain
/// has several writes and two of its values read what the rows before wrote.
#[test]
fn a_chain_of_writes_in_a_call_adds_to_what_the_rows_before_it_left() {
    let writes = "UNWIND [10, 20, 30] AS x WITH a, x, a.n AS before CREATE (:Log {v: before}) \
                  SET a:Seen SET a.count = a.count + 1, a.n = a.n + x + a.count \
                  RETURN count(*) AS c";
    for (language, query) in [
        (
            "cypher",
            format!("MATCH (a:Acc) CALL {{ WITH a {writes} }} RETURN c"),
        ),
        (
            "gql",
            format!("MATCH (a:Acc) CALL (a) {{ {writes} }} RETURN c").replace("CREATE", "INSERT"),
        ),
    ] {
        let db = GrafeoDB::new_in_memory();
        rows(
            &db,
            "gql",
            "INSERT (:Acc {n: 100, count: 0}), (:Acc {n: 100, count: 0})",
        );
        assert_eq!(
            rows(&db, language, &query),
            [[Value::Int64(3)], [Value::Int64(3)]],
            "{language}"
        );
        // 100 + (10 + 1) + (20 + 2) + (30 + 3), and each log holds the value from before.
        assert_eq!(
            rows(&db, language, "MATCH (a:Acc:Seen) RETURN a.n, a.count"),
            [
                [Value::Int64(166), Value::Int64(3)],
                [Value::Int64(166), Value::Int64(3)]
            ]
            .map(|row| row.to_vec()),
            "{language}"
        );
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (l:Log) WHERE l.v = 100 RETURN count(*) AS c"
            ),
            [[Value::Int64(6)]],
            "{language}"
        );
    }
}

/// What the items of one `SET` leave on a node that a row names twice, `p` and `q`.
struct Twice {
    a: i64,
    b: Option<i64>,
    c: Option<i64>,
    seen: bool,
}

/// An item of a `SET` of the variable `V`, and what the row `i` does with it.
type Item = (&'static str, fn(&mut Twice, i64));

const ITEMS: [Item; 6] = [
    ("V.a = V.a + i", |left, i| left.a += i),
    ("V.b = V.a", |left, _| left.b = Some(left.a)),
    ("V.b = coalesce(V.b, 0) + V.a", |left, _| {
        left.b = Some(left.b.unwrap_or(0) + left.a);
    }),
    ("V += {b: coalesce(V.b, 0) + V.a}", |left, _| {
        left.b = Some(left.b.unwrap_or(0) + left.a);
    }),
    ("V.c = coalesce(V.c, 0) + coalesce(V.b, 0)", |left, _| {
        left.c = Some(left.c.unwrap_or(0) + left.b.unwrap_or(0));
    }),
    ("V:Seen", |left, _| left.seen = true),
];

/// The rows of the `SET`s of [`ITEMS`]: the second name out of a list, and beside a `WHERE` that
/// reads the node late.
const NAMED_TWICE: [(&str, &str); 4] = [
    (
        "cypher",
        "MATCH (p:P) UNWIND range(1, ROWS) AS i UNWIND [p] AS q",
    ),
    (
        "cypher",
        "MATCH (p:P) UNWIND range(1, ROWS) AS i WITH p, i, p AS q WHERE p.id > 0",
    ),
    ("gql", "MATCH (p:P) FOR i IN range(1, ROWS) FOR q IN [p]"),
    (
        "gql",
        "MATCH (p:P) FOR i IN range(1, ROWS) LET q = p FILTER p.id > 0",
    ),
];

/// `items` in the order GQL applies them: as written, but the values before the maps where a value
/// follows a map and none follows a map of its own name (it reads the node as it was before the
/// map, ISO/IEC 39075:2024 13.3 GR 6).
fn gql_order<'a>(items: &[(&'a Item, &'a str)]) -> Vec<(&'a Item, &'a str)> {
    let is_map = |item: &Item| item.0.starts_with("V +=");
    let mut maps = Vec::new();
    let (mut follows_a_map, mut follows_its_map) = (false, false);
    for (item, name) in items {
        if is_map(item) {
            maps.push(*name);
        } else if item.0.starts_with("V.") {
            follows_a_map |= !maps.is_empty();
            follows_its_map |= maps.contains(name);
        }
    }
    let mut order = items.to_vec();
    if follows_a_map && !follows_its_map {
        order.sort_by_key(|(item, _)| is_map(item));
    }
    order
}

/// One `SET` of `items` (each with the name it uses) over `rows` rows against the model.
fn items_of_one_set(items: &[(&Item, &str)], rows_of_it: i64, wrong: &mut Vec<String>) {
    let set = items
        .iter()
        .map(|((item, _), name)| {
            item.replace("V.", &format!("{name}."))
                .replace("V ", &format!("{name} "))
                .replace("V:", &format!("{name}:"))
        })
        .collect::<Vec<_>>()
        .join(", ");
    let number = |value: Option<i64>| value.map_or(Value::Null, Value::Int64);
    let model = |items: &[(&Item, &str)]| {
        let mut left = Twice {
            a: 5,
            b: None,
            c: None,
            seen: false,
        };
        for i in 1..=rows_of_it {
            for ((_, apply), _) in items {
                apply(&mut left, i);
            }
        }
        [[
            Value::Int64(left.a),
            number(left.b),
            number(left.c),
            Value::Bool(left.seen),
        ]]
    };
    let written = model(items);
    let in_gql = model(&gql_order(items));
    for (language, head) in NAMED_TWICE {
        let expected = if language == "gql" { &in_gql } else { &written };
        let db = GrafeoDB::new_in_memory();
        rows(&db, "gql", "INSERT (:P {id: 1, a: 5})");
        let query = format!("{head} SET {set}").replace("ROWS", &rows_of_it.to_string());
        rows(&db, language, &query);
        let found = rows(&db, "cypher", "MATCH (p:P) RETURN p.a, p.b, p.c, p:Seen");
        if found != *expected {
            wrong.push(format!("{language} `{query}`: {found:?}, not {expected:?}"));
        }
    }
}

/// Every two and three items of one `SET`, each with either name of the node: a row goes through
/// all of them before the next one starts, so an item reads what the items before it wrote for its
/// own row and for the rows before, under either name.
#[test]
fn a_row_goes_through_every_item_of_a_set_before_the_next_row() {
    let named = ITEMS
        .iter()
        .flat_map(|item| [(item, "p"), (item, "q")])
        .collect::<Vec<_>>();
    let mut wrong = Vec::new();
    for first in &named {
        for second in &named {
            items_of_one_set(&[*first, *second], 3, &mut wrong);
            items_of_one_set(&[*first, *second], 2049, &mut wrong);
            for third in &named {
                items_of_one_set(&[*first, *second, *third], 3, &mut wrong);
            }
        }
    }
    let shown = wrong.iter().take(12).cloned().collect::<Vec<_>>();
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        shown.join("\n")
    );
}

/// The same with the values written out, a subquery in an item, a label between two items, and two
/// clauses: those run one after the other, so the second reads what the first left for all rows.
#[test]
fn items_of_one_set_and_two_clauses_that_read_each_other() {
    const ADDS: &str = "p.a = p.a + i, q.b = coalesce(q.b, 0) + p.a";
    for (set, property, expected) in [
        (format!("SET {ADDS}"), "b", 25),
        (format!("SET {ADDS} + COUNT {{ (p)-->(:X) }}"), "b", 28),
        (format!("SET {ADDS}, p.c = coalesce(p.c, 0) + q.b"), "c", 45),
        (
            "SET p.a = p.a + i, q:Seen, p.c = coalesce(p.c, 0) + p.a".to_string(),
            "c",
            25,
        ),
        (
            "SET p.a = p.a + i SET q.b = coalesce(q.b, 0) + p.a".to_string(),
            "b",
            33,
        ),
    ] {
        for (language, head) in NAMED_TWICE {
            let db = GrafeoDB::new_in_memory();
            rows(&db, "gql", "INSERT (:P {id: 1, a: 5})-[:R]->(:X)");
            let query = format!("{head} {set}").replace("ROWS", "3");
            rows(&db, language, &query);
            assert_eq!(
                rows(&db, "gql", &format!("MATCH (p:P) RETURN p.a, p.{property}")),
                [[Value::Int64(11), Value::Int64(expected)]],
                "{language} `{query}`"
            );
        }
    }
}

/// A `SET` near the plan depth limit is a chain of as many writes as it has items.
#[test]
fn a_set_of_as_many_items_as_a_plan_takes() {
    let items = (0..60)
        .map(|k| format!("p.a = p.a + i, q.v{k} = p.a"))
        .collect::<Vec<_>>()
        .join(", ");
    for (language, head) in NAMED_TWICE {
        let db = GrafeoDB::new_in_memory();
        rows(&db, "gql", "INSERT (:P {id: 1, a: 0})");
        let query = format!("{head} SET {items}").replace("ROWS", "3");
        rows(&db, language, &query);
        // Row 3 starts at 60 * (1 + 2) and adds 3 for each pair of items.
        assert_eq!(
            rows(&db, "gql", "MATCH (p:P) RETURN p.a, p.v0, p.v59"),
            [[360, 183, 360].map(Value::Int64)],
            "{language}"
        );
    }
}

/// Rows from a file feed two writes: the property read before them has its value from before, and
/// the second write adds to what the rows before it left.
#[test]
fn rows_of_a_file_feed_a_chain_of_writes() {
    let dir = tempfile::tempdir().unwrap();
    for count in [3_i64, 2049] {
        let path = dir.path().join(format!("rows{count}.csv"));
        let mut lines = vec!["x".to_string()];
        lines.extend((1..=count).map(|x| x.to_string()));
        std::fs::write(&path, lines.join("\n")).unwrap();
        let path = path.to_string_lossy().replace('\\', "/");
        for (language, load, make) in [
            (
                "cypher",
                format!(
                    "LOAD CSV WITH HEADERS FROM 'file:///{}' AS row",
                    path.trim_start_matches('/')
                ),
                "CREATE",
            ),
            (
                "gql",
                format!("LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS row"),
                "INSERT",
            ),
        ] {
            for (writes, b) in [
                ("SET a.n = a.n + x, q.b = coalesce(q.b, 0) + a.n", None),
                ("SET a.n = a.n + x, q.b = coalesce(q.b, 0) + 1", Some(count)),
            ] {
                let db = GrafeoDB::new_in_memory();
                rows(&db, "gql", "INSERT (:Acc {k: 1, n: 100})");
                let query = format!(
                    "{load} MATCH (a:Acc {{k: 1}}) WITH a, toInteger(row.x) AS x, a.n AS before \
                     UNWIND [a] AS q {make} (:Log {{v: before}}) {writes}"
                );
                rows(&db, language, &query);
                let (mut n, mut sum) = (100, 0);
                for x in 1..=count {
                    n += x;
                    sum += n;
                }
                assert_eq!(
                    rows(&db, "gql", "MATCH (a:Acc) RETURN a.n, a.b"),
                    [[n, b.unwrap_or(sum)].map(Value::Int64)],
                    "{language}, {count} rows, `{query}`"
                );
                assert_eq!(
                    rows(&db, "gql", "MATCH (l:Log {v: 100}) RETURN count(l)"),
                    [[Value::Int64(count)]],
                    "{language}, {count} rows, `{query}`"
                );
            }
        }
    }
}

/// A stored procedure that writes between two writes: the property read before them has its value
/// from before, and each write adds to what the rows before it left.
#[test]
fn a_call_of_a_procedure_that_writes_between_two_writes() {
    for count in [3_i64, 2049] {
        for language in LANGUAGES {
            let db = GrafeoDB::new_in_memory();
            rows(&db, "gql", "INSERT (:Acc {k: 1, n: 100, m: 0, c: 0})");
            rows(
                &db,
                "gql",
                "CREATE PROCEDURE add_to_c(by INTEGER) RETURNS (c INTEGER) AS { \
                 MATCH (a:Acc {k: 1}) SET a.c = a.c + $by RETURN a.c AS c }",
            );
            let query = format!(
                "MATCH (a:Acc) UNWIND range(1, {count}) AS x WITH a, x, a.n AS before \
                 {} (:Log {{v: before}}) SET a.m = a.m + x WITH a, x CALL add_to_c(2) YIELD c \
                 SET a.n = a.n + x",
                if language == "gql" {
                    "INSERT"
                } else {
                    "CREATE"
                }
            );
            rows(&db, language, &query);
            let sum = count * (count + 1) / 2;
            assert_eq!(
                rows(&db, "gql", "MATCH (a:Acc) RETURN a.n, a.m, a.c"),
                [[100 + sum, sum, 2 * count].map(Value::Int64)],
                "{language} `{query}`"
            );
            assert_eq!(
                rows(&db, "gql", "MATCH (l:Log {v: 100}) RETURN count(l)"),
                [[Value::Int64(count)]],
                "{language} `{query}`"
            );
        }
    }
}
