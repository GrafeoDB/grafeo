//! A filter, a result list, a sort list or a grouping list holds any number of
//! `EXISTS` and `COUNT` subqueries: each is one more step of the plan and none
//! is a level of it, so a long list takes no more stack than a short one.
//!
//! - each list with thousands of subqueries is planned, run, explained, profiled and
//!   dropped on a stack below the 1 MiB of the main thread on Windows, and
//!   answers as the same list of 3;
//! - the plan of each list is as deep for 300 subqueries as for 3;
//! - several subqueries in one filter answer as each in a filter of its own,
//!   whatever their kinds and order;
//! - a `LIMIT 1` over many of them reads no more than the first chunk needs;
//! - `PROFILE` has a line per subquery of a filter, with its rows;
//! - what a subquery says of its row stays in it, and a condition beside it
//!   still drops the rows a subquery would refuse.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main many_subqueries::
//! ```

#![cfg(feature = "gql")]

use grafeo_common::testing::child_process;
use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// The stack each long list runs on; a debug build has larger frames.
const STACK: usize = if cfg!(debug_assertions) { 1024 } else { 960 } * 1024;

/// Each subquery as a level took 1 KiB of stack or more in a release build, and more in
/// a debug one. Fewer there, as the work grows with the square of the list.
const MANY: usize = if cfg!(debug_assertions) { 1_500 } else { 5_000 };

/// Three nodes in a row and one apart: 1 to 2 to 3, and 4.
const NODES: &str =
    "INSERT (:N {v: 1})-[:E]->(:N {v: 2})-[:E]->(:N {v: 3}), (:N {v: 4}), (:Alone {v: 5})";

#[cfg(feature = "sparql")]
const TRIPLES: &str = "PREFIX : <urn:> INSERT DATA { \
     :a :v 1 ; :e :b . :b :v 2 ; :e :c . :c :v 3 . :d :v 4 }";

fn database() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(NODES).unwrap();
    #[cfg(feature = "sparql")]
    db.execute_sparql(TRIPLES).unwrap();
    db
}

fn joined(size: usize, separator: &str, term: impl Fn(usize) -> String) -> String {
    (0..size).map(term).collect::<Vec<_>>().join(separator)
}

/// `a` has an edge to a node whose `v` is not `100 + i`: true for 1 and 2.
fn exists(i: usize) -> String {
    format!("EXISTS {{ MATCH (a)-[:E]->(b) WHERE b.v <> {} }}", 100 + i)
}

/// `a` has an edge to a node of `v` `100 + i`: true for none.
fn exists_not(i: usize) -> String {
    format!("EXISTS {{ MATCH (a)-[:E]->(b) WHERE b.v = {} }}", 100 + i)
}

/// The edges of `a` to a node whose `v` is not `100 + i`.
fn count(i: usize) -> String {
    format!("COUNT {{ MATCH (a)-[:E]->(b) WHERE b.v <> {} }}", 100 + i)
}

/// `true` for every `a`: it shares nothing with the row.
fn apart(i: usize) -> String {
    format!("EXISTS {{ MATCH (x:Alone) WHERE x.v <> {} }}", 100 + i)
}

fn filtered(predicate: &str) -> String {
    format!("MATCH (a:N) WHERE {predicate} RETURN a.v AS v ORDER BY v")
}

/// The kinds a filter can mix, by turns.
fn mixed(i: usize) -> String {
    match i % 8 {
        0 => exists(i),
        1 => format!("NOT {}", exists_not(i)),
        2 => format!("({} OR a.v = 4)", exists(i)),
        3 => "EXISTS { (a)-->() }".to_string(),
        4 => format!("{} > 0", count(i)),
        5 => apart(i),
        6 => format!("a.v <> {}", 100 + i),
        _ => format!("NOT ({} AND a.v = 1)", exists_not(i)),
    }
}

/// A list: its name, its language, and the statement with so many items.
type List = (&'static str, &'static str, fn(usize) -> String);

const LISTS: &[List] = &[
    ("EXISTS in an AND", "gql", |n| {
        filtered(&joined(n, " AND ", exists))
    }),
    ("EXISTS in an OR", "gql", |n| {
        filtered(&joined(n, " OR ", exists))
    }),
    ("NOT EXISTS in an AND", "gql", |n| {
        filtered(&joined(n, " AND ", |i| format!("NOT {}", exists_not(i))))
    }),
    ("NOT EXISTS in an OR", "gql", |n| {
        filtered(&joined(n, " OR ", |i| format!("NOT {}", exists(i))))
    }),
    ("EXISTS of an edge", "gql", |n| {
        filtered(&joined(n, " AND ", |_| "EXISTS { (a)-->() }".to_string()))
    }),
    ("EXISTS apart from the row", "gql", |n| {
        filtered(&joined(n, " AND ", apart))
    }),
    ("COUNT in an AND", "gql", |n| {
        filtered(&joined(n, " AND ", |i| format!("{} > 0", count(i))))
    }),
    ("COUNT in an OR", "gql", |n| {
        filtered(&joined(n, " OR ", |i| format!("{} > 0", count(i))))
    }),
    ("every kind in one filter", "gql", |n| {
        filtered(&joined(n.max(8), " AND ", mixed))
    }),
    ("COUNT in a RETURN", "gql", |n| {
        let items = joined(n, ", ", |i| format!("{} AS c{i}", count(i)));
        format!("MATCH (a:N) RETURN a.v AS v, {items} ORDER BY v")
    }),
    ("EXISTS in a RETURN", "gql", |n| {
        let items = joined(n, ", ", |i| format!("{} AS c{i}", exists(i)));
        format!("MATCH (a:N) RETURN a.v AS v, {items} ORDER BY v")
    }),
    ("COUNT in a WITH", "gql", |n| {
        let items = joined(n, ", ", |i| format!("{} AS c{i}", count(i)));
        format!("MATCH (a:N) WITH a.v AS v, {items} RETURN v, c0, c1 + c2 AS s ORDER BY v")
    }),
    ("COUNT in an ORDER BY", "gql", |n| {
        let keys = joined(n, ", ", |i| format!("{} DESC", count(i)));
        format!("MATCH (a:N) RETURN a.v AS v ORDER BY {keys}, a.v")
    }),
    // The keys read a column, so they are computed after the RETURN.
    ("COUNT of a column in an ORDER BY", "gql", |n| {
        let keys = joined(n, ", ", |i| {
            format!(
                "COUNT {{ MATCH (a)-[:E]->(b) WHERE b.v <> {} + z }} DESC",
                100 + i
            )
        });
        format!("MATCH (a:N) RETURN a.v AS v, 0 AS z ORDER BY {keys}, a.v")
    }),
    ("COUNT in grouping keys", "gql", |n| {
        let keys = joined(n, ", ", |i| format!("{} AS c{i}", count(i)));
        format!("MATCH (a:N) RETURN count(a) AS n, {keys} ORDER BY n, c0")
    }),
    ("COUNT in the arguments of aggregates", "gql", |n| {
        let sums = joined(n, ", ", |i| format!("sum({}) AS c{i}", count(i)));
        format!("MATCH (a:N) RETURN {sums}")
    }),
    ("EXISTS after a write", "gql", |n| {
        format!(
            "MATCH (a:N) SET a.seen = true WITH a WHERE {} RETURN a.v AS v ORDER BY v",
            joined(n, " AND ", exists)
        )
    }),
    ("COUNT after a write", "gql", |n| {
        let items = joined(n, ", ", |i| format!("{} AS c{i}", count(i)));
        format!("MATCH (a:N) SET a.seen = true RETURN a.v AS v, {items} ORDER BY v")
    }),
    ("EXISTS in the WHERE of an OPTIONAL MATCH", "gql", |n| {
        format!(
            "MATCH (z:Alone) OPTIONAL MATCH (a:N) WHERE {} RETURN a.v AS v ORDER BY v",
            joined(n, " AND ", exists)
        )
    }),
    #[cfg(feature = "cypher")]
    ("EXISTS in a Cypher filter", "cypher", |n| {
        filtered(&joined(n, " AND ", exists))
    }),
    #[cfg(feature = "gremlin")]
    ("Gremlin and()", "gremlin", |n| {
        let terms = joined(n, ", ", |i| format!("out('E').has('v', neq({}))", 100 + i));
        format!("g.V().hasLabel('N').and({terms}).values('v')")
    }),
    #[cfg(feature = "gremlin")]
    ("Gremlin or()", "gremlin", |n| {
        let terms = joined(n, ", ", |i| format!("out('E').has('v', neq({}))", 100 + i));
        format!("g.V().hasLabel('N').or({terms}).values('v')")
    }),
    #[cfg(feature = "sparql")]
    ("SPARQL &&", "sparql", |n| {
        let terms = joined(n, " && ", triple_exists);
        format!("PREFIX : <urn:> SELECT ?v {{ ?s :v ?v FILTER({terms}) }} ORDER BY ?v")
    }),
    #[cfg(feature = "sparql")]
    ("SPARQL ||", "sparql", |n| {
        let terms = joined(n, " || ", triple_exists);
        format!("PREFIX : <urn:> SELECT ?v {{ ?s :v ?v FILTER({terms}) }} ORDER BY ?v")
    }),
    #[cfg(feature = "sparql")]
    ("SPARQL ORDER BY", "sparql", |n| {
        let keys = joined(n, " ", |i| format!("DESC({})", triple_exists(i)));
        format!("PREFIX : <urn:> SELECT ?v {{ ?s :v ?v }} ORDER BY {keys} ?v")
    }),
    #[cfg(feature = "sparql")]
    ("SPARQL HAVING", "sparql", |n| {
        let terms = joined(n, " && ", triple_exists);
        format!(
            "PREFIX : <urn:> SELECT (MAX(?x) AS ?v) {{ ?s :v ?x }} GROUP BY ?s \
             HAVING({terms}) ORDER BY ?v"
        )
    }),
];

/// `?s` has a triple `:e`, whose object is not `:x{i}`: true for 1 and 2.
#[cfg(feature = "sparql")]
fn triple_exists(i: usize) -> String {
    format!("EXISTS {{ ?s :e ?o{i} FILTER(?o{i} != :x{i}) }}")
}

fn run(db: &GrafeoDB, language: &str, statement: &str) -> Vec<Vec<Value>> {
    db.execute_language(statement, language, None)
        .unwrap_or_else(|error| panic!("{language}: {error}"))
        .rows()
        .to_vec()
}

const CHILD_VAR: &str = "GRAFEO_MANY_SUBQUERIES_CHILD";

/// The child: runs one list of [`MANY`] on a small stack. A no-op when run
/// directly.
#[test]
fn many_subqueries_child() {
    let Ok(name) = std::env::var(CHILD_VAR) else {
        return;
    };
    let (_, language, list) = *LISTS
        .iter()
        .find(|(known, ..)| *known == name)
        .expect("a list of that name");
    std::thread::Builder::new()
        .stack_size(STACK)
        .spawn(move || {
            // Each run has a database of its own: some of the lists write.
            let few = run(&database(), language, &list(3));
            let many = list(MANY);
            let db = database();
            let rows = run(&db, language, &many);
            assert_eq!(rows.len(), few.len(), "the number of rows");
            for (row, expected) in rows.iter().zip(&few) {
                assert_eq!(&row[..expected.len()], &expected[..], "against 3 items");
            }
            for prefix in ["EXPLAIN", "PROFILE"] {
                // Gremlin has no PROFILE before a traversal.
                if (prefix, language) == ("PROFILE", "gremlin") {
                    continue;
                }
                assert_ne!(
                    run(&db, language, &format!("{prefix} {many}")),
                    Vec::<Vec<Value>>::new()
                );
            }
        })
        .expect("spawn the thread")
        .join()
        .expect("the list runs");
}

/// Every list of [`MANY`] subqueries, each in a process of its own: an
/// overflow of the stack ends the process.
#[test]
fn lists_of_any_number_of_subqueries_run_on_a_small_stack() {
    let mut failed = Vec::new();
    for (name, ..) in LISTS {
        let output = child_process::output(
            grafeo_common::child_test!("many_subqueries_child").env(CHILD_VAR, name),
        )
        .expect("run the child");
        if !output.status.success() {
            let error = String::from_utf8_lossy(&output.stderr);
            let error: String = error.chars().take(400).collect();
            failed.push(format!("{name}: {}: {error}", output.status));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// An `EXISTS` in a SPARQL result list may read the names defined before it, so each
/// is a level of the plan: a long list is refused before it runs, not an overflow.
#[cfg(feature = "sparql")]
#[test]
fn a_sparql_result_list_of_many_exists_is_refused() {
    let db = database();
    let list = |size: usize| {
        let items = joined(size, " ", |i| format!("({} AS ?c{i})", triple_exists(i)));
        db.execute_sparql(&format!(
            "PREFIX : <urn:> SELECT ?v {items} {{ ?s :v ?v }} ORDER BY ?v"
        ))
    };
    assert_eq!(list(3).unwrap().rows().len(), 4);
    let error = list(MANY).unwrap_err().to_string();
    assert!(error.contains("plan depth limit"), "{error}");
}

/// The depth of the plan `EXPLAIN` shows: its most indented line.
fn depth(db: &GrafeoDB, language: &str, statement: &str) -> usize {
    let rows = run(db, language, &format!("EXPLAIN {statement}"));
    let Value::String(plan) = &rows[0][0] else {
        panic!("a text");
    };
    plan.lines()
        .map(|line| line.len() - line.trim_start().len())
        .max()
        .unwrap()
}

/// A list stays a list in the plan the optimizer makes.
#[test]
fn a_longer_list_is_not_a_deeper_plan() {
    let db = database();
    for (name, language, list) in LISTS {
        // 8 has every kind of the mixed filter.
        assert_eq!(
            depth(&db, language, &list(300)),
            depth(&db, language, &list(8)),
            "{name}"
        );
    }
}

/// The lists answer what their conditions say, at 3 as written out here.
#[test]
fn the_lists_answer_right() {
    let ints = |values: &[i64]| -> Vec<Value> { values.iter().map(|v| Value::Int64(*v)).collect() };
    let expected = |name: &str| match name {
        "EXISTS in an AND"
        | "EXISTS in an OR"
        | "EXISTS of an edge"
        | "COUNT in an AND"
        | "COUNT in an OR"
        | "every kind in one filter"
        | "EXISTS after a write"
        | "EXISTS in the WHERE of an OPTIONAL MATCH"
        | "EXISTS in a Cypher filter" => ints(&[1, 2]),
        "NOT EXISTS in an AND"
        | "EXISTS apart from the row"
        | "COUNT in a RETURN"
        | "EXISTS in a RETURN"
        | "COUNT in a WITH"
        | "COUNT in an ORDER BY"
        | "COUNT of a column in an ORDER BY"
        | "COUNT after a write" => ints(&[1, 2, 3, 4]),
        "NOT EXISTS in an OR" => ints(&[3, 4]),
        "COUNT in grouping keys" => ints(&[2, 2]),
        "COUNT in the arguments of aggregates" => ints(&[2]),
        other => panic!("no answer written for `{other}`"),
    };
    for (name, language, list) in LISTS {
        // SPARQL and Gremlin rows are compared by their number below.
        if matches!(*language, "sparql" | "gremlin") {
            let rows = run(&database(), language, &list(3));
            let count = if name.contains("ORDER BY") { 4 } else { 2 };
            assert_eq!(rows.len(), count, "{name}");
            continue;
        }
        let rows = run(&database(), language, &list(3));
        let first: Vec<Value> = rows.iter().map(|row| row[0].clone()).collect();
        assert_eq!(first, expected(name), "{name}");
    }
}

/// Every pair and triple of kinds in one filter, against the same kinds each
/// in a `WITH a WHERE` of its own. Which `EXISTS` is a join and which an edge check
/// depends on its place, so the pairs also filter rows with a null and with a node twice.
#[test]
fn several_kinds_in_one_filter_answer_as_one_after_the_other() {
    let db = database();
    let kinds: Vec<String> = (0..8)
        .map(mixed)
        .chain([
            "EXISTS { MATCH (a)-[:E]->(b) WHERE b.v = 3 }".to_string(),
            "NOT EXISTS { MATCH (a)-[:E]->(b) WHERE b.v = 2 }".to_string(),
            "NOT EXISTS { (a)-->() }".to_string(),
            "NOT EXISTS { MATCH (x:Alone) WHERE x.v = 5 }".to_string(),
            "(a.v = 3 OR EXISTS { MATCH (a)-[:E]->(b) WHERE b.v = 2 })".to_string(),
        ])
        .collect();
    let mut languages = vec!["gql"];
    if cfg!(feature = "cypher") {
        languages.push("cypher");
    }
    let mut kept = 0;
    // 2 and 3 twice, and four rows without a node.
    let rows = "UNWIND [1, 2] AS i MATCH (n:N) OPTIONAL MATCH (n)-[:E]->(a) WITH a WHERE";
    for one in &kinds {
        for two in &kinds {
            for language in &languages {
                let given = |filters: &str| {
                    run(
                        &db,
                        language,
                        &format!("{rows} {filters} RETURN a.v AS v ORDER BY v"),
                    )
                };
                let together = given(&format!("{one} AND {two}"));
                let apart = given(&format!("{one} WITH a WHERE {two}"));
                assert_eq!(together, apart, "{language}: {one} AND {two}");
                kept += together.len();
            }
            for three in &kinds {
                let together = filtered(&format!("{one} AND {two} AND {three}"));
                let apart = format!(
                    "MATCH (a:N) WITH a WHERE {one} WITH a WHERE {two} WITH a WHERE {three} \
                     RETURN a.v AS v ORDER BY v"
                );
                for language in &languages {
                    let rows = run(&db, language, &together);
                    assert_eq!(rows, run(&db, language, &apart), "{language}: {together}");
                    kept += rows.len();
                }
            }
        }
    }
    assert!(kept > 0, "some of the filters keep rows");
}

/// The first row needs one chunk of the scan, however many joins it passes.
#[test]
fn a_limit_over_many_exists_reads_no_more_than_over_one() {
    let db = GrafeoDB::new_in_memory();
    db.execute("UNWIND range(1, 20000) AS v INSERT (:N {v: v})-[:E]->(:M {v: v})")
        .unwrap();
    // It shares nothing with the row: a join that streams its rows.
    let read = |size: usize| {
        let terms = joined(size, " AND ", |i| {
            format!("EXISTS {{ MATCH (x:M) WHERE x.v = {} }}", 1 + i)
        });
        let result = db
            .execute(&format!("MATCH (a:N) WHERE {terms} RETURN a.v LIMIT 1"))
            .unwrap();
        assert_eq!(result.rows().len(), 1);
        result.rows_scanned().unwrap()
    };
    let (one, two) = (read(1), read(2));
    assert_eq!(read(40), one + 39 * (two - one));
}

/// `EXPLAIN` and `PROFILE` list the subqueries of a filter side by side, each with
/// the rows it keeps.
#[test]
fn a_profile_has_a_line_per_subquery() {
    let db = database();
    let query = filtered(&format!(
        "{} AND NOT EXISTS {{ MATCH (a)-[:E]->(b) WHERE b.v = 3 }}",
        exists(0)
    ));
    for prefix in ["EXPLAIN", "PROFILE"] {
        let rows = run(&db, "gql", &format!("{prefix} {query}"));
        let Value::String(plan) = &rows[0][0] else {
            panic!("a text");
        };
        let lines: Vec<&str> = plan
            .lines()
            .filter(|line| line.contains("(Semi)") || line.contains("(Anti)"))
            .collect();
        assert_eq!(lines.len(), 2, "{plan}");
        let indent = |line: &str| line.len() - line.trim_start().len();
        assert_eq!(indent(lines[0]), indent(lines[1]), "{plan}");
        if prefix == "PROFILE" {
            // 1 and 2 have an edge; that of 2 leads to 3.
            assert!(lines[0].contains("rows=2"), "{plan}");
            assert!(lines[1].contains("rows=1"), "{plan}");
        }
    }
}

/// A condition on the row inside a `NOT EXISTS` says nothing of the rows it keeps,
/// so a later `OPTIONAL MATCH` of the same node does not take it over.
#[test]
fn a_condition_in_a_not_exists_stays_in_it() {
    let db = database();
    // The body, and the node it drops.
    let bodies = [
        ("MATCH (a)-[:E]->(b) WHERE b.v > 1 AND a.v = 2", 2),
        ("MATCH (a)-[:E]->(b) WHERE a.v = 2", 2),
        ("MATCH (a)-[:E]->(b)-[:E]->(c) WHERE a.v = 1", 1),
    ];
    let mut languages = vec!["gql"];
    if cfg!(feature = "cypher") {
        languages.push("cypher");
    }
    for (body, dropped) in bodies {
        let expected: Vec<Vec<Value>> = [(1, Some(2)), (2, Some(3)), (3, None), (4, None)]
            .into_iter()
            .filter(|(v, _)| *v != dropped)
            .map(|(v, next)| vec![Value::Int64(v), next.map_or(Value::Null, Value::Int64)])
            .collect();
        for language in &languages {
            let query = format!(
                "MATCH (a:N) WHERE NOT EXISTS {{ {body} }} \
                 OPTIONAL MATCH (a)-[:E]->(k) RETURN a.v AS v, k.v AS w ORDER BY v"
            );
            assert_eq!(run(&db, language, &query), expected, "{language}: {query}");
        }
    }
}

/// A name only the body has says nothing of a later `MATCH` that gives the same name to
/// other nodes, whose `OPTIONAL MATCH` then does not take the body's condition over.
#[test]
fn a_condition_on_a_name_of_the_body_stays_in_it() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:N {v: 1})-[:E]->(:N {v: 2})-[:E]->(:N {v: 9}), \
         (a)-[:E]->(:N {v: 3})-[:E]->(:N {v: 8})",
    )
    .unwrap();
    let both = [(2, Some(9)), (3, Some(8))];
    let cases = [
        ("EXISTS { MATCH (a)-[:E]->(b) WHERE b.v = 3 }", &both[..]),
        (
            "NOT EXISTS { MATCH (a)-[:E]->(b) WHERE b.v = 9 }",
            &[both[0], both[1], (8, None)][..],
        ),
    ];
    let mut languages = vec!["gql"];
    if cfg!(feature = "cypher") {
        languages.push("cypher");
    }
    for (filter, expected) in cases {
        let expected: Vec<Vec<Value>> = expected
            .iter()
            .map(|(b, k)| vec![Value::Int64(*b), k.map_or(Value::Null, Value::Int64)])
            .collect();
        for language in &languages {
            let query = format!(
                "MATCH (a:N) WHERE {filter} MATCH (a)-[:E]->(b) \
                 OPTIONAL MATCH (b)-[:E]->(k) RETURN b.v AS b, k.v AS k ORDER BY b"
            );
            assert_eq!(run(&db, language, &query), expected, "{language}: {query}");
        }
    }
}

/// A value that is no node is refused by every kind of `EXISTS`, wherever it stands among
/// the others. (Each body here finds a node; one that finds none has nothing to compare.)
#[test]
fn a_value_that_is_no_node_is_refused_beside_any_exists() {
    let db = database();
    let edge = "EXISTS { (a)-[:E]->() }";
    let join = "EXISTS { MATCH (a)-[:E]->(b) WHERE b.v > 1 }";
    let not = "NOT EXISTS { MATCH (a)-[:E]->(b) WHERE b.v = 3 }";
    let mut filters = vec![format!("(false OR {join})")];
    for one in [edge, join, not] {
        filters.push(one.to_string());
        for two in [edge, join, not] {
            filters.push(format!("{one} AND {two}"));
        }
    }
    for filter in filters {
        let query =
            format!("MATCH (n:N) UNWIND [n, 5] AS a WITH a WHERE {filter} RETURN count(*) AS c");
        let given = [
            db.execute(&query),
            #[cfg(feature = "cypher")]
            db.execute_cypher(&query),
        ];
        for result in given {
            let error = result.expect_err(&query).to_string();
            assert!(error.contains("a node is needed here"), "{query}: {error}");
        }
    }
}
