//! A node or an edge that an expression gives (`[a] + [b]`, a comprehension,
//! `reduce`, `CASE`, `coalesce`, an index into any of them) is the node or the
//! edge: it reads and writes as the variable does, or as the item of the list
//! written out. An integer beside it stays an integer, also when it is the id
//! of a node. Each query runs in GQL and Cypher.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main elements_from_expressions::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// Binds Alix `a`, Gus `b` and Amsterdam `c` with the edges `r` and `s`
/// between them. Node `a` and edge `s` have the same id.
const PATH: &str = "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b:Person {name: 'Gus'})\
                    -[s:LIKES]->(c:City) ";

fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for query in [
        "CREATE (:Pad {i: 0})-[:PAD]->(:Pad {i: 9})",
        "CREATE (:Person {name: 'Alix', i: 1})-[:KNOWS {name: 'knows', i: 1}]->\
         (:Person {name: 'Gus', i: 2})-[:LIKES {name: 'likes', i: 2}]->\
         (:City {name: 'Amsterdam', i: 3})-[:PART_OF {name: 'part', i: 3}]->\
         (:Country {name: 'Netherlands', i: 4})",
    ] {
        db.execute_language(query, "cypher", None).unwrap();
    }
    db
}

/// The rows of `query` after [`PATH`], or the code it is refused with.
fn outcome(db: &GrafeoDB, language: &str, query: &str) -> Result<Vec<Vec<Value>>, String> {
    db.execute_language(&format!("{PATH}{query}"), language, None)
        .map(|result| result.rows().to_vec())
        .map_err(|error| error.to_string())
}

/// What every node and edge of the graph has as `seen`, by kind and `i`.
fn seen(db: &GrafeoDB) -> Vec<Vec<Value>> {
    ["MATCH (x)", "MATCH ()-[x]->()"]
        .iter()
        .flat_map(|pattern| {
            db.execute_language(
                &format!("{pattern} WHERE x.seen IS NOT NULL RETURN '{pattern}' AS kind, x.i AS i, x.seen AS seen ORDER BY i"),
                "cypher",
                None,
            )
            .unwrap()
            .rows()
            .to_vec()
        })
        .collect()
}

/// The ways to make the list of `a` and `b`, beside `[a, b]`.
fn lists(a: &str, b: &str) -> Vec<String> {
    vec![
        format!("[{a}] + [{b}]"),
        format!("[{a}] || [{b}]"),
        format!("[{a}] + [] + [{b}]"),
        format!("[q IN [{a}, {b}] | q]"),
        format!("[q IN [{a}] + [{b}] | q]"),
        format!("reduce(l = [], q IN [{a}, {b}] | l + [q])"),
        format!("reduce(l = [], q IN [{a}, {b}] | l || [q])"),
        format!("CASE WHEN c.i > 0 THEN [{a}, {b}] ELSE [] END"),
        format!("CASE WHEN c.i < 0 THEN [] ELSE [{a}, {b}] END"),
        format!("coalesce(null, [{a}, {b}])"),
        format!("[coalesce(null, {a}), {b}]"),
        format!("[CASE WHEN c.i > 0 THEN {a} END, {b}]"),
        format!("[CASE WHEN c.i < 0 THEN {b} ELSE {a} END, {b}]"),
        format!("coalesce(null, [{a}] + [CASE WHEN c.i > 0 THEN {b} END])"),
        format!("tail([{b}] + [{a}] + [{b}])"),
        format!("reverse([{b}] + [{a}])"),
        format!("([{a}] + [{b}] + [{a}])[0..2]"),
        format!("{{k: [{a}] + [{b}]}}.k"),
    ]
}

/// The ways to give `a` itself, where `a.i < b.i` unless they are equal.
fn items(a: &str, b: &str) -> Vec<String> {
    vec![
        format!("coalesce(null, {a})"),
        format!("coalesce({a}, {b})"),
        format!("CASE WHEN c.i > 0 THEN {a} ELSE {b} END"),
        format!("CASE c.i WHEN 3 THEN {a} ELSE {b} END"),
        format!("reduce(acc = {a}, q IN [{b}] | acc)"),
        format!("reduce(acc = {b}, q IN [{a}] | q)"),
        format!("reduce(acc = {b}, q IN [{a}] | CASE WHEN q.i < acc.i THEN q ELSE acc END)"),
        format!("head([{a}] + [{b}])"),
        format!("last([{b}] + [{a}])"),
        format!("([{a}] + [{b}])[0]"),
        format!("[q IN [{a}, {b}] | q][0]"),
        format!("{{k: CASE WHEN c.i > 0 THEN {a} END}}.k"),
        format!("nullif({a}, {b})"),
    ]
}

const FUNCTIONS: [&str; 6] = ["labels", "type", "id", "elementId", "keys", "properties"];

/// The ways to read the list `@`.
fn list_reads() -> Vec<String> {
    let mut reads: Vec<String> = [
        "RETURN [x IN @ | x.name] AS v",
        "RETURN any(x IN @ WHERE x.i = 2) AS v",
        "RETURN all(x IN @ WHERE x.i > 1) AS v",
        "RETURN none(x IN @ WHERE x.i = 2) AS v",
        "RETURN single(x IN @ WHERE x.i = 2) AS v",
        "RETURN size([x IN @ WHERE x.i > 1]) AS v",
        "RETURN reduce(t = 0, x IN @ | t + x.i) AS v",
        "RETURN [x IN @ | [z IN [x] | z.name]] AS v",
        "RETURN head(@).name AS v",
        "RETURN @ AS v",
        "RETURN a IN (@) AS v",
        "RETURN s IN (@) AS v",
        "UNWIND @ AS x RETURN x AS v",
        "UNWIND @ AS x RETURN x.name AS v",
        "FOR x IN @ RETURN x.name AS v",
        "UNWIND @ AS x WITH DISTINCT x RETURN x.name AS v",
        "UNWIND @ AS x WITH x ORDER BY x.i DESC RETURN x.name AS v",
        "UNWIND @ AS x WITH collect(x) AS xs RETURN [y IN xs | y.name] AS v",
        "UNWIND @ AS x WITH x, count(*) AS n RETURN x.name AS v, n ORDER BY v",
        "WITH @ AS xs RETURN [x IN xs | x.name] AS v",
        "WITH @ AS xs RETURN xs[1].name AS v",
        "WITH @ AS xs UNWIND xs AS x RETURN x.name AS v",
        "WITH @ AS xs WHERE any(x IN xs WHERE x.i = 2) RETURN size(xs) AS v",
    ]
    .map(String::from)
    .to_vec();
    for function in FUNCTIONS {
        reads.push(format!("RETURN [x IN @ | {function}(x)] AS v"));
        reads.push(format!("UNWIND @ AS x RETURN {function}(x) AS v"));
    }
    reads
}

/// The ways to read the item `@`.
fn item_reads() -> Vec<String> {
    let mut reads: Vec<String> = [
        "WITH @ AS x RETURN x.name AS v",
        "LET x = @ RETURN x.name AS v",
        "RETURN @ AS v",
        "WITH @ AS x RETURN x AS v",
        "RETURN [x IN [@] | x.name] AS v",
        "WITH @ AS x ORDER BY x.i RETURN x.name AS v",
        "WITH @ AS x, count(*) AS n RETURN x.name AS v, n",
        "RETURN @ = a AS v",
        "RETURN @ = r AS v",
        "RETURN [@] = [a] AS v",
        "RETURN [@] = [b] AS v",
    ]
    .map(String::from)
    .to_vec();
    for function in FUNCTIONS {
        reads.push(format!("RETURN {function}(@) AS v"));
        reads.push(format!("WITH @ AS x RETURN {function}(x) AS v"));
    }
    reads
}

/// Whether `language` has the words of `query`: `FOR`, `LET` and `||` are GQL's
/// only.
fn has(language: &str, query: &str) -> bool {
    language == "gql"
        || !(query.starts_with("FOR") || query.starts_with("LET") || query.contains("||"))
}

/// Runs each of `reads` with each of `forms` for its `@`, in both languages,
/// against the same with `plain`.
fn read_as(plain: &str, forms: &[String], reads: &[String]) {
    let db = people();
    let mut wrong = Vec::new();
    let mut runs = 0;
    for language in LANGUAGES {
        for read in reads {
            let query = read.replace('@', plain);
            if !has(language, &query) {
                continue;
            }
            let expected = outcome(&db, language, &query)
                .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
            for form in forms {
                let query = read.replace('@', form);
                if !has(language, &query) {
                    continue;
                }
                runs += 1;
                let found = outcome(&db, language, &query);
                if found.as_ref() != Ok(&expected) {
                    wrong.push(format!(
                        "{language}: {query}\n     found {found:?}\n  expected {expected:?}"
                    ));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {runs} wrong:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(40)].join("\n")
    );
}

#[test]
fn a_list_of_nodes_reads_as_the_list_written_out() {
    read_as("[a, b]", &lists("a", "b"), &list_reads());
}

#[test]
fn a_list_of_edges_reads_as_the_list_written_out() {
    read_as("[r, s]", &lists("r", "s"), &list_reads());
}

/// `a` and `s` have the same id.
#[test]
fn a_list_of_a_node_and_an_edge_reads_as_the_list_written_out() {
    read_as("[a, s]", &lists("a", "s"), &list_reads());
    read_as("[r, b]", &lists("r", "b"), &list_reads());
}

#[test]
fn a_list_of_a_node_and_a_null_reads_as_the_list_written_out() {
    read_as("[a, null]", &lists("a", "null"), &list_reads());
    read_as("[s, null]", &lists("s", "null"), &list_reads());
}

/// The integer is the id of Gus, and stays an integer.
#[test]
fn a_list_of_a_node_and_an_integer_reads_as_the_list_written_out() {
    let mut reads = list_reads();
    reads.retain(|read| !read.contains(" IN (@) AS v"));
    read_as("[a, id(b)]", &lists("a", "id(b)"), &reads);
    read_as("[r, id(s)]", &lists("r", "id(s)"), &reads);
}

#[test]
fn an_item_reads_as_its_variable() {
    read_as("a", &items("a", "b"), &item_reads());
    read_as("r", &items("r", "s"), &item_reads());
    read_as("a", &items("a", "s"), &item_reads());
    read_as("r", &items("r", "b"), &item_reads());
}

#[test]
fn an_end_of_an_edge_reads_and_writes_as_its_node() {
    let ends = ["endNode(r)", "startNode(s)", "head([endNode(r)])"].map(String::from);
    read_as("b", &ends, &item_reads());
    writes_as("b", &ends, &[SET_ONE]);
    // Where the planner does not know that it is a node.
    let reads = [
        "[@, 7]",
        "[@] + [7]",
        "[q IN [7] | @]",
        "reduce(acc = 7, q IN [1] | @)",
    ]
    .map(|read| format!("RETURN {read} AS v"));
    read_as("b", &ends, &reads);
}

/// Runs `write` with each of `forms` for its `@`, in both languages, each on
/// a graph of its own, against the same with `plain`: the rows and what the
/// graph has after it.
fn writes_as(plain: &str, forms: &[String], writes: &[&str]) {
    let run = |language: &str, query: &str| {
        let db = people();
        let rows = outcome(&db, language, query);
        (rows, seen(&db))
    };
    let mut wrong = Vec::new();
    for language in LANGUAGES {
        for write in writes {
            let expected = run(language, &write.replace('@', plain));
            assert!(
                expected.0.is_ok(),
                "{language}: {write} of {plain}: {expected:?}"
            );
            for form in forms {
                let query = write.replace('@', form);
                if !has(language, &query) {
                    continue;
                }
                let found = run(language, &query);
                if found != expected {
                    wrong.push(format!(
                        "{language}: {query}\n     found {found:?}\n  expected {expected:?}"
                    ));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(40)].join("\n")
    );
}

const SET_EACH: &str = "UNWIND @ AS x SET x.seen = x.i RETURN x.seen AS v";
const SET_ONE: &str = "WITH @ AS x SET x.seen = x.i RETURN x.seen AS v";

#[test]
fn a_write_to_the_items_of_a_list_writes_to_those_elements() {
    let match_each = "UNWIND @ AS x MATCH (x)-->(k) RETURN k.name AS v";
    writes_as("[a, b]", &lists("a", "b"), &[SET_EACH, match_each]);
    writes_as("[r, s]", &lists("r", "s"), &[SET_EACH]);
    writes_as("[a, s]", &lists("a", "s"), &[SET_EACH]);
    writes_as("[r, b]", &lists("r", "b"), &[SET_EACH]);
}

#[test]
fn a_write_to_an_item_writes_to_that_element() {
    let match_one = "WITH @ AS x MATCH (x)-->(k) RETURN k.name AS v";
    writes_as("a", &items("a", "b"), &[SET_ONE, match_one]);
    writes_as("a", &items("a", "s"), &[SET_ONE, match_one]);
    writes_as("r", &items("r", "s"), &[SET_ONE]);
    writes_as("r", &items("r", "b"), &[SET_ONE]);
}

/// The first node of a list by a property, picked by `reduce`: the write goes
/// to Alix, not to the node `acc` began as.
#[test]
fn a_write_to_the_node_reduce_picks_hits_that_node() {
    let picked = "WITH reduce(acc = b, q IN [a] | CASE WHEN q.i < acc.i THEN q ELSE acc END) AS x ";
    for language in LANGUAGES {
        let db = people();
        outcome(&db, language, &format!("{picked}SET x.seen = x.i")).unwrap();
        assert_eq!(
            seen(&db),
            vec![vec![
                Value::from("MATCH (x)"),
                Value::Int64(1),
                Value::Int64(1)
            ]],
            "{language}"
        );
        assert_eq!(
            outcome(
                &db,
                language,
                &format!("{picked}MATCH (x)-->(k) RETURN k.name")
            )
            .unwrap(),
            vec![vec![Value::from("Gus")]],
            "{language}"
        );
    }
}

/// `CASE WHEN ... THEN [a, b] ELSE [] END`, the way to write a conditional
/// write without a subquery.
#[test]
fn a_write_to_the_list_case_gives_hits_its_nodes() {
    let case = "CASE WHEN a.i > 0 THEN [a, b] ELSE [] END";
    let both = [1, 2].map(|i| vec![Value::from("MATCH (x)"), Value::Int64(i), Value::Int64(i)]);
    for language in LANGUAGES {
        let db = people();
        outcome(
            &db,
            language,
            &format!("UNWIND {case} AS x SET x.seen = x.i"),
        )
        .unwrap();
        assert_eq!(seen(&db), both, "{language}");
        let found = outcome(
            &db,
            language,
            &format!("UNWIND {case} AS x MATCH (x)-->(k) RETURN k.name"),
        );
        assert_eq!(
            found.unwrap(),
            [vec![Value::from("Gus")], vec![Value::from("Amsterdam")]],
            "{language}"
        );
    }
    let db = people();
    outcome(
        &db,
        "cypher",
        &format!("FOREACH (x IN {case} | SET x.seen = x.i)"),
    )
    .unwrap();
    assert_eq!(seen(&db), both, "FOREACH");
}

/// Where a variable's column and a value an expression gives come together,
/// the same node or edge is one, and its id is another value.
#[test]
fn a_variable_and_an_element_an_expression_gives_are_one_where_they_meet() {
    for (language, query, rows) in [
        (
            "gql cypher",
            "MATCH (n:Person) RETURN n AS x UNION MATCH (n:Person) RETURN [n][0] AS x",
            2,
        ),
        (
            "gql cypher",
            "MATCH ()-[e]->() RETURN e AS x UNION MATCH ()-[e]->() RETURN [e][0] AS x",
            4,
        ),
        (
            "gql cypher",
            "MATCH (n:Person) RETURN n AS x UNION MATCH (n:Person) RETURN id(n) AS x",
            4,
        ),
        (
            "gql",
            "MATCH (n:Person) RETURN n AS x INTERSECT MATCH (n:Person) RETURN [n][0] AS x",
            2,
        ),
        (
            "gql",
            "MATCH (n:Person) RETURN n AS x EXCEPT MATCH (n:Person) RETURN [n][0] AS x",
            0,
        ),
        (
            "gql cypher",
            "MATCH (n:Person) WITH collect(n) AS ns UNWIND ns AS x MATCH (m:Person) WHERE m = x \
             RETURN m, x",
            2,
        ),
        (
            "gql cypher",
            "MATCH (n:Person), (m:Person) WHERE [n][0] = m RETURN n, m",
            2,
        ),
        (
            "gql cypher",
            "MATCH ()-[e]->() MATCH ()-[f]->() WHERE [e][0] = f RETURN e, f",
            4,
        ),
        (
            "gql cypher",
            "MATCH (n:Person) WITH collect(n) AS ns MATCH (m) WHERE m IN ns RETURN m",
            2,
        ),
    ] {
        for language in language.split(' ') {
            let found = people()
                .execute_language(query, language, None)
                .map(|result| result.rows().len())
                .map_err(|error| error.to_string());
            assert_eq!(found, Ok(rows), "{language}: {query}");
        }
    }
}
