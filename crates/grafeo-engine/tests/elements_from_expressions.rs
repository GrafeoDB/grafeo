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

/// A test of a label, of an end of an edge or of a property takes the element
/// an expression gives as it takes the variable, and `:` and `IS LABELED` test
/// the type of an edge. Each once as it is and once negated: a null would drop
/// the row from both.
#[test]
fn a_test_of_an_element_takes_the_element_an_expression_gives() {
    let node_forms = [
        "startNode(r)",
        "nodes(p)[0]",
        "[a][0]",
        "head([a])",
        "coalesce(null, a)",
        "{n: a}.n",
    ];
    let edge_forms = [
        "r",
        "edges(p)[0]",
        "[r][0]",
        "head([r])",
        "coalesce(null, r)",
        "{e: r}.e",
    ];
    let mut tests: Vec<(&str, String, bool)> = Vec::new();
    for node in ["a"].iter().chain(&node_forms) {
        tests.extend([
            ("gql cypher", format!("{node}:Person"), true),
            ("gql cypher", format!("{node}:City"), false),
            ("gql cypher", format!("hasLabel({node}, 'Person')"), true),
            ("gql", format!("{node} IS LABELED Person"), true),
            ("gql", format!("{node} IS NOT LABELED Person"), false),
            ("gql", format!("{node} IS SOURCE OF r"), true),
            ("gql", format!("{node} IS DESTINATION OF r"), false),
            (
                "gql cypher",
                format!("property_exists({node}, 'name')"),
                true,
            ),
            (
                "gql cypher",
                format!("property_exists({node}, 'age')"),
                false,
            ),
        ]);
    }
    for edge in edge_forms {
        tests.extend([
            ("gql cypher", format!("{edge}:KNOWS"), true),
            ("gql cypher", format!("{edge}:LIKES"), false),
            // In any case, as `-[:knows]->` matches it.
            ("gql cypher", format!("{edge}:knows"), true),
            ("gql cypher", format!("hasLabel({edge}, 'Knows')"), true),
            ("gql", format!("{edge} IS LABELED KNOWS"), true),
            ("gql", format!("{edge} IS NOT LABELED KNOWS"), false),
            ("gql", format!("{edge} IS DIRECTED"), true),
            (
                "gql cypher",
                format!("property_exists({edge}, 'name')"),
                true,
            ),
            (
                "gql cypher",
                format!("property_exists({edge}, 'age')"),
                false,
            ),
        ]);
    }
    let db = people();
    let path = "MATCH p = (a:Person {name: 'Alix'})-[r:KNOWS]->(b)";
    for (languages, test, holds) in tests {
        for language in languages.split(' ') {
            for (condition, kept) in [(test.clone(), holds), (format!("NOT ({test})"), !holds)] {
                let found = db
                    .execute_language(
                        &format!("{path} WHERE {condition} RETURN a.name"),
                        language,
                        None,
                    )
                    .map(|result| result.rows().len())
                    .map_err(|error| error.to_string());
                assert_eq!(found, Ok(usize::from(kept)), "{language}: {condition}");
            }
        }
    }
}

/// A test of the type of an edge inside EXISTS, NOT EXISTS and COUNT.
#[test]
fn a_label_test_of_an_edge_holds_in_a_subquery() {
    let db = people();
    for language in LANGUAGES {
        for (query, want) in [
            (
                "MATCH (a:Person) WHERE EXISTS { MATCH (a)-[e]->() WHERE e:KNOWS } RETURN a.i",
                vec![vec![1]],
            ),
            (
                "MATCH (a:Person) WHERE NOT EXISTS { MATCH (a)-[e]->() WHERE e:KNOWS } RETURN a.i",
                vec![vec![2]],
            ),
            (
                "MATCH (a:Person) RETURN a.i, COUNT { MATCH (a)-[e]->() WHERE e:KNOWS } AS c ORDER BY a.i",
                vec![vec![1, 1], vec![2, 0]],
            ),
        ] {
            let want: Vec<Vec<Value>> = want
                .into_iter()
                .map(|row| row.into_iter().map(Value::Int64).collect())
                .collect();
            let found = db.execute_language(query, language, None).unwrap();
            assert_eq!(found.rows(), want, "{language}: {query}");
        }
    }
}

/// The condition of a quantified edge holds for each edge of the path.
#[test]
fn a_label_test_in_a_quantified_edge_holds_for_each_edge() {
    let found = people()
        .execute("MATCH (a {i: 1})-[e WHERE e IS LABELED KNOWS]->{1,2}(b) RETURN b.i")
        .unwrap();
    assert_eq!(found.rows(), [[Value::Int64(2)]]);
}

/// A label test of an edge's end before a `SET` of that label reads the labels as they were, and
/// one after it the new ones.
#[test]
fn a_label_test_of_an_expression_beside_a_set_of_the_label_reads_the_right_labels() {
    for (query, found) in [
        (
            "MATCH (x)-[e]->(y) WHERE NOT startNode(e):Seen SET y:Seen RETURN x.i AS i ORDER BY i",
            vec![1, 2],
        ),
        (
            "MATCH (x)-[e]->(y) SET y:Seen WITH e, x WHERE startNode(e):Seen RETURN x.i AS i",
            vec![2],
        ),
    ] {
        let db = GrafeoDB::new_in_memory();
        db.execute(
            "INSERT (:Person {name: 'Alix', i: 1})-[:KNOWS]->(:Person {name: 'Gus', i: 2})\
             -[:LIKES]->(:City {name: 'Oslo', i: 3})",
        )
        .unwrap();
        let rows = db.execute_language(query, "cypher", None).unwrap();
        let found: Vec<Vec<Value>> = found.into_iter().map(|i| vec![Value::Int64(i)]).collect();
        assert_eq!(rows.rows(), found, "{query}");
        let seen = db
            .execute("MATCH (n:Seen) RETURN n.i ORDER BY n.i")
            .unwrap();
        assert_eq!(
            seen.rows(),
            [[Value::Int64(2)], [Value::Int64(3)]],
            "{query}"
        );
    }
}

/// `property_exists` and `IS DIRECTED` of a null are null, of another value that is no element
/// false (ISO/IEC 39075 19.13 and 19.8, general rule 2 a).
#[test]
fn a_test_of_a_null_element_is_null() {
    let db = people();
    let (yes, no) = (Value::Bool(true), Value::Bool(false));
    for language in LANGUAGES {
        let optional = db
            .execute_language(
                "MATCH (a) OPTIONAL MATCH (a)-[e]->(b) RETURN a.i, property_exists(b, 'name'), \
                 property_exists(e, 'name'), isDirected(e) ORDER BY a.i",
                language,
                None,
            )
            .unwrap();
        let row = |i, node: &Value, edge: &Value, directed: &Value| {
            vec![
                Value::Int64(i),
                node.clone(),
                edge.clone(),
                directed.clone(),
            ]
        };
        let null = Value::Null;
        let want = vec![
            row(0, &no, &no, &yes),
            row(1, &yes, &yes, &yes),
            row(2, &yes, &yes, &yes),
            row(3, &yes, &yes, &yes),
            row(4, &null, &null, &null),
            row(9, &null, &null, &null),
        ];
        assert_eq!(optional.rows(), want, "{language}");
        for (test, want) in [
            ("property_exists(null, 'name')", &null),
            ("property_exists({name: 1}, 'name')", &no),
            ("property_exists(3, 'name')", &no),
            ("isDirected(null)", &null),
            ("isDirected(3)", &no),
        ] {
            let found = db
                .execute_language(&format!("RETURN {test}"), language, None)
                .unwrap();
            assert_eq!(&found.rows()[0][0], want, "{language}: {test}");
        }
    }
}

/// The nodes without an edge have no `b`, so they stay: one node has a `b` without a name.
#[test]
fn a_delete_after_a_test_of_a_missing_element_keeps_the_nodes_without_one() {
    for (language, delete) in [
        (
            "gql",
            "MATCH (a) OPTIONAL MATCH (a)-[e]->(b) FILTER NOT property_exists(b, 'name') DETACH DELETE a",
        ),
        (
            "cypher",
            "MATCH (a) OPTIONAL MATCH (a)-[e]->(b) WITH a, b WHERE NOT property_exists(b, 'name') \
             DETACH DELETE a",
        ),
    ] {
        let db = people();
        db.execute_language(delete, language, None).unwrap();
        let left = db.execute("MATCH (n) RETURN n.i ORDER BY n.i").unwrap();
        let want: Vec<Vec<Value>> = [1, 2, 3, 4, 9].map(|i| vec![Value::Int64(i)]).to_vec();
        assert_eq!(left.rows(), want, "{language}");
    }
}

/// A `DELETE` after such a test removes the elements the variable would.
#[test]
fn a_delete_after_a_label_test_of_an_expression_removes_the_right_elements() {
    let left = |language: &str, delete: &str| {
        let db = people();
        db.execute_language(delete, language, None).unwrap();
        [
            "MATCH (n) RETURN n.name AS name, n.i AS i ORDER BY i",
            "MATCH ()-[e]->() RETURN type(e) AS t ORDER BY t",
        ]
        .map(|query| db.execute(query).unwrap().rows().to_vec())
    };
    for language in LANGUAGES {
        for (by_expression, by_variable) in [
            (
                "MATCH (x)-[e]->(y) WHERE NOT startNode(e):Person DETACH DELETE x",
                "MATCH (x)-[e]->(y) WHERE NOT x:Person DETACH DELETE x",
            ),
            (
                "MATCH (x) WHERE NOT EXISTS { MATCH (x)-[e]->(y) WHERE startNode(e):Person } DETACH DELETE x",
                "MATCH (x) WHERE NOT EXISTS { MATCH (x:Person)-[e]->(y) } DETACH DELETE x",
            ),
            (
                "MATCH (x)-[e]->(y) WHERE NOT e:knows DELETE e",
                "MATCH (x)-[e]->(y) WHERE type(e) <> 'KNOWS' DELETE e",
            ),
        ] {
            let right = left(language, by_variable);
            assert_ne!(
                right,
                left(language, "MATCH (n:None) DELETE n"),
                "{by_variable}"
            );
            assert_eq!(
                left(language, by_expression),
                right,
                "{language}: {by_expression}"
            );
        }
    }
}

/// The ends of an edge are read as the edge is: null once the statement deleted it, there for one
/// it just wrote, and still there for a transaction that began before another one deleted it.
#[test]
fn the_ends_of_an_edge_follow_what_the_reader_sees() {
    let ends = |start: Value, end: Value| [[start, end]];
    for language in ["gql", "cypher"] {
        let db = GrafeoDB::new_in_memory();
        db.execute("INSERT (:P {i: 1})-[:KNOWS]->(:P {i: 2})")
            .unwrap();
        let run = |session: &grafeo_engine::Session, query: &str| {
            session
                .execute_language(query, language, None)
                .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
                .rows()
                .to_vec()
        };
        let read = "MATCH ()-[e]->() RETURN startNode(e).i AS a, endNode(e).i AS b";
        let (mut writer, mut reader) = (db.session(), db.session());
        reader.begin_transaction().unwrap();
        assert_eq!(run(&reader, read), ends(1.into(), 2.into()), "{language}");
        writer.begin_transaction().unwrap();
        assert_eq!(
            run(
                &writer,
                "MATCH ()-[e:KNOWS]->() DELETE e \
                 WITH e RETURN startNode(e).i AS a, endNode(e).i AS b"
            ),
            ends(Value::Null, Value::Null),
            "{language}"
        );
        assert_eq!(
            run(
                &writer,
                "MATCH (a:P {i: 1}), (b:P {i: 2}) CREATE (b)-[e:KNOWS]->(a) \
                 RETURN startNode(e).i AS a, endNode(e).i AS b"
            ),
            ends(2.into(), 1.into()),
            "{language}"
        );
        assert_eq!(run(&writer, read), ends(2.into(), 1.into()), "{language}");
        writer.commit().unwrap();
        assert_eq!(run(&reader, read), ends(1.into(), 2.into()), "{language}");
        reader.commit().unwrap();
        assert_eq!(run(&reader, read), ends(2.into(), 1.into()), "{language}");
    }
}
