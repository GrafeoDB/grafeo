//! GQL pattern unions: `|` and `|+|` between path patterns. The sides are
//! combined by name, null for a name a side does not bind. `|+|` keeps every
//! match; `|` keeps one of those that are the same path with the same names,
//! per row before the pattern. The rows before the pattern are read once, so a
//! write among them runs once.
//!
//! The oracle of the matrix is each side run alone, its rows put together.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main pattern_unions::
//! ```

#![cfg(feature = "gql")]

use std::collections::BTreeSet;

use grafeo_engine::GrafeoDB;

/// Alix knows Gus twice and Gus knows Alix; Gus likes Vincent, who knows
/// himself; Alix lives in Amsterdam.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for statement in [
        "INSERT (:Person {name: 'Alix', n: 0}), (:Person {name: 'Gus', n: 0}), \
         (:Person {name: 'Vincent', n: 0}), (:City {name: 'Amsterdam', n: 0})",
        "MATCH (a {name: 'Alix'}), (g {name: 'Gus'}), (v {name: 'Vincent'}), \
         (c {name: 'Amsterdam'}) \
         INSERT (a)-[:KNOWS {w: 1}]->(g), (a)-[:KNOWS {w: 2}]->(g), (g)-[:KNOWS {w: 3}]->(a), \
         (g)-[:LIKES {w: 4}]->(v), (v)-[:KNOWS {w: 5}]->(v), (a)-[:LIVES_IN {w: 6}]->(c)",
    ] {
        db.execute(statement).unwrap();
    }
    db
}

/// Alix knows Gus, who likes Vincent.
fn chain() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:Person {name: 'Alix'})-[:KNOWS]->(:Person {name: 'Gus'})\
         -[:LIKES]->(:Person {name: 'Vincent'})",
    )
    .unwrap();
    db
}

/// The rows of `query`, each value written out, in order.
fn rows(db: &GrafeoDB, query: &str) -> Vec<Vec<String>> {
    let result = db
        .execute(query)
        .unwrap_or_else(|error| panic!("{query}: {error}"));
    let mut rows: Vec<Vec<String>> = result
        .rows()
        .iter()
        .map(|row| row.iter().map(|value| value.to_string()).collect())
        .collect();
    rows.sort();
    rows
}

/// Asserts the rows of `query`, in any order.
fn assert_rows(db: &GrafeoDB, query: &str, expected: &[&[&str]]) {
    let mut expected: Vec<Vec<String>> = expected
        .iter()
        .map(|row| row.iter().map(|value| (*value).to_string()).collect())
        .collect();
    expected.sort();
    assert_eq!(rows(db, query), expected, "{query}");
}

/// A side of a union and the names it binds.
type Side = (&'static str, &'static [&'static str]);

const SIDES: &[Side] = &[
    ("(a:Person)-[:KNOWS]->(b)", &["a", "b"]),
    ("(b:Person)-[:KNOWS]->(a)", &["a", "b"]),
    ("(b)<-[:KNOWS]-(a:Person)", &["a", "b"]),
    ("(a:Person)-[:KNOWS|LIKES]->(b)", &["a", "b"]),
    ("(a)-[:KNOWS]->{1,2}(b)", &["a", "b"]),
    ("(a)-[:KNOWS]->()-[:LIKES]->(c)", &["a", "c"]),
    ("(a:Person {name: 'Alix'})", &["a"]),
    ("(b:Person)", &["b"]),
    ("()-[:KNOWS]->()", &[]),
    ("(a)-[:NEVER]->(d)", &["a", "d"]),
];

/// The rows of `sides` after `before`, each side run alone: the columns of
/// `bound`, then the path, then `names`, null where the side binds none. One
/// row of each when `set`.
fn each_alone(
    db: &GrafeoDB,
    before: &str,
    bound: &[&str],
    sides: &[Side],
    names: &[&str],
    set: bool,
) -> Vec<Vec<String>> {
    let mut all = Vec::new();
    for (pattern, binds) in sides {
        let columns: Vec<String> = bound
            .iter()
            .map(|name| format!("{name}.name"))
            .chain(["p".to_string()])
            .chain(names.iter().map(|name| {
                if binds.contains(name) || bound.contains(name) {
                    format!("{name}.name")
                } else {
                    "NULL".to_string()
                }
            }))
            .enumerate()
            .map(|(at, column)| format!("{column} AS c{at}"))
            .collect();
        all.extend(rows(
            db,
            &format!("{before} MATCH p = {pattern} RETURN {}", columns.join(", ")),
        ));
    }
    if set {
        all = all
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
    }
    all.sort();
    all
}

/// Asserts the union of `sides` after `before` gives what each side gives
/// alone, with and without a path variable, for `|` and `|+|`.
fn assert_union_of_sides(db: &GrafeoDB, before: &str, bound: &[&str], sides: &[Side]) {
    let names: Vec<&str> = ["a", "b", "c", "d"]
        .into_iter()
        .filter(|name| sides.iter().any(|(_, binds)| binds.contains(name)))
        .collect();
    let columns: Vec<String> = names
        .iter()
        .enumerate()
        .map(|(at, name)| format!("{name}.name AS n{at}"))
        .collect();
    let bound_columns: Vec<String> = bound
        .iter()
        .enumerate()
        .map(|(at, name)| format!("{name}.name AS b{at}"))
        .collect();
    for (operator, set) in [("|", true), ("|+|", false)] {
        let union = sides
            .iter()
            .map(|(pattern, _)| *pattern)
            .collect::<Vec<_>>()
            .join(&format!(" {operator} "));
        let expected = each_alone(db, before, bound, sides, &names, set);

        let with_path: Vec<String> = bound_columns
            .iter()
            .cloned()
            .chain(["p".to_string()])
            .chain(columns.iter().cloned())
            .collect();
        let query = format!(
            "{before} MATCH p = ({union}) RETURN {}",
            with_path.join(", ")
        );
        assert_eq!(rows(db, &query), expected, "{query}");

        // Without the path: the same rows, so as many of each.
        let without: Vec<String> = bound_columns
            .iter()
            .cloned()
            .chain(["1 AS one".to_string()])
            .chain(columns.iter().cloned())
            .collect();
        let query = format!("{before} MATCH {union} RETURN {}", without.join(", "));
        let mut expected: Vec<Vec<String>> = expected
            .into_iter()
            .map(|mut row| {
                row[bound.len()] = "1".to_string();
                row
            })
            .collect();
        expected.sort();
        assert_eq!(rows(db, &query), expected, "{query}");
    }
}

#[test]
fn a_union_gives_what_its_sides_give_alone() {
    let db = people();
    for first in SIDES {
        for second in SIDES {
            assert_union_of_sides(&db, "", &[], &[*first, *second]);
        }
    }
    for window in SIDES.windows(3) {
        assert_union_of_sides(&db, "", &[], window);
    }
}

#[test]
fn a_union_after_a_match_gives_what_its_sides_give_alone() {
    let db = people();
    for before in [
        // A name of some sides is bound, one of none, and a bound null.
        "MATCH (a:Person)",
        "MATCH (b:Person)",
        "OPTIONAL MATCH (a:Nobody)",
        "MATCH (a:Nobody)",
    ] {
        let bound = if before.contains("(b") { "b" } else { "a" };
        for first in SIDES {
            for second in SIDES {
                assert_union_of_sides(&db, before, &[bound], &[*first, *second]);
            }
        }
    }
}

#[test]
fn a_name_is_the_same_element_on_both_sides() {
    let db = chain();
    for operator in ["|", "|+|"] {
        assert_rows(
            &db,
            &format!(
                "MATCH (a:Person)-[:KNOWS]->(b) {operator} (b:Person)-[:KNOWS]->(a) \
                 RETURN a.name, b.name"
            ),
            &[&["\"Alix\"", "\"Gus\""], &["\"Gus\"", "\"Alix\""]],
        );
        for (first, second) in [
            (
                "(x:Person {name: 'Alix'})",
                "(:Person)-[:KNOWS]->(x:Person)",
            ),
            (
                "(:Person)-[:KNOWS]->(x:Person)",
                "(x:Person {name: 'Alix'})",
            ),
        ] {
            assert_rows(
                &db,
                &format!("MATCH {first} {operator} {second} RETURN x.name"),
                &[&["\"Alix\""], &["\"Gus\""]],
            );
        }
    }
}

#[test]
fn a_name_one_side_does_not_bind_is_null() {
    let db = chain();
    let pattern = "(x:Person {name: 'Alix'}) | (y:Person {name: 'Gus'})";
    assert_rows(
        &db,
        &format!("MATCH {pattern} RETURN x.name, y.name"),
        &[&["\"Alix\"", "NULL"], &["NULL", "\"Gus\""]],
    );
    assert_rows(
        &db,
        &format!("MATCH {pattern} RETURN count(x), count(y), count(*)"),
        &[&["1", "1", "2"]],
    );
    assert_rows(
        &db,
        &format!("MATCH {pattern} WHERE y IS NULL RETURN x.name"),
        &[&["\"Alix\""]],
    );
    // A null matches nothing in what follows.
    assert_rows(
        &db,
        &format!("MATCH {pattern} MATCH (x)-[:KNOWS]->(z) RETURN z.name"),
        &[&["\"Gus\""]],
    );
    assert_rows(
        &db,
        &format!("MATCH {pattern}, (y)-[:LIKES]->(z) RETURN z.name"),
        &[&["\"Vincent\""]],
    );
}

#[test]
fn a_delete_after_a_union_deletes_the_named_element() {
    for operator in ["|", "|+|"] {
        for (first, second) in [
            ("(a:Person)-[:KNOWS]->(b)", "(b:Person)-[:LIKES]->(a)"),
            ("(b:Person)-[:LIKES]->(a)", "(a:Person)-[:KNOWS]->(b)"),
        ] {
            let db = chain();
            db.execute(&format!(
                "MATCH {first} {operator} {second} DETACH DELETE a"
            ))
            .unwrap();
            assert_rows(&db, "MATCH (n) RETURN n.name", &[&["\"Gus\""]]);

            let db = chain();
            db.execute(&format!("MATCH {first} {operator} {second} SET a.seen = 1"))
                .unwrap();
            assert_rows(
                &db,
                "MATCH (n {seen: 1}) RETURN n.name",
                &[&["\"Alix\""], &["\"Vincent\""]],
            );
        }
    }
}

#[test]
fn a_set_union_keeps_one_of_each_path() {
    let db = people();
    for (pattern, count) in [
        // The same side twice.
        ("(x:Person) | (x:Person)", 3),
        ("(x:Person) |+| (x:Person)", 6),
        // Parallel edges are two paths, named or not.
        (
            "(a {name: 'Alix'})-[:KNOWS]->(b) | (a {name: 'Alix'})-[:KNOWS]->(b)",
            2,
        ),
        (
            "(a {name: 'Alix'})-[e:KNOWS]->(b) | (a {name: 'Alix'})-[e:KNOWS]->(b)",
            2,
        ),
        (
            "({name: 'Alix'})-[:KNOWS]->() | ({name: 'Alix'})-[:KNOWS]->()",
            2,
        ),
        // One path in two shapes.
        (
            "(a {name: 'Alix'})-[:KNOWS]->()-[:KNOWS]->(b) | (a {name: 'Alix'})-[:KNOWS]->{2}(b)",
            2,
        ),
        // An edge walked from its other end is another path; a loop is not.
        ("(a)-[:LIKES]->(b) | (b)<-[:LIKES]-(a)", 2),
        (
            "(a {name: 'Vincent'})-[:KNOWS]->(b) | (b)<-[:KNOWS]-(a {name: 'Vincent'})",
            1,
        ),
        // A lone node is a path of its own.
        (
            "(a {name: 'Alix'}) | (a {name: 'Alix'})-[:LIVES_IN]->(b)",
            2,
        ),
        // The same path under other names is another match.
        ("(a)-[:LIKES]->(b) | (b)-[:LIKES]->(a)", 2),
        // Unnamed start nodes tell two matches apart.
        ("(:Person) | (:Person)", 3),
    ] {
        assert_rows(
            &db,
            &format!("MATCH {pattern} RETURN count(*)"),
            &[&[&count.to_string()]],
        );
    }
    // Overlapping quantifiers are their union, as in the paper's ->{1,5} | ->{3,7}.
    assert_eq!(
        rows(
            &db,
            "MATCH (a)-[:KNOWS]->{1,2}(b) | (a)-[:KNOWS]->{2,3}(b) RETURN a.name, b.name"
        ),
        rows(&db, "MATCH (a)-[:KNOWS]->{1,3}(b) RETURN a.name, b.name"),
    );
}

#[test]
fn equal_rows_before_a_union_stay_apart() {
    let db = people();
    for (before, count) in [
        ("UNWIND [1, 1] AS i", 6),
        ("UNWIND [1, 1, 2] AS i", 9),
        ("UNWIND [] AS i", 0),
    ] {
        assert_rows(
            &db,
            &format!("{before} MATCH (x:Person) | (x:Person) RETURN count(*)"),
            &[&[&count.to_string()]],
        );
    }
}

/// Each row before a set union keeps its own matches: two rows that reach the
/// same end both keep it, and a row whose matches are all those of the row
/// before keeps every one.
#[test]
fn rows_before_a_set_union_that_reach_the_same_end_both_keep_it() {
    let db = people();
    assert_rows(
        &db,
        "MATCH (s:Person) MATCH (s)-[:KNOWS]->(b) | (s)-[:LIKES]->(b) RETURN s.name, b.name",
        &[
            &["\"Alix\"", "\"Gus\""],
            &["\"Alix\"", "\"Gus\""],
            &["\"Gus\"", "\"Alix\""],
            &["\"Gus\"", "\"Vincent\""],
            &["\"Vincent\"", "\"Vincent\""],
        ],
    );
    assert_rows(
        &db,
        "UNWIND [1, 1] AS i MATCH (s {name: 'Alix'}) \
         MATCH (s)-[:KNOWS]->(b) | (s)-[:KNOWS]->(b) RETURN i, b.name",
        &[
            &["1", "\"Gus\""],
            &["1", "\"Gus\""],
            &["1", "\"Gus\""],
            &["1", "\"Gus\""],
        ],
    );
}

#[test]
fn a_union_inside_a_union_is_one_set() {
    let db = people();
    for pattern in [
        "((x:Person) | (x:Person)) | (x:Person)",
        "(x:Person) | ((x:Person) | (x:Person))",
    ] {
        assert_rows(&db, &format!("MATCH {pattern} RETURN count(*)"), &[&["3"]]);
    }
    let error = db
        .execute("MATCH ((x:Person) | (x:Person) |+| (x:Person)) RETURN count(*)")
        .expect_err("mixed operators");
    assert!(error.to_string().contains("Cannot mix"), "{error}");
}

#[test]
fn a_lone_node_is_a_path_of_no_edges() {
    let db = people();
    assert_rows(
        &db,
        "MATCH p = (a:Person {name: 'Alix'}) RETURN length(p), size(nodes(p))",
        &[&["0", "1"]],
    );
    assert_rows(
        &db,
        "MATCH p = ((a:Person {name: 'Gus'}) | (a:Person {name: 'Gus'})-[:LIKES]->(b)) \
         RETURN length(p), a.name, b.name",
        &[&["0", "\"Gus\"", "NULL"], &["1", "\"Gus\"", "\"Vincent\""]],
    );
}

#[test]
fn a_write_before_a_union_runs_once() {
    for pattern in [
        "(x:Person) | (x:Person)",
        "(x:Person) |+| (x:Person)",
        "(x:Person) | (x:Person) | (y:City)",
        "((x:Person)-[:KNOWS]->(y)){1,3}",
        "((x:Person)-[:KNOWS]->(m)-[:LIKES]->(y)){1,3}",
        "(x:Person)->{1,3}(y)",
        "(c:City), ((x:Person) | (x:Person))",
        "(c:City), ((x:Person)-[:KNOWS]->(m)-[:LIKES]->(y)){1,2}",
    ] {
        for (write, check, expected) in [
            ("INSERT (:Log)", "MATCH (l:Log) RETURN count(l)", "1"),
            (
                "MATCH (a:Person {name: 'Alix'}) INSERT (:Log) WITH a",
                "MATCH (l:Log) RETURN count(l)",
                "1",
            ),
            (
                "MATCH (a:Person {name: 'Alix'}) SET a.n = a.n + 1 WITH a",
                "MATCH (a:Person {name: 'Alix'}) RETURN a.n",
                "1",
            ),
            (
                "MATCH (a:Person {name: 'Alix'})-[e:LIVES_IN]->() DELETE e WITH a",
                "MATCH ()-[e]->() RETURN count(e)",
                "5",
            ),
        ] {
            let db = people();
            let next = if write.starts_with("INSERT") {
                "NEXT"
            } else {
                ""
            };
            let query = format!("{write} {next} MATCH {pattern} RETURN count(*)");
            let session = db.session();
            session
                .execute(&query)
                .unwrap_or_else(|error| panic!("{query}: {error}"));
            assert_rows(&db, check, &[&[expected]]);
        }
    }
}

/// The ends a repeated pattern finds do not depend on which of them a MATCH
/// before it binds, no repetition included.
#[test]
fn a_repeated_pattern_meets_the_ends_bound_before_it() {
    let db = people();
    for quantifier in ["{0,1}", "{1,2}", "{0,0}"] {
        let path = format!("(s:Person)((x)-[:KNOWS]->(m)-[:KNOWS]->(y)){quantifier}(t:Person)");
        let returned = "RETURN s.name, t.name, size(m)";
        let alone = rows(&db, &format!("MATCH {path} {returned}"));
        assert!(!alone.is_empty(), "{quantifier}");
        for before in [
            "MATCH (s:Person)",
            "MATCH (t:Person)",
            "MATCH (s:Person), (t:Person)",
            "MATCH (t:Person) MATCH (s:Person)",
        ] {
            let query = format!("{before} MATCH {path} {returned}");
            assert_eq!(rows(&db, &query), alone, "{query}");
        }
    }
    // With a path variable, no repetition is the path of the one node.
    assert_rows(
        &db,
        "MATCH p = (s:Person {name: 'Gus'})((x)-[:KNOWS]->(m)-[:LIVES_IN]->(y)){0,1}(t) \
         RETURN length(p), t.name",
        &[&["0", "\"Gus\""], &["2", "\"Amsterdam\""]],
    );
}

#[test]
fn a_name_that_is_a_list_on_one_side_is_one_on_every_side() {
    let db = people();
    for (first, second) in [
        ("(a)-[e:LIKES]->(b)", "(a)-[e:KNOWS]->{2}(b)"),
        ("(a)-[e:KNOWS]->{2}(b)", "(a)-[e:LIKES]->(b)"),
    ] {
        let union = format!("{first} |+| {second}");
        assert_rows(
            &db,
            &format!("MATCH {union} WHERE size(e) = 1 RETURN a.name, e[0].w, b.name"),
            &[&["\"Gus\"", "4", "\"Vincent\""]],
        );
        assert_rows(
            &db,
            &format!("MATCH {union} FILTER a.name = 'Vincent' RETURN size(e), e[0].w, e[1].w"),
            &[&["2", "5", "5"]],
        );
    }
    // A side that does not bind the list gives null, not an empty list.
    assert_rows(
        &db,
        "MATCH (a:City) | (a)-[e:LIKES]->{1,2}(b) RETURN a.name, e IS NULL",
        &[&["\"Amsterdam\"", "true"], &["\"Gus\"", "false"]],
    );
}

/// OPTIONAL gives each row what MATCH gives it, or one row with nulls for the
/// names the pattern binds (ISO/IEC 39075:2024 14.4).
#[test]
fn an_optional_union_gives_what_the_match_gives_or_nulls() {
    let db = people();
    for (union, condition) in [
        ("(a)-[:LIKES]->(x) | (a)-[:LIVES_IN]->(y)", ""),
        // A side that does not use the name of the row.
        ("(a)-[:LIKES]->(x) | (y:City)", ""),
        ("(a)-[:NEVER]->(x) | (a)-[:NEVER]->(y)", ""),
        // A WHERE belongs to the pattern: on a new name, the row's, both.
        ("(a)-[:LIKES]->(x) | (y:City)", "WHERE y IS NULL"),
        (
            "(a)-[:KNOWS]->(x) | (a)-[:LIVES_IN]->(y)",
            "WHERE a.name = 'Gus'",
        ),
        ("(a)-[:KNOWS]->(x) | (y:City)", "WHERE x.name > a.name"),
        // A condition inside a side that reads the row.
        (
            "(x:Person WHERE x.name > a.name) | (a)-[:LIVES_IN]->(y)",
            "",
        ),
        // Another part of the same clause.
        (
            "(a)-[:KNOWS]->(x) | (a)-[:LIVES_IN]->(y), (a)-[:LIKES]->(v)",
            "",
        ),
    ] {
        for union in [union.to_string(), union.replace('|', "|+|")] {
            for before in ["MATCH (a:Person)", "OPTIONAL MATCH (a:Nobody)"] {
                let returned = "RETURN a.name, x.name, y.name";
                let found = rows(
                    &db,
                    &format!("{before} MATCH {union} {condition} {returned}"),
                );
                let mut expected = found.clone();
                for row in rows(&db, &format!("{before} RETURN a.name")) {
                    if !found.iter().any(|match_| match_[0] == row[0]) {
                        expected.push(vec![row[0].clone(), "NULL".into(), "NULL".into()]);
                    }
                }
                expected.sort();
                let query = format!("{before} OPTIONAL MATCH {union} {condition} {returned}");
                assert_eq!(rows(&db, &query), expected, "{query}");
            }
        }
    }
}

#[test]
fn an_optional_union_is_one_clause_of_its_statement() {
    let db = people();
    // First, with and without a match.
    assert_rows(
        &db,
        "OPTIONAL MATCH (x:City) | (y:Nobody) RETURN x.name, y.name",
        &[&["\"Amsterdam\"", "NULL"]],
    );
    assert_rows(
        &db,
        "OPTIONAL MATCH (x:Nobody) | (y:Nobody) RETURN x.name, y.name",
        &[&["NULL", "NULL"]],
    );
    // A FILTER drops rows, where a WHERE only decides what matches.
    assert_rows(
        &db,
        "MATCH (a:Person) OPTIONAL MATCH (a)-[:LIKES]->(x) | (a)-[:LIVES_IN]->(y) \
         FILTER y IS NOT NULL RETURN a.name",
        &[&["\"Alix\""]],
    );
    // Equal rows before it stay apart.
    assert_rows(
        &db,
        "UNWIND [1, 1] AS i OPTIONAL MATCH (x:City) | (x:City) RETURN i, x.name",
        &[&["1", "\"Amsterdam\""], &["1", "\"Amsterdam\""]],
    );
    // A write before it runs once.
    db.execute(
        "MATCH (a:Person {name: 'Alix'}) INSERT (:Log) WITH a \
         OPTIONAL MATCH (a)-[:KNOWS]->(x) | (y:City) RETURN count(*)",
    )
    .unwrap();
    assert_rows(&db, "MATCH (l:Log) RETURN count(l)", &[&["1"]]);
}

/// One name cannot be a node on one side and an edge on the other, as in two
/// parts of one pattern.
#[test]
fn a_name_is_one_kind_on_every_side() {
    let db = people();
    for operator in ["|", "|+|"] {
        for (first, second) in [
            ("(x:Person)", "()-[x:KNOWS]->()"),
            ("()-[x:KNOWS]->()", "(x:Person)"),
            ("((y:City) | (x:Person))", "()-[x:KNOWS]->()"),
            ("(x:Person)", "()-[x:KNOWS]->{1,2}()"),
        ] {
            let query = format!("MATCH {first} {operator} {second} RETURN x");
            let error = db.execute(&query).expect_err(&query);
            assert!(
                error.to_string().contains("cannot also be"),
                "{query}: {error}"
            );
        }
    }
}
