//! An `EXISTS` that binds a variable of the row in only some of its rows: by an
//! `OPTIONAL MATCH` alone, or by one side of a union of patterns (GQL). Such a
//! body holds for every row it gives, not only for the values it finds, so it
//! runs per row and is no join on that variable. The oracle is `COUNT` of the
//! same body, beside the names written out.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main exists_bound_in_part::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_engine::GrafeoDB;

const BOTH: &[&str] = &["gql", "cypher"];
const GQL: &[&str] = &["gql"];
const ALL: &[&str] = &["Alix", "Gus", "Mia", "Vincent"];

/// Alix knows Gus, Gus knows Mia, Vincent knows nobody.
fn database() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:Person {name: 'Alix'})-[:KNOWS]->(:Person {name: 'Gus'})\
         -[:KNOWS]->(:Person {name: 'Mia'}), (:Person {name: 'Vincent'})",
    )
    .unwrap();
    db
}

/// The first column of `query`, sorted, as text.
fn first_column(db: &GrafeoDB, language: &str, query: &str) -> Vec<String> {
    let result = db
        .execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
    let mut found: Vec<String> = result
        .rows()
        .iter()
        .map(|row| match row[0].as_str() {
            Some(text) => text.to_string(),
            None => format!("{:?}", row[0]),
        })
        .collect();
    found.sort();
    found
}

/// Asserts that `EXISTS { body }` keeps exactly the people `kept` as `a`: alone,
/// negated, in an `OR`, in a `RETURN`, before a write, and as `COUNT { body } > 0`.
fn keeps(languages: &[&str], body: &str, kept: &[&str]) {
    let dropped: Vec<&str> = ALL
        .iter()
        .copied()
        .filter(|name| !kept.contains(name))
        .collect();
    for language in languages {
        let people = |rest: &str| {
            let query = format!("MATCH (a:Person) {rest}");
            first_column(&database(), language, &query)
        };
        let test = |test: &str| people(&format!("WHERE {test} RETURN a.name AS name"));
        let context = format!("{language} `{body}`");
        assert_eq!(test(&format!("COUNT {{ {body} }} > 0")), kept, "{context}");
        assert_eq!(
            test(&format!("COUNT {{ {body} }} = 0")),
            dropped,
            "{context}"
        );
        assert_eq!(test(&format!("EXISTS {{ {body} }}")), kept, "{context}");
        assert_eq!(
            test(&format!("NOT EXISTS {{ {body} }}")),
            dropped,
            "{context}"
        );
        assert_eq!(
            test(&format!("(EXISTS {{ {body} }} OR a.name = 'Hans')")),
            kept,
            "{context}"
        );
        assert_eq!(
            people(&format!(
                "WITH a.name AS name, EXISTS {{ {body} }} AS found WHERE found RETURN name"
            )),
            kept,
            "{context}"
        );
        for (write, read, expected) in [
            (
                format!("NOT EXISTS {{ {body} }} DETACH DELETE a"),
                "MATCH (n:Person) RETURN n.name AS name",
                kept,
            ),
            (
                format!("EXISTS {{ {body} }} SET a.seen = 1"),
                "MATCH (n:Person) WHERE n.seen = 1 RETURN n.name AS name",
                kept,
            ),
        ] {
            let db = database();
            let write = format!("MATCH (a:Person) WHERE {write}");
            db.execute_language(&write, language, None)
                .unwrap_or_else(|error| panic!("{language} `{write}`: {error}"));
            assert_eq!(
                first_column(&db, language, read),
                expected,
                "{language} `{write}`"
            );
        }
    }
}

/// Reported by weeksie in #870.
#[test]
fn a_variable_of_the_row_in_the_optional_part_only() {
    let person = "MATCH (b:Person)";
    let knows = "OPTIONAL MATCH (b)-[:KNOWS]->(a)";
    keeps(BOTH, &format!("{person} {knows}"), ALL);
    keeps(
        BOTH,
        &format!("{person} OPTIONAL MATCH (b)-[:KNOWS]->(c) OPTIONAL MATCH (c)-[:KNOWS]->(a)"),
        ALL,
    );
    keeps(
        BOTH,
        &format!("{person} {knows} OPTIONAL MATCH (a)-[:KNOWS]->(c)"),
        ALL,
    );
    keeps(BOTH, &format!("{person} {knows} WHERE a.name = 'Gus'"), ALL);
    // No row to keep.
    keeps(
        BOTH,
        &format!("MATCH (b:Person {{name: 'Hans'}}) {knows}"),
        &[],
    );
}

#[test]
fn a_match_after_the_optional_part_goes_on_from_the_row() {
    keeps(
        BOTH,
        "MATCH (b:Person) OPTIONAL MATCH (b)-[:KNOWS]->(a) MATCH (a)-[:KNOWS]->(c)",
        &["Alix", "Gus"],
    );
}

#[test]
fn a_variable_of_the_row_in_both_parts() {
    keeps(
        BOTH,
        "MATCH (b:Person)-[:KNOWS]->(a) OPTIONAL MATCH (a)-[:KNOWS]->(c)",
        &["Gus", "Mia"],
    );
    keeps(
        BOTH,
        "MATCH (b:Person)-[:KNOWS]->(a) OPTIONAL MATCH (a)-[:KNOWS]->(b)",
        &["Gus", "Mia"],
    );
}

#[test]
fn an_optional_part_with_names_of_its_own() {
    keeps(
        BOTH,
        "MATCH (a)-[:KNOWS]->(b) OPTIONAL MATCH (b)-[:KNOWS]->(c)",
        &["Alix", "Gus"],
    );
    keeps(
        BOTH,
        "MATCH (b:Person)-[:KNOWS]->(c) OPTIONAL MATCH (c)-[:KNOWS]->(d)",
        ALL,
    );
}

#[test]
fn an_edge_of_the_row_in_the_optional_part_only() {
    let body = "MATCH (b:Person {name: 'Vincent'}) OPTIONAL MATCH (b)-[e]->()";
    for language in BOTH {
        let edges = |test: &str| {
            let query = format!("MATCH (a:Person)-[e]->() WHERE {test} RETURN a.name AS name");
            first_column(&database(), language, &query)
        };
        assert_eq!(edges(&format!("EXISTS {{ {body} }}")), ["Alix", "Gus"]);
        assert_eq!(edges(&format!("NOT EXISTS {{ {body} }}")), [""; 0]);
    }
}

#[test]
fn a_null_of_the_row_and_an_exists_inside_another() {
    let body = "MATCH (b:Person) OPTIONAL MATCH (b)-[:KNOWS]->(a)";
    keeps(BOTH, &format!("MATCH (a) WHERE EXISTS {{ {body} }}"), ALL);
    for language in BOTH {
        let query = format!(
            "MATCH (z:Person) OPTIONAL MATCH (z)-[:KNOWS]->(a) WITH z, a \
             WHERE EXISTS {{ {body} }} RETURN z.name AS name"
        );
        assert_eq!(
            first_column(&database(), language, &query),
            ALL,
            "{language}"
        );
    }
}

#[test]
fn a_variable_of_the_row_on_one_side_of_a_union() {
    let first = |side: &str| format!("MATCH ((b:Person)-[:KNOWS]->(a) | {side})");
    keeps(GQL, &first("(b:Person {name: 'Gus'})"), ALL);
    keeps(GQL, &first("(b:Person {name: 'Hans'})"), &["Gus", "Mia"]);
    keeps(
        GQL,
        "MATCH ((b:Person {name: 'Gus'}) | (b:Person)-[:KNOWS]->(a))",
        ALL,
    );
    keeps(
        GQL,
        "MATCH ((b:Person {name: 'Hans'}) |+| (b:Person)-[:KNOWS]->(a))",
        &["Gus", "Mia"],
    );
    // The side without the variable reads the row's value for it, not null.
    let vincent = first("(b:Person {name: 'Vincent'})");
    keeps(GQL, &format!("{vincent} WHERE a.name = 'Alix'"), &["Alix"]);
    keeps(
        GQL,
        &format!("{} OPTIONAL MATCH (b)-[:KNOWS]->(a)", first("(b:Person)")),
        ALL,
    );
}

#[test]
fn a_variable_of_the_row_on_every_side_of_a_union_or_on_none() {
    keeps(
        GQL,
        "MATCH ((b:Person)-[:KNOWS]->(a) | (a)-[:KNOWS]->(b:Person))",
        &["Alix", "Gus", "Mia"],
    );
    let none = "MATCH ((b:Person)-[:KNOWS]->(c) | (b:Person)<-[:KNOWS]-(c))";
    keeps(GQL, none, ALL);
    keeps(
        GQL,
        &format!("{none} WHERE c.name = a.name"),
        &["Alix", "Gus", "Mia"],
    );
}

#[test]
fn a_union_is_counted_for_each_row() {
    let counts = |body: &str| {
        let query = format!(
            "MATCH (a:Person) RETURN a.name || ' ' || CAST(COUNT {{ {body} }} AS STRING) AS n"
        );
        first_column(&database(), "gql", &query)
    };
    assert_eq!(
        counts("MATCH ((b:Person)-[:KNOWS]->(a) | (b:Person {name: 'Gus'}))"),
        ["Alix 1", "Gus 2", "Mia 2", "Vincent 1"]
    );
    assert_eq!(
        counts("MATCH ((b:Person)-[:KNOWS]->(a) | (a)-[:KNOWS]->(b:Person))"),
        ["Alix 1", "Gus 2", "Mia 1", "Vincent 0"]
    );
    // `|` keeps one of two matches of the same path and names, `|+|` both.
    assert_eq!(
        counts("MATCH ((b)-[:KNOWS]->(a) | (b)-[:KNOWS]->())"),
        ["Alix 2", "Gus 2", "Mia 2", "Vincent 2"]
    );
    assert_eq!(
        counts("MATCH ((b)-[:KNOWS]->(a) |+| (b)-[:KNOWS]->())"),
        ["Alix 2", "Gus 3", "Mia 3", "Vincent 2"]
    );
}

#[test]
fn a_repeated_pattern_of_two_edges_beside_the_row() {
    let twice = |start: &str, times: &str, end: &str| {
        format!("MATCH ({start}) ((y)-[:KNOWS]->()-[:KNOWS]->(z)){{{times}}} {end}")
    };
    let alix = "x:Person {name: 'Alix'}";
    keeps(
        GQL,
        &twice("x:Person", "1,1", "(c) WHERE c.name = a.name"),
        &["Mia"],
    );
    keeps(
        GQL,
        &twice(alix, "0,1", "(c) WHERE c.name = a.name"),
        &["Alix", "Mia"],
    );
    // No repetition: the last node is the first one, which must be the row's.
    keeps(GQL, &twice(alix, "0,1", "(a)"), &["Alix", "Mia"]);
    keeps(GQL, &twice("x:Person", "0,1", "(a)"), ALL);
}

/// The column a VALUE returns may have the name of a variable of the row: it is
/// the body's value, not the row's.
#[test]
fn a_value_returned_under_a_name_of_the_row() {
    let found = |body: &str| {
        let query = format!(
            "MATCH (a:Person) LET q = VALUE {{ {body} }} \
             RETURN a.name || ' ' || coalesce(q.name, 'nobody') AS n"
        );
        first_column(&database(), "gql", &query)
    };
    assert_eq!(
        found("MATCH (x:Person {name: 'Mia'}) RETURN x AS a"),
        ["Alix Mia", "Gus Mia", "Mia Mia", "Vincent Mia"]
    );
    assert_eq!(
        found("MATCH (x:Person {name: 'Mia'}) RETURN null AS a"),
        ["Alix nobody", "Gus nobody", "Mia nobody", "Vincent nobody"]
    );
}
