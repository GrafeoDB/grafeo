//! What a GraphQL selection set gives: equal fields are one, `@skip` and `@include`
//! decide with the values of their variables, a type condition leaves out fields and not
//! rows, and root fields with different columns line up by name. The expected columns and
//! rows are written out.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main graphql_selections::
//! ```

#![cfg(feature = "graphql")]

use std::collections::HashMap;

use grafeo_common::types::Value;
use grafeo_common::utils::error::Result;
use grafeo_engine::GrafeoDB;

/// Alix and Mia are employees, Gus is not. Alix knows Gus and Mia and likes Mia, Gus
/// likes the dog Rex.
const DATA: &str = "INSERT (a:Person:Employee {name: 'Alix', age: 30, dept: 'Core'}), \
    (g:Person {name: 'Gus', age: 25, dept: 'Guest'}), \
    (m:Person:Employee {name: 'Mia', age: 41, dept: 'Sales'}), (r:Dog {name: 'Rex', age: 3}), \
    (a)-[:knows]->(g), (a)-[:knows]->(m), (a)-[:likes]->(m), (g)-[:likes]->(r)";

#[cfg(feature = "triple-store")]
const DATA_RDF: &str = "@prefix ex: <http://example.org/> .
ex:alix a ex:Person, ex:Employee ; ex:name \"Alix\" ; ex:age 30 ; ex:dept \"Core\" ;
    ex:knows ex:gus, ex:mia ; ex:likes ex:mia .
ex:gus a ex:Person ; ex:name \"Gus\" ; ex:age 25 ; ex:dept \"Guest\" ; ex:likes ex:rex .
ex:mia a ex:Person, ex:Employee ; ex:name \"Mia\" ; ex:age 41 ; ex:dept \"Sales\" .
ex:rex a ex:Dog ; ex:name \"Rex\" ; ex:age 3 .
";

/// What a query runs over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Over {
    PropertyGraph,
    #[cfg(feature = "triple-store")]
    Rdf,
}
use Over::PropertyGraph;

const BOTH: &[Over] = &[
    PropertyGraph,
    #[cfg(feature = "triple-store")]
    Over::Rdf,
];

fn data(over: Over) -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    match over {
        PropertyGraph => {
            db.execute(DATA).unwrap();
        }
        #[cfg(feature = "triple-store")]
        Over::Rdf => {
            db.load_rdf_text(DATA_RDF, grafeo_engine::RdfFormat::Turtle, None)
                .unwrap();
        }
    }
    db
}

fn text(value: &Value) -> String {
    match value {
        Value::String(text) => text.to_string(),
        Value::Int64(number) => number.to_string(),
        Value::Null => "null".to_string(),
        other => format!("{other:?}"),
    }
}

type Params<'a> = &'a [(&'a str, Value)];

/// The columns of `query`, joined with `|`, and its rows in their order, as well.
fn run(over: Over, db: &GrafeoDB, query: &str, params: Params) -> Result<(String, Vec<String>)> {
    let params: HashMap<String, Value> = params
        .iter()
        .map(|(name, value)| ((*name).to_string(), value.clone()))
        .collect();
    let session = db.session();
    let result = match over {
        PropertyGraph if params.is_empty() => session.execute_graphql(query),
        PropertyGraph => session.execute_graphql_with_params(query, params),
        #[cfg(feature = "triple-store")]
        Over::Rdf if params.is_empty() => session.execute_graphql_rdf(query),
        #[cfg(feature = "triple-store")]
        Over::Rdf => session.execute_graphql_rdf_with_params(query, params),
    }?;
    let rows = result
        .rows()
        .iter()
        .map(|row| row.iter().map(text).collect::<Vec<_>>().join("|"))
        .collect();
    Ok((result.columns.join("|"), rows))
}

/// Asserts the columns and the rows, in any order, of each query. Every case runs; the
/// failures are listed together.
fn assert_gives(over: &[Over], cases: &[(&str, &str, &[&str])]) {
    let mut wrong = Vec::new();
    for &over in over {
        let db = data(over);
        for &(query, columns, rows) in cases {
            let given = run(over, &db, query, &[]).map(|(columns, mut rows)| {
                rows.sort();
                (columns, rows)
            });
            let mut rows: Vec<String> = rows.iter().map(ToString::to_string).collect();
            rows.sort();
            let expected = (columns.to_string(), rows);
            if !matches!(&given, Ok(given) if *given == expected) {
                wrong.push(format!(
                    "{over:?}, `{query}`:\n  gives {given:?}\n  not   {expected:?}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Asserts that each query fails with an error that holds each of the texts.
fn assert_fails(over: &[Over], cases: &[(&str, Params, &[&str])]) {
    let mut wrong = Vec::new();
    for &over in over {
        let db = data(over);
        for &(query, params, texts) in cases {
            match run(over, &db, query, params) {
                Err(error) if texts.iter().all(|text| error.to_string().contains(text)) => {}
                given => wrong.push(format!("{over:?}, `{query}`: {given:?}, not {texts:?}")),
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn equal_fields_are_one() {
    let friends: &[&str] = &["Gus|25", "Mia|41"];
    assert_gives(
        BOTH,
        &[
            // A relationship given twice is followed once, with both selections.
            (
                "{ person { knows { name } knows { age } } }",
                "knows_name|knows_age",
                friends,
            ),
            (
                "{ person { ...F knows { age } } } fragment F on Person { knows { name } }",
                "knows_name|knows_age",
                friends,
            ),
            (
                "{ person { p: knows { name } p: knows { name age } } }",
                "p_name|p_age",
                friends,
            ),
            // With equal arguments, in any order.
            (
                "{ person { knows(name: \"Gus\", age: 25) { name } \
                 knows(age: 25, name: \"Gus\") { age } } }",
                "knows_name|knows_age",
                &["Gus|25"],
            ),
            // Three levels deep.
            (
                "{ person { knows { likes { name } } knows { likes { age } name } } }",
                "knows_likes_name|knows_likes_age|knows_name",
                &["Rex|3|Gus"],
            ),
            // The first keeps its place.
            ("{ dog { name age name } }", "name|age", &["Rex|3"]),
            // Another alias is another field: every pair of friends.
            (
                "{ person { a: knows { name } b: knows { age } } }",
                "a_name|b_age",
                &["Gus|25", "Gus|41", "Mia|25", "Mia|41"],
            ),
            // So are other arguments.
            (
                "{ person { knows(name: \"Gus\") { name } knows(name: \"Mia\") { age } } }",
                "knows_name|knows_age",
                &["Gus|41"],
            ),
            // Root fields are queries of their own.
            ("{ dog { name } dog { name } }", "name", &["Rex", "Rex"]),
        ],
    );
    assert_fails(
        BOTH,
        &[(
            "{ person { x: name x: age } }",
            &[],
            &["duplicate column name 'x'"],
        )],
    );
}

#[test]
fn a_type_condition_leaves_out_fields_and_not_rows() {
    let departments: &[&str] = &["Alix|Core", "Gus|null", "Mia|Sales"];
    let everyone: &[&str] = &["Alix", "Gus", "Mia"];
    assert_gives(
        &[PropertyGraph],
        &[
            // Inline, named, nested, and with a small first letter.
            (
                "{ person { name ... on Employee { dept } } }",
                "name|dept",
                departments,
            ),
            (
                "{ person { name ...E } } fragment E on Employee { dept }",
                "name|dept",
                departments,
            ),
            (
                "{ person { ... on Person { name ... on Employee { dept } } } }",
                "name|dept",
                departments,
            ),
            (
                "{ person { ...P } } fragment P on person { name ...E } \
                 fragment E on employee { dept }",
                "name|dept",
                departments,
            ),
            // Two conditions beside each other, one that no node meets.
            (
                "{ person { name ... on Employee { dept } ... on Manager { age } } }",
                "name|dept|age",
                &["Alix|Core|null", "Gus|null|null", "Mia|Sales|null"],
            ),
            // Conditions inside each other must both hold.
            (
                "{ person { name ... on Employee { ... on Manager { dept } } } }",
                "name|dept",
                &["Alix|null", "Gus|null", "Mia|null"],
            ),
            // One field under two conditions needs one of them, and none where it
            // stands outside as well.
            (
                "{ person { age ... on Dog { name } ... on Employee { name } } }",
                "age|name",
                &["30|Alix", "25|null", "41|Mia"],
            ),
            (
                "{ person { ... on Employee { name } name } }",
                "name",
                everyone,
            ),
            // A row none of whose fields is selected goes.
            (
                "{ person { ... on Employee { name dept } } }",
                "name|dept",
                &["Alix|Core", "Mia|Sales"],
            ),
            (
                "{ person { ... on Employee { dept } ... on Manager { age } } }",
                "dept|age",
                &["Core|null", "Sales|null"],
            ),
            (
                "{ person { ...F } } fragment F on User { name }",
                "name",
                &[],
            ),
            (
                "{ dog { ...F } } fragment F on Person { name }",
                "name",
                &[],
            ),
            // The condition around a relationship is part of its match.
            (
                "{ person { name ... on Employee { knows { name } } } }",
                "name|knows_name",
                &["Alix|Gus", "Alix|Mia"],
            ),
            (
                "{ person { name ... on Employee { likes { name } } } }",
                "name|likes_name",
                &["Alix|Mia"],
            ),
            (
                "{ person { name ... on Manager { knows { name } } } }",
                "name|knows_name",
                &[],
            ),
            // The nodes a relationship leads to.
            (
                "{ person { name likes { ...F } } } fragment F on Person { name }",
                "name|likes_name",
                &["Alix|Mia"],
            ),
            (
                "{ person { name likes { name ... on Person { dept } } } }",
                "name|likes_name|likes_dept",
                &["Alix|Mia|Sales", "Gus|Rex|null"],
            ),
            // A condition that the root's label meets is none.
            (
                "{ person { knows { name } ...F } } fragment F on Person { knows { age } }",
                "knows_name|knows_age",
                &["Gus|25", "Mia|41"],
            ),
            // Aggregates of the nodes that meet it.
            (
                "{ person { _count ... on Employee { sum_age } } }",
                "_count|sum_age",
                &["3|71"],
            ),
            (
                "{ person { sum_age ... on Employee { _count } } }",
                "sum_age|_count",
                &["96|2"],
            ),
            (
                "{ personAggregate { ... on Employee { count max_age } } }",
                "count|max_age",
                &["2|41"],
            ),
        ],
    );
    let unsupported = |query| (query, &[][..], &["GRAFEO-Q004", "'knows'"][..]);
    assert_fails(
        &[PropertyGraph],
        &[
            unsupported("{ person { knows { name } ... on Employee { knows { age } } } }"),
            unsupported(
                "{ person { ... on Manager { knows { name } } ... on Employee { knows { age } } } }",
            ),
        ],
    );
}

/// Over RDF every field and every type condition has to match for a row to exist.
#[cfg(feature = "triple-store")]
#[test]
fn a_type_condition_over_rdf_has_to_match_as_any_field_does() {
    assert_gives(
        &[Over::Rdf],
        &[
            (
                "{ person { name ... on Employee { dept } } }",
                "name|dept",
                &["Alix|Core", "Mia|Sales"],
            ),
            (
                "{ person { name ...E } } fragment E on Employee { name dept }",
                "name|dept",
                &["Alix|Core", "Mia|Sales"],
            ),
            (
                "{ person { knows { name } ... on Employee { knows { age } } } }",
                "knows_name|knows_age",
                &["Gus|25", "Mia|41"],
            ),
        ],
    );
}

/// A root field without selections is one column, the node itself, whatever its arguments.
#[cfg(feature = "triple-store")]
#[test]
fn a_root_field_over_rdf_without_selections_is_one_column() {
    let gus: &[&str] = &["http://example.org/gus"];
    assert_gives(
        &[Over::Rdf],
        &[
            ("{ a: person(name: \"Gus\") }", "a", gus),
            ("{ a: person(name: \"Gus\", age: 25) }", "a", gus),
        ],
    );
    let (columns, rows) = run(
        Over::Rdf,
        &data(Over::Rdf),
        "{ person(name: \"Gus\") }",
        &[],
    )
    .unwrap();
    assert_eq!(
        (columns.split('|').count(), rows),
        (1, vec![gus[0].to_string()])
    );
}

/// `{ Person { ...F } }` with a fragment on Person costs what `{ Person { name } }` does.
#[test]
fn a_condition_on_the_scanned_label_adds_nothing_to_the_plan() {
    let db = data(PropertyGraph);
    let plan = |query: &str| run(PropertyGraph, &db, query, &[]).unwrap();
    assert_eq!(
        plan("EXPLAIN { Person { ...F } } fragment F on Person { name age }"),
        plan("EXPLAIN { Person { name age } }")
    );
}

#[test]
fn root_fields_with_different_columns_line_up_by_name() {
    assert_gives(
        BOTH,
        &[
            (
                "{ person { name } person { age } }",
                "name|age",
                &[
                    "Alix|null",
                    "Gus|null",
                    "Mia|null",
                    "null|30",
                    "null|25",
                    "null|41",
                ],
            ),
            (
                "{ person { name } ...Q } fragment Q on Query { dog { age name } }",
                "name|age",
                &["Alix|null", "Gus|null", "Mia|null", "Rex|3"],
            ),
            (
                "{ person { name age } dog { name } }",
                "name|age",
                &["Alix|30", "Gus|25", "Mia|41", "Rex|null"],
            ),
            // Equal columns, as before.
            (
                "{ person { name } dog { name } }",
                "name",
                &["Alix", "Gus", "Mia", "Rex"],
            ),
        ],
    );
    assert_gives(
        &[PropertyGraph],
        &[
            (
                "{ personCount dogCount }",
                "personCount|dogCount",
                &["3|null", "null|1"],
            ),
            (
                "{ dog { name } personAggregate { max_age } }",
                "name|max_age",
                &["Rex|null", "null|41"],
            ),
        ],
    );
    for &over in BOTH {
        let db = data(over);
        // The rows of the first come first, in their order.
        let ordered = match over {
            PropertyGraph => "{ person(orderBy: {name: DESC}, first: 2) { name } dog { age } }",
            #[cfg(feature = "triple-store")]
            Over::Rdf => "{ dog { name } person(name: \"Gus\") { age } }",
        };
        let expected: &[&str] = match over {
            PropertyGraph => &["Mia|null", "Gus|null", "null|3"],
            #[cfg(feature = "triple-store")]
            Over::Rdf => &["Rex|null", "null|25"],
        };
        let (columns, rows) = run(over, &db, ordered, &[]).unwrap();
        assert_eq!(
            (columns.as_str(), rows.as_slice()),
            ("name|age", expected.map_to_strings().as_slice())
        );

        // Whole nodes: a column per alias, one column without.
        let (columns, rows) = run(over, &db, "{ a: person b: dog }", &[]).unwrap();
        assert_eq!(columns, "a|b", "{over:?}");
        assert_eq!(rows.len(), 4, "{over:?}: {rows:?}");
        assert_eq!(rows.iter().filter(|row| row.ends_with("|null")).count(), 3);
        assert_eq!(
            rows.iter().filter(|row| row.starts_with("null|")).count(),
            1
        );
        let (columns, rows) = run(over, &db, "{ person dog }", &[]).unwrap();
        assert!(!columns.contains('|'), "{over:?}: {columns}");
        assert_eq!(rows.len(), 4, "{over:?}: {rows:?}");
        assert!(!rows.contains(&"null".to_string()), "{over:?}: {rows:?}");
    }
}

trait MapToStrings {
    fn map_to_strings(&self) -> Vec<String>;
}
impl MapToStrings for [&str] {
    fn map_to_strings(&self) -> Vec<String> {
        self.iter().map(ToString::to_string).collect()
    }
}

/// `@skip` and `@include` with a literal, a parameter and a default, on every kind of
/// selection.
#[test]
fn a_directive_decides_with_its_value_wherever_it_stands() {
    // The query, and what it gives with the selection and without.
    let places: [(&str, (&str, &[&str]), (&str, &[&str])); 6] = [
        (
            "dog { name age @D }",
            ("name|age", &["Rex|3"]),
            ("name", &["Rex"]),
        ),
        (
            "person { name likes @D { age } }",
            ("name|likes_age", &["Alix|41", "Gus|3"]),
            ("name", &["Alix", "Gus", "Mia"]),
        ),
        (
            "dog { name likes: age ...F @D } } fragment F on Dog { age ",
            ("name|likes|age", &["Rex|3|3"]),
            ("name|likes", &["Rex|3"]),
        ),
        (
            "dog { name ... @D { age } }",
            ("name|age", &["Rex|3"]),
            ("name", &["Rex"]),
        ),
        (
            "dog { name } person(name: \"Gus\") @D { name }",
            ("name", &["Gus", "Rex"]),
            ("name", &["Rex"]),
        ),
        (
            "dog { name } ...Q @D } fragment Q on Query { person(name: \"Mia\") { name }",
            ("name", &["Mia", "Rex"]),
            ("name", &["Rex"]),
        ),
    ];
    let mut wrong = Vec::new();
    for &over in BOTH {
        let db = data(over);
        for (selections, with, without) in places {
            for (directive, value, selected) in [
                ("skip", true, false),
                ("skip", false, true),
                ("include", true, true),
                ("include", false, false),
            ] {
                let literal = selections.replace("@D", &format!("@{directive}(if: {value})"));
                let variable = selections.replace("@D", &format!("@{directive}(if: $v)"));
                let given = [("v", Value::Bool(value))];
                let queries: [(String, Params); 5] = [
                    (format!("{{ {literal} }}"), &[]),
                    (format!("query($v: Boolean!) {{ {variable} }}"), &given),
                    (
                        format!("query($v: Boolean = {value}) {{ {variable} }}"),
                        &[],
                    ),
                    // A value given wins over the default, and is not needed for one of them.
                    (
                        format!("query($v: Boolean = {}) {{ {variable} }}", !value),
                        &given,
                    ),
                    (
                        format!("query($v: Boolean = {value}, $w: Int = 3) {{ {variable} }}"),
                        &[("w", Value::Int64(19))],
                    ),
                ];
                let (columns, rows) = if selected { with } else { without };
                let expected = (columns.to_string(), rows.map_to_strings());
                for (query, params) in queries {
                    let given = run(over, &db, &query, params).map(|(columns, mut rows)| {
                        rows.sort();
                        (columns, rows)
                    });
                    if !matches!(&given, Ok(given) if *given == expected) {
                        wrong.push(format!("{over:?}, `{query}`, {params:?}: {given:?}"));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// One session, one text, another value.
#[test]
fn a_directive_reads_the_value_of_each_call() {
    let query = "query($v: Boolean!) { dog { name age @include(if: $v) } }";
    for &over in BOTH {
        let db = data(over);
        for value in [true, false, true] {
            let (columns, _) = run(over, &db, query, &[("v", Value::Bool(value))]).unwrap();
            assert_eq!(columns, if value { "name|age" } else { "name" }, "{over:?}");
        }
    }
}

#[test]
fn a_directive_without_a_boolean_is_an_error() {
    let skip = "query($v: Boolean) { dog { name age @skip(if: $v) } }";
    assert_fails(
        BOTH,
        &[
            (skip, &[], &["@skip", "$v"]),
            (skip, &[("w", Value::Bool(true))], &["@skip", "$v"]),
            (skip, &[("v", Value::Null)], &["@skip", "$v"]),
            (skip, &[("v", Value::Int64(1))], &["@skip", "$v"]),
            (skip, &[("v", Value::from("true"))], &["@skip", "$v"]),
            ("{ dog { name age @include } }", &[], &["@include", "'if'"]),
            ("{ dog { name age @include(if: 1) } }", &[], &["@include"]),
            ("{ dog { name @skip(if: null) } }", &[], &["@skip"]),
        ],
    );
    // A directive of another name says nothing, as before.
    assert_gives(BOTH, &[("{ dog { name @lower } }", "name", &["Rex"])]);
}

/// A selection that directives empty gives no column, and never the node or its id. The
/// match still counts for the rows.
#[test]
fn a_selection_left_empty_gives_no_column() {
    assert_gives(
        BOTH,
        &[
            (
                "{ person { name knows { name @skip(if: true) } } }",
                "name",
                &["Alix", "Alix"],
            ),
            (
                "{ person { name knows { likes { name @skip(if: true) } } } }",
                "name",
                &["Alix"],
            ),
            ("{ person { name @skip(if: true) } }", "", &[]),
            ("{ person { knows { name @skip(if: true) } } }", "", &[]),
            (
                "{ person { ...F @skip(if: true) } } fragment F on Person { name }",
                "",
                &[],
            ),
            (
                "{ person { name @skip(if: true) } dog { name } }",
                "name",
                &["Rex"],
            ),
            ("{ person @skip(if: true) { name } }", "", &[]),
        ],
    );
}

/// The names of the people, in order.
fn names(db: &GrafeoDB) -> Vec<String> {
    let result = db.execute("MATCH (p:Person) RETURN p.name AS name ORDER BY name");
    result
        .unwrap()
        .rows()
        .iter()
        .map(|row| text(&row[0]))
        .collect()
}

#[test]
fn a_mutation_obeys_its_directives_and_type_conditions() {
    let skipped = "mutation($v: Boolean!) { deletePerson(name: \"Gus\") @skip(if: $v) }";
    let db = data(PropertyGraph);
    let given = run(PropertyGraph, &db, skipped, &[("v", Value::Bool(true))]).unwrap();
    assert_eq!(given, (String::new(), Vec::new()));
    assert_eq!(names(&db), ["Alix", "Gus", "Mia"]);
    // Without a value nothing is written either, also when it is on a field of the node.
    run(PropertyGraph, &db, skipped, &[]).expect_err("no value for $v");
    let field = "mutation($v: Boolean) { deletePerson(name: \"Gus\") { name @skip(if: $v) } }";
    run(PropertyGraph, &db, field, &[]).expect_err("no value for $v");
    assert_eq!(names(&db), ["Alix", "Gus", "Mia"]);
    run(PropertyGraph, &db, skipped, &[("v", Value::Bool(false))]).unwrap();
    assert_eq!(names(&db), ["Alix", "Mia"]);

    // One whose selection is left empty writes, and returns nothing.
    let emptied = "mutation { createPerson(name: \"Jules\") { name @skip(if: true) } }";
    let given = run(PropertyGraph, &db, emptied, &[]).unwrap();
    assert_eq!(given, (String::new(), Vec::new()));
    assert_eq!(names(&db), ["Alix", "Jules", "Mia"]);

    // What it returns is a selection like any other.
    let typed = "mutation { createPerson(name: \"Vincent\", dept: \"Core\") \
                 { name ... on Employee { dept } } }";
    let given = run(PropertyGraph, &db, typed, &[]).unwrap();
    assert_eq!(
        given,
        ("name|dept".to_string(), vec!["Vincent|null".to_string()])
    );

    // A default of a variable counts in a mutation as in a query.
    let default = "mutation($n: String = \"Butch\") { createPerson(name: $n) { name } }";
    let given = run(PropertyGraph, &db, default, &[]).unwrap();
    assert_eq!(given, ("name".to_string(), vec!["Butch".to_string()]));
}

/// The second field was dropped without a word.
#[test]
fn a_mutation_with_two_fields_is_refused_before_it_writes() {
    let db = data(PropertyGraph);
    let before = names(&db);
    for query in [
        "mutation { createPerson(name: \"Jules\") { name } createDog(name: \"Fido\") { name } }",
        "mutation { deletePerson(name: \"Gus\") ...M } \
         fragment M on Mutation { deletePerson(name: \"Mia\") }",
    ] {
        let error = run(PropertyGraph, &db, query, &[])
            .expect_err(query)
            .to_string();
        assert!(error.contains("GRAFEO-Q004"), "`{query}`: {error}");
        assert_eq!(names(&db), before, "`{query}`");
    }
    // One that a directive leaves out does not count.
    let one = "mutation { createPerson(name: \"Jules\") @skip(if: true) \
               createPerson(name: \"Butch\") { name } }";
    let given = run(PropertyGraph, &db, one, &[]).unwrap();
    assert_eq!(given.1, ["Butch"]);
    assert_eq!(names(&db), ["Alix", "Butch", "Gus", "Mia"]);
}

/// At the root the types are `Query` and `Mutation`.
#[test]
fn a_fragment_at_the_root_is_on_the_type_of_the_operation() {
    assert_fails(
        BOTH,
        &[
            (
                "{ ...F } fragment F on Person { dog { name } }",
                &[],
                &["'Person'", "'Query'"],
            ),
            (
                "{ ... on Mutation { dog { name } } }",
                &[],
                &["'Mutation'", "'Query'"],
            ),
        ],
    );
}

/// A directive other than `@skip` and `@include` decides nothing.
#[test]
fn an_unknown_directive_is_ignored() {
    assert_gives(
        BOTH,
        &[
            ("{ dog { name @lower age } }", "name|age", &["Rex|3"]),
            (
                "{ dog @cached(ttl: 5) { name @lower @skip(if: true) age } }",
                "age",
                &["3"],
            ),
        ],
    );
}

/// Client tools send one fragment more than once.
#[test]
fn two_equal_fragments_of_one_name_are_one() {
    let query = "{ dog { ...F } } fragment F on Dog { name age } fragment F on Dog { name age }";
    assert_gives(BOTH, &[(query, "name|age", &["Rex|3"])]);
}

#[test]
fn two_different_fragments_of_one_name_are_an_error() {
    let query = "{ dog { ...F } } fragment F on Dog { name } fragment F on Dog { age }";
    assert_fails(BOTH, &[(query, &[], &["fragment 'F' is defined twice"])]);
}
