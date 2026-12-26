//! A GraphQL fragment stands for the selections it holds: a query with fragments gives
//! the columns and rows of the query with their selections written out in place, over a
//! property graph and over RDF. A fragment that includes itself and a spread of a
//! fragment the query does not define are errors that name the fragment.
//!
//! The queries that used to end the process run in a child process: a stack overflow
//! there ends the child, which the parent sees, instead of ending the test run.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main graphql_fragments::
//! ```

#![cfg(feature = "graphql")]

use grafeo_common::testing::child_process;
use grafeo_common::types::Value;
use grafeo_common::utils::error::Result;
use grafeo_engine::query::limits::MAX_PLAN_DEPTH;
use grafeo_engine::{Config, GrafeoDB};

/// Alix knows Gus and likes Mia, Gus knows Mia and likes Alix, Mia knows and likes
/// Alix. Alix is an employee as well.
const PEOPLE: &str = "INSERT (a:Person:Employee {name: 'Alix', age: 30}), \
    (g:Person {name: 'Gus', age: 25}), (m:Person {name: 'Mia', age: 41}), \
    (a)-[:knows]->(g), (g)-[:knows]->(m), (m)-[:knows]->(a), \
    (a)-[:likes]->(m), (g)-[:likes]->(a), (m)-[:likes]->(a)";

/// The same people as triples.
#[cfg(feature = "triple-store")]
const PEOPLE_RDF: &str = "@prefix ex: <http://example.org/> .
ex:alix a ex:Person, ex:Employee ; ex:name \"Alix\" ; ex:age 30 ; ex:knows ex:gus ; ex:likes ex:mia .
ex:gus a ex:Person ; ex:name \"Gus\" ; ex:age 25 ; ex:knows ex:mia ; ex:likes ex:alix .
ex:mia a ex:Person ; ex:name \"Mia\" ; ex:age 41 ; ex:knows ex:alix ; ex:likes ex:alix .
";

/// What a query runs over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Over {
    PropertyGraph,
    #[cfg(feature = "triple-store")]
    Rdf,
}

const BOTH: &[Over] = &[
    Over::PropertyGraph,
    #[cfg(feature = "triple-store")]
    Over::Rdf,
];

/// The people, in a database that takes statements of up to `max_query_length` bytes.
fn people(over: Over, max_query_length: usize) -> GrafeoDB {
    let config = Config::in_memory().with_max_query_length(max_query_length);
    let db = GrafeoDB::with_config(config).unwrap();
    match over {
        Over::PropertyGraph => {
            db.execute(PEOPLE).unwrap();
        }
        #[cfg(feature = "triple-store")]
        Over::Rdf => {
            db.load_rdf_text(PEOPLE_RDF, grafeo_engine::RdfFormat::Turtle, None)
                .unwrap();
        }
    }
    db
}

/// The columns of `query` over the people, and its rows, sorted.
fn answer_of(over: Over, db: &GrafeoDB, query: &str) -> Result<(Vec<String>, Vec<Vec<Value>>)> {
    let result = match over {
        Over::PropertyGraph => db.execute_graphql(query),
        #[cfg(feature = "triple-store")]
        Over::Rdf => db.session().execute_graphql_rdf(query),
    }?;
    let mut rows = result.rows().to_vec();
    rows.sort_by_key(|row| format!("{row:?}"));
    Ok((result.columns.clone(), rows))
}

fn answer(over: Over, query: &str) -> Result<(Vec<String>, Vec<Vec<Value>>)> {
    answer_of(over, &people(over, 1 << 20), query)
}

/// Asserts that each query with fragments gives what its written-out form gives, and
/// that this is `rows` rows, so two empty results do not agree by accident. Every case
/// runs; the failures are listed together.
fn assert_as_written_out(over: &[Over], cases: &[(&str, &str, usize)]) {
    let mut wrong = Vec::new();
    for &over in over {
        for &(fragments, written_out, rows) in cases {
            let expected = answer(over, written_out)
                .unwrap_or_else(|error| panic!("{over:?}, `{written_out}`: {error}"));
            assert_eq!(expected.1.len(), rows, "{over:?}, `{written_out}`");
            match answer(over, fragments) {
                Ok(given) if given == expected => {}
                given => wrong.push(format!(
                    "{over:?}, `{fragments}`:\n  gives    {given:?}\n  not      {expected:?}"
                )),
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_fragment_gives_what_its_selections_give_in_place() {
    assert_as_written_out(
        BOTH,
        &[
            // A relationship in a fragment, with an alias, and two levels of them.
            (
                "{ Person { ...F } } fragment F on Person { name knows { name } }",
                "{ Person { name knows { name } } }",
                3,
            ),
            (
                "{ Person { ...F } } fragment F on Person { pal: knows { n: name likes { name } } }",
                "{ Person { pal: knows { n: name likes { name } } } }",
                3,
            ),
            // An argument on it.
            (
                "{ Person { ...F } } fragment F on Person { name knows(name: \"Mia\") { name } }",
                "{ Person { name knows(name: \"Mia\") { name } } }",
                1,
            ),
            // A spread in a fragment, three deep, between other fields.
            (
                "{ Person { ...F } } fragment F on Person { name ...G age } \
                 fragment G on Person { ...H } fragment H on Person { likes { name } }",
                "{ Person { name likes { name } age } }",
                3,
            ),
            // A spread below a relationship of a fragment.
            (
                "{ Person { ...F } } fragment F on Person { knows { ...G } } \
                 fragment G on Person { name likes { name } }",
                "{ Person { knows { name likes { name } } } }",
                3,
            ),
            // Two relationships from two fragments.
            (
                "{ Person { ...F ...G } } fragment F on Person { knows { name } } \
                 fragment G on Person { likes { name } }",
                "{ Person { knows { name } likes { name } } }",
                3,
            ),
            // A relationship, a spread and an inline fragment inside an inline fragment.
            (
                "{ Person { ... { name knows { name } } } }",
                "{ Person { name knows { name } } }",
                3,
            ),
            (
                "{ Person { ... on Person { ...F } } } fragment F on Person { name knows { name } }",
                "{ Person { name knows { name } } }",
                3,
            ),
            (
                "{ Person { ... { ... { age likes { name } } } } }",
                "{ Person { age likes { name } } }",
                3,
            ),
            // The type condition of an inline fragment below a relationship of a fragment.
            (
                "{ Person { ...F } } fragment F on Person { name knows { ... on Employee { name } } }",
                "{ Person { name knows { ... on Employee { name } } } }",
                1,
            ),
            // Fragments of the root's selections.
            (
                "{ ...Q } fragment Q on Query { Person { name } }",
                "{ Person { name } }",
                3,
            ),
            ("{ ... { Person { name } } }", "{ Person { name } }", 3),
            (
                "{ ... on Query { Person { name } } }",
                "{ Person { name } }",
                3,
            ),
            (
                "{ Employee { name } ...Q } fragment Q on Query { Person { ...F } } \
                 fragment F on Person { name }",
                "{ Employee { name } Person { name } }",
                4,
            ),
            // Directives on the spread and inside the fragment.
            (
                "{ Person { name ...F @skip(if: true) } } fragment F on Person { knows { name } }",
                "{ Person { name } }",
                3,
            ),
            (
                "{ Person { ...F } } \
                 fragment F on Person { name knows @include(if: false) { name } age }",
                "{ Person { name age } }",
                3,
            ),
            // A fragment spread twice in one selection set counts once, also through
            // another fragment, and again in another selection set.
            (
                "{ Person { ...F ...F } } fragment F on Person { knows { name } }",
                "{ Person { knows { name } } }",
                3,
            ),
            (
                "{ Person { ...F ...G } } fragment F on Person { knows { name } } \
                 fragment G on Person { ...F name }",
                "{ Person { knows { name } name } }",
                3,
            ),
            (
                "{ Person { ...F knows { ...F } } } fragment F on Person { name }",
                "{ Person { name knows { name } } }",
                3,
            ),
            // A spread that is skipped does not count as the first of the two.
            (
                "{ Person { ...F @skip(if: true) ...F } } fragment F on Person { knows { name } }",
                "{ Person { knows { name } } }",
                3,
            ),
            // The same field in the selection set and in its fragments counts once.
            (
                "{ Person { name ...F } } fragment F on Person { name age }",
                "{ Person { name age } }",
                3,
            ),
            (
                "{ Person { ...F } } fragment F on Person { name ...G } \
                 fragment G on Person { name age }",
                "{ Person { name age } }",
                3,
            ),
        ],
    );
    // A type condition in a fragment leaves out the field on a property graph, and the
    // row over RDF.
    for &over in BOTH {
        let rows = if over == Over::PropertyGraph { 3 } else { 1 };
        assert_as_written_out(
            &[over],
            &[(
                "{ Person { ...F } } fragment F on Person { name ... on Employee { age } }",
                "{ Person { name ... on Employee { age } } }",
                rows,
            )],
        );
    }
}

/// The aggregates of a property graph work through a fragment as they do in place.
#[test]
fn a_fragment_of_aggregates_aggregates() {
    assert_as_written_out(
        &[Over::PropertyGraph],
        &[
            (
                "{ Person { ...F } } fragment F on Person { _count sum_age }",
                "{ Person { _count sum_age } }",
                1,
            ),
            (
                "{ Person { _count ...F } } fragment F on Person { max_age }",
                "{ Person { _count max_age } }",
                1,
            ),
            ("{ Person { ... { _count } } }", "{ Person { _count } }", 1),
            (
                "{ PersonAggregate { ...F } } fragment F on Person { sum_age avg_age }",
                "{ PersonAggregate { sum_age avg_age } }",
                1,
            ),
            // One plain field among them, and none is an aggregate, as in place.
            (
                "{ Person { name ...F } } fragment F on Person { _count }",
                "{ Person { name _count } }",
                3,
            ),
        ],
    );
    // The type condition selects the nodes that are aggregated.
    for query in [
        "{ Person { ... on Employee { _count sum_age } } }",
        "{ PersonAggregate { ... on Employee { count sum_age } } }",
    ] {
        let (_, rows) = answer(Over::PropertyGraph, query).unwrap();
        assert_eq!(rows, [[Value::Int64(1), Value::Int64(30)]], "`{query}`");
    }
}

/// Two different fields under one name stay an error; two equal ones, written out, are
/// one field.
#[test]
fn equal_fields_count_once_and_different_ones_do_not_share_a_name() {
    assert_as_written_out(
        BOTH,
        &[
            ("{ Person { name name } }", "{ Person { name } }", 3),
            (
                "{ Person { n: name age n: name } }",
                "{ Person { n: name age } }",
                3,
            ),
        ],
    );
    for &over in BOTH {
        for query in [
            "{ Person { n: name n: age } }",
            "{ Person { n: name ...F } } fragment F on Person { n: age }",
        ] {
            let error = answer(over, query).expect_err(query).to_string();
            assert!(error.contains("'n'"), "{over:?}, `{query}`: {error}");
        }
    }
}

/// `@skip` and `@include` decide about a root field as about any other.
#[test]
fn directives_apply_to_root_fields() {
    assert_as_written_out(
        BOTH,
        &[
            (
                "{ Person { name } Employee @skip(if: true) { name } }",
                "{ Person { name } }",
                3,
            ),
            (
                "{ Person @include(if: false) { name } Employee { name } }",
                "{ Employee { name } }",
                1,
            ),
        ],
    );
    // A query without any field left gives an empty result.
    for &over in BOTH {
        for query in [
            "{ Person @skip(if: true) { name } }",
            "{ ...Q @include(if: false) } fragment Q on Query { Person { name } }",
        ] {
            let given = answer(over, query).unwrap_or_else(|error| panic!("`{query}`: {error}"));
            assert_eq!(given, (Vec::new(), Vec::new()), "{over:?}, `{query}`");
        }
    }
}

#[test]
fn a_mutation_reads_its_fragments_too() {
    let db = people(Over::PropertyGraph, 1 << 20);
    let query = "mutation { ...M } fragment M on Mutation { createPerson(name: \"Vincent\") { ...F } } \
                 fragment F on Person { name }";
    let (columns, rows) = answer_of(Over::PropertyGraph, &db, query).unwrap();
    assert_eq!(columns, ["name"]);
    assert_eq!(rows, [[Value::from("Vincent")]]);
    let count = |db: &GrafeoDB| {
        db.execute("MATCH (p:Person) RETURN count(p)")
            .unwrap()
            .rows()[0][0]
            .clone()
    };
    assert_eq!(count(&db), Value::Int64(4));
    // One that names an unknown fragment writes nothing.
    let unknown = "mutation { createPerson(name: \"Jules\") { ...Missing } }";
    answer_of(Over::PropertyGraph, &db, unknown).expect_err(unknown);
    assert_eq!(count(&db), Value::Int64(4));
}

/// A mutation that `@skip` or `@include` leaves out wrote all the same.
#[test]
fn a_mutation_that_is_left_out_writes_nothing() {
    let people_of = |db: &GrafeoDB| {
        db.execute("MATCH (p:Person) RETURN p.name AS name, p.age AS age ORDER BY name")
            .unwrap()
            .rows()
            .to_vec()
    };
    let before = people_of(&people(Over::PropertyGraph, 1 << 20));
    for mutation in [
        "createPerson(name: \"Jules\")",
        "updatePerson(name: \"Gus\", age: 88)",
        "deletePerson(name: \"Gus\")",
    ] {
        for (directive, runs) in [
            ("@skip(if: true)", false),
            ("@include(if: false)", false),
            ("@skip(if: false)", true),
            ("@include(if: true)", true),
            ("@include(if: true) @skip(if: true)", false),
        ] {
            for query in [
                format!("mutation {{ {mutation} {directive} }}"),
                format!("mutation {{ ...M {directive} }} fragment M on Mutation {{ {mutation} }}"),
                format!("mutation {{ ... {directive} {{ {mutation} }} }}"),
            ] {
                let db = people(Over::PropertyGraph, 1 << 20);
                let (columns, rows) = answer_of(Over::PropertyGraph, &db, &query)
                    .unwrap_or_else(|error| panic!("`{query}`: {error}"));
                assert_eq!(people_of(&db) != before, runs, "`{query}`");
                if !runs {
                    assert!(columns.is_empty() && rows.is_empty(), "`{query}`: {rows:?}");
                }
            }
        }
    }
    // The one that is not left out runs.
    let db = people(Over::PropertyGraph, 1 << 20);
    let second = "mutation { createPerson(name: \"Jules\") @skip(if: true) { name } \
                  createPerson(name: \"Vincent\") { name } }";
    let (_, rows) = answer_of(Over::PropertyGraph, &db, second).unwrap();
    assert_eq!(rows, [[Value::from("Vincent")]]);
    assert_eq!(people_of(&db).len(), 4);
}

/// A spread of a fragment the document does not define gave fewer columns than asked
/// for, without a word.
#[test]
fn a_spread_of_an_unknown_fragment_is_an_error_that_names_it() {
    for &over in BOTH {
        for query in [
            "{ Person { name ...Missing } }",
            "{ Person { name knows { ...Missing } } }",
            "{ Person { name ... { ...Missing } } }",
            "{ Person { ...F } } fragment F on Person { name ...Missing }",
            "{ Person { name } ...Missing }",
            "{ Person { name ...Missing @skip(if: true) } }",
        ] {
            let error = answer(over, query).expect_err(query).to_string();
            assert!(error.contains("'Missing'"), "{over:?}, `{query}`: {error}");
        }
    }
    // One the query never reaches is not looked at.
    let unused = "{ Person { name } } fragment F on Person { ...Missing }";
    for &over in BOTH {
        assert_eq!(answer(over, unused).unwrap().1.len(), 3, "{over:?}");
    }
}

const CHILD_VAR: &str = "GRAFEO_GRAPHQL_FRAGMENTS_CHILD";
/// What the child prints before an error and before the number of rows.
const REFUSED: &str = "refused: ";
const ACCEPTED: &str = "accepted: ";

/// `size` fragments, each with `selections` of the next one's name, the last with a name.
fn chain(size: usize, selections: impl Fn(&str) -> String) -> String {
    let fragments = (0..size).map(|i| {
        let inner = if i + 1 < size {
            selections(&format!("...F{}", i + 1))
        } else {
            "name".to_string()
        };
        format!("fragment F{i} on Person {{ {inner} }}")
    });
    let fragments: Vec<_> = fragments.collect();
    format!("{{ Person {{ ...F0 }} }} {}", fragments.join(" "))
}

/// `levels` fragments that each spread the next one under two types: the field of the last
/// one stands under twice as many lists of conditions at every level.
fn conditions(levels: usize) -> String {
    chain(levels, |next| {
        let level = next.trim_start_matches("...F");
        format!("... on A{level} {{ {next} }} ... on B{level} {{ {next} }}")
    })
}

/// The query of a case the child runs.
fn case(name: &str) -> String {
    let person = "on Person";
    match name.split_once(':') {
        Some(("chain", size)) => chain(size.parse().unwrap(), str::to_string),
        // A copy of the next fragment under each of two relationships: twice as many
        // relationships at every level.
        Some(("two relationships", size)) => chain(size.parse().unwrap(), |next| {
            format!("knows {{ {next} }} likes {{ {next} }}")
        }),
        Some(("spread twice", size)) => {
            chain(size.parse().unwrap(), |next| format!("{next} {next}"))
        }
        Some(("spread twice in turn", size)) => chain(size.parse().unwrap(), |next| {
            format!("{next} age ... {{ {next} }}")
        }),
        Some(("conditions", levels)) => conditions(levels.parse().unwrap()),
        // No fragment: many fields under 50 types, each in the one before it.
        Some(("fields under 50 types", fields)) => {
            let fields: Vec<_> = (0..fields.parse().unwrap())
                .map(|i: usize| format!("f{i}"))
                .collect();
            let types: Vec<_> = (0..50).map(|i| format!("... on A{i} {{ ")).collect();
            let types = types.concat();
            format!(
                "{{ Person {{ name {types}{} {}}} }}",
                fields.join(" "),
                "} ".repeat(50)
            )
        }
        // In each root field, a field at every level of 120 types, each in the one before it.
        Some(("a field at each of 120 types", roots)) => {
            let roots: Vec<_> = (0..roots.parse().unwrap())
                .map(|i: usize| format!("p{i}: Person {{ name ...F0 }} "))
                .collect();
            let fragments: Vec<_> = (0..119)
                .map(|i| format!("fragment F{i} on A{i} {{ f{i} ...F{} }} ", i + 1))
                .collect();
            let (roots, fragments) = (roots.concat(), fragments.concat());
            format!("{{ {roots}}} {fragments}fragment F119 on A119 {{ f119 }}")
        }
        // As many fields under few conditions.
        Some(("conditions over fields", levels)) => {
            let fields: Vec<_> = (0..100).map(|i| format!("field{i}")).collect();
            conditions(levels.parse().unwrap())
                .replace("{ name }", &format!("{{ {} }}", fields.join(" ")))
        }
        _ => match name {
            "itself" => format!("{{ Person {{ ...F }} }} fragment F {person} {{ name ...F }}"),
            "two" => format!(
                "{{ Person {{ ...F }} }} fragment F {person} {{ name ...G }} \
                 fragment G {person} {{ age ...F }}"
            ),
            "three, entered by another" => format!(
                "{{ Person {{ ...E }} }} fragment E {person} {{ ...F }} \
                 fragment F {person} {{ ...G }} fragment G {person} {{ ...H }} \
                 fragment H {person} {{ ...F }}"
            ),
            "through a relationship" => {
                format!("{{ Person {{ ...F }} }} fragment F {person} {{ name knows {{ ...F }} }}")
            }
            "through an inline fragment" => {
                format!("{{ Person {{ ...F }} }} fragment F {person} {{ name ... {{ ...F }} }}")
            }
            "at the root" => "{ ...F } fragment F on Query { Person { name } ...F }".to_string(),
            "skipped" => {
                format!(
                    "{{ Person {{ ...F }} }} fragment F {person} {{ name ...F @skip(if: true) }}"
                )
            }
            "unused" => {
                format!("{{ Person {{ name }} }} fragment F {person} {{ name ...F }}")
            }
            other => panic!("no case `{other}`"),
        },
    }
}

/// The child: runs one case and prints its error or its number of rows. A no-op when
/// run directly.
#[test]
fn graphql_fragments_child() {
    let Ok(which) = std::env::var(CHILD_VAR) else {
        return;
    };
    let (over, name) = which.split_once('/').unwrap();
    let over = *BOTH
        .iter()
        .find(|candidate| format!("{candidate:?}") == over)
        .unwrap();
    match answer(over, &case(name)) {
        Ok((_, rows)) => println!("\n{ACCEPTED}{}", rows.len()),
        Err(error) => println!("\n{REFUSED}{error}"),
    }
}

/// The error of case `name`, or its number of rows; `Err` too when the process died.
fn in_a_child(over: Over, name: &str) -> std::result::Result<usize, String> {
    let output = child_process::output(
        grafeo_common::child_test!("graphql_fragments_child")
            .env(CHILD_VAR, format!("{over:?}/{name}")),
    )
    .map_err(|error| error.to_string())?;
    let printed = String::from_utf8_lossy(&output.stdout).into_owned();
    if let Some(rows) = printed.lines().find_map(|line| line.strip_prefix(ACCEPTED)) {
        return Ok(rows.parse().unwrap());
    }
    Err(printed.split_once(REFUSED).map_or_else(
        || format!("the process died: {}", output.status),
        |(_, e)| e.to_string(),
    ))
}

#[test]
fn a_fragment_that_includes_itself_is_an_error_that_names_it() {
    let mut wrong = Vec::new();
    for &over in BOTH {
        for name in [
            "itself",
            "two",
            "three, entered by another",
            "through a relationship",
            "through an inline fragment",
            "at the root",
            "skipped",
        ] {
            match in_a_child(over, name) {
                Err(error) if error.contains("fragment 'F' includes itself") => {}
                given => wrong.push(format!("{over:?}, {name}: {given:?}")),
            }
        }
        // A query that never reaches it runs, as it did.
        assert_eq!(in_a_child(over, "unused"), Ok(3), "{over:?}");
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A chain of fragments nests like any other statement: it runs at 100, and fails with
/// the depth limit's error far past it.
#[test]
fn a_long_chain_of_fragments_is_refused_by_the_depth_limit() {
    let limit = format!("plan depth limit of {MAX_PLAN_DEPTH} levels");
    let mut wrong = Vec::new();
    for &over in BOTH {
        for name in ["chain:100", "spread twice:100", "spread twice in turn:50"] {
            let given = in_a_child(over, name);
            if given != Ok(3) {
                wrong.push(format!("{over:?}, {name}: {given:?}"));
            }
        }
        for name in ["chain:2000", "chain:10000", "spread twice:10000"] {
            match in_a_child(over, name) {
                Err(error) if error.contains(&limit) => {}
                given => wrong.push(format!("{over:?}, {name}: {given:?}")),
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Fragments that each spread the next one under two relationships: 2^40 of them, written
/// out.
#[test]
fn fragments_that_double_at_each_level_are_refused_by_the_depth_limit() {
    let limit = format!("plan depth limit of {MAX_PLAN_DEPTH} levels");
    for &over in BOTH {
        assert_eq!(in_a_child(over, "two relationships:3"), Ok(3), "{over:?}");
        let error = in_a_child(over, "two relationships:40").expect_err("2^40 relationships");
        assert!(error.contains(&limit), "{over:?}: {error}");
    }
}

/// The conditions around a field count as written out, with a fragment and without: they
/// are checked for every field.
#[test]
fn conditions_that_double_at_each_level_are_refused_by_the_length_limit() {
    let mut wrong = Vec::new();
    for &over in BOTH {
        // These run. No person is of the types, so no row has a field.
        for name in ["conditions:5", "conditions over fields:3"] {
            let given = in_a_child(over, name);
            if given != Ok(0) {
                wrong.push(format!("{over:?}, {name}: {given:?}"));
            }
        }
        // The name stands outside the types: over RDF they filter the rows all the same, and
        // each field and type is a level of the plan.
        let (case, rows) = if over == Over::PropertyGraph {
            ("fields under 50 types:100", 3)
        } else {
            ("fields under 50 types:20", 0)
        };
        let given = in_a_child(over, case);
        if given != Ok(rows) {
            wrong.push(format!("{over:?}, {case}: {given:?}"));
        }
        for name in [
            "fields under 50 types:10000",
            "conditions:14",
            "conditions:19",
            "conditions:60",
            "conditions over fields:10",
        ] {
            match in_a_child(over, name) {
                Err(error) if error.contains("query length limit of 1048576 bytes") => {}
                given => wrong.push(format!("{over:?}, {name}: {given:?}")),
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A field at every level of nested types has a condition of its own, as long as the
/// levels around it: the tests count as written out, though no two fields share them.
#[test]
fn conditions_that_add_up_are_refused_by_the_length_limit() {
    let over = Over::PropertyGraph;
    assert_eq!(in_a_child(over, "a field at each of 120 types:1"), Ok(3));
    let error = in_a_child(over, "a field at each of 120 types:10").expect_err("72,600 tests");
    assert!(
        error.contains("query length limit of 1048576 bytes"),
        "{error}"
    );
}

/// Fields under one type condition share its test: each still has its value on the nodes
/// of the type, and null on the others, wherever the condition stands.
#[test]
fn fields_that_share_a_type_condition_keep_their_values() {
    let text = Value::from;
    let (null, int) = (|| Value::Null, Value::Int64);
    let alix = || vec![text("Alix"), int(30), text("Alix")];
    let other = |name| vec![text(name), null(), null()];
    let cases = [
        (
            "{ Person { name ... on Employee { age n: name } } }",
            vec![alix(), other("Gus"), other("Mia")],
        ),
        // In a relationship, on the node it leads to.
        (
            "{ Person { name knows { n: name ... on Employee { age m: name } } } }",
            vec![
                vec![text("Alix"), text("Gus"), null(), null()],
                vec![text("Gus"), text("Mia"), null(), null()],
                vec![text("Mia"), text("Alix"), int(30), text("Alix")],
            ],
        ),
        // On both nodes of one.
        (
            "{ Person { name ... on Employee { age a: age } \
             knows { n: name ... on Employee { b: age c: age } } } }",
            vec![
                vec![text("Alix"), int(30), int(30), text("Gus"), null(), null()],
                vec![text("Gus"), null(), null(), text("Mia"), null(), null()],
                vec![text("Mia"), null(), null(), text("Alix"), int(30), int(30)],
            ],
        ),
        // Next to a condition of one field.
        (
            "{ Person { name ... on Employee { age n: name } ... on Manager { a: age } } }",
            vec![
                [alix(), vec![null()]].concat(),
                [other("Gus"), vec![null()]].concat(),
                [other("Mia"), vec![null()]].concat(),
            ],
        ),
        (
            "{ Person { _count ... on Employee { sum_age max_age } } }",
            vec![vec![int(3), int(30), int(30)]],
        ),
        (
            "{ PersonAggregate { count ... on Employee { sum_age max_age } } }",
            vec![vec![int(3), int(30), int(30)]],
        ),
        (
            "{ Person { name ... on Employee { age n: name } } \
             Employee { name ... on Person { age n: name } } }",
            vec![alix(), alix(), other("Gus"), other("Mia")],
        ),
        (
            "{ Person(orderBy: {age: DESC}, first: 2) { name ... on Employee { age n: name } } }",
            vec![alix(), other("Mia")],
        ),
        (
            "mutation { updatePerson(name: \"Alix\", age: 31) \
             { name ... on Employee { age n: name } } }",
            vec![vec![text("Alix"), int(31), text("Alix")]],
        ),
        // A new node has only the label it is created with.
        (
            "mutation { createPerson(name: \"Jules\", age: 52) \
             { name ... on Employee { age n: name } } }",
            vec![other("Jules")],
        ),
    ];
    let mut wrong = Vec::new();
    for (query, expected) in cases {
        match answer(Over::PropertyGraph, query) {
            Ok((_, rows)) if rows == expected => {}
            given => wrong.push(format!(
                "`{query}`:\n  gives {given:?}\n  not   {expected:?}"
            )),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Every root field with a copy of one long fragment: the query written out is far
/// longer than a statement may be, though its text is short.
#[test]
fn a_query_that_is_too_long_written_out_is_refused() {
    let joined = |term: fn(usize) -> String| (0..200).map(term).collect::<Vec<_>>().join(" ");
    let fields = joined(|i| format!("field{i}"));
    let roots = joined(|i| format!("p{i}: Person {{ ...F }}"));
    let query = format!("{{ {roots} }} fragment F on Person {{ {fields} }}");
    let over = Over::PropertyGraph;
    // About 6 KB of text, and 350 KB written out.
    assert!(query.len() < 10_000);
    let error = answer_of(over, &people(over, 100_000), &query)
        .expect_err("a query of 40,000 fields")
        .to_string();
    assert!(
        error.contains("query length limit of 100000 bytes"),
        "{error}"
    );
    assert!(error.contains("fragments"), "{error}");
    // Within the limit it runs.
    let (_, rows) = answer_of(over, &people(over, 1 << 20), &query).unwrap();
    assert_eq!(rows.len(), 600);
    // A query without fragments whose root fields have the same columns is measured by its
    // text alone, however close it is.
    let plain = format!("{{ Person {{ {fields} }} PersonAggregate {{ {fields} }} }}");
    answer_of(over, &people(over, plain.len().max(PEOPLE.len())), &plain).unwrap();
    // Root fields with other columns each get the columns of all.
    let others = joined(|i| format!("Person {{ a{i}: name b{i}: age }}"));
    let others = format!("{{ {others} }}");
    let error = answer_of(over, &people(over, others.len()), &others)
        .expect_err("200 root fields of 400 columns each")
        .to_string();
    assert!(error.contains("columns written out"), "{error}");
    let (columns, rows) = answer_of(over, &people(over, 1 << 20), &others).unwrap();
    assert_eq!((columns.len(), rows.len()), (400, 600));
}
