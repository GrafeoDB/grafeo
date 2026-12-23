//! What the arguments of a GraphQL field mean on a property graph: in a query, a count and
//! a delete each of them filters, in an update the first one does and the others are
//! written. Which people a filter means is decided here in Rust, not read from a query.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main graphql_arguments::
//! ```

#![cfg(feature = "graphql")]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use grafeo_common::types::{PropertyKey, Value};
use grafeo_common::utils::error::Result;
use grafeo_engine::GrafeoDB;

/// A person, by name, age and city.
type Person = (&'static str, Option<i64>, &'static str);

const PEOPLE: [Person; 5] = [
    ("Alix", Some(30), "Prague"),
    ("Gus", Some(25), "Berlin"),
    ("Gus", Some(41), "Prague"),
    ("Jules", None, "Prague"),
    ("Mia", Some(41), "Berlin"),
];

/// The people, who all know Mia, and a dog that has the name, age and city of one of them.
/// Jules has the properties that are named as the operators in [`filters`].
fn data() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for (name, age, city) in PEOPLE {
        let age = age.map_or(String::new(), |age| format!(", age: {age}"));
        db.execute(&format!(
            "INSERT (:Person {{name: '{name}', city: '{city}'{age}}})"
        ))
        .unwrap();
    }
    db.execute(
        "MATCH (p:Person {name: 'Jules'}) SET p.age_gt = 28, p.age_ne = 25, \
         p.name_in = ['Gus', 'Mia'], p.city_starts_with = 'Pra'",
    )
    .unwrap();
    db.execute("INSERT (:Dog {name: 'Gus', age: 25, city: 'Berlin'})")
        .unwrap();
    db.execute("MATCH (p:Person), (m:Person {name: 'Mia'}) INSERT (p)-[:knows]->(m)")
        .unwrap();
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

fn rows(result: &grafeo_engine::database::QueryResult) -> Vec<String> {
    let mut rows: Vec<String> = result
        .rows()
        .iter()
        .map(|row| row.iter().map(text).collect::<Vec<_>>().join("|"))
        .collect();
    rows.sort();
    rows
}

/// The rows of a GraphQL statement, sorted.
fn run(db: &GrafeoDB, query: &str, params: &[(&str, Value)]) -> Result<Vec<String>> {
    let params: HashMap<String, Value> = params
        .iter()
        .map(|(name, value)| ((*name).to_string(), value.clone()))
        .collect();
    let session = db.session();
    let result = if params.is_empty() {
        session.execute_graphql(query)
    } else {
        session.execute_graphql_with_params(query, params)
    }?;
    Ok(rows(&result))
}

fn gql(db: &GrafeoDB, query: &str) -> Vec<String> {
    rows(&db.execute(query).unwrap())
}

fn line((name, age, city): &Person) -> String {
    let age = age.map_or("null".to_string(), |age| age.to_string());
    format!("{name}|{age}|{city}")
}

/// The people for whom `keep` holds, as [`stored`] and a query for the three fields give
/// them.
fn people(keep: impl Fn(&Person) -> bool) -> Vec<String> {
    let mut lines: Vec<String> = PEOPLE.iter().filter(|p| keep(p)).map(line).collect();
    lines.sort();
    lines
}

/// The people in the database.
fn stored(db: &GrafeoDB) -> Vec<String> {
    gql(db, "MATCH (p:Person) RETURN p.name, p.age, p.city")
}

/// Asserts that a statement fails with `code` and leaves every person as they were.
fn refused(cases: &[(&str, &[(&str, Value)], &str)]) {
    let db = data();
    let mut wrong = Vec::new();
    for (query, params, code) in cases {
        match run(&db, query, params) {
            Err(error) if error.to_string().contains(code) => {}
            given => wrong.push(format!("`{query}`: {given:?}, not {code}")),
        }
        assert_eq!(stored(&db), people(|_| true), "`{query}` wrote");
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A filter: its argument with `@` for the value, the value as a literal and as the value
/// of a variable, the variable's type, and who it means.
type Filter = (
    &'static str,
    &'static str,
    Value,
    &'static str,
    fn(&Person) -> bool,
);

fn filters() -> Vec<Filter> {
    let gus_and_mia = Value::List(vec!["Gus".into(), "Mia".into()].into());
    vec![
        ("name: @", "\"Gus\"", "Gus".into(), "String", |p| {
            p.0 == "Gus"
        }),
        ("age: @", "41", 41_i64.into(), "Int", |p| p.1 == Some(41)),
        ("age_gt: @", "28", 28_i64.into(), "Int", |p| {
            p.1.is_some_and(|age| age > 28)
        }),
        ("age_ne: @", "25", 25_i64.into(), "Int", |p| {
            p.1.is_some_and(|age| age != 25)
        }),
        (
            "name_in: @",
            "[\"Gus\", \"Mia\"]",
            gus_and_mia,
            "[String]",
            |p| p.0 != "Alix" && p.0 != "Jules",
        ),
        (
            "city_starts_with: @",
            "\"Pra\"",
            "Pra".into(),
            "String",
            |p| p.2 == "Prague",
        ),
        ("nickname: @", "\"Gus\"", "Gus".into(), "String", |_| false),
        ("where: {age_lt: @}", "41", 41_i64.into(), "Int", |p| {
            p.1.is_some_and(|age| age < 41)
        }),
        (
            "filter: {city: @}",
            "\"Berlin\"",
            "Berlin".into(),
            "String",
            |p| p.2 == "Berlin",
        ),
        (
            "filter: {name_in: @}",
            "[\"Gus\", \"Mia\"]",
            Value::List(vec!["Gus".into(), "Mia".into()].into()),
            "[String]",
            |p| p.0 != "Alix" && p.0 != "Jules",
        ),
    ]
}

/// Runs `check` with every single filter and every two of them in both orders, each value
/// as a literal and as a variable: the declaration of the variables, the arguments, the
/// values of the variables and the filters.
fn each_filter(mut check: impl FnMut(&str, &str, &[(&str, Value)], &[&Filter])) {
    let filters = filters();
    let mut run = |chosen: &[&Filter]| {
        for form in 0..1_usize << chosen.len() {
            let mut declared = Vec::new();
            let mut arguments = Vec::new();
            let mut params = Vec::new();
            for (at, (argument, literal, value, of_type, _)) in chosen.iter().enumerate() {
                let name = ["a", "b"][at];
                if form & (1 << at) == 0 {
                    arguments.push(argument.replace('@', literal));
                } else {
                    arguments.push(argument.replace('@', &format!("${name}")));
                    declared.push(format!("${name}: {of_type}"));
                    params.push((name, value.clone()));
                }
            }
            let declared = if declared.is_empty() {
                String::new()
            } else {
                format!("({})", declared.join(", "))
            };
            check(&declared, &arguments.join(", "), &params, chosen);
        }
    };
    let name = |filter: &Filter| filter.0.split(':').next();
    for first in &filters {
        run(&[first]);
        for second in filters.iter().filter(|second| name(second) != name(first)) {
            run(&[first, second]);
        }
    }
}

/// Whether all of `chosen` mean `person`.
fn means(chosen: &[&Filter], person: &Person) -> bool {
    chosen.iter().all(|filter| (filter.4)(person))
}

/// A delete with two arguments used the first one, and deleted who the second one spares.
/// An operator belongs in a `where`: alone it is the property of that name, which Jules has.
#[test]
fn a_delete_deletes_who_all_of_its_arguments_mean_and_nobody_else() {
    let mut wrong = Vec::new();
    each_filter(|declared, arguments, params, chosen| {
        let db = data();
        let query = format!("mutation{declared} {{ deletePerson({arguments}) }}");
        let given = run(&db, &query, params).map_err(|error| error.to_string());
        let left = stored(&db);
        let operator = chosen.iter().any(|filter| {
            let name = filter.0.split(':').next().unwrap();
            ["age_gt", "age_ne", "name_in", "city_starts_with"].contains(&name)
        });
        let (runs, expected) = match (operator, chosen.len()) {
            (true, 1) => (true, people(|person| person.0 != "Jules")),
            (true, _) => (false, people(|_| true)),
            (false, _) => (true, people(|person| !means(chosen, person))),
        };
        let answered = match &given {
            Ok(_) => runs,
            Err(error) => !runs && error.contains("GRAFEO-Q004") && error.contains("where"),
        };
        if !answered || left != expected {
            wrong.push(format!(
                "`{query}` gives {given:?}, leaves {left:?}\n  not {expected:?}"
            ));
        }
        assert_eq!(
            gql(&db, "MATCH (d:Dog) RETURN d.name"),
            ["Gus"],
            "`{query}`"
        );
    });
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// A client may send null for what it has not set. Jules has no age, and is not meant either.
#[test]
fn a_null_property_matches_nobody() {
    for name in ["Gus", "Jules"] {
        for (declared, age, params) in [
            ("", "null", vec![]),
            ("($a: Int)", "$a", vec![("a", Value::Null)]),
            ("($a: Int = null)", "$a", vec![]),
        ] {
            for arguments in [
                format!("name: \"{name}\", age: {age}"),
                format!("age: {age}, name: \"{name}\""),
                format!("name: \"{name}\", where: {{age: {age}}}"),
                format!("age: {age}"),
            ] {
                let db = data();
                let query = format!("query{declared} {{ person({arguments}) {{ name }} }}");
                assert!(run(&db, &query, &params).unwrap().is_empty(), "`{query}`");
                let delete = format!("mutation{declared} {{ deletePerson({arguments}) }}");
                run(&db, &delete, &params).unwrap_or_else(|error| panic!("`{delete}`: {error}"));
                assert_eq!(stored(&db), people(|_| true), "`{delete}`");
            }
        }
    }
}

/// `n` is the property with the operator's name, `x` one that the operator means.
#[test]
fn an_operator_alone_in_a_delete_is_a_property_and_in_a_where_a_comparison() {
    for (name, value, by_name, by_value) in [
        ("x_gt", "30", "x_gt: 30, x: 10", "x_gt: 5, x: 40"),
        ("x_gte", "30", "x_gte: 30, x: 10", "x_gte: 5, x: 30"),
        ("x_lt", "30", "x_lt: 30, x: 40", "x_lt: 5, x: 10"),
        ("x_lte", "30", "x_lte: 30, x: 40", "x_lte: 5, x: 30"),
        ("x_ne", "30", "x_ne: 30, x: 30", "x_ne: 5, x: 31"),
        (
            "x_contains",
            "\"li\"",
            "x_contains: 'li', x: 'Gus'",
            "x_contains: 'us', x: 'Alix'",
        ),
        (
            "x_starts_with",
            "\"Al\"",
            "x_starts_with: 'Al', x: 'Gus'",
            "x_starts_with: 'G', x: 'Alix'",
        ),
        (
            "x_ends_with",
            "\"ix\"",
            "x_ends_with: 'ix', x: 'Gus'",
            "x_ends_with: 's', x: 'Alix'",
        ),
        (
            "x_in",
            "[\"x\", \"y\"]",
            "x_in: ['x', 'y'], x: 'z'",
            "x_in: ['q'], x: 'x'",
        ),
    ] {
        let stock = || {
            let db = GrafeoDB::new_in_memory();
            let rules = format!(
                "INSERT (:Rule {{name: 'by name', {by_name}}}), (:Rule {{name: 'by value', {by_value}}})"
            );
            db.execute(&rules).unwrap();
            db
        };
        let left = |db: &GrafeoDB| gql(db, "MATCH (r:Rule) RETURN r.name");
        let both = ["by name", "by value"];
        let param = match value {
            "30" => Value::Int64(30),
            "[\"x\", \"y\"]" => Value::List(vec!["x".into(), "y".into()].into()),
            text => text.trim_matches('"').into(),
        };
        let v = &[("v", param)][..];
        for (arguments, params, expected) in [
            (format!("{name}: {value}"), &[][..], &["by value"][..]),
            (format!("{name}: $v"), v, &["by value"]),
            // Null is not given, so the other argument still stands alone.
            (format!("{name}: {value}, where: null"), &[], &["by value"]),
            (format!("where: null, {name}: {value}"), &[], &["by value"]),
            (format!("where: {{{name}: {value}}}"), &[], &["by name"]),
            (format!("filter: {{{name}: $v}}"), v, &["by name"]),
        ] {
            let db = stock();
            let query = format!("mutation($v: Any) {{ deleteRule({arguments}) }}");
            run(&db, &query, params).unwrap_or_else(|error| panic!("`{query}`: {error}"));
            assert_eq!(left(&db), expected, "`{query}`");
        }
        for (arguments, params) in [
            (format!("{name}: {value}, name: \"by name\""), &[][..]),
            (format!("name: \"by name\", {name}: $v"), v),
        ] {
            let db = stock();
            let query = format!("mutation($v: Any) {{ deleteRule({arguments}) }}");
            let error = run(&db, &query, params).expect_err(&query).to_string();
            assert!(
                error.contains("GRAFEO-Q004") && error.contains("where"),
                "`{query}`: {error}"
            );
            assert_eq!(left(&db), both, "`{query}`");
        }
    }
}

/// `opt_in: true` is about the property `opt_in`, also when a variable holds the value.
#[test]
fn in_is_an_operator_for_a_list_only() {
    let stock = || {
        let db = GrafeoDB::new_in_memory();
        db.execute(
            "INSERT (:Rule {name: 'a', opt_in: true, opt: 'x'}), \
             (:Rule {name: 'b', opt_in: false, opt: 'y'})",
        )
        .unwrap();
        db
    };
    let yes = || vec![("v", Value::Bool(true))];
    let list = || vec![("v", Value::List(vec!["y".into()].into()))];
    for (query, params, expected) in [
        ("{ rule(opt_in: true) { name } }", vec![], "a"),
        ("query($v: B) { rule(opt_in: $v) { name } }", yes(), "a"),
        (
            "query($v: B = true) { rule(opt_in: $v) { name } }",
            vec![],
            "a",
        ),
        (
            "query($v: B) { rule(where: {opt_in: $v}) { name } }",
            yes(),
            "a",
        ),
        ("{ rule(opt_in: [\"y\"]) { name } }", vec![], "b"),
        ("query($v: B) { rule(opt_in: $v) { name } }", list(), "b"),
    ] {
        assert_eq!(
            run(&stock(), query, &params).unwrap(),
            [expected],
            "`{query}` {params:?}"
        );
    }
    for (query, params, left) in [
        ("mutation { deleteRule(opt_in: true) }", vec![], "b"),
        ("mutation($v: B) { deleteRule(opt_in: $v) }", yes(), "b"),
        (
            "mutation($v: B) { deleteRule(name: \"a\", opt_in: $v) }",
            yes(),
            "b",
        ),
        (
            "mutation($v: B) { deleteRule(opt_in: $v, opt: \"x\") }",
            yes(),
            "b",
        ),
        (
            "mutation($v: B) { deleteRule(where: {opt_in: $v}) }",
            list(),
            "a",
        ),
    ] {
        let db = stock();
        run(&db, query, &params).unwrap();
        assert_eq!(
            gql(&db, "MATCH (r:Rule) RETURN r.name"),
            [left],
            "`{query}` {params:?}"
        );
    }
    let db = stock();
    let query = "mutation($v: B) { deleteRule(name: \"a\", opt_in: $v) }";
    let error = run(&db, query, &list()).expect_err(query).to_string();
    assert!(error.contains("GRAFEO-Q004"), "{error}");
    assert_eq!(gql(&db, "MATCH (r:Rule) RETURN r.name"), ["a", "b"]);
}

/// Clients send null for a filter or a limit that is not set.
#[test]
fn a_null_filter_or_limit_is_not_given() {
    let forms = |name: &str| {
        [
            (String::new(), format!("{name}: null"), vec![]),
            (
                "($n: Any)".to_string(),
                format!("{name}: $n"),
                vec![("n", Value::Null)],
            ),
            (
                "($n: Any = null)".to_string(),
                format!("{name}: $n"),
                vec![],
            ),
        ]
    };
    for name in [
        "where", "filter", "first", "limit", "skip", "offset", "orderBy",
    ] {
        for (declared, null, params) in forms(name) {
            let db = data();
            for (field, expected) in [
                (
                    format!("person(name: \"Gus\", {null}) {{ age }}"),
                    &["25", "41"][..],
                ),
                (format!("person({null}) {{ _count }}"), &["5"]),
                (
                    format!("person(name: \"Gus\", {null}) {{ _count }}"),
                    &["2"],
                ),
                (format!("personCount({null})"), &["5"]),
                (
                    format!("personAggregate({null}, name: \"Gus\") {{ count }}"),
                    &["2"],
                ),
            ] {
                let query = format!("query{declared} {{ {field} }}");
                let given = run(&db, &query, &params);
                let given = given.unwrap_or_else(|error| panic!("`{query}`: {error}"));
                assert_eq!(given, expected, "`{query}`");
            }
            if ["where", "filter"].contains(&name) {
                let query = format!(
                    "query{declared} {{ person(name: \"Alix\") {{ knows(name: \"Mia\", {null}) {{ name }} }} }}"
                );
                assert_eq!(run(&db, &query, &params).unwrap(), ["Mia"], "`{query}`");
            }
            for arguments in [
                format!("name: \"Gus\", {null}"),
                format!("{null}, name: \"Gus\""),
            ] {
                let db = data();
                let query = format!("mutation{declared} {{ deletePerson({arguments}) }}");
                run(&db, &query, &params).unwrap_or_else(|error| panic!("`{query}`: {error}"));
                assert_eq!(stored(&db), people(|person| person.0 != "Gus"), "`{query}`");
            }
            // Without another argument no condition is left.
            let query = format!("mutation{declared} {{ deletePerson({null}) }}");
            refused(&[(&query, &params, "GRAFEO-Q002")]);
        }
        // A variable without a value may be a forgotten filter.
        let query = format!("mutation($n: Any) {{ deletePerson(name: \"Gus\", {name}: $n) }}");
        refused(&[(&query, &[], "GRAFEO-Q002")]);
    }
    let db = data();
    let query = "query($w: W) { person(name: \"Gus\", where: $w) { age } }";
    assert_eq!(run(&db, query, &[]).unwrap(), ["25", "41"]);
    // Two that would limit: the null one is not given, and the other stands alone.
    for query in [
        "mutation { deleteRule(limit: 5, first: null) }",
        "mutation { deleteRule(first: null, limit: 5) }",
    ] {
        let db = GrafeoDB::new_in_memory();
        db.execute("INSERT (:Rule {name: 'a', limit: 5}), (:Rule {name: 'b', limit: 7})")
            .unwrap();
        run(&db, query, &[]).unwrap();
        assert_eq!(gql(&db, "MATCH (r:Rule) RETURN r.name"), ["b"], "`{query}`");
    }
}

/// The keys of an object in a variable have no order, so the rows came in none.
#[test]
fn an_order_in_a_variable_is_an_error_where_rows_have_one() {
    let order = || {
        let keys = BTreeMap::from([(PropertyKey::new("age"), "DESC".into())]);
        [("o", Value::Map(Arc::new(keys)))]
    };
    refused(&[(
        "query($o: O) { person(orderBy: $o) { name } }",
        &order(),
        "GRAFEO-Q004",
    )]);
    let db = data();
    for query in [
        "query($o: O) { personCount(orderBy: $o) }",
        "query($o: O) { person(orderBy: $o) { _count } }",
    ] {
        assert_eq!(run(&db, query, &order()).unwrap(), ["5"], "`{query}`");
    }
}

/// The arguments, operators among them, mean the same people in a query and in a count, which left them out.
#[test]
fn a_query_and_a_count_follow_all_of_their_arguments() {
    let db = data();
    let mut wrong = Vec::new();
    each_filter(|declared, arguments, params, chosen| {
        let found = people(|person| means(chosen, person));
        let ages: i64 = PEOPLE
            .iter()
            .filter(|p| means(chosen, p))
            .filter_map(|p| p.1)
            .sum();
        let some = PEOPLE.iter().any(|p| means(chosen, p) && p.1.is_some());
        let count = found.len().to_string();
        let sum = if some {
            ages.to_string()
        } else {
            "null".to_string()
        };
        for (field, expected) in [
            (format!("person({arguments}) {{ name age city }}"), found),
            (
                format!("person({arguments}) {{ _count }}"),
                vec![count.clone()],
            ),
            (format!("personCount({arguments})"), vec![count.clone()]),
            (
                format!("personAggregate({arguments}) {{ count sum_age }}"),
                vec![format!("{count}|{sum}")],
            ),
        ] {
            let query = format!("query{declared} {{ {field} }}");
            let given = run(&db, &query, params);
            if !matches!(&given, Ok(given) if *given == expected) {
                wrong.push(format!("`{query}` gives {given:?}\n  not {expected:?}"));
            }
        }
    });
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The number of the node with `name`, which is not a property.
fn id_of(db: &GrafeoDB, name: &str) -> i64 {
    let found = gql(
        db,
        &format!("MATCH (p:Person {{name: '{name}'}}) RETURN id(p)"),
    );
    found[0].parse().unwrap()
}

/// A query reads the property, a delete the node.
#[test]
fn the_id_of_a_query_is_the_property_of_that_name() {
    let db = data();
    let mia = id_of(&db, "Mia");
    db.execute(&format!(
        "MATCH (p:Person {{name: 'Jules'}}) SET p.id = {mia}"
    ))
    .unwrap();
    let query = format!("{{ person(id: {mia}) {{ id name }} }}");
    assert_eq!(run(&db, &query, &[]).unwrap(), [format!("{mia}|Jules")]);
    let delete = format!("mutation {{ deletePerson(id: {mia}) }}");
    run(&db, &delete, &[]).unwrap();
    assert_eq!(stored(&db), people(|person| person.0 != "Mia"));
}

#[test]
fn the_id_of_a_delete_is_the_nodes_and_one_more_condition() {
    for (arguments, variable) in [
        ("id: @, name: \"Mia\"", false),
        ("name: \"Mia\", id: @", false),
        ("id: @, name: \"Mia\"", true),
        ("where: {age_gt: 40}, id: @", true),
        ("id: @", false),
        ("id: @", true),
    ] {
        for (name, deleted) in [("Mia", true), ("Alix", false)] {
            let deleted = deleted || arguments == "id: @";
            let db = data();
            let id = id_of(&db, name);
            let (declared, value, params) = if variable {
                (
                    "($id: Int)",
                    "$id".to_string(),
                    vec![("id", Value::Int64(id))],
                )
            } else {
                ("", id.to_string(), Vec::new())
            };
            let arguments = arguments.replace('@', &value);
            let query = format!("mutation{declared} {{ deletePerson({arguments}) }}");
            run(&db, &query, &params).unwrap();
            let left = people(|person| !(deleted && person.0 == name));
            assert_eq!(stored(&db), left, "`{query}` with the id of {name}");
        }
    }
}

#[test]
fn a_delete_refuses_what_it_does_not_read_before_it_writes() {
    let w = Value::Map(Arc::new(BTreeMap::from([(
        PropertyKey::new("age"),
        25_i64.into(),
    )])));
    refused(&[
        // `id` would be the node's in one place and the property in the other.
        (
            "mutation { deletePerson(where: {id: 0}) }",
            &[],
            "GRAFEO-Q004",
        ),
        (
            "mutation { deletePerson(name: \"Gus\", filter: {id_ne: 0}) }",
            &[],
            "GRAFEO-Q004",
        ),
        (
            "mutation { deletePerson(id_gt: 0, name: \"Gus\") }",
            &[],
            "GRAFEO-Q004",
        ),
        (
            "mutation { deletePerson(name: \"Gus\", id_in: [0, 1]) }",
            &[],
            "GRAFEO-Q004",
        ),
        // A delete has no order and no page.
        (
            "mutation { deletePerson(name: \"Gus\", first: 1) }",
            &[],
            "GRAFEO-Q004",
        ),
        (
            "mutation { deletePerson(first: 1, name: \"Gus\") }",
            &[],
            "GRAFEO-Q004",
        ),
        (
            "mutation { deletePerson(name: \"Gus\", limit: 1) }",
            &[],
            "GRAFEO-Q004",
        ),
        (
            "mutation { deletePerson(name: \"Gus\", skip: 1) }",
            &[],
            "GRAFEO-Q004",
        ),
        (
            "mutation { deletePerson(name: \"Gus\", offset: 1) }",
            &[],
            "GRAFEO-Q004",
        ),
        (
            "mutation { deletePerson(name: \"Gus\", orderBy: {age: ASC}) }",
            &[],
            "GRAFEO-Q004",
        ),
        (
            "mutation { deletePerson(first: 1, skip: 1) }",
            &[],
            "GRAFEO-Q004",
        ),
        // No condition is not everyone.
        ("mutation { deletePerson }", &[], "GRAFEO-Q002"),
        ("mutation { deletePerson(where: {}) }", &[], "GRAFEO-Q002"),
        (
            "mutation { deletePerson(where: {}, filter: {}) }",
            &[],
            "GRAFEO-Q002",
        ),
        // Nor is a filter that is not an object.
        (
            "mutation($w: W) { deletePerson(where: $w) }",
            &[("w", w.clone())],
            "GRAFEO-Q004",
        ),
        (
            "mutation($w: W) { deletePerson(name: \"Gus\", where: $w) }",
            &[("w", w)],
            "GRAFEO-Q004",
        ),
        (
            "mutation { deletePerson(name: \"Gus\", filter: \"x\") }",
            &[],
            "GRAFEO-Q004",
        ),
    ]);
}

/// A name that means something beside other arguments is a property when it stands alone.
#[test]
fn a_reserved_name_that_is_the_only_argument_of_a_delete_is_a_property() {
    for (name, literal, value) in [
        ("first", "5", Value::Int64(5)),
        ("limit", "5", Value::Int64(5)),
        ("skip", "5", Value::Int64(5)),
        ("offset", "5", Value::Int64(5)),
        ("orderBy", "\"x\"", "x".into()),
        ("where", "\"x\"", "x".into()),
        ("filter", "\"x\"", "x".into()),
        // Of the node's id there is no comparison.
        ("id_gt", "5", Value::Int64(5)),
    ] {
        let stock = || {
            let db = GrafeoDB::new_in_memory();
            for (item, value) in [("a", literal), ("b", "7")] {
                db.execute(&format!(
                    "INSERT (:Rule {{name: '{item}', `{name}`: {value}}})"
                ))
                .unwrap();
            }
            db
        };
        let db = stock();
        run(
            &db,
            &format!("mutation {{ deleteRule({name}: {literal}) }}"),
            &[],
        )
        .unwrap();
        assert_eq!(gql(&db, "MATCH (r:Rule) RETURN r.name"), ["b"], "{name}");
        // A variable may hold an object, which a filter has to show.
        if !["where", "filter"].contains(&name) {
            let db = stock();
            let query = format!("mutation($v: Any) {{ deleteRule({name}: $v) }}");
            run(&db, &query, &[("v", value)]).unwrap();
            assert_eq!(gql(&db, "MATCH (r:Rule) RETURN r.name"), ["b"], "{name}");
        }
    }
}

#[test]
fn a_filter_of_a_query_that_is_not_an_object_is_an_error_and_an_empty_one_filters_nothing() {
    let w = Value::Map(Arc::new(BTreeMap::from([(
        PropertyKey::new("age"),
        25_i64.into(),
    )])));
    refused(&[
        (
            "query($w: W) { person(where: $w) { name } }",
            &[("w", w.clone())],
            "GRAFEO-Q004",
        ),
        (
            "query($w: W) { person(name: \"Gus\", where: $w) { name } }",
            &[("w", w.clone())],
            "GRAFEO-Q004",
        ),
        ("{ person(filter: \"x\") { name } }", &[], "GRAFEO-Q004"),
        ("{ personCount(where: 5) }", &[], "GRAFEO-Q004"),
        (
            "query($w: W) { person { knows(filter: $w) { name } } }",
            &[("w", w)],
            "GRAFEO-Q004",
        ),
    ]);
    let db = data();
    for (query, expected) in [
        ("{ person(where: {}) { _count } }", "5"),
        ("{ person(where: {}, name: \"Gus\") { _count } }", "2"),
        ("{ personCount(where: {}) }", "5"),
        ("{ personAggregate(filter: {}) { count } }", "5"),
    ] {
        assert_eq!(run(&db, query, &[]).unwrap(), [expected], "`{query}`");
    }
    let nested = "{ person(name: \"Alix\") { knows(where: {}) { name } } }";
    assert_eq!(run(&db, nested, &[]).unwrap(), ["Mia"]);
}

/// The first argument, or the node's id, says who; the others are written.
#[test]
fn an_update_changes_who_its_filter_means_and_nobody_else() {
    for (who, literal, value) in [
        ("name", "\"Gus\"", Value::from("Gus")),
        ("age", "41", 41_i64.into()),
        ("nickname", "\"Gus\"", "Gus".into()),
        // Not an operator here: Jules has a property of that name.
        ("age_gt", "28", 28_i64.into()),
    ] {
        let means = |person: &Person| match who {
            "name" => person.0 == "Gus",
            "age" => person.1 == Some(41),
            "age_gt" => person.0 == "Jules",
            _ => false,
        };
        let expected = {
            let mut lines: Vec<String> = PEOPLE
                .iter()
                .map(|p| {
                    if means(p) {
                        line(&(p.0, p.1, "Paris"))
                    } else {
                        line(p)
                    }
                })
                .collect();
            lines.sort();
            lines
        };
        for form in 0..4 {
            let (filter, city) = (form & 1 != 0, form & 2 != 0);
            let mut params = Vec::new();
            if filter {
                params.push(("a", value.clone()));
            }
            if city {
                params.push(("b", "Paris".into()));
            }
            let query = format!(
                "mutation($a: Any, $b: Any) {{ updatePerson({who}: {}, city: {}) {{ name }} }}",
                if filter { "$a" } else { literal },
                if city { "$b" } else { "\"Paris\"" },
            );
            let db = data();
            run(&db, &query, &params).unwrap_or_else(|error| panic!("`{query}`: {error}"));
            assert_eq!(stored(&db), expected, "`{query}`");
            assert_eq!(
                gql(&db, "MATCH (d:Dog) RETURN d.city"),
                ["Berlin"],
                "`{query}`"
            );
        }
    }
}

#[test]
fn the_id_of_an_update_says_who_wherever_it_stands() {
    for query in [
        "mutation($id: Int) { updatePerson(id: $id, city: \"Paris\") { name } }",
        "mutation($id: Int) { updatePerson(city: \"Paris\", id: $id) { name } }",
    ] {
        let db = data();
        let id = Value::Int64(id_of(&db, "Mia"));
        assert_eq!(
            run(&db, query, &[("id", id)]).unwrap(),
            ["Mia"],
            "`{query}`"
        );
        let paris = gql(&db, "MATCH (p:Person {city: 'Paris'}) RETURN p.name");
        assert_eq!(paris, ["Mia"], "`{query}`");
    }
}

/// The conditions would be written on every node the first argument means, or match nobody.
#[test]
fn an_update_refuses_a_filter_object() {
    let w = Value::Map(Arc::new(BTreeMap::from([(
        PropertyKey::new("age"),
        25_i64.into(),
    )])));
    refused(&[
        (
            "mutation { updatePerson(where: {age: 25}, city: \"Paris\") }",
            &[],
            "GRAFEO-Q004",
        ),
        (
            "mutation { updatePerson(name: \"Gus\", where: {age: 25}, city: \"Paris\") }",
            &[],
            "GRAFEO-Q004",
        ),
        (
            "mutation { updatePerson(id: 0, where: {age: 25}, city: \"Paris\") }",
            &[],
            "GRAFEO-Q004",
        ),
        (
            "mutation { updatePerson(name: \"Gus\", filter: {}) }",
            &[],
            "GRAFEO-Q004",
        ),
        (
            "mutation($w: W) { updatePerson(where: $w, city: \"Paris\") }",
            &[("w", w.clone())],
            "GRAFEO-Q004",
        ),
        (
            "mutation($w: W) { updatePerson(filter: $w, city: \"Paris\") }",
            &[("w", w)],
            "GRAFEO-Q004",
        ),
    ]);
}

/// `where` and `filter` are properties too, and a variable writes them.
#[test]
fn an_update_writes_a_property_named_as_a_filter_from_a_variable() {
    let object = Value::Map(Arc::new(BTreeMap::from([(
        PropertyKey::new("age"),
        25_i64.into(),
    )])));
    for name in ["where", "filter"] {
        for value in [Value::from("x"), object.clone()] {
            let db = data();
            let mia = id_of(&db, "Mia");
            for query in [
                format!("mutation($w: W) {{ updatePerson(name: \"Mia\", {name}: $w) {{ name }} }}"),
                format!("mutation($w: W) {{ updatePerson({name}: $w, id: {mia}) {{ name }} }}"),
            ] {
                db.execute(&format!("MATCH (p:Person) REMOVE p.`{name}`"))
                    .unwrap();
                let given = run(&db, &query, &[("w", value.clone())]).unwrap();
                assert_eq!(given, ["Mia"], "`{query}`");
                let read = format!(
                    "MATCH (p:Person) WHERE p.`{name}` IS NOT NULL RETURN p.name, p.`{name}`"
                );
                let written = db.execute(&read).unwrap();
                let row = vec![Value::from("Mia"), value.clone()];
                assert_eq!(written.rows(), [row], "`{query}`");
            }
        }
    }
}

/// A variable in the filter of a mutation was null, so it matched nobody without a word.
#[test]
fn a_mutation_needs_a_value_for_each_variable() {
    refused(&[
        (
            "mutation($n: String) { deletePerson(name: $n) }",
            &[],
            "GRAFEO-Q002",
        ),
        (
            "mutation($n: String) { deletePerson(where: {name: $n}) }",
            &[],
            "GRAFEO-Q002",
        ),
        (
            "mutation($n: String) { deletePerson(name_in: [\"Gus\", $n]) }",
            &[],
            "GRAFEO-Q002",
        ),
        (
            "mutation($n: Int) { deletePerson(id: $n) }",
            &[],
            "GRAFEO-Q002",
        ),
        (
            "mutation($n: String) { updatePerson(name: $n, city: \"Paris\") }",
            &[],
            "GRAFEO-Q002",
        ),
        (
            "mutation($n: String) { updatePerson(name: \"Gus\", city: $n) }",
            &[],
            "GRAFEO-Q002",
        ),
        (
            "mutation($n: String) { createPerson(name: \"Butch\", tags: [$n]) }",
            &[],
            "GRAFEO-Q002",
        ),
        (
            "mutation($n: String) { createPerson(name: \"Butch\", m: {k: $n}) }",
            &[],
            "GRAFEO-Q002",
        ),
    ]);
    // Null is a value, which nobody has.
    for (query, params) in [
        ("mutation { deletePerson(name: null) }", vec![]),
        ("mutation { deletePerson(age: null) }", vec![]),
        (
            "mutation($n: String) { deletePerson(name: $n) }",
            vec![("n", Value::Null)],
        ),
        (
            "mutation($n: String) { updatePerson(age: $n, city: \"Paris\") }",
            vec![("n", Value::Null)],
        ),
    ] {
        let db = data();
        run(&db, query, &params).unwrap();
        assert_eq!(stored(&db), people(|_| true), "`{query}`");
    }
    // A default is a value too, unless the call gives another.
    let default = "mutation($n: String = \"Mia\") { deletePerson(name: $n) }";
    let db = data();
    run(&db, default, &[]).unwrap();
    assert_eq!(stored(&db), people(|person| person.0 != "Mia"));
    run(&db, default, &[("n", "Alix".into())]).unwrap();
    assert_eq!(
        stored(&db),
        people(|person| person.0 != "Mia" && person.0 != "Alix")
    );
}

/// Both were null in silence.
#[test]
fn an_object_and_a_variable_in_a_list_or_an_object_keep_their_values() {
    let db = data();
    let v = || [("v", Value::Int64(2))];
    for (query, params, read, expected) in [
        (
            "mutation { createItem(name: \"a\", m: {k: 1, in: {l: [true]}}) }",
            &[][..],
            "MATCH (i:Item {name: 'a'}) RETURN i.m.k, i.m['in'].l[0] = true",
            "1|Bool(true)",
        ),
        (
            "mutation($v: Int) { createItem(name: \"b\", m: {k: $v, l: [1, $v]}) }",
            &v()[..],
            "MATCH (i:Item {name: 'b'}) RETURN i.m.k, i.m.l[0], i.m.l[1]",
            "2|1|2",
        ),
        (
            "mutation($v: Int) { createItem(name: \"c\", l: [1, $v, {k: $v}]) }",
            &v()[..],
            "MATCH (i:Item {name: 'c'}) RETURN i.l[0], i.l[1], i.l[2].k",
            "1|2|2",
        ),
        (
            "mutation($v: Int) { updateItem(name: \"c\", m: {k: $v}, l: [$v]) }",
            &v()[..],
            "MATCH (i:Item {name: 'c'}) RETURN i.m.k, i.l[0], size(i.l)",
            "2|2|1",
        ),
        (
            "mutation($m: M = {k: 3}) { createItem(name: \"d\", m: $m) }",
            &[][..],
            "MATCH (i:Item {name: 'd'}) RETURN i.m.k",
            "3",
        ),
    ] {
        run(&db, query, params).unwrap_or_else(|error| panic!("`{query}`: {error}"));
        assert_eq!(gql(&db, read), [expected], "`{query}`");
    }
    let query = "query($v: String) { person(name_in: [\"Alix\", $v]) { name } }";
    let given = run(&db, query, &[("v", "Mia".into())]).unwrap();
    assert_eq!(given, ["Alix", "Mia"]);
    // An object filters by its value, as it does in GQL.
    let query = "query($v: Int) { item(m: {k: $v}) { name } }";
    assert_eq!(run(&db, query, &[("v", Value::Int64(3))]).unwrap(), ["d"]);
    assert_eq!(
        run(&db, "{ item(m: {k: 3}) { name } }", &[]).unwrap(),
        ["d"]
    );
}

#[test]
fn a_page_and_an_order_leave_a_count_as_it_is() {
    let db = data();
    for (query, expected) in [
        ("{ personCount(skip: 1) }", &["5"][..]),
        (
            "{ personCount(name: \"Gus\", first: 1, orderBy: {age: ASC}) }",
            &["2"],
        ),
        (
            "{ personAggregate(skip: 1, orderBy: {age: ASC}) { count } }",
            &["5"],
        ),
        // Ordering only aggregates was an internal error.
        ("{ person(orderBy: {name: ASC}) { _count } }", &["5"]),
        (
            "{ person(name: \"Gus\", orderBy: {age: DESC}, first: 1) { _count max_age } }",
            &["2|41"],
        ),
        ("{ person(first: 1) { _count } }", &["5"]),
        ("{ person(skip: 1) { _count } }", &[]),
        // The order of people stays.
        (
            "{ person(orderBy: {age: DESC}, first: 1, name: \"Gus\") { age } }",
            &["41"],
        ),
    ] {
        assert_eq!(run(&db, query, &[]).unwrap(), expected, "`{query}`");
    }
}

/// Over RDF an argument is an exact value, and no term is a list or an object. A null limit
/// is not given there either.
#[cfg(feature = "triple-store")]
#[test]
fn over_rdf_a_list_or_an_object_matches_nobody_and_a_null_limit_is_none() {
    let db = GrafeoDB::new_in_memory();
    let data = "@prefix ex: <http://example.org/> . ex:gus a ex:Person ; ex:name \"Gus\" .";
    db.load_rdf_text(data, grafeo_engine::RdfFormat::Turtle, None)
        .unwrap();
    let session = db.session();
    for (query, expected) in [
        ("{ person(name: \"Gus\") { name } }", 1),
        ("{ person(name: [\"Gus\"]) { name } }", 0),
        ("{ person(name: {is: \"Gus\"}) { name } }", 0),
        (
            "query($v: String = \"Gus\") { person(name: [$v]) { name } }",
            0,
        ),
    ] {
        let result = session.execute_graphql_rdf(query);
        let result = result.unwrap_or_else(|error| panic!("`{query}`: {error}"));
        assert_eq!(result.rows().len(), expected, "`{query}`");
    }
    for name in ["first", "limit", "skip", "offset"] {
        let query = format!("query($n: Int) {{ person({name}: $n) {{ name }} }}");
        let null = HashMap::from([("n".to_string(), Value::Null)]);
        let result = session.execute_graphql_rdf_with_params(&query, null);
        let result = result.unwrap_or_else(|error| panic!("`{query}`: {error}"));
        assert_eq!(result.rows().len(), 1, "`{query}`");
    }
}
