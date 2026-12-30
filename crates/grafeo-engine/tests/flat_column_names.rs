//! A variable or an alias may have any name, also the one a property of
//! another variable would have with an underscore (`a_age` beside `a.age`).
//! The planner gave the column it makes for `a.age` that name, so a query
//! that groups, aggregates or sorts read the one in the place of the other
//! (reported by weeksie in #871 and by Threadwise in #882).
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main flat_column_names::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// Three people whose ages, cities and names sort in different orders, and
/// two edges whose `w` sorts the other way than the ages of their starts.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (alix:P {name: 'Alix', age: 30, city: 'Prague'}), \
         (gus:P {name: 'Gus', age: 40, city: 'Berlin'}), \
         (mia:P {name: 'Mia', age: 20, city: 'Paris'}), \
         (alix)-[:R {w: 1}]->(gus), (gus)-[:R {w: 0}]->(mia)",
    )
    .unwrap();
    db
}

/// The rows of `query`, or its error. Columns are compared by their place, as their names differ.
fn answer(db: &GrafeoDB, language: &str, query: &str) -> Result<Vec<Vec<Value>>, String> {
    db.execute_language(query, language, None)
        .map(|result| result.rows().to_vec())
        .map_err(|error| error.to_string())
}

/// Queries with a variable or an alias `NAME`, beside the property `a.age`
/// (`r.w` in the last ones) that the planner makes a column for.
const QUERIES: [&str; 22] = [
    // A group key, an aggregate's argument, its second one, and both
    "MATCH (a:P) WITH a, -a.age AS NAME RETURN a.age, NAME, count(*) ORDER BY NAME",
    "MATCH (a:P) WITH a, a.name AS NAME RETURN sum(a.age), min(NAME)",
    "MATCH (a:P) WITH a, -a.age AS NAME RETURN collect(a.age), collect(NAME)",
    "MATCH (a:P) WITH a, -a.age AS NAME RETURN count(DISTINCT a.age), max(NAME), min(a.age)",
    "MATCH (a:P) WITH a, a.name AS NAME RETURN a.city, max(a.age), max(NAME) ORDER BY a.city",
    "MATCH (a:P) WITH a, 1 AS NAME WITH a.age AS x, NAME, count(*) AS c RETURN x, c ORDER BY x",
    // A variable of the pattern has the name
    "MATCH (NAME:P)-[:R]->(a:P) RETURN a.age, NAME.name, count(*) ORDER BY a.age",
    "MATCH (NAME:P)-[:R]->(a:P) RETURN NAME.name, a.name ORDER BY a.age",
    "MATCH (NAME:P)-[:R]->(a:P) WITH NAME, a ORDER BY a.age LIMIT 1 RETURN NAME.name, a.name",
    // A sort after a WITH, with and without a LIMIT, also of an expression
    "MATCH (a:P) WITH a, -a.age AS NAME ORDER BY a.age RETURN a.name",
    "MATCH (a:P) WITH a, -a.age AS NAME ORDER BY a.age DESC LIMIT 1 RETURN a.name",
    "MATCH (a:P) WITH a.name AS name, -a.age AS NAME ORDER BY a.age LIMIT 2 RETURN name",
    "MATCH (a:P) WITH a, -a.age AS NAME ORDER BY NAME, a.age RETURN a.name",
    "MATCH (a:P) WITH a, -a.age AS NAME ORDER BY a.age + 1 LIMIT 1 RETURN a.name",
    // A sort after a RETURN
    "MATCH (a:P) RETURN a.name, -a.age AS NAME ORDER BY a.age",
    "MATCH (a:P) RETURN a.name, -a.age AS NAME ORDER BY a.age LIMIT 1",
    "MATCH (a:P) RETURN a, -a.age AS NAME, a.name AS name ORDER BY a.age LIMIT 1",
    "MATCH (a:P) RETURN DISTINCT a, a.name AS NAME ORDER BY a.age LIMIT 2",
    "MATCH (a:P) RETURN a.age AS NAME, a.name AS name ORDER BY a.age DESC LIMIT 2",
    "MATCH (a:P) RETURN a.age AS NAME, count(*) AS c ORDER BY a.age DESC",
    // A property of an edge
    "MATCH (a:P)-[r:R]->() WITH a, r, -r.w AS NAME ORDER BY r.w LIMIT 1 RETURN a.name",
    "MATCH (a:P)-[r:R]->() WITH a, r, a.name AS NAME RETURN r.w, NAME, count(*) ORDER BY r.w",
];

#[test]
fn a_query_gives_the_same_rows_whatever_its_variable_is_called() {
    let db = people();
    for language in ["gql", "cypher"] {
        for query in QUERIES {
            let flat = if query.contains("[r:R]") {
                "r_w"
            } else {
                "a_age"
            };
            let expected = answer(&db, language, &query.replace("NAME", "other"));
            assert!(
                expected.as_ref().is_ok_and(|rows| !rows.is_empty()),
                "{language} `{query}`: {expected:?}"
            );
            let query = query.replace("NAME", flat);
            assert_eq!(
                answer(&db, language, &query),
                expected,
                "{language} `{query}`"
            );
        }
    }
}

/// Also with the prefix the planner gives its own columns.
#[test]
fn a_variable_may_have_the_prefix_of_the_planners_columns() {
    let db = people();
    for language in ["gql", "cypher"] {
        for name in ["`__expr_`", "`__expr_a_age`", "`__expr_aage`"] {
            let query = format!(
                "MATCH (a:P) WITH a, -a.age AS {name} ORDER BY a.age LIMIT 1 RETURN a.name"
            );
            assert_eq!(
                answer(&db, language, &query),
                Ok(vec![vec![Value::from("Mia")]]),
                "{language} `{query}`"
            );
        }
    }
}

/// The names of the planner's columns hold a NUL, which nothing shows: not
/// the columns of a result, nor a plan.
#[test]
fn a_plan_and_a_result_do_not_show_the_planners_names() {
    let db = people();
    for language in ["gql", "cypher"] {
        for query in [
            "MATCH (a:P) RETURN a.name AS name ORDER BY a.age LIMIT 1",
            "MATCH (a:P) RETURN a.name AS name, a.city AS city ORDER BY a.age + 1, a.name",
            "MATCH (a:P) WITH a ORDER BY a.age RETURN a.city, sum(a.age + 1) AS total",
        ] {
            for before in ["", "EXPLAIN ", "PROFILE "] {
                let query = format!("{before}{query}");
                let result = db
                    .execute_language(&query, language, None)
                    .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
                let shown = format!("{:?} {:?}", result.columns, result.rows());
                assert!(
                    !shown.contains("\\0") && !shown.contains("__expr_"),
                    "{language} `{query}`: {shown}"
                );
            }
        }
    }
}
