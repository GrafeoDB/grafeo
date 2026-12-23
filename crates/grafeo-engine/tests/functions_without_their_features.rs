//! Functions and operators that need a feature this build may not have: a
//! regular expression match (`=~`) and LIKE need `regex` or `regex-lite`,
//! `text_score` and `text_match` need `text-index`, `point`, `distance` and
//! `withinBBox` need `spatial`, and Cypher's own temporal constructors
//! (`openCypher.date`) need `cypher`. Without the feature a query that uses one is
//! an error that says what the build lacks, before any row is read; it used
//! to be null for every row, so a WHERE kept none. With the feature, the text
//! functions also need a text index on the property (#308). A stored point and
//! its components need no feature (#534).
//!
//! ```bash
//! cargo test -p grafeo-engine --no-default-features --features lpg,gql,grafeo-file \
//!     --test functions_without_their_features
//! cargo test -p grafeo-engine --all-features --test functions_without_their_features
//! ```

#![cfg(feature = "gql")]

use std::collections::HashMap;

use grafeo_common::types::{Point, Value};
use grafeo_common::utils::error::Result;
use grafeo_engine::GrafeoDB;
use grafeo_engine::database::QueryResult;

/// Two directories.
fn directories() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Directory {path: 'src/tests'}), (:Directory {path: 'src/app'})")
        .unwrap();
    db
}

/// The number of rows of `result`, which must not be an error.
#[cfg(any(feature = "regex", feature = "regex-lite", feature = "text-index"))]
fn row_count(query: &str, result: Result<QueryResult>) -> usize {
    result
        .unwrap_or_else(|error| panic!("{query}: {error}"))
        .rows()
        .len()
}

/// The message of `result`'s error.
fn error_of(query: &str, result: Result<QueryResult>) -> String {
    match result {
        Ok(rows) => panic!("{query}: expected an error, got {:?}", rows.rows()),
        Err(error) => error.to_string(),
    }
}

/// Queries with a regular expression match or a LIKE pattern.
const PATTERN_QUERIES: &[&str] = &[
    "MATCH (d:Directory) WHERE d.path =~ '.*test.*' RETURN d.path",
    "MATCH (d:Directory) RETURN d.path =~ 'src/.*' AS in_src",
    "MATCH (d:Directory) WHERE d.path LIKE '%test%' RETURN d.path",
];

#[cfg(not(any(feature = "regex", feature = "regex-lite")))]
#[test]
fn a_pattern_match_without_regex_says_the_build_has_none() {
    let db = directories();
    for query in PATTERN_QUERIES {
        let error = error_of(query, db.execute(query));
        assert!(
            error.contains("this build has no regular expressions")
                && error.contains("'regex'")
                && error.contains("'regex-lite'"),
            "{query}: {error}"
        );
    }
}

#[cfg(any(feature = "regex", feature = "regex-lite"))]
#[test]
fn a_pattern_match_with_regex_runs() {
    let db = directories();
    let counts: Vec<usize> = PATTERN_QUERIES
        .iter()
        .map(|query| row_count(query, db.execute(query)))
        .collect();
    assert_eq!(counts, [1, 2, 1]);
}

/// Queries that call a point function, each with its name.
const POINT_QUERIES: &[(&str, &str)] = &[
    ("point", "RETURN point({x: 1, y: 2}) AS p"),
    (
        "distance",
        "MATCH (s:Stop) RETURN distance(s.loc, s.loc) AS d",
    ),
    (
        "withinBBox",
        "MATCH (s:Stop) WHERE withinBBox(s.loc, s.loc, s.loc) RETURN s.loc",
    ),
];

/// A stop at a point, given as a parameter.
fn stop() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    let at = Value::Point(Point::wgs84(4.9041, 52.3676).unwrap());
    db.execute_with_params(
        "INSERT (:Stop {loc: $at})",
        HashMap::from([("at".to_string(), at)]),
    )
    .unwrap();
    db
}

/// `spatial` is the functions only: every build stores a point, gives it back
/// and reads its components.
#[test]
fn a_stored_point_and_its_components_need_no_feature() {
    let db = stop();
    let result = db
        .execute(
            "MATCH (s:Stop) WHERE s.loc.latitude > 52 \
             RETURN s.loc, s.loc.x, s.loc.longitude, s.loc['srid'], s.loc.height",
        )
        .unwrap();
    assert_eq!(
        result.rows(),
        [vec![
            Value::Point(Point::wgs84(4.9041, 52.3676).unwrap()),
            Value::Float64(4.9041),
            Value::Float64(4.9041),
            Value::Int64(4326),
            Value::Null,
        ]]
    );
}

#[cfg(not(feature = "spatial"))]
#[test]
fn a_point_function_without_spatial_says_the_build_lacks_it() {
    let db = stop();
    for (function, query) in POINT_QUERIES {
        let error = error_of(query, db.execute(query));
        assert!(
            error.contains(&format!(
                "Function '{function}' is not available in this build"
            )) && error.contains("'spatial'"),
            "{query}: {error}"
        );
    }
}

#[cfg(feature = "spatial")]
#[test]
fn a_point_function_with_spatial_runs() {
    let db = stop();
    for (function, query) in POINT_QUERIES {
        let result = db.execute(query);
        assert!(result.is_ok(), "{function}: {:?}", result.err());
        assert_eq!(result.unwrap().rows().len(), 1, "{function}");
    }
}

/// Cypher's own temporal constructors, each with a text only they read. GQL
/// reads such a name in backquotes.
const CYPHER_CONSTRUCTORS: &[(&str, &str, &str)] = &[
    ("openCypher.date", "2015-W30-2", "2015-07-21"),
    ("openCypher.localtime", "2140", "21:40:00"),
    ("openCypher.time", "2140-02", "21:40:00-02:00"),
    (
        "openCypher.localdatetime",
        "2015202T21",
        "2015-07-21T21:00:00",
    ),
    (
        "openCypher.datetime",
        "20150721T21Z",
        "2015-07-21T21:00:00Z",
    ),
    ("openCypher.duration", "P2.5W", "P17DT12H"),
];

#[test]
fn a_temporal_constructor_of_cypher_needs_cypher() {
    let db = GrafeoDB::new_in_memory();
    for (function, text, expected) in CYPHER_CONSTRUCTORS {
        let query = format!("RETURN CAST(`{function}`('{text}') AS STRING) AS t");
        let result = db.execute(&query);
        if cfg!(feature = "cypher") {
            assert_eq!(
                result.unwrap().rows()[0][0],
                Value::from(*expected),
                "{query}"
            );
            continue;
        }
        let error = error_of(&query, result);
        assert!(
            error.contains(&format!(
                "Function '{function}' is not available in this build"
            )) && error.contains("'cypher'"),
            "{query}: {error}"
        );
    }
}

/// GQL calls openCypher's dotted functions by their names in backquotes, in
/// a build with Cypher or without it.
#[test]
fn a_dotted_temporal_function_in_backquotes_needs_no_feature() {
    let db = GrafeoDB::new_in_memory();
    for (call, expected) in [
        ("`date.truncate`('month', DATE '2024-05-17')", "2024-05-01"),
        (
            "`duration.between`(DATE '2024-05-17', DATE '2024-06-18')",
            "P1M1D",
        ),
    ] {
        let query = format!("RETURN CAST({call} AS STRING) AS t");
        let result = db.execute(&query).unwrap();
        assert_eq!(result.rows()[0][0], Value::from(expected), "{query}");
    }
}

/// What GQL and Cypher share needs no feature: a map's fields, a text.
#[test]
fn a_temporal_constructor_of_gql_needs_no_feature() {
    let db = GrafeoDB::new_in_memory();
    let query = "RETURN CAST(date({year: 2020, week: 53}) AS STRING) AS a, \
                 CAST(localtime('12:00:00+01:00') AS STRING) AS b";
    assert_eq!(
        db.execute(query).unwrap().rows(),
        [["2020-12-28", "12:00:00"].map(Value::from).to_vec()]
    );
}

/// Queries that call a text search function.
const TEXT_QUERIES: &[&str] = &[
    "MATCH (d:Directory) RETURN text_score(d.path, 'tests') AS score",
    "MATCH (d:Directory) WHERE text_match(d.path, 'tests') RETURN d.path",
];

#[cfg(not(feature = "text-index"))]
#[test]
fn a_text_function_without_text_index_says_the_build_lacks_it() {
    let db = directories();
    for (query, function) in TEXT_QUERIES.iter().zip(["text_score", "text_match"]) {
        let error = error_of(query, db.execute(query));
        assert!(
            error.contains(&format!(
                "Function '{function}' is not available in this build"
            )) && error.contains("'text-index'"),
            "{query}: {error}"
        );
    }
}

#[cfg(feature = "text-index")]
#[test]
fn a_text_function_with_text_index_runs() {
    let db = directories();
    db.create_text_index("Directory", "path").unwrap();
    let counts: Vec<usize> = TEXT_QUERIES
        .iter()
        .map(|query| row_count(query, db.execute(query)))
        .collect();
    assert_eq!(counts, [2, 1], "a score per directory, one match");
}

#[cfg(feature = "text-index")]
#[test]
fn a_text_function_without_a_text_index_says_to_create_one() {
    let db = directories();
    for (query, function) in TEXT_QUERIES.iter().zip(["text_score", "text_match"]) {
        let error = error_of(query, db.execute(query));
        assert!(
            error.contains(&format!(
                "{function}(d.path, ...) needs a text index on 'path'"
            )) && error.contains("USING TEXT"),
            "{query}: {error}"
        );
    }
}
