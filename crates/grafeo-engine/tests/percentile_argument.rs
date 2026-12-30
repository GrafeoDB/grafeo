//! The percentile of `percentileDisc` and `percentileCont` (GQL and SQL/PGQ
//! `percentile_disc`, `percentile_cont`) is a literal, a parameter or an
//! expression of them, the same for every row, and a number from 0 to 1
//! (openCypher TCK 2024.3 Aggregation6). Anything but a number literal used
//! to become the median, and a literal outside 0 to 1 was moved to its end.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main percentile_argument::
//! ```

#![cfg(all(feature = "cypher", feature = "gql"))]

use std::collections::HashMap;

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// Three nodes with `price` 10.0, 20.0 and 30.0.
fn database() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute_cypher("CREATE (:P {price: 10.0}), (:P {price: 20.0}), (:P {price: 30.0})")
        .unwrap();
    db
}

fn run(
    db: &GrafeoDB,
    language: &str,
    query: &str,
    params: &[(&str, Value)],
) -> grafeo_common::utils::error::Result<Vec<Vec<Value>>> {
    let params: HashMap<String, Value> = params
        .iter()
        .map(|(name, value)| ((*name).to_string(), value.clone()))
        .collect();
    let result = match language {
        "gql" => db.execute_with_params(query, params),
        #[cfg(feature = "sql-pgq")]
        "sql" => db.execute_sql_with_params(query, params),
        _ => db.execute_cypher_with_params(query, params),
    }?;
    Ok(result.rows().to_vec())
}

fn value(db: &GrafeoDB, language: &str, query: &str, params: &[(&str, Value)]) -> Value {
    let rows = run(db, language, query, params)
        .unwrap_or_else(|error| panic!("{language}: {query} {params:?}: {error}"));
    assert_eq!(rows.len(), 1, "{language}: {query} {params:?}: {rows:?}");
    rows[0][0].clone()
}

fn status(db: &GrafeoDB, language: &str, query: &str, params: &[(&str, Value)]) -> String {
    let error = run(db, language, query, params)
        .expect_err(&format!("{language}: {query} {params:?} should fail"));
    grafeo_common::utils::gqlstatus::GqlStatus::from(&error)
        .as_str()
        .to_string()
}

const CYPHER_DISC: &str = "MATCH (n:P) RETURN percentileDisc(n.price, $p) AS p";
const CYPHER_CONT: &str = "MATCH (n:P) RETURN percentileCont(n.price, $p) AS p";
const GQL_DISC: &str = "MATCH (n:P) RETURN percentile_disc(n.price, $p) AS p";
const GQL_CONT: &str = "MATCH (n:P) RETURN percentile_cont(n.price, $p) AS p";

/// A parameter is the percentile, in Cypher and GQL, at both ends and inside
/// (TCK Aggregation6 [1] and [2]: 0.0 and 1.0 gave the median).
#[test]
fn a_parameter_is_the_percentile() {
    let db = database();
    for (language, query) in [
        ("cypher", CYPHER_DISC),
        ("cypher", CYPHER_CONT),
        ("gql", GQL_DISC),
        ("gql", GQL_CONT),
    ] {
        for (percentile, expected) in [
            (Value::Float64(0.0), 10.0),
            (Value::Float64(0.5), 20.0),
            (Value::Float64(1.0), 30.0),
            (Value::Int64(0), 10.0),
            (Value::Int64(1), 30.0),
            (
                Value::Float64(0.75),
                match query {
                    // Two of three values are less than three quarters of them
                    CYPHER_DISC => 30.0,
                    // Position 1 + 0.75 * 2, cut off
                    GQL_DISC => 20.0,
                    _ => 25.0,
                },
            ),
        ] {
            assert_eq!(
                value(&db, language, query, &[("p", percentile.clone())]),
                Value::Float64(expected),
                "{language}: {query} with {percentile:?}"
            );
        }
    }
}

/// The discrete percentile `v` of integers: one of them, and in GQL a float.
fn number(language: &str, v: i32) -> Value {
    if language == "gql" {
        Value::Float64(f64::from(v))
    } else {
        Value::Int64(i64::from(v))
    }
}

/// The discrete percentile is the first value that reaches the share in Cypher and SQL/PGQ
/// (ISO/IEC 9075-2), and the value at position `1 + p * (n - 1)`, cut off, in GQL (ISO/IEC
/// 39075, 20.9), for groups as for all rows. The `DELETE` after it reads that value.
///
/// Reported by weeksie in #878.
#[test]
fn a_discrete_percentile_follows_the_rule_of_the_language() {
    let db = GrafeoDB::new_in_memory();
    let groups = [("1", 1), ("2", 2), ("3", 3), ("4", 4), ("5", 5)];
    for (g, count) in groups {
        db.execute(&format!(
            "FOR x IN range(1, {count}) INSERT (:N {{x: x, g: '{g}'}})"
        ))
        .unwrap();
    }
    // Per percentile the value of the groups of one to five values, first SQL's, then GQL's
    for (percentile, reached, cut_off) in [
        ("0", [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        ("0.0", [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        ("0.2", [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        ("0.21", [1, 1, 1, 1, 2], [1, 1, 1, 1, 1]),
        ("0.25", [1, 1, 1, 1, 2], [1, 1, 1, 1, 2]),
        ("0.5", [1, 1, 2, 2, 3], [1, 1, 2, 2, 3]),
        ("0.51", [1, 2, 2, 3, 3], [1, 1, 2, 2, 3]),
        ("0.7", [1, 2, 3, 3, 4], [1, 1, 2, 3, 3]),
        ("0.9", [1, 2, 3, 4, 5], [1, 1, 2, 3, 4]),
        ("1", [1, 2, 3, 4, 5], [1, 2, 3, 4, 5]),
        ("1.0", [1, 2, 3, 4, 5], [1, 2, 3, 4, 5]),
    ] {
        for (language, query, expected) in [
            (
                "gql",
                "MATCH (n:N) RETURN n.g AS g, percentile_disc(n.x, @) AS v ORDER BY g",
                cut_off,
            ),
            (
                "cypher",
                "MATCH (n:N) RETURN n.g AS g, percentileDisc(n.x, @) AS v ORDER BY g",
                reached,
            ),
            #[cfg(feature = "sql-pgq")]
            (
                "sql",
                "SELECT g, PERCENTILE_DISC(x, @) AS v FROM GRAPH_TABLE (MATCH (n:N) \
                 COLUMNS (n.g AS g, n.x AS x)) AS t GROUP BY g ORDER BY g",
                reached,
            ),
        ] {
            let query = query.replace('@', percentile);
            let found = run(&db, language, &query, &[]).unwrap();
            let wanted: Vec<Vec<Value>> = groups
                .iter()
                .zip(expected)
                .map(|((g, _), v)| vec![Value::from(*g), number(language, v)])
                .collect();
            assert_eq!(found, wanted, "{language}: {query}");
        }
        for (language, function, expected) in [
            ("gql", "percentile_disc", cut_off),
            ("cypher", "percentileDisc", reached),
        ] {
            let query = format!("MATCH (n:N {{g: '5'}}) RETURN {function}(n.x, {percentile}) AS v");
            assert_eq!(
                value(&db, language, &query, &[]),
                number(language, expected[4]),
                "{language}: {query}"
            );
        }
    }
    // The fifth value goes in GQL, whose 0.9 is the fourth; no other is above Cypher's
    let count = |language: &str| {
        let query = "MATCH (n:N {g: '5'}) RETURN count(*) AS c";
        value(&db, language, query, &[])
    };
    db.execute_cypher(
        "MATCH (n:N {g: '5'}) WITH percentileDisc(n.x, 0.9) AS cut \
         MATCH (m:N {g: '5'}) WHERE m.x > cut DETACH DELETE m",
    )
    .unwrap();
    assert_eq!(count("cypher"), Value::Int64(5));
    db.execute(
        "MATCH (n:N {g: '5'}) WITH percentile_disc(n.x, 0.9) AS cut \
         MATCH (m:N {g: '5'}) WHERE m.x > cut DETACH DELETE m",
    )
    .unwrap();
    assert_eq!(count("gql"), Value::Int64(4));
}

/// The discrete percentile is one of the values in Cypher and SQL/PGQ (openCypher 9: "either
/// an Integer or a Float, depending on the values"): an integer past 2^53 is itself, finds its
/// node, can be stored, and indexes a list. GQL's is a float (ISO/IEC 39075, 20.9).
#[test]
fn a_discrete_percentile_of_integers_is_an_integer() {
    let db = GrafeoDB::new_in_memory();
    let big = |more: i64| Value::Int64((1 << 53) + more);
    db.execute_cypher(
        "CREATE (:B {v: 9007199254740993}), (:B {v: 9007199254740995}), (:B {v: 9007199254740997})",
    )
    .unwrap();
    let cypher = |query: &str| run(&db, "cypher", query, &[]).unwrap();
    let median = "MATCH (n:B) WITH percentileDisc(n.v, 0.5) AS p";
    assert_eq!(cypher(&format!("{median} RETURN p")), [[big(3)]]);
    for distinct in ["", "DISTINCT "] {
        let query = format!("MATCH (n:B) RETURN percentileDisc({distinct}n.v, 0.1) AS p");
        assert_eq!(cypher(&query), [[big(1)]], "{query}");
    }
    let found = format!("{median} MATCH (m:B) WHERE m.v = p SET m.median = p RETURN m.v AS v");
    assert_eq!(cypher(&found), [[big(3)]]);
    assert_eq!(
        cypher(
            "MATCH (n:B) WHERE n.median IS NOT NULL RETURN n.v = n.median AS same, n.median AS m"
        ),
        [[Value::Bool(true), big(3)]]
    );
    // Arithmetic and a list index take it as the integer it is
    assert_eq!(
        cypher(
            "UNWIND [1, 2, 3, 4, 5] AS x WITH percentileDisc(x, 0.5) AS p \
             RETURN p, p / 2 AS half, p / 2.0 AS exact, [10, 20, 30, 40][p] AS item"
        ),
        [[
            Value::Int64(3),
            Value::Int64(1),
            Value::Float64(1.5),
            Value::Int64(40)
        ]]
    );
    assert_eq!(
        cypher(
            "UNWIND [3, 1.5, 2] AS x RETURN percentileDisc(x, 0) AS low, \
             percentileDisc(x, 0.5) AS mid, percentileDisc(x, 1) AS high"
        ),
        [[Value::Float64(1.5), Value::Int64(2), Value::Int64(3)]]
    );
    // The largest group first, sorted by the percentile
    assert_eq!(
        cypher(
            "UNWIND [['a', 1], ['a', 2.5], ['b', 7]] AS r \
             RETURN r[0] AS g, percentileDisc(r[1], 1) AS p ORDER BY p DESC"
        ),
        [
            [Value::from("b"), Value::Int64(7)],
            [Value::from("a"), Value::Float64(2.5)]
        ]
    );
    assert_eq!(
        cypher("UNWIND [] AS x RETURN percentileDisc(x, 0.5) AS p"),
        [[Value::Null]]
    );
    // percentileCont stays a float
    assert_eq!(
        cypher("UNWIND [1, 2, 3] AS x RETURN percentileCont(x, 0.5) AS p"),
        [[Value::Float64(2.0)]]
    );
    #[cfg(feature = "sql-pgq")]
    assert_eq!(
        run(
            &db,
            "sql",
            "SELECT PERCENTILE_DISC(v, 0.5) AS p FROM GRAPH_TABLE (MATCH (n:B) COLUMNS (n.v AS v))",
            &[]
        )
        .unwrap(),
        [[big(3)]]
    );
    assert_eq!(
        value(
            &db,
            "gql",
            "FOR x IN [1, 2, 3] RETURN percentile_disc(x, 0.5) AS p",
            &[]
        ),
        Value::Float64(2.0)
    );
}

/// A group variable's percentile has GQL's rule too.
#[test]
fn a_discrete_percentile_over_the_edges_of_a_path_is_gqls() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:S {k: 0})-[:R {w: 1}]->(:M)-[:R {w: 2}]->(:M)-[:R {w: 3}]->(:M)\
         -[:R {w: 4}]->(:M)-[:R {w: 5}]->(:T)",
    )
    .unwrap();
    let query = "MATCH (s:S)-[e:R]->{5}(t:T) RETURN percentile_disc(e.w, 0.9) AS v";
    assert_eq!(value(&db, "gql", query, &[]), Value::Float64(4.0));
}

/// A literal at either end, and an expression of literals and parameters.
#[test]
fn a_literal_or_an_expression_of_constants_is_the_percentile() {
    let db = database();
    for (language, query, params, expected) in [
        (
            "cypher",
            "MATCH (n:P) RETURN percentileDisc(n.price, 0) AS p",
            vec![],
            10.0,
        ),
        (
            "cypher",
            "MATCH (n:P) RETURN percentileDisc(n.price, 1.0) AS p",
            vec![],
            30.0,
        ),
        (
            "gql",
            "MATCH (n:P) RETURN percentile_cont(n.price, 1) AS p",
            vec![],
            30.0,
        ),
        (
            "gql",
            "MATCH (n:P) RETURN percentile_cont(n.price, 0.0) AS p",
            vec![],
            10.0,
        ),
        (
            "cypher",
            "MATCH (n:P) RETURN percentileCont(n.price, $p / 4.0) AS p",
            vec![("p", Value::Int64(1))],
            15.0,
        ),
        (
            "gql",
            "MATCH (n:P) RETURN percentile_disc(n.price, 1 - $p) AS p",
            vec![("p", Value::Float64(0.0))],
            30.0,
        ),
    ] {
        assert_eq!(
            value(&db, language, query, &params),
            Value::Float64(expected),
            "{language}: {query}"
        );
    }
}

/// A percentile that reads the rows is refused before the statement runs
/// (42000), even where every row would give the same number.
#[test]
fn a_percentile_that_reads_the_rows_is_refused() {
    let db = database();
    for (language, query) in [
        (
            "cypher",
            "MATCH (n:P) RETURN percentileDisc(n.price, n.price / 100) AS p",
        ),
        (
            "cypher",
            "MATCH (n:P) WITH n, 0.5 AS half RETURN percentileCont(n.price, half) AS p",
        ),
        (
            "gql",
            "MATCH (n:P) RETURN percentile_disc(n.price, n.price / 100) AS p",
        ),
    ] {
        assert_eq!(
            status(&db, language, query, &[]),
            "42000",
            "{language}: {query}"
        );
    }
}

/// A percentile outside 0 to 1 is 22003, a null or no number 22G03, as a
/// literal and as a parameter (TCK Aggregation6 [3] and [4]); none is moved
/// to the nearest end.
#[test]
fn a_percentile_outside_zero_to_one_or_no_number_is_refused() {
    let db = database();
    for (language, query) in [
        ("cypher", CYPHER_DISC),
        ("cypher", CYPHER_CONT),
        ("gql", GQL_DISC),
        ("gql", GQL_CONT),
    ] {
        for (percentile, expected) in [
            (Value::Float64(1.5), "22003"),
            (Value::Float64(-0.1), "22003"),
            (Value::Float64(1.1), "22003"),
            (Value::Int64(1000), "22003"),
            (Value::Int64(-1), "22003"),
            (Value::Float64(f64::NAN), "22003"),
            (Value::Null, "22G03"),
            (Value::from("half"), "22G03"),
        ] {
            assert_eq!(
                status(&db, language, query, &[("p", percentile.clone())]),
                expected,
                "{language}: {query} with {percentile:?}"
            );
        }
    }
    for (language, query, expected) in [
        (
            "cypher",
            "MATCH (n:P) RETURN percentileDisc(n.price, 1.5) AS p",
            "22003",
        ),
        (
            "cypher",
            "MATCH (n:P) RETURN percentileCont(n.price, -0.1) AS p",
            "22003",
        ),
        (
            "gql",
            "MATCH (n:P) RETURN percentile_disc(n.price, 1.5) AS p",
            "22003",
        ),
        (
            "gql",
            "MATCH (n:P) RETURN percentile_cont(n.price, -0.1) AS p",
            "22003",
        ),
        (
            "cypher",
            "MATCH (n:P) RETURN percentileDisc(n.price, null) AS p",
            "22G03",
        ),
        (
            "gql",
            "MATCH (n:P) RETURN percentile_cont(n.price, NULL) AS p",
            "22G03",
        ),
    ] {
        assert_eq!(
            status(&db, language, query, &[]),
            expected,
            "{language}: {query}"
        );
    }
}

/// SQL/PGQ reads a parameter as the percentile too, and refuses one
/// outside 0 to 1.
#[cfg(feature = "sql-pgq")]
#[test]
fn sql_pgq_takes_a_parameter_as_the_percentile() {
    let db = database();
    let query = "SELECT PERCENTILE_DISC(price, $p) AS p \
                 FROM GRAPH_TABLE (MATCH (n:P) COLUMNS (n.price AS price))";
    assert_eq!(
        value(&db, "sql", query, &[("p", Value::Float64(0.0))]),
        Value::Float64(10.0)
    );
    assert_eq!(
        value(&db, "sql", query, &[("p", Value::Float64(1.0))]),
        Value::Float64(30.0)
    );
    assert_eq!(
        status(&db, "sql", query, &[("p", Value::Float64(1.5))]),
        "22003"
    );
}
