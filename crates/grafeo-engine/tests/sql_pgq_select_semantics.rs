//! SQL/PGQ (SQL:2023 GRAPH_TABLE) semantics of a SELECT: the property map of
//! every element of a pattern filters it, and LIMIT and OFFSET cut the rows of
//! the query after GROUP BY, HAVING, DISTINCT and ORDER BY.
//!
//! Run with:
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main sql_pgq_select_semantics::
//! ```

#![cfg(feature = "sql-pgq")]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// Alix knows Gus (since 3) and Vincent (since 19); Gus knows Mia (since 3);
/// Vincent knows Jules (since 88); Mia knows Jules (since 3).
fn friends() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    session
        .execute(
            "INSERT (alix:Person {name: 'Alix', city: 'Amsterdam'}), \
                    (gus:Person {name: 'Gus', city: 'Berlin'}), \
                    (vincent:Person {name: 'Vincent', city: 'Paris'}), \
                    (mia:Person {name: 'Mia', city: 'Prague'}), \
                    (jules:Person {name: 'Jules', city: 'Amsterdam'}), \
                    (alix)-[:KNOWS {since: 3}]->(gus), \
                    (alix)-[:KNOWS {since: 19}]->(vincent), \
                    (gus)-[:KNOWS {since: 3}]->(mia), \
                    (vincent)-[:KNOWS {since: 88}]->(jules), \
                    (mia)-[:KNOWS {since: 3}]->(jules)",
        )
        .unwrap();
    db
}

/// Four people: one in Amsterdam, two in Berlin, one in Paris.
fn cities() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    session
        .execute(
            "INSERT (:Person {name: 'Alix', city: 'Amsterdam'}), \
                    (:Person {name: 'Gus', city: 'Berlin'}), \
                    (:Person {name: 'Vincent', city: 'Berlin'}), \
                    (:Person {name: 'Mia', city: 'Paris'})",
        )
        .unwrap();
    db
}

fn rows(db: &GrafeoDB, query: &str) -> Vec<Vec<Value>> {
    db.session()
        .execute_sql(query)
        .unwrap_or_else(|error| panic!("{query}: {error}"))
        .rows()
        .to_vec()
}

/// The first column of every row, sorted.
fn sorted_names(db: &GrafeoDB, query: &str) -> Vec<String> {
    let mut names: Vec<String> = rows(db, query)
        .into_iter()
        .map(|row| match &row[0] {
            Value::String(name) => name.to_string(),
            Value::Null => "null".to_string(),
            other => panic!("{query}: expected a name, got {other:?}"),
        })
        .collect();
    names.sort();
    names
}

fn text(value: &str) -> Value {
    Value::String(value.into())
}

// ============================================================================
// Property maps on every element of a pattern
// ============================================================================
//
// SQL/PGQ (ISO/IEC 9075-16:2023) takes its element patterns from GQL: a
// property map `{k: v}` on an element pattern is a predicate on that element
// (ISO/IEC 39075:2024 16.7 <path pattern expression>, the <element property
// specification> of an <element pattern>: `x.k = v` for each pair), whichever
// element of the path it stands on.

#[test]
fn a_property_map_on_the_second_node_filters_it() {
    let db = friends();
    assert_eq!(
        sorted_names(
            &db,
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person {name: 'Alix'})-[:KNOWS]->(b:Person {name: 'Gus'})
                COLUMNS (b.name AS name))"
        ),
        ["Gus"],
        "the map on b keeps only Gus, as `WHERE b.name = 'Gus'` does"
    );
    assert_eq!(
        sorted_names(
            &db,
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person {name: 'Alix'})-[:KNOWS]->({city: 'Paris'})
                COLUMNS (a.name AS name))"
        ),
        ["Alix"],
        "an anonymous node with a map filters too: Alix knows one person in Paris"
    );
}

#[test]
fn a_property_map_on_a_third_node_filters_it() {
    let db = friends();
    assert_eq!(
        sorted_names(
            &db,
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person {name: 'Alix'})-[:KNOWS]->(b)-[:KNOWS]->(c:Person {name: 'Jules'})
                COLUMNS (b.name AS via))"
        ),
        ["Vincent"],
        "only the walk through Vincent ends at Jules in two hops"
    );
}

#[test]
fn a_property_map_on_an_edge_filters_it() {
    let db = friends();
    assert_eq!(
        sorted_names(
            &db,
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person {name: 'Alix'})-[e:KNOWS {since: 19}]->(b)
                COLUMNS (b.name AS name))"
        ),
        ["Vincent"],
        "a named edge with a map"
    );
    assert_eq!(
        sorted_names(
            &db,
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person {name: 'Alix'})-[:KNOWS {since: 3}]->(b)
                COLUMNS (b.name AS name))"
        ),
        ["Gus"],
        "an anonymous edge with a map"
    );
}

#[test]
fn a_property_map_on_the_end_of_a_variable_length_edge_filters_it() {
    let db = friends();
    assert_eq!(
        sorted_names(
            &db,
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person {name: 'Alix'})-[:KNOWS*1..3]->(b:Person {name: 'Jules'})
                COLUMNS (b.name AS name))"
        ),
        ["Jules", "Jules"],
        "two walks reach Jules (through Vincent, and through Gus and Mia); \
         the other people Alix reaches are left out"
    );
}

#[test]
fn a_property_map_on_a_variable_length_edge_holds_for_every_edge_of_the_walk() {
    let db = friends();
    for edge in ["e:KNOWS*1..3 {since: 3}", ":KNOWS*1..3 {since: 3}"] {
        let query = format!(
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person {{name: 'Alix'}})-[{edge}]->(b)
                COLUMNS (b.name AS name))"
        );
        assert_eq!(
            sorted_names(&db, &query),
            ["Gus", "Jules", "Mia"],
            "{edge}: the walks of edges since 3 only (Alix, Gus, Mia, Jules); \
             the edges since 19 and 88 break the walks through Vincent"
        );
    }
}

#[test]
fn a_property_map_on_a_later_node_takes_a_parameter() {
    let db = friends();
    let params = std::collections::HashMap::from([("city".to_string(), text("Prague"))]);
    let result = db
        .session()
        .execute_sql_with_params(
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person {name: 'Alix'})-[:KNOWS*1..2]->(b:Person {city: $city})
                COLUMNS (b.name AS name))",
            params,
        )
        .unwrap();
    assert_eq!(result.rows(), [vec![text("Mia")]]);
}

#[test]
fn a_property_map_in_an_optional_match_filters_only_the_optional_part() {
    let db = friends();
    assert_eq!(
        sorted_names(
            &db,
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person {name: 'Alix'})
                OPTIONAL MATCH (a)-[:KNOWS]->(b:Person {city: 'Berlin'})
                COLUMNS (b.name AS name))"
        ),
        ["Gus"],
        "Alix knows one person in Berlin"
    );
    assert_eq!(
        sorted_names(
            &db,
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person {name: 'Alix'})
                OPTIONAL MATCH (a)-[:KNOWS]->(b:Person {city: 'Prague'})
                COLUMNS (b.name AS name))"
        ),
        ["null"],
        "nobody Alix knows lives in Prague: the optional part is null and Alix's row stays"
    );
}

// ============================================================================
// LIMIT and OFFSET after GROUP BY, HAVING, DISTINCT and ORDER BY
// ============================================================================
//
// ISO/IEC 9075-2 <query expression>: the <order by clause>, <result offset
// clause> and <fetch first clause> (LIMIT) apply to the rows of the <query
// specification>, which are the rows after its FROM, WHERE, GROUP BY, HAVING
// and SELECT (with DISTINCT). Cutting the GRAPH_TABLE rows first splits
// groups and drops rows that DISTINCT would have kept.

#[test]
fn limit_cuts_the_groups_not_the_rows_they_are_built_from() {
    let db = cities();
    assert_eq!(
        rows(
            &db,
            "SELECT city, COUNT(*) AS n FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.city AS city))
             GROUP BY city ORDER BY city LIMIT 3"
        ),
        [
            vec![text("Amsterdam"), Value::Int64(1)],
            vec![text("Berlin"), Value::Int64(2)],
            vec![text("Paris"), Value::Int64(1)],
        ]
    );
    assert_eq!(
        rows(
            &db,
            "SELECT city, COUNT(*) AS n FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.city AS city))
             GROUP BY city ORDER BY n DESC LIMIT 1"
        ),
        [vec![text("Berlin"), Value::Int64(2)]],
        "the largest group, counted over every row"
    );
}

#[test]
fn offset_skips_groups_not_the_rows_they_are_built_from() {
    let db = cities();
    assert_eq!(
        rows(
            &db,
            "SELECT city, COUNT(*) AS n FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.city AS city))
             GROUP BY city ORDER BY city LIMIT 2 OFFSET 1"
        ),
        [
            vec![text("Berlin"), Value::Int64(2)],
            vec![text("Paris"), Value::Int64(1)],
        ]
    );
}

#[test]
fn limit_after_having_keeps_the_groups_that_pass_it() {
    let db = cities();
    assert_eq!(
        rows(
            &db,
            "SELECT city, COUNT(*) AS n FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.city AS city))
             GROUP BY city HAVING COUNT(*) > 1 ORDER BY city LIMIT 1"
        ),
        [vec![text("Berlin"), Value::Int64(2)]]
    );
}

#[test]
fn limit_on_an_aggregate_without_group_by_counts_every_row() {
    let db = cities();
    assert_eq!(
        rows(
            &db,
            "SELECT COUNT(*) AS n FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.city AS city)) LIMIT 1"
        ),
        [vec![Value::Int64(4)]],
        "the one row of the aggregate counts all four people"
    );
}

#[test]
fn limit_cuts_the_distinct_rows() {
    let db = cities();
    assert_eq!(
        rows(
            &db,
            "SELECT DISTINCT city FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.city AS city))
             ORDER BY city LIMIT 3"
        ),
        [
            vec![text("Amsterdam")],
            vec![text("Berlin")],
            vec![text("Paris")]
        ]
    );
    assert_eq!(
        rows(
            &db,
            "SELECT DISTINCT city FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.city AS city))
             ORDER BY city DESC LIMIT 2 OFFSET 1"
        ),
        [vec![text("Berlin")], vec![text("Amsterdam")]],
        "OFFSET skips distinct rows too"
    );
}

#[test]
fn limit_and_offset_without_grouping_keep_their_order() {
    let db = cities();
    assert_eq!(
        rows(
            &db,
            "SELECT name FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.name AS name))
             ORDER BY name LIMIT 2 OFFSET 1"
        ),
        [vec![text("Gus")], vec![text("Mia")]]
    );
}

#[test]
fn limit_counts_distinct_rows_of_walks_that_reach_a_node_twice() {
    // Two walks reach Jules: DISTINCT keeps one row for him, and LIMIT
    // counts that row once.
    let db = friends();
    assert_eq!(
        rows(
            &db,
            "SELECT DISTINCT name FROM GRAPH_TABLE (
                MATCH (a:Person {name: 'Alix'})-[:KNOWS*1..3]->(b)
                COLUMNS (b.name AS name))
             ORDER BY name LIMIT 4"
        ),
        [
            vec![text("Gus")],
            vec![text("Jules")],
            vec![text("Mia")],
            vec![text("Vincent")],
        ]
    );
}

// ORDER BY of a property in a grouping query

/// Above the groups there is no `a` of the pattern: an ORDER BY that repeats
/// the property of a grouped column (`a.name` of `COLUMNS (a.name AS who)`)
/// reads that column. It did only for a column named `a_name`.
#[test]
fn a_grouping_query_sorts_by_the_property_of_a_grouped_column() {
    let db = cities();
    let names = |names: &[&str]| -> Vec<Vec<Value>> {
        names
            .iter()
            .map(|name| vec![text(name), Value::Int64(1)])
            .collect()
    };
    let descending = names(&["Vincent", "Mia", "Gus", "Alix"]);
    for column in ["a_name", "who"] {
        for (select, group_by) in [
            (
                format!("{column}, COUNT(*) AS n"),
                format!("GROUP BY {column}"),
            ),
            (
                format!("t.{column}, COUNT(*) AS n"),
                format!("GROUP BY t.{column}"),
            ),
            // The SELECT gives it another name, or groups by what it returns
            (
                format!("{column} AS x, COUNT(*) AS n"),
                format!("GROUP BY {column}"),
            ),
            (format!("{column}, COUNT(*) AS n"), String::new()),
        ] {
            let query = format!(
                "SELECT {select} FROM GRAPH_TABLE (MATCH (a:Person) \
                 COLUMNS (a.name AS {column}, a.city AS city)) AS t {group_by} \
                 ORDER BY a.name DESC"
            );
            assert_eq!(rows(&db, &query), descending, "{query}");
            let first = format!("{query} LIMIT 1");
            assert_eq!(rows(&db, &first), descending[..1], "{first}");
        }
        // The pattern's variable is a column too, grouped or not
        let query = format!(
            "SELECT {column}, COUNT(*) AS n FROM GRAPH_TABLE (MATCH (a:Person) \
             COLUMNS (a AS a, a.name AS {column})) AS t GROUP BY {column} ORDER BY a.name DESC"
        );
        assert_eq!(rows(&db, &query), descending, "{query}");
        // The column itself, which the SELECT gives another name
        let query = format!(
            "SELECT {column} AS x, COUNT(*) AS n FROM GRAPH_TABLE (MATCH (a:Person) \
             COLUMNS (a.name AS {column})) AS t GROUP BY {column} ORDER BY {column} DESC"
        );
        assert_eq!(rows(&db, &query), descending, "{query}");
    }
    // The SELECT swaps the names: `a.name` is what it calls `city`, and so is `city`
    for key in ["a.name", "city"] {
        let query = format!(
            "SELECT who AS city, city AS who FROM GRAPH_TABLE (MATCH (a:Person) \
             COLUMNS (a.name AS who, a.city AS city)) AS t GROUP BY who, city ORDER BY {key} DESC"
        );
        let expected = [
            ["Vincent", "Berlin"],
            ["Mia", "Paris"],
            ["Gus", "Berlin"],
            ["Alix", "Amsterdam"],
        ];
        assert_eq!(
            rows(&db, &query),
            expected.map(|row| row.map(text)),
            "{query}"
        );
    }
}

/// A group key and an aggregate may repeat the property of a column too, whatever the
/// column is called: `MIN(a.name)` over `COLUMNS (a.name AS who)` reads `who`. The headings
/// are the text of the query.
#[test]
fn a_grouping_query_reads_the_property_of_a_column() {
    let db = cities();
    let counted = |names: [&str; 4]| -> Vec<Vec<Value>> {
        let row = |name| vec![text(name), Value::Int64(1)];
        names.map(row).to_vec()
    };
    let descending = counted(["Vincent", "Mia", "Gus", "Alix"]);
    let ascending = counted(["Alix", "Gus", "Mia", "Vincent"]);
    let min_per_city = vec![
        vec![text("Amsterdam"), text("Alix")],
        vec![text("Berlin"), text("Gus")],
        vec![text("Paris"), text("Mia")],
    ];
    for columns in [
        "a.name AS a_name, a.city AS city",
        "a.name AS who, a.city AS city",
        "a.city AS a_name, a.name AS who, a.city AS city",
        "a.name AS first, a.name AS second, a.city AS city",
        "a AS a, a.name AS who, a.city AS city",
    ] {
        for (select, after, headings, expected) in [
            (
                "a.name, COUNT(*)",
                "GROUP BY a.name ORDER BY a.name DESC",
                &["a.name", "count(*)"][..],
                descending.clone(),
            ),
            (
                "a.name AS x, COUNT(*) AS n",
                "GROUP BY a.name ORDER BY a.name DESC",
                &["x", "n"],
                descending.clone(),
            ),
            (
                "a.name AS x, COUNT(*) AS n",
                "ORDER BY x",
                &["x", "n"],
                ascending.clone(),
            ),
            (
                "MIN(a.name), MAX(a.name)",
                "",
                &["min(a.name)", "max(a.name)"],
                vec![vec![text("Alix"), text("Vincent")]],
            ),
            (
                "city, MIN(a.name) AS first_name",
                "GROUP BY city ORDER BY a.city",
                &["city", "first_name"],
                min_per_city.clone(),
            ),
            (
                "COUNT(DISTINCT a.city) AS n",
                "",
                &["n"],
                vec![vec![Value::Int64(3)]],
            ),
        ] {
            let query = format!(
                "SELECT {select} FROM GRAPH_TABLE (MATCH (a:Person) COLUMNS ({columns})) AS t {after}"
            );
            let result = db
                .session()
                .execute_sql(&query)
                .unwrap_or_else(|error| panic!("{query}: {error}"));
            assert_eq!(result.columns, headings, "{query}");
            assert_eq!(result.rows(), expected, "{query}");
        }
    }
}

/// A column that has the name of the pattern's variable is what the name means.
#[test]
fn a_grouping_query_reads_no_property_of_a_variable_a_column_hides() {
    let db = friends();
    let names = |start: &str| {
        let query = format!(
            "SELECT DISTINCT x.name AS name FROM GRAPH_TABLE (MATCH {start} COLUMNS (x AS x, x.name AS name))"
        );
        sorted_names(&db, &query)
    };
    let befriended = names("(a:Person)-[:KNOWS]->(x:Person)");
    assert_ne!(befriended, names("(x:Person)-[:KNOWS]->(b:Person)"));
    let query = "SELECT a.name AS x, COUNT(*) AS n FROM GRAPH_TABLE (\
                 MATCH (a:Person)-[:KNOWS]->(b:Person) COLUMNS (b AS a, a.name AS a_name)) AS t \
                 GROUP BY a.name";
    assert_eq!(sorted_names(&db, query), befriended);
}

/// The one row of a query without groups needs no order.
#[test]
fn a_query_that_aggregates_all_rows_takes_an_order_by_of_a_property() {
    let db = cities();
    for name in ["a_name", "n"] {
        for (aggregate, expected) in [
            ("COUNT(*)", Value::Int64(4)),
            ("MIN(who)", text("Alix")),
            ("MIN(a.name)", text("Alix")),
        ] {
            for after in ["ORDER BY a.name", "ORDER BY a.city DESC, a.name LIMIT 1"] {
                let query = format!(
                    "SELECT {aggregate} AS {name} FROM GRAPH_TABLE (MATCH (a:Person) \
                     COLUMNS (a.name AS who)) AS t {after}"
                );
                assert_eq!(rows(&db, &query), [vec![expected.clone()]], "{query}");
            }
        }
    }
    let unknown = "SELECT COUNT(*) AS n FROM GRAPH_TABLE (MATCH (a:Person) \
                   COLUMNS (a.name AS who)) AS t ORDER BY b.name";
    let error = db.session().execute_sql(unknown).unwrap_err().to_string();
    assert!(error.contains("'b'"), "{error}");
}

/// Without groups the ORDER BY reads the pattern, whatever the columns are called.
#[test]
fn a_query_without_groups_sorts_by_a_property_beside_a_column_of_its_flat_name() {
    let db = cities();
    for distinct in ["", "DISTINCT "] {
        for column in ["a_name", "who"] {
            let query = format!(
                "SELECT {distinct}{column} FROM GRAPH_TABLE (MATCH (a:Person) \
                 COLUMNS (a.city AS {column}, a.name AS name)) AS t ORDER BY a.name DESC"
            );
            let sorted: Vec<Value> = rows(&db, &query)
                .into_iter()
                .map(|row| row[0].clone())
                .collect();
            let expected = if distinct.is_empty() {
                vec![
                    text("Berlin"),
                    text("Paris"),
                    text("Berlin"),
                    text("Amsterdam"),
                ]
            } else {
                vec![text("Berlin"), text("Paris"), text("Amsterdam")]
            };
            assert_eq!(sorted, expected, "{query}");
        }
    }
}

/// A property of no grouped column is an error that names the property. A
/// column that only has its flat name (`a.city AS a_name`) is another value,
/// and so is a property of a column that has the variable's name.
#[test]
fn a_grouping_query_refuses_to_sort_by_a_property_of_no_grouped_column() {
    let db = friends();
    for (columns, group_by, key) in [
        ("a.name AS a_name, a.city AS city", "city", "a.name"),
        ("a.city AS a_name", "a_name", "a.name"),
        ("a.city AS a_name, a.name AS who", "a_name", "a.name"),
        ("b AS a, a.name AS a_name", "a_name", "a.name"),
    ] {
        let query = format!(
            "SELECT {group_by}, COUNT(*) AS n FROM GRAPH_TABLE (MATCH (a:Person)-[:KNOWS]->(b:Person) \
             COLUMNS ({columns})) AS t GROUP BY {group_by} ORDER BY {key}"
        );
        let error = db.session().execute_sql(&query).unwrap_err().to_string();
        assert!(
            error.contains(key) && !error.contains('\0') && !error.contains("a_name"),
            "{query}: {error}"
        );
    }
    // An aggregate with the flat name is another value too: the rows were in its order
    let query = "SELECT city, MIN(who) AS a_name FROM GRAPH_TABLE (MATCH (a:Person) \
                 COLUMNS (a.name AS who, a.city AS city)) AS t GROUP BY city ORDER BY a.name";
    let error = db.session().execute_sql(query).unwrap_err().to_string();
    assert!(error.contains("a.name") && !error.contains('\0'), "{error}");
}

/// A property of a node or an edge that is a column, as a group key and in an
/// aggregate, beside a column of its flat name.
#[test]
fn a_grouping_query_reads_the_property_beside_a_column_of_its_flat_name() {
    let cities = cities();
    let query = "SELECT p.city AS x FROM GRAPH_TABLE (MATCH (p:Person) \
                 COLUMNS (p AS p, p.name AS p_city)) AS t GROUP BY p";
    assert_eq!(
        sorted_names(&cities, query),
        ["Amsterdam", "Berlin", "Berlin", "Paris"]
    );
    let friends = friends();
    let query = "SELECT SUM(k.since) AS total FROM GRAPH_TABLE (\
                 MATCH (a:Person)-[k:KNOWS]->(b:Person) COLUMNS (k AS k, 1 AS k_since)) AS t";
    assert_eq!(rows(&friends, query), [vec![Value::Int64(116)]]);
}
