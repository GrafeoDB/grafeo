//! The WHERE of a Cypher WITH sees the variables bound before the WITH as
//! well as the WITH's own: `WITH a.name AS name WHERE a.age > 30` filters by
//! `a`, which the WITH does not pass on (openCypher TCK 2024.3 WithWhere1,
//! WithWhere2, WithWhere7, TriadicSelection1, Comparison2). The WHERE ran
//! after the projection, so it failed with "Undefined variable 'a'". What the
//! WITH does not project stays out of scope after it. A WHERE after the ORDER
//! BY, SKIP or LIMIT of the WITH does not see it: a subquery there that names
//! it is an error (it took the name for a new variable and matched rows the
//! statement does not mean).
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main with_where_scope::
//! ```

#![cfg(feature = "cypher")]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// `(:X {name: 'A', k: 1})`, the same with `B` and 2, and `C` and 3; `A`
/// knows `B`.
fn database() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute_cypher(
        "CREATE (a:X {name: 'A', k: 1})-[:KNOWS]->(:X {name: 'B', k: 2}), (:X {name: 'C', k: 3})",
    )
    .unwrap();
    db
}

fn rows(db: &GrafeoDB, query: &str) -> (Vec<String>, Vec<Vec<Value>>) {
    let result = db
        .execute_cypher(query)
        .unwrap_or_else(|error| panic!("{query}: {error}"));
    (result.columns.clone(), result.rows().to_vec())
}

fn names(values: &[&str]) -> Vec<Vec<Value>> {
    values.iter().map(|name| vec![Value::from(*name)]).collect()
}

/// The WHERE reads a variable the WITH leaves out, alone and beside one it
/// projects; `RETURN *` gives only the WITH's columns.
#[test]
fn a_with_where_reads_variables_bound_before_it() {
    let db = database();
    for (query, expected) in [
        (
            "MATCH (a:X) WITH a.name AS name WHERE a.k = 2 RETURN *",
            names(&["B"]),
        ),
        (
            "MATCH (a:X) WITH a.name AS name WHERE name = 'B' OR a.k = 3 RETURN * ORDER BY name",
            names(&["B", "C"]),
        ),
        (
            "MATCH (other:X) OPTIONAL MATCH (a)-[r:KNOWS]->(other) WITH other WHERE r IS NULL \
             RETURN other.name AS name ORDER BY name",
            names(&["A", "C"]),
        ),
        (
            "MATCH (a:X) WITH DISTINCT a.k > 1 AS big WHERE a.k <> 1 RETURN *",
            vec![vec![Value::Bool(true)]],
        ),
    ] {
        let (columns, found) = rows(&db, query);
        assert_eq!(found, expected, "{query}");
        assert!(columns.len() == 1, "{query}: {columns:?}");
    }
}

/// An ORDER BY, SKIP or LIMIT after such a WITH still sorts by what the WHERE
/// read or by another variable of the input, and what follows sees only the
/// WITH's columns.
#[test]
fn order_by_skip_and_limit_after_it() {
    let db = database();
    for (query, expected) in [
        (
            "MATCH (a:X) WITH a.name AS name WHERE a.k > 1 ORDER BY a.k DESC RETURN *",
            names(&["C", "B"]),
        ),
        (
            "MATCH (a:X), (b:X {name: 'A'}) WITH a.name AS name WHERE a.k > 1 \
             ORDER BY b.k, a.k DESC RETURN *",
            names(&["C", "B"]),
        ),
        (
            "MATCH (a:X) WITH a.name AS name WHERE a.k > 1 ORDER BY a.k LIMIT 1 RETURN *",
            names(&["B"]),
        ),
        (
            "MATCH (a:X) WITH a.name AS name WHERE a.k >= 1 ORDER BY a.k SKIP 2 RETURN *",
            names(&["C"]),
        ),
    ] {
        let (columns, found) = rows(&db, query);
        assert_eq!(columns, ["name"], "{query}");
        assert_eq!(found, expected, "{query}");
    }
}

/// After the WITH, the variables it left out are gone, also those its WHERE
/// read.
#[test]
fn what_the_with_leaves_out_stays_out_of_scope() {
    let db = database();
    let error = db
        .execute_cypher("MATCH (a:X) WITH a.name AS name WHERE a.k = 2 RETURN a")
        .expect_err("a is not in scope after the WITH");
    assert_eq!(
        grafeo_common::utils::gqlstatus::GqlStatus::from(&error).as_str(),
        "42002",
        "{error}"
    );
    assert!(error.to_string().contains("'a'"), "{error}");
}

/// In a CALL body, such a WITH keeps the body's imports: the second MATCH
/// reads the imported `p`, with and without DISTINCT.
#[test]
fn a_with_where_in_a_call_body_keeps_the_imports() {
    let db = GrafeoDB::new_in_memory();
    db.execute_cypher(
        "CREATE (:X {name: 'A'})-[:KNOWS]->(:X {name: 'B', k: 2}), (:X {name: 'C'})-[:KNOWS]->(:X {name: 'D', k: 4})",
    )
    .unwrap();
    for distinct in ["", "DISTINCT "] {
        let query = format!(
            "MATCH (p:X {{name: 'A'}}) CALL {{ WITH p MATCH (p)-->(f) WITH {distinct}f.name AS n WHERE f.k > 1 MATCH (p)-->(c) RETURN n, c.name AS c }} RETURN n, c"
        );
        let (_, found) = rows(&db, &query);
        assert_eq!(
            found,
            vec![vec![Value::from("B"), Value::from("B")]],
            "{query}"
        );
    }
}

/// A subquery in the WHERE (a pattern comprehension, an EXISTS) reads a
/// variable the WITH leaves out as the row's: only `A` knows anyone. Run on
/// the projection alone, the pattern matched for every row.
#[test]
fn a_subquery_in_the_where_reads_the_rows_variables() {
    let db = database();
    for query in [
        "MATCH (a:X) WITH a.name AS k WHERE size([(a)-->(:X) | 1]) > 0 RETURN k",
        "MATCH (a:X) WITH a.name AS k WHERE EXISTS { (a)-->() } RETURN k",
        "MATCH (a:X) WITH DISTINCT a.name AS k WHERE EXISTS { (a)-->() } RETURN k",
        // A subquery inside a list predicate: which names it reads is not
        // known, so the WITH keeps every variable of its input.
        "MATCH (a:X) WITH a.name AS k WHERE any(x IN [1] WHERE EXISTS { (a)-->() }) RETURN k",
    ] {
        let (columns, found) = rows(&db, query);
        assert_eq!(columns, ["k"], "{query}");
        assert_eq!(found, names(&["A"]), "{query}");
    }
}

/// A parameter named by a number (`$1`, openCypher's decimal-integer
/// parameter name) is read as any other (TCK WithWhere2 [2]).
#[test]
fn a_parameter_named_by_a_number() {
    let db = database();
    let params = std::collections::HashMap::from([("1".to_string(), Value::Int64(2))]);
    let result = db
        .execute_cypher_with_params(
            "MATCH (a:X) WITH a WHERE a.k = $1 RETURN a.name AS name",
            params,
        )
        .unwrap();
    assert_eq!(result.rows(), names(&["B"]).as_slice());
}

/// `(:P {k: 1})`, `(:P {k: 2})` and `(:P {k: 3})`, the first with an edge to
/// both others and the second with one to the third.
fn triangle() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute_cypher(
        "CREATE (a:P {k: 1})-[:R]->(b:P {k: 2}), (a)-[:R]->(c:P {k: 3}), (b)-[:R]->(c)",
    )
    .unwrap();
    db
}

fn keys(db: &GrafeoDB) -> Vec<Vec<Value>> {
    rows(db, "MATCH (n:P) RETURN n.k AS k ORDER BY k").1
}

fn numbers(values: &[i64]) -> Vec<Vec<Value>> {
    values.iter().map(|k| vec![Value::Int64(*k)]).collect()
}

/// A subquery in a WHERE after the ORDER BY, SKIP or LIMIT of a WITH that
/// names a variable the WITH leaves out is refused, and nothing is deleted:
/// its `p` was a new variable, so the DELETE removed 2 and 3. Right after the
/// WITH the same WHERE reads `p` and removes 3 alone.
#[test]
fn a_subquery_after_the_sort_or_limit_of_a_with_names_no_variable_it_leaves_out() {
    for condition in [
        "EXISTS { MATCH (p {k: 2})-[:R]->() }",
        "(p)-[:R]->(:P {k: 3}) AND (p)<-[:R]-()",
        "COUNT { MATCH (p {k: 2})-[:R]->() } > 0",
        "EXISTS { MATCH (z:P)-[:R]->() WHERE z.k = p.k AND p.k = 2 }",
        "size([(p)-[:R]->(z:P {k: 3}) WHERE p.k = 2 | z.k]) > 0",
    ] {
        let db = triangle();
        let direct = format!("MATCH (p:P)-[:R]->(q:P) WITH q WHERE {condition} DETACH DELETE q");
        rows(&db, &direct);
        assert_eq!(keys(&db), numbers(&[1, 2]), "{direct}");
        for before in [
            "WITH q",
            "WITH q AS q",
            "WITH q WHERE p.k > 0",
            "WITH DISTINCT q",
            "WITH DISTINCT q WHERE p.k > 0",
        ] {
            for between in [
                "ORDER BY q.k",
                "ORDER BY p.k",
                "SKIP 0",
                "LIMIT 9",
                "ORDER BY q.k SKIP 0 LIMIT 9",
            ] {
                // Refused for the ORDER BY itself
                if before.contains("DISTINCT") && between == "ORDER BY p.k" {
                    continue;
                }
                let db = triangle();
                let query = format!(
                    "MATCH (p:P)-[:R]->(q:P) {before} {between} WHERE {condition} DETACH DELETE q"
                );
                let error = db
                    .execute_cypher(&query)
                    .err()
                    .unwrap_or_else(|| panic!("{query} ran"));
                assert!(
                    error.to_string().contains("Undefined variable 'p'"),
                    "{query}: {error}"
                );
                assert_eq!(keys(&db), numbers(&[1, 2, 3]), "{query}");
            }
        }
    }
}

/// What such a subquery may name: what the WITH passes on, a name given again,
/// an import of a CALL body, and a new variable, also one that an aggregate or
/// an earlier WITH dropped.
#[test]
fn a_subquery_after_the_sort_or_limit_of_a_with_reads_the_names_in_scope() {
    let db = triangle();
    let of_two = "WHERE EXISTS { MATCH (p {k: 2})-[:R]->() }";
    let into_q = "WHERE EXISTS { MATCH (p {k: 2})-[:R]->(q) }";
    for between in [
        "ORDER BY q.k",
        "ORDER BY q.k SKIP 0",
        "ORDER BY q.k LIMIT 9",
    ] {
        for (query, expected) in [
            (format!("WITH p, q {between} {of_two} RETURN q.k"), vec![3]),
            (
                format!(
                    "WITH p, q {between} WHERE (p)-[:R]->(:P {{k: 3}}) AND (p)<-[:R]-() RETURN q.k"
                ),
                vec![3],
            ),
            (format!("WITH * {between} {of_two} RETURN q.k"), vec![3]),
            (
                format!("WITH q, q AS p {between} {of_two} RETURN q.k"),
                vec![2],
            ),
            (
                format!(
                    "WITH q {between} WHERE EXISTS {{ MATCH (q)<-[:R]-(z {{k: 2}}) }} RETURN q.k"
                ),
                vec![3, 3],
            ),
            (
                format!(
                    "WITH q {between} MATCH (p {{k: 1}}) WHERE EXISTS {{ MATCH (p)-[:R]->(q) }} RETURN q.k"
                ),
                vec![2, 3, 3],
            ),
            (
                format!("WITH q, count(*) AS c {between} {into_q} RETURN q.k"),
                vec![3],
            ),
            (
                format!("WITH DISTINCT p, q {between} {of_two} RETURN q.k"),
                vec![3],
            ),
            (
                format!("WITH q {between} WITH DISTINCT q {between} {into_q} RETURN q.k"),
                vec![3],
            ),
            (
                format!(
                    "WITH q WHERE p.k > 0 WITH DISTINCT q WHERE q.k > 0 {between} {into_q} RETURN q.k"
                ),
                vec![3],
            ),
            (
                format!("WITH q {between} WITH q {between} {into_q} RETURN q.k"),
                vec![3, 3],
            ),
            (
                format!(
                    "CALL {{ WITH p MATCH (p)-[:R]->(z) WITH z AS q {between} {of_two} RETURN q AS r }} RETURN DISTINCT r.k"
                ),
                vec![3],
            ),
        ] {
            let query = format!("MATCH (p:P)-[:R]->(q:P) {query}");
            let mut found = rows(&db, &query).1;
            found.sort_by_key(|row| row[0].as_int64());
            assert_eq!(found, numbers(&expected), "{query}");
        }
    }
}
/// [`triangle`], with a procedure `one()` that gives one row.
#[cfg(feature = "gql")]
fn triangle_and_procedure() -> GrafeoDB {
    let db = triangle();
    db.execute("CREATE PROCEDURE one() RETURNS (v INT64) AS { RETURN 1 AS v }")
        .unwrap();
    db
}

/// GQL refuses a subquery that names what the WITH before it leaves out as Cypher does, after the
/// ORDER BY, SKIP or LIMIT of the WITH and in a second WHERE, also behind a procedure called
/// without YIELD: the name was a new variable, so the DELETE removed every node.
#[cfg(feature = "gql")]
#[test]
fn a_where_after_the_sort_or_limit_of_a_with_names_nothing_it_leaves_out_in_gql_and_cypher() {
    let mut wrong = Vec::new();
    let mut ran = 0;
    for language in ["gql", "cypher"] {
        for before in ["MATCH (p:P)", "CALL one() MATCH (p:P)"] {
            for with in [
                "WITH p AS x",
                "WITH DISTINCT p AS x",
                "WITH p AS x, 1 AS o",
                "WITH p AS x WHERE p.k > 0",
                "WITH DISTINCT p AS x WHERE x.k > 0",
                "WITH DISTINCT p AS x WHERE p.k > 0",
            ] {
                for between in [
                    "",
                    "LIMIT 9",
                    "SKIP 0",
                    "ORDER BY x.k",
                    "ORDER BY x.k SKIP 0 LIMIT 9",
                    "LIMIT 9 WHERE x.k > 0 LIMIT 8",
                ] {
                    // The WHERE of the WITH itself: it reads `p`
                    if between.is_empty() && !with.contains("WHERE") {
                        continue;
                    }
                    for condition in [
                        "EXISTS { MATCH (p)-[:R]->() }",
                        "EXISTS { (p)-[:R]->() }",
                        "NOT EXISTS { MATCH (p)-[:R]->() }",
                        "COUNT { MATCH (p)-[:R]->() } > 0",
                        "x.k > 0 AND EXISTS { MATCH (p)-[:R]->() }",
                        "EXISTS { MATCH (z:P)-[:R]->() WHERE z.k = p.k }",
                    ] {
                        for end in ["DETACH DELETE x", "RETURN x.k"] {
                            let query =
                                format!("{before} {with} {between} WHERE {condition} {end}");
                            let db = triangle_and_procedure();
                            let refused = db
                                .execute_language(&query, language, None)
                                .err()
                                .map(|error| error.to_string());
                            let named = refused
                                .as_ref()
                                .is_some_and(|error| error.contains("Undefined variable 'p'"));
                            if !named || keys(&db) != numbers(&[1, 2, 3]) {
                                wrong.push(format!("{language} `{query}`: {refused:?}"));
                            }
                            ran += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}: {wrong:#?}", wrong.len());
    assert!(ran > 1000, "{ran}");
}

/// The same for a column of the procedure itself, with and without YIELD.
#[cfg(feature = "gql")]
#[test]
fn a_where_after_the_sort_or_limit_of_a_with_names_no_column_of_a_call_it_leaves_out() {
    for language in ["gql", "cypher"] {
        for call in ["CALL nod()", "CALL nod() YIELD n"] {
            for with in ["WITH n AS x LIMIT 9", "WITH DISTINCT n AS x ORDER BY x.k"] {
                for condition in [
                    "EXISTS { MATCH (n)-[:F]->() }",
                    "NOT EXISTS { MATCH (n)<-[:F]-() }",
                    "COUNT { MATCH (n)-[:F]->() } > 0",
                    "EXISTS { MATCH (x)-[:F]->(m) WHERE m.k > n.k }",
                ] {
                    let db = chain();
                    let query = format!("{call} {with} WHERE {condition} DETACH DELETE x");
                    let error = db
                        .execute_language(&query, language, None)
                        .expect_err(&query)
                        .to_string();
                    assert!(
                        error.contains("Undefined variable 'n'"),
                        "{language} `{query}`: {error}"
                    );
                    assert_eq!(keys(&db), numbers(&[1, 2, 3, 4]), "{language} `{query}`");
                }
            }
        }
    }
}

/// What such a WHERE may still name: what the WITH passes on, a name nobody has, an import of a
/// CALL body, and a new variable where the WITH aggregates, an earlier WITH dropped the name, or
/// another clause stands between. GQL's FILTER reads only the rows it gets.
#[cfg(feature = "gql")]
#[test]
fn a_where_after_the_sort_or_limit_of_a_with_reads_the_same_in_gql_and_cypher() {
    let of_p = "WHERE EXISTS { MATCH (p)-[:R]->() }";
    let both: &[(String, &[i64])] = &[
        (format!("WITH p AS x {of_p}"), &[3]),
        (format!("WITH DISTINCT p AS x {of_p}"), &[3]),
        (format!("WITH p AS x, p LIMIT 9 {of_p}"), &[3]),
        (format!("WITH p, p AS x ORDER BY x.k {of_p}"), &[3]),
        (
            format!("CALL (p) {{ WITH p AS x LIMIT 9 {of_p} RETURN x }}"),
            &[3],
        ),
        (
            "WITH p AS x LIMIT 9 WHERE EXISTS { MATCH (zz)-[:R]->(x) }".to_string(),
            &[1],
        ),
        (format!("WITH p AS x, count(*) AS c LIMIT 9 {of_p}"), &[]),
        (format!("WITH p AS q WITH q AS x LIMIT 9 {of_p}"), &[]),
        (format!("WITH p AS x WITH * LIMIT 9 {of_p}"), &[]),
        (format!("WITH p AS x WITH DISTINCT * LIMIT 9 {of_p}"), &[]),
        (
            format!("WITH p AS x LIMIT 9 MATCH (p:P {{k: 1}}) {of_p}"),
            &[],
        ),
    ];
    let of_gql: &[(String, &[i64])] = &[
        (format!("LET x = p LIMIT 9 {of_p}"), &[3]),
        (format!("WITH p AS x LIMIT 9 FILTER {of_p}"), &[]),
        (
            "WITH p AS x LIMIT 9 FILTER EXISTS { MATCH (p)-[:R]->() }".to_string(),
            &[],
        ),
        (format!("WITH p AS x LIMIT 9 LET y = 1 {of_p}"), &[]),
        (
            format!("WITH DISTINCT p AS x LET y = 1 LIMIT 9 {of_p}"),
            &[],
        ),
        (format!("RETURN p AS x LIMIT 9 NEXT FILTER {of_p}"), &[]),
    ];
    for (language, queries) in [("gql", both), ("cypher", both), ("gql", of_gql)] {
        for (query, left) in queries {
            let query = format!("MATCH (p:P) {query} DETACH DELETE x");
            let db = triangle_and_procedure();
            db.execute_language(&query, language, None)
                .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
            assert_eq!(keys(&db), numbers(left), "{language} `{query}`");
        }
    }
}

/// The variable of a list expression is its own, in the subquery or beside it,
/// also when the WITH dropped a variable of that name.
#[test]
fn a_list_variable_beside_a_dropped_one_of_its_name_is_its_own() {
    let db = triangle();
    for between in ["", "ORDER BY k", "SKIP 0", "LIMIT 9"] {
        for (condition, expected) in [
            (
                "EXISTS { MATCH (q:P) WHERE any(p IN [k] WHERE p = q.k) }",
                &[1, 2, 3][..],
            ),
            (
                "EXISTS { MATCH (q:P) WHERE q.k IN [p IN [k] | p + 1] }",
                &[1, 2],
            ),
            (
                "EXISTS { MATCH (q:P) WHERE reduce(s = 0, p IN [k, 1] | s + p) = q.k }",
                &[1, 2],
            ),
            (
                "any(p IN xs WHERE p = k) AND EXISTS { MATCH (q:P {k: 3}) }",
                &[1, 2],
            ),
        ] {
            let query = format!(
                "MATCH (p:P) WITH p.k AS k, [1, 2] AS xs {between} WHERE {condition} RETURN k"
            );
            let mut found = rows(&db, &query).1;
            found.sort_by_key(|row| row[0].as_int64());
            assert_eq!(found, numbers(expected), "{query}");
        }
    }
}

/// `1->2->3->4`, and a procedure whose column `n` is the third.
fn chain() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for statement in [
        "INSERT (:P {k: 1})-[:F]->(:P {k: 2})-[:F]->(:P {k: 3})-[:F]->(:P {k: 4})",
        "CREATE PROCEDURE nod() RETURNS (n NODE) AS { MATCH (n:P {k: 3}) RETURN n }",
    ] {
        db.execute(statement).unwrap();
    }
    db
}

/// The keys left after `query` deleted nodes, or its error.
fn left_after(query: &str) -> Result<Vec<Vec<Value>>, String> {
    let db = chain();
    db.execute_cypher(query)
        .map_err(|error| error.to_string())?;
    Ok(rows(&db, "MATCH (p:P) RETURN p.k ORDER BY p.k").1)
}

/// A bare pattern brings in no name, so one that a WITH left out is an error in the WHERE after
/// it, for a WITH that aggregates and after ORDER BY, SKIP and LIMIT. It was a new variable, and
/// a DELETE took every node with an edge. The name comes from a MATCH or from a procedure called
/// without YIELD.
#[test]
fn a_bare_pattern_reads_no_name_that_the_with_left_out() {
    let conditions = [
        "(x)-[:F]->(n)",
        "NOT (x)-[:F]->(n)",
        "x.k > 0 AND (n)<-[:F]-(x)",
        "any(i IN [1] WHERE (x)-[:F]->(n))",
        "EXISTS { MATCH (x)-[:F]->(y) WHERE (x)-[:F]->(n) }",
    ];
    for before in [
        "MATCH (n:P {k: 3})",
        "CALL nod()",
        "MATCH (o:P {k: 1}) CALL nod()",
    ] {
        for with in [
            "WITH x, count(*) AS c",
            "WITH x, count(*) AS c ORDER BY c",
            "WITH x, count(*) AS c ORDER BY c SKIP 0 LIMIT 9",
            "WITH DISTINCT x ORDER BY x.k",
            "WITH x ORDER BY x.k",
            "WITH x SKIP 0",
            "WITH x LIMIT 9",
            "WITH x ORDER BY x.k SKIP 1 LIMIT 9",
        ] {
            for condition in conditions {
                let query = format!("{before} MATCH (x:P) {with} WHERE {condition}");
                for end in ["RETURN x.k", "DETACH DELETE x"] {
                    let answer = left_after(&format!("{query} {end}"));
                    let error = answer.expect_err(&format!("{query} {end}"));
                    assert!(
                        error.contains("GRAFEO-Q002") && error.contains("Undefined variable 'n'"),
                        "{query} {end}: {error}"
                    );
                }
            }
        }
    }
}

/// What the check leaves alone: a name that the rows of the WITH did not have, or that a pattern
/// or a list around the bare one binds, and a WITH that passes the name on.
#[test]
fn a_bare_pattern_reads_every_other_name_as_before() {
    let with_an_edge = Ok(vec![vec![Value::Int64(4)]]);
    let call = "CALL nod() WITH 1 AS a MATCH (x:P)";
    let body = "CALL { CALL nod() RETURN count(*) AS c } MATCH (x:P)";
    for query in [
        format!("{call} WHERE (x)-[:F]->(zz)"),
        format!("{call} WITH x ORDER BY x.k WHERE (x)-[:F]->(zz)"),
        format!("{call} WITH x, count(*) AS d WHERE (x)-[:F]->(zz)"),
        format!("{body} WHERE (x)-[:F]->(n)"),
        format!("{body} WITH x ORDER BY x.k WHERE (x)-[:F]->(n)"),
        "CALL nod() MATCH (x:P) WITH x LIMIT 9 WHERE (x)-[:F]->(zz)".to_string(),
        "CALL nod() MATCH (x:P) WITH x LIMIT 9 WHERE EXISTS { MATCH (x)-[:F]->(n) }".to_string(),
        "MATCH (n:P {k: 3}) MATCH (x:P) WITH x, count(*) AS c \
         WHERE EXISTS { MATCH (x)-[:F]->(n) WHERE (x)-[:F]->(n) }"
            .to_string(),
        "MATCH (n:P {k: 3}) MATCH (x:P) WITH x, count(*) AS c \
         WHERE size([(x)-[:F]->(n) WHERE (x)-[:F]->(n) | 1]) = 1"
            .to_string(),
    ] {
        let query = format!("{query} DETACH DELETE x");
        assert_eq!(left_after(&query), with_an_edge, "{query}");
    }
    // The name that goes on, and the one the WHERE of a plain WITH still reads
    let without_the_second = Ok([1, 3, 4].map(|k| vec![Value::Int64(k)]).to_vec());
    for query in [
        "MATCH (n:P {k: 3}), (x:P) WITH x, n, count(*) AS c WHERE (x)-[:F]->(n)",
        "MATCH (n:P {k: 3}), (x:P) WITH x, n LIMIT 99 WHERE (x)-[:F]->(n)",
        "MATCH (n:P {k: 3}), (x:P) WITH x WHERE (x)-[:F]->(n)",
        "CALL nod() MATCH (x:P) WITH * WHERE (x)-[:F]->(n)",
    ] {
        let query = format!("{query} DETACH DELETE x");
        assert_eq!(left_after(&query), without_the_second, "{query}");
    }
}

/// The mark that such a WITH leaves for the patterns above it is no part of what EXPLAIN shows as
/// it stands.
#[test]
fn an_explained_with_after_a_call_shows_no_control_character() {
    let query = "EXPLAIN CALL nod() MATCH (x:P) WITH x, count(*) AS c WHERE (x)-[:F]->() RETURN x";
    let plan = format!("{:?}", rows(&chain(), query).1);
    assert!(!plan.contains("\\u{"), "{plan}");
}

/// The column `n` of `query` over [`chain`], or its error.
#[cfg(feature = "gql")]
fn found(language: &str, query: &str) -> Result<Vec<Value>, String> {
    let result = chain().execute_language(query, language, None);
    let result = result.map_err(|error| error.to_string())?;
    assert_eq!(result.columns, ["n"], "{language} `{query}`");
    Ok(result.rows().iter().map(|row| row[0].clone()).collect())
}

/// GQL's WHERE of a WITH reads the aliases first, then what came in, as Cypher's does.
#[cfg(feature = "gql")]
#[test]
fn a_with_where_reads_the_same_in_gql_and_cypher() {
    let call = "CALL nod() MATCH (p:P)";
    let exists = "EXISTS { MATCH (p)-[:F]->(y) }";
    for (start, end, wanted) in [
        (
            "WITH p.k AS n WHERE p.k > 2",
            "RETURN n ORDER BY n",
            vec![3, 4],
        ),
        (
            "WITH p.k AS n WHERE p.k + n > 5",
            "RETURN n ORDER BY n",
            vec![3, 4],
        ),
        ("WITH p.k AS n WHERE p.k > 3", "RETURN *", vec![4]),
        (
            "WITH DISTINCT p.k % 2 AS n WHERE p.k > 3",
            "RETURN n",
            vec![0],
        ),
        (
            "WITH 0 - p.k AS p WHERE p < -2",
            "RETURN p AS n ORDER BY n",
            vec![-4, -3],
        ),
        (
            &format!("WITH p.k AS n WHERE {exists}"),
            "RETURN n ORDER BY n",
            vec![1, 2, 3],
        ),
        (
            &format!("WITH DISTINCT p.k AS n WHERE NOT {exists}"),
            "RETURN n",
            vec![4],
        ),
        (
            "WITH p.k AS n WHERE COUNT { MATCH (p)-[:F]->(y) } = 0",
            "RETURN n",
            vec![4],
        ),
        (
            "WITH p.k AS n WHERE any(x IN [3] WHERE p.k > x) OR n = 1",
            "RETURN n ORDER BY n",
            vec![1, 4],
        ),
        (
            "WITH p.k AS n WHERE p.k > 1",
            "ORDER BY p.k DESC LIMIT 2 RETURN n",
            vec![4, 3],
        ),
        (
            "WITH p.k AS n WHERE p.k > 1",
            "ORDER BY COUNT { MATCH (p)-[:F]->(y) WHERE y.k > 0 }, n LIMIT 2 RETURN n",
            vec![4, 2],
        ),
        (
            "WITH p, p.k AS v WITH p WHERE EXISTS { MATCH (p)-[:F]->(w) WHERE w.k > v }",
            "RETURN p.k AS n ORDER BY n",
            vec![1, 2, 3],
        ),
        // A later clause gets only the columns of the WITH
        (
            "WITH p.k AS n WHERE p.k > 3",
            "MATCH (p:P) RETURN p.k AS n ORDER BY n",
            vec![1, 2, 3, 4],
        ),
    ] {
        for language in ["gql", "cypher"] {
            for first in ["MATCH (p:P)", call] {
                let query = format!("{first} {start} {end}");
                let wanted: Vec<_> = wanted.iter().map(|&n| Value::Int64(n)).collect();
                assert_eq!(found(language, &query), Ok(wanted), "{language} `{query}`");
            }
        }
    }
    // After a CALL without YIELD the names of the input are not known
    for (with, wanted) in [
        (
            "WITH p, p.k AS n WHERE EXISTS { MATCH (p)-[:F]->(w) WHERE w.k > n }",
            vec![1, 2, 3],
        ),
        (
            "WITH p.k AS n WHERE EXISTS { MATCH (z:P) WHERE z.k = n + 1 }",
            vec![1, 2, 3],
        ),
        (
            "WITH DISTINCT p.k AS n WHERE EXISTS { MATCH (p)-[:F]->(w) }",
            vec![1, 2, 3],
        ),
    ] {
        for language in ["gql", "cypher"] {
            let query = format!("{call} {with} RETURN n ORDER BY n");
            let wanted: Vec<_> = wanted.iter().map(|&n| Value::Int64(n)).collect();
            assert_eq!(found(language, &query), Ok(wanted), "{language} `{query}`");
        }
    }
}

/// The name of a procedure's column in a subquery's pattern means the same in the WHERE of a WITH
/// as in a plain WHERE: the row's node after a YIELD, an error without one.
#[cfg(feature = "gql")]
#[test]
fn a_column_named_in_a_with_where_reads_as_in_a_plain_where() {
    let condition = "EXISTS { MATCH (p)-[:F]->(n) }";
    for (call, wanted) in [
        ("CALL nod()", Err("GRAFEO-Q002")),
        ("CALL nod() YIELD n", Ok(vec![Value::Int64(2)])),
    ] {
        for (with, key) in [
            ("", "p.k"),
            ("WITH p", "p.k"),
            ("WITH DISTINCT p", "p.k"),
            ("WITH p.k AS v", "v"),
        ] {
            for language in ["gql", "cypher"] {
                let query = format!(
                    "{call} MATCH (p:P) {with} WHERE {condition} RETURN {key} AS n ORDER BY n"
                );
                let found = found(language, &query);
                let found = found.as_ref().map_err(|error| &error[..11]);
                assert_eq!(
                    found,
                    wanted.as_ref().map_err(|e| *e),
                    "{language} `{query}`"
                );
            }
        }
    }
}

/// A name that a list body in a WHERE reads is checked like any other, so a statement that
/// deletes by a misspelled or dropped one deletes nothing.
#[cfg(feature = "gql")]
#[test]
fn a_list_body_in_a_where_reads_no_unknown_name() {
    for query in [
        "MATCH (p:P) WHERE any(x IN [1] WHERE zed.k IS NULL)",
        "MATCH (p:P) WHERE all(x IN [1] WHERE zed.k IS NULL)",
        "MATCH (p:P) WHERE none(x IN [1] WHERE zed.k = x)",
        "MATCH (p:P) WHERE single(x IN [1] WHERE zed.k IS NULL)",
        "MATCH (p:P) WHERE size([x IN [1] WHERE zed.k IS NULL]) = 1",
        "MATCH (p:P) WHERE size([x IN [1] | zed.k]) = 1",
        "MATCH (p:P) WHERE reduce(s = 0, x IN [1] | coalesce(zed.k, 0)) = 0",
        "MATCH (q:P)-[:F]->(p) WITH p WITH * WHERE none(x IN [9] WHERE q.k = x)",
        "MATCH (q:P)-[:F]->(p) WITH p WITH p WHERE none(x IN [9] WHERE q.k = x)",
        "MATCH (q:P)-[:F]->(p) WITH p, count(*) AS c WHERE none(x IN [9] WHERE q.k = x)",
    ] {
        for language in ["gql", "cypher"] {
            let db = chain();
            let result = db.execute_language(&format!("{query} DETACH DELETE p"), language, None);
            let error = result.expect_err(query).to_string();
            assert!(
                error.contains("GRAFEO-Q002"),
                "{language} `{query}`: {error}"
            );
            assert_eq!(
                rows(&db, "MATCH (p:P) RETURN p.k").1.len(),
                4,
                "{language} `{query}`"
            );
        }
    }
}

/// The same in each place of a repeated pattern, whatever number of steps it may have.
#[cfg(feature = "gql")]
#[test]
fn a_repeated_pattern_reads_no_unknown_name() {
    for search in ["", "ANY SHORTEST "] {
        for repeat in ["{1}", "{1,3}", "{0,2}"] {
            for pattern in [
                "((a)-[r:F]->(b) WHERE zed.k IS NULL)@",
                "((a)-[r:F WHERE zed.k IS NULL]->(b))@",
                "((a)-[r:F {k: zed.k}]->(b))@",
                "((a WHERE zed.k IS NULL)-[r:F]->(b))@",
                "((a)-[r:F]->(b WHERE zed.k IS NULL))@",
                "((a {k: zed.k})-[r:F]->(b))@",
                "((a)-[r:F]->(b {k: zed.k}))@",
                "((a)-[r:F]->(b)-[s:F WHERE zed.k IS NULL]->(c))@",
                "((a)-[r:F]->(b WHERE zed.k IS NULL)-[s:F]->(c))@",
                "(a)-[r:F WHERE zed.k IS NULL]->@(b)",
            ] {
                if !search.is_empty() && pattern.starts_with("((") {
                    // Not supported, whatever it reads
                    continue;
                }
                let pattern = pattern.replace('@', repeat);
                let query = format!("MATCH (p:P) MATCH {search}{pattern} DETACH DELETE p");
                let db = chain();
                let error = db.execute(&query).expect_err(&query).to_string();
                assert!(
                    error.contains("Undefined variable 'zed'"),
                    "`{query}`: {error}"
                );
                assert_eq!(rows(&db, "MATCH (p:P) RETURN p.k").1.len(), 4, "`{query}`");
            }
        }
    }
}

/// The condition of an edge with a quantifier, or a list body in any element of a pattern, may read
/// what the pattern binds later.
#[cfg(feature = "gql")]
#[test]
fn a_list_body_in_a_pattern_reads_a_later_node() {
    for (language, pattern, wanted) in [
        (
            "gql",
            "(a)-[r:F WHERE a.k + 2 = b.k]->{1,2}()-[:F]->(b)",
            vec![1, 2],
        ),
        (
            "gql",
            "(a)-[r:F WHERE a.k + 2 = b.k]->{1}(), ()-[:F]->(b)",
            vec![1, 2],
        ),
        (
            "cypher",
            "(a)-[r:F*1..2 WHERE a.k + 2 = b.k]->()-[:F]->(b)",
            vec![1, 2],
        ),
        (
            "gql",
            "(a WHERE any(x IN [3] WHERE x = b.k))-[:F]->(b)",
            vec![2],
        ),
        (
            "gql",
            "(a WHERE a.k < 3 AND reduce(s = 0, x IN [1] | s + b.k) = 3)-[:F]->(b)",
            vec![2],
        ),
        (
            "cypher",
            "(a {k: size([x IN [3, 2] WHERE x = b.k])})-[:F]->(b)",
            vec![1],
        ),
    ] {
        let query = format!("MATCH {pattern} RETURN a.k AS n ORDER BY n");
        let kept: Vec<_> = (1..=4)
            .filter(|key| !wanted.contains(key))
            .map(|key| vec![Value::Int64(key)])
            .collect();
        let wanted: Vec<_> = wanted.into_iter().map(Value::Int64).collect();
        assert_eq!(found(language, &query), Ok(wanted), "{language} `{query}`");
        let db = chain();
        let delete = format!("MATCH {pattern} DETACH DELETE a");
        db.execute_language(&delete, language, None).expect(&delete);
        assert_eq!(
            rows(&db, "MATCH (p:P) RETURN p.k ORDER BY p.k").1,
            kept,
            "{language} `{delete}`"
        );
    }
}

/// The condition of any element of a pattern may read what the MATCH binds later, as in the MATCH's
/// own WHERE: a `#` in the pattern is where the condition stands, and nothing in the other.
#[cfg(feature = "gql")]
#[test]
fn a_condition_in_a_pattern_reads_a_later_element() {
    let (gql, both): (&[&str], &[&str]) = (&["gql"], &["gql", "cypher"]);
    for (languages, pattern, condition, wanted) in [
        (gql, "(a#)-[:F]->(b)", "b.k = 3", 2),
        (gql, "(a#)-[r:F]->(b)", "a.k = 2 AND r IS NOT NULL", 2),
        (both, "(a)-[r:F#]->()-[:F]->(b)", "a.k + b.k > 4", 2),
        // An element of another part, and one that a part before has bound
        (gql, "(a#)-[:F]->(), (b)", "b.k = a.k + 3", 1),
        (both, "(a)-[r:F#]->(), (b)", "b.k = a.k + 3", 1),
        (gql, "(a#)-[:F]->(b), (b)-[:F]->(c)", "c.k = 4", 2),
        (gql, "(b)-[:F]->(c), (a#)-[:F]->(b)", "b.k = 3", 2),
        (gql, "(b {k: 3}) MATCH (a#)-[:F]->(b)", "a.k < b.k", 2),
    ] {
        let inside = pattern.replace('#', &format!(" WHERE {condition}"));
        let below = format!("{} WHERE {condition}", pattern.replace('#', ""));
        for language in languages {
            for written in [&inside, &below] {
                let query = format!("MATCH {written} RETURN a.k AS n");
                let wanted = vec![Value::Int64(wanted)];
                assert_eq!(found(language, &query), Ok(wanted), "{language} `{query}`");
            }
        }
    }
    for (query, wanted) in [
        (
            "MATCH ((a WHERE b.k = 3)-[:F]->(b)){1} RETURN a[0].k AS n",
            vec![2],
        ),
        // The condition of an edge that a row lacks holds
        (
            "MATCH (a)-[r:F WHERE b.k = 4]->?()-[:F]->(b) RETURN a.k AS n ORDER BY n",
            vec![1, 2, 2, 3],
        ),
    ] {
        let wanted = wanted.into_iter().map(Value::Int64).collect();
        assert_eq!(found("gql", query), Ok(wanted), "`{query}`");
    }
}

/// The map of an element reads a later element too, also in an OPTIONAL MATCH, which keeps the rows
/// without a match; a name that no element has stays unknown.
#[cfg(feature = "gql")]
#[test]
fn a_map_in_a_pattern_reads_a_later_element() {
    let number = Value::Int64;
    for language in ["gql", "cypher"] {
        for (query, wanted) in [
            ("MATCH (a {k: b.k - 1})-[:F]->(b {k: 3})", vec![number(2)]),
            ("MATCH (a {k: b.k - 3})-[:F]->(), (b)", vec![number(1)]),
            (
                "MATCH (a {k: c.k - 2})-[:F]->(b), (b)-[:F]->(c {k: 4})",
                vec![number(2)],
            ),
            (
                "MATCH (b)-[:F]->(c), (a {k: b.k - 1})-[:F]->(b {k: 3})",
                vec![number(2)],
            ),
            ("MATCH (a)-[:F {w: b.k}]->()-[:F]->(b)", vec![]),
            (
                "MATCH (z:P) OPTIONAL MATCH (a {k: b.k - 1})-[:F]->(b {k: z.k})",
                vec![Value::Null, number(1), number(2), number(3)],
            ),
        ] {
            let query = format!("{query} RETURN a.k AS n");
            let mut rows = found(language, &query).expect(&query);
            rows.sort_by_key(Value::as_int64);
            assert_eq!(rows, wanted, "{language} `{query}`");
        }
        let query = "MATCH (a {k: c.k})-[:F]->(b) RETURN a.k AS n";
        let error = found(language, query).unwrap_err();
        assert!(
            error.contains("Undefined variable 'c'"),
            "{language}: {error}"
        );
    }
    let query = "MATCH (z:P) OPTIONAL MATCH (a WHERE b.k = z.k AND z.k < 4)-[:F]->(b) \
                 RETURN a.k AS n ORDER BY z.k";
    let wanted = vec![Value::Null, number(1), number(2), Value::Null];
    assert_eq!(found("gql", query), Ok(wanted), "`{query}`");
}

/// In a body, a condition that reads a name of the row around it stays on its node, also where a
/// later element has that name: a search over every node for each row is slow.
#[cfg(feature = "gql")]
#[test]
fn a_condition_in_a_body_that_reads_the_row_stays_on_its_node() {
    let stays = |language: &str, query: &str| {
        let result = chain().execute_language(&format!("EXPLAIN {query}"), language, None);
        let plan = format!("{}", result.unwrap().rows()[0][0]);
        let (_, below) = plan.split_once("q.k Eq").expect(&plan);
        let (between, _) = below.split_once("NodeScan (q:P)").expect(&plan);
        assert!(
            !between.contains("Expand") && !between.contains("Join"),
            "{language} `{query}`: {plan}"
        );
    };
    let one_part = "(q:P {k: n.k - 1})-[:F]->(n)";
    for pattern in [
        one_part,
        "(q:P {k: n.k - 1}), (n)-[:F]->(r)",
        "(q:P {k: n.k - 1}), (q)-[:F]->(n)",
    ] {
        for language in ["gql", "cypher"] {
            stays(
                language,
                &format!("MATCH (n:P) RETURN COUNT {{ MATCH {pattern} }} AS c"),
            );
            stays(
                language,
                &format!("MATCH (n:P) WHERE EXISTS {{ MATCH {pattern} }} RETURN n.k AS k"),
            );
        }
        stays(
            "gql",
            &format!("MATCH (n:P) RETURN VALUE {{ MATCH {pattern} RETURN sum(q.k) }} AS s"),
        );
    }
    let comprehension = format!("MATCH (n:P) RETURN [{one_part} | q.k] AS l");
    stays("cypher", &comprehension);
}

/// A condition goes below a WITH that passes on what it reads: a list's own variable and the
/// length of a path that goes on are no reason to stay above it.
#[cfg(feature = "gql")]
#[test]
fn a_condition_on_what_a_with_passes_on_goes_below_it() {
    for language in ["gql", "cypher"] {
        for (query, below) in [
            ("MATCH (p:P) WITH p, p.k AS v WHERE p.k = 2 RETURN v", true),
            (
                "MATCH (p:P) WITH p, p.k AS v WHERE any(x IN [1, 2] WHERE x = p.k) RETURN v",
                true,
            ),
            (
                "MATCH q = (a:P)-[:F]->(b) WITH q, a.k AS v WHERE length(q) = 1 RETURN v",
                true,
            ),
            ("MATCH (p:P) WITH p.k AS v, p WHERE v = 2 RETURN v", false),
        ] {
            let result = chain().execute_language(&format!("EXPLAIN {query}"), language, None);
            let plan = format!("{}", result.unwrap().rows()[0][0]);
            let place = |operator: &str| plan.find(operator).expect(&plan);
            assert_eq!(
                place("Project") < place("Filter"),
                below,
                "{language} `{query}`: {plan}"
            );
        }
    }
}
