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
