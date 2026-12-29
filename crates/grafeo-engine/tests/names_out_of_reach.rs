//! A name that a subquery reads, or a bare pattern names, where the statement gives it but not to
//! that place: in a later clause, in another body, or before a `WITH` that drops it. It was null
//! in the subquery and any node in the pattern, so a `DELETE` behind it took nodes it should keep.
//! It is an error now, and what the place can see still runs.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main names_out_of_reach::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// Runs `statement` on the chain 1 to 4: its error, if it has one, and the nodes it leaves.
fn left_by(language: &str, statement: &str) -> (Option<String>, Vec<i64>) {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:P {k: 1})-[:F]->(:P {k: 2})-[:F]->(:P {k: 3})-[:F]->(:P {k: 4})")
        .unwrap();
    db.execute("CREATE PROCEDURE nod() RETURNS (n NODE) AS { MATCH (n:P {k: 3}) RETURN n }")
        .unwrap();
    db.execute(
        "CREATE PROCEDURE one() RETURNS (v INT64) AS { MATCH (p:P {k: 1}) RETURN p.k AS v }",
    )
    .unwrap();
    let error = db.execute_language(statement, language, None).err();
    let left = db
        .execute("MATCH (p:P) RETURN p.k AS k ORDER BY k")
        .unwrap();
    let left = left.rows().iter().map(|row| match row[0] {
        Value::Int64(k) => k,
        ref other => panic!("{other:?}"),
    });
    (error.map(|error| error.to_string()), left.collect())
}

/// Each of `statements`, with the languages it is for, is refused and deletes nothing.
fn refused(statements: &[(&str, String)]) {
    let mut wrong = Vec::new();
    for (languages, statement) in statements {
        for language in languages.split(' ') {
            let (error, left) = left_by(language, statement);
            let undefined = error.as_ref().is_some_and(|error| {
                error.contains("GRAFEO-Q002")
                    && (error.contains("Undefined variable")
                        || error.contains("which the WITH does not return"))
            });
            if !undefined || left != [1, 2, 3, 4] {
                wrong.push(format!("{language}: {statement}: {error:?}, left {left:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Each of `statements` runs and leaves the nodes beside it.
fn runs(statements: &[(&str, &str, &[i64])]) {
    let mut wrong = Vec::new();
    for (languages, statement, want) in statements {
        for language in languages.split(' ') {
            let (error, left) = left_by(language, statement);
            if error.is_some() || left != *want {
                wrong.push(format!("{language}: {statement}: {error:?}, left {left:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Conditions whose subquery reads `y`: in a `WHERE`, in a pattern, one body further in, and in a
/// test that null passes.
const READS: [&str; 5] = [
    "NOT EXISTS { MATCH (x)-[:F]->(q) WHERE q.k = y.k }",
    "COUNT { MATCH (x)-[:F]->(q) WHERE q.k = y.k } = 0",
    "NOT EXISTS { MATCH (x)-[:F]->(q {k: y.k}) }",
    "NOT EXISTS { MATCH (x)-[:F]->(q) WHERE EXISTS { MATCH (q)-[:F]->(r) WHERE r.k = y.k } }",
    "EXISTS { MATCH (x) WHERE y.k IS NULL }",
];

#[test]
fn a_subquery_may_not_read_a_name_given_elsewhere() {
    let mut statements = Vec::new();
    for (languages, form) in [
        // Given later
        (
            "gql cypher",
            "MATCH (x:P) WHERE @ MATCH (y:P {k: 1}) DETACH DELETE x",
        ),
        (
            "gql cypher",
            "MATCH (x:P) WHERE @ WITH x, x AS y DETACH DELETE x",
        ),
        (
            "gql cypher",
            "MATCH (x:P) WHERE @ UNWIND [1] AS y DETACH DELETE x",
        ),
        ("cypher", "MATCH (x:P) WHERE @ CREATE (y:Q) DETACH DELETE x"),
        ("gql", "MATCH (x:P) WHERE @ INSERT (y:Q) DETACH DELETE x"),
        (
            "gql cypher",
            "MATCH (x:P) WHERE @ OPTIONAL MATCH (x)-[:F]->(y) DETACH DELETE x",
        ),
        (
            "gql cypher",
            "MATCH (x:P) WITH x, x AS y, @ AS h WHERE h DETACH DELETE x",
        ),
        // Dropped by a WITH
        (
            "gql cypher",
            "MATCH (x:P), (y:P {k: 2}) WITH x MATCH (x) WHERE @ DETACH DELETE x",
        ),
        (
            "gql cypher",
            "MATCH (x:P), (y:P {k: 2}) WITH x WITH x WHERE @ DETACH DELETE x",
        ),
        (
            "gql cypher",
            "MATCH (x:P), (y:P {k: 2}) WITH x, count(*) AS c WHERE @ DETACH DELETE x",
        ),
        (
            "gql cypher",
            "MATCH (x:P), (y:P {k: 2}) WITH x, count(*) AS c MATCH (x) WHERE @ DETACH DELETE x",
        ),
        (
            "gql",
            "MATCH (x:P), (y:P {k: 2}) WITH x FILTER @ DETACH DELETE x",
        ),
        // Given in another body
        (
            "gql cypher",
            "MATCH (x:P) WHERE EXISTS { MATCH (y:P {k: 2}) } AND @ DETACH DELETE x",
        ),
        (
            "gql cypher",
            "MATCH (x:P) WHERE EXISTS { MATCH (y:P {k: 2}) } MATCH (x) WHERE @ DETACH DELETE x",
        ),
        (
            "gql cypher",
            "MATCH (x:P) WHERE any(y IN [x] WHERE y.k > 0) AND @ DETACH DELETE x",
        ),
        (
            "gql cypher",
            "MATCH (x:P) CALL (x) { MATCH (y:P {k: 2}) RETURN 1 AS i } MATCH (x) WHERE @ DETACH DELETE x",
        ),
        (
            "gql cypher",
            "MATCH (x:P), (y:P {k: 2}) CALL (x) { MATCH (x) WHERE @ RETURN 1 AS i } DETACH DELETE x",
        ),
        (
            "cypher",
            "MATCH (y:P {k: 2}) CALL { MATCH (x:P) WHERE @ RETURN x } DETACH DELETE x",
        ),
        // Behind a call whose columns only the planner knows
        (
            "gql cypher",
            "CALL nod() MATCH (x:P) WHERE @ DETACH DELETE x",
        ),
        (
            "gql cypher",
            "CALL nod() MATCH (x:P), (y:P {k: 2}) WITH x MATCH (x) WHERE @ DETACH DELETE x",
        ),
    ] {
        for read in READS {
            statements.push((languages, form.replace('@', read)));
        }
    }
    refused(&statements);
}

/// Neither a leading underscore nor backquotes hide a name.
#[test]
fn a_name_of_any_spelling_is_checked() {
    let mut statements = Vec::new();
    for start in ["", "CALL nod() "] {
        for name in ["_y", "_zz", "`a b`", "`*`"] {
            for form in [
                "MATCH (x:P) WHERE NOT EXISTS { MATCH (x)-[:F]->(q) WHERE q.k = y.k } DETACH DELETE x",
                "MATCH (x:P), (y:P {k: 2}) WITH x MATCH (x) \
                 WHERE NOT EXISTS { MATCH (x)-[:F]->(q) WHERE q.k = y.k } DETACH DELETE x",
            ] {
                let form = form.replace("y.k", &format!("{name}.k"));
                let form = form.replace("(y:P", &format!("({name}:P"));
                statements.push(("gql cypher", format!("{start}{form}")));
            }
        }
    }
    refused(&statements);
}

/// Bodies that give the name of the call's column a value of their own and drop it, which
/// `DETACH DELETE x` follows: once they read any node for it, or null.
#[test]
fn a_body_may_not_read_a_name_it_gave_and_dropped() {
    let size = "size([(x)-[:F]->(y) WHERE y = @ | 1]) > 0";
    let mut statements = Vec::new();
    for body in [
        format!("WITH x, 1 AS @ WITH x, count(*) AS c WHERE {size}"),
        format!("WITH x, 1 AS @ WITH x WITH x, count(*) AS c WHERE {size}"),
        "WITH x, 1 AS @ WITH x MATCH (x) WHERE (x)-[:F]->(@)".to_string(),
        "WITH x, 1 AS @ WITH x, count(*) AS c WHERE (x)-[:F]->(@)".to_string(),
        "UNWIND [1] AS @ WITH x, count(*) AS c WHERE (x)-[:F]->(@)".to_string(),
    ] {
        for (name, call) in [
            ("n", "nod()"),
            ("n", "nod() YIELD n"),
            ("other", "nod() YIELD n AS other"),
        ] {
            let body = body.replace('@', name);
            statements.push((
                "cypher",
                format!(
                    "CALL {call} MATCH (x:P) CALL (*) {{ {body} RETURN 1 AS i }} DETACH DELETE x"
                ),
            ));
        }
    }
    refused(&statements);
}

/// A bare pattern brings in no name, so one that a `WITH` further back dropped is an error too.
#[test]
fn a_bare_pattern_may_not_name_what_an_earlier_with_dropped() {
    let mut statements = Vec::new();
    let call = "CALL nod() WITH 1 AS a MATCH (x:P)";
    let first = format!("{call} WHERE (x)-[:F]->(n) DETACH DELETE x");
    statements.push(("cypher", first));
    for start in [
        "MATCH (x:P), (n:P {k: 3})",
        "CALL nod() MATCH (x:P)",
        call,
        "MATCH (x:P), (n:P {k: 3}) WITH x CALL one()",
        "MATCH (x:P), (n:P {k: 1}) WITH x CALL nod()",
    ] {
        for rest in [
            "WITH x WITH x LIMIT 9 WHERE (x)-[:F]->(n) DETACH DELETE x",
            "WITH x WITH x ORDER BY x.k WHERE (x)-[:F]->(n) DETACH DELETE x",
            "WITH x WITH x WHERE (x)-[:F]->(n) DETACH DELETE x",
            "WITH x WITH x, (x)-[:F]->(n) AS h WHERE h DETACH DELETE x",
            "WITH x MATCH (x) WHERE (x)-[:F]->(n) DETACH DELETE x",
            "WITH x UNWIND [1] AS i WITH x, i WHERE (x)-[:F]->(n) DETACH DELETE x",
            "WITH x, count(*) AS c MATCH (x) WHERE (x)-[:F]->(n) DETACH DELETE x",
            "WITH x CALL (*) { WITH x MATCH (x) WHERE (x)-[:F]->(n) RETURN 1 AS i } DETACH DELETE x",
            "WITH x WITH x ORDER BY exists((x)-[:F]->(n)) DESC LIMIT 1 DETACH DELETE x",
            "WITH x WITH x AS y ORDER BY exists((x)-[:F]->(n)) DESC LIMIT 1 DETACH DELETE y",
            "WITH x WITH DISTINCT x ORDER BY exists((x)-[:F]->(n)) DESC LIMIT 1 DETACH DELETE x",
            "WITH x WITH * ORDER BY exists((x)-[:F]->(n)) DESC LIMIT 1 DETACH DELETE x",
            "WITH x CALL one() WITH x ORDER BY exists((x)-[:F]->(n)) DESC LIMIT 1 DETACH DELETE x",
            "WITH x RETURN x.k AS k ORDER BY exists((x)-[:F]->(n))",
        ] {
            statements.push(("cypher", format!("{start} {rest}")));
        }
    }
    refused(&statements);
}

/// The same where the pattern is a value that a clause writes or matches: it wrote true for a node
/// that no edge joins to the dropped one.
#[test]
fn a_bare_pattern_as_a_value_may_not_name_what_a_with_dropped() {
    let mut statements = Vec::new();
    for start in [
        "MATCH (x:P), (n:P {k: 4}) WITH x",
        "CALL nod() MATCH (x:P) WITH x",
        "MATCH (x:P), (n:P {k: 4}) WITH x CALL one()",
    ] {
        for rest in [
            "SET x.v = exists((x)-[:F]->(n))",
            "SET x += {v: exists((x)-[:F]->(n))}",
            "CREATE (:P {k: x.k, v: exists((x)-[:F]->(n))})",
            "CREATE (:Q) CREATE (:P {k: x.k, v: exists((x)-[:F]->(n))})",
            "MERGE (:P {k: x.k, v: exists((x)-[:F]->(n))})",
            "MERGE (y:P {k: x.k}) ON MATCH SET y.k = 9, y.v = exists((x)-[:F]->(n))",
            "MERGE (y:P {k: x.k + 9}) ON CREATE SET y.v = exists((x)-[:F]->(n))",
            "MATCH (y:P {v: exists((x)-[:F]->(n))}) DETACH DELETE y",
            "OPTIONAL MATCH (y:P {v: exists((x)-[:F]->(n))}) DETACH DELETE x",
            "FOREACH (i IN [1] | SET x.k = 9, x.v = exists((x)-[:F]->(n)))",
            "UNWIND [(x)-[:F]->(n)] AS h WITH x, h WHERE h DETACH DELETE x",
            "WITH x, any(i IN [1] WHERE (x)-[:F]->(n)) AS h MATCH (x) WHERE h DETACH DELETE x",
            "RETURN any(i IN [1] WHERE (x)-[:F]->(n)) AS h",
        ] {
            statements.push(("cypher", format!("{start} {rest}")));
        }
    }
    refused(&statements);
}

/// Nor may one in the body of a `CALL` name a variable around it that the body does not import.
#[test]
fn a_bare_pattern_in_a_body_may_not_name_what_the_body_does_not_import() {
    refused(
        &[
            "MATCH (x:P), (n:P {k: 3}) CALL (x) { MATCH (x) WHERE (x)-[:F]->(n) RETURN 1 AS i } DETACH DELETE x",
            "MATCH (x:P), (n:P {k: 3}) CALL { WITH x MATCH (x) WHERE (x)-[:F]->(n) RETURN 1 AS i } DETACH DELETE x",
            "MATCH (n:P {k: 3}) CALL { MATCH (x:P) WHERE (x)-[:F]->(n) RETURN x } DETACH DELETE x",
            "MATCH (x:P), (n:P {k: 3}) WITH x CALL nod() CALL (x) { MATCH (x) WHERE (x)-[:F]->(n) RETURN 1 AS i } DETACH DELETE x",
            "CALL nod() YIELD n MATCH (x:P) CALL (x) { MATCH (y:P) WHERE y.k = x.k AND (x)-[:F]->(n) RETURN y } DETACH DELETE y",
            "MATCH (x:P), (n:P {k: 3}) CALL (x) { WITH x ORDER BY exists((x)-[:F]->(n)) DESC RETURN 1 AS i } DETACH DELETE x",
            "MATCH (x:P), (n:P {k: 3}) CALL (x) { RETURN 1 AS i ORDER BY exists((x)-[:F]->(n)) DESC } DETACH DELETE x",
            "MATCH (n:P {k: 3}) CALL { MATCH (x:P) WITH x ORDER BY exists((x)-[:F]->(n)) DESC LIMIT 1 RETURN x } DETACH DELETE x",
        ]
        .map(|statement| ("cypher", statement.to_string())),
    );
}

/// Each statement but the marked ones means the node before 3, which is 2.
#[test]
fn a_name_in_reach_is_read() {
    runs(&[
        // The WHERE of a plain WITH sees what the WITH drops
        (
            "gql cypher",
            "MATCH (x:P), (y:P {k: 3}) WITH x WHERE EXISTS { MATCH (x)-[:F]->(q) WHERE q.k = y.k } DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "gql cypher",
            "CALL nod() MATCH (x:P) WITH x WHERE EXISTS { MATCH (x)-[:F]->(q) WHERE q.k = n.k } DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "MATCH (x:P) CALL (*) { WITH x, 3 AS n WITH x WHERE EXISTS { MATCH (x)-[:F]->(y) WHERE y.k = n } RETURN 1 AS i } DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "CALL nod() MATCH (x:P) CALL (*) { WITH x, 3 AS n WITH x WHERE EXISTS { MATCH (x)-[:F]->(y) WHERE y.k = n } RETURN 1 AS i } DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "CALL nod() MATCH (x:P) CALL (*) { WITH x, 3 AS n WITH x WHERE size([(x)-[:F]->(y) WHERE y.k = n | 1]) > 0 RETURN 1 AS i } DETACH DELETE x",
            &[1, 3, 4],
        ),
        // Passed on, or given anew
        (
            "gql cypher",
            "MATCH (x:P), (y:P {k: 3}) WITH x, y, count(*) AS c MATCH (x) WHERE EXISTS { MATCH (x)-[:F]->(q) WHERE q.k = y.k } DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "gql cypher",
            "MATCH (x:P), (y:P {k: 1}) WITH x MATCH (y:P {k: 3}) WHERE EXISTS { MATCH (x)-[:F]->(q) WHERE q.k = y.k } DETACH DELETE x",
            &[1, 3, 4],
        ),
        // A column of a call without YIELD, also behind a `*`
        (
            "gql cypher",
            "CALL nod() MATCH (x:P) WHERE EXISTS { MATCH (x)-[:F]->(q) WHERE q.k = n.k } DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "gql cypher",
            "CALL nod() MATCH (x:P) WITH * MATCH (x) WHERE EXISTS { MATCH (x)-[:F]->(q) WHERE q.k = n.k } DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "CALL nod() MATCH (x:P) WITH *, 1 AS o MATCH (x) WHERE EXISTS { MATCH (x)-[:F]->(q) WHERE q.k = n.k } DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "CALL nod() MATCH (x:P) CALL (*) { MATCH (x) WHERE EXISTS { MATCH (x)-[:F]->(q) WHERE q.k = n.k } RETURN 1 AS i } DETACH DELETE x",
            &[1, 3, 4],
        ),
        // A path of the body, and one of the row
        (
            "gql cypher",
            "MATCH (x:P) WHERE EXISTS { MATCH t = (x)-[:F]->(q) WHERE length(t) = 1 AND q.k = 3 } DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "gql cypher",
            "MATCH t = (x:P)-[:F]->(z:P {k: 3}) WHERE EXISTS { MATCH (x)-[:F]->(q) WHERE length(t) = 1 } DETACH DELETE x",
            &[1, 3, 4],
        ),
        // Names of any spelling
        (
            "gql cypher",
            "MATCH (x:P), (_y:P {k: 3}) WHERE EXISTS { MATCH (x)-[:F]->(q) WHERE q.k = _y.k } DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "gql cypher",
            "MATCH (x:P), (`a b`:P {k: 3}) WHERE EXISTS { MATCH (x)-[:F]->(q) WHERE q.k = `a b`.k } DETACH DELETE x",
            &[1, 3, 4],
        ),
    ]);
}

/// A sort key reads the rows below the `WITH` or `RETURN` it sorts, so also what that one drops.
#[test]
fn a_bare_pattern_in_a_sort_key_reads_the_rows_below() {
    let statements = [
        "MATCH (x:P), (n:P {k: 3}) WITH x @ DETACH DELETE x",
        "MATCH (x:P), (n:P {k: 3}) WITH x, n WITH x @ DETACH DELETE x",
        "MATCH (x:P), (n:P {k: 3}) WITH x, n WITH x, n @ DETACH DELETE x",
        // Given anew, by a WITH, a pattern and a call
        "MATCH (x:P), (n:P {k: 1}) WITH x MATCH (m:P {k: 3}) WITH x, m AS n @ DETACH DELETE x",
        "MATCH (x:P), (n:P {k: 1}) WITH x MATCH (m:P {k: 3}) WITH *, m AS n @ DETACH DELETE x",
        "MATCH (x:P), (n:P {k: 1}) WITH x MATCH (x), (n:P {k: 3}) WITH x @ DETACH DELETE x",
        "MATCH (x:P), (n:P {k: 1}) WITH x CALL nod() WITH x @ DETACH DELETE x",
        "CALL nod() MATCH (x:P) WITH x @ DETACH DELETE x",
        "CALL nod() MATCH (x:P) WITH * @ DETACH DELETE x",
        // Imported
        "MATCH (n:P {k: 3}) CALL (n) { MATCH (x:P) WITH x WITH x @ RETURN x } DETACH DELETE x",
        "MATCH (n:P {k: 3}) CALL { WITH n MATCH (x:P) WITH x @ RETURN x } DETACH DELETE x",
        "MATCH (n:P {k: 3}) CALL (n) { MATCH (x:P) RETURN x @ } DETACH DELETE x",
    ];
    let key = "ORDER BY exists((x)-[:F]->(n)) DESC LIMIT 1";
    let statements = statements.map(|statement| statement.replace('@', key));
    runs(
        &statements
            .each_ref()
            .map(|statement| ("cypher", statement.as_str(), &[1, 3, 4][..])),
    );
}

#[test]
fn a_bare_pattern_names_what_it_can_see() {
    runs(&[
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 3}) WITH x WHERE (x)-[:F]->(n) DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 3}) WITH x, n WITH x, n LIMIT 9 WHERE (x)-[:F]->(n) DETACH DELETE x",
            &[1, 3, 4],
        ),
        // Given anew, by a clause and by a second call
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 1}) WITH x MATCH (n:P {k: 3}) WHERE (x)-[:F]->(n) DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 1}) WITH x MATCH (x), (n:P {k: 3}) WITH x, n WHERE (x)-[:F]->(n) DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "CALL nod() MATCH (x:P) WITH x CALL nod() MATCH (x) WHERE (x)-[:F]->(n) DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 1}) WITH x CALL nod() MATCH (x) WHERE (x)-[:F]->(n) DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "UNWIND [1] AS n MATCH (x:P) WITH x CALL nod() WITH * WHERE (x)-[:F]->(n) DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 1}) WITH x CALL nod() WITH x, [(x)-[:F]->(n)] AS l UNWIND l AS h WITH x, h WHERE h DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 1}) WITH x CALL nod() CALL (*) { WITH x WHERE (x)-[:F]->(n) RETURN 1 AS i } DETACH DELETE x",
            &[1, 3, 4],
        ),
        // Given anew by the clause that has the pattern, or by a CREATE before it
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 1}) WITH x CREATE (n:Q {v: 1}) CREATE (:Q {v: exists((x)-[:F]->(n))}) DETACH DELETE x",
            &[],
        ),
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 1}) WITH x MATCH (n:P {k: 3}) SET n.v = exists((x)-[:F]->(n)) DETACH DELETE x",
            &[],
        ),
        // The body's own name, where the row around it has another of that name
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 4}) CALL (x) { MATCH (n:P {k: 3}) WHERE (x)-[:F]->(n) RETURN n AS y } DETACH DELETE x",
            &[1, 3, 4],
        ),
        // Imported, also where a WITH of the body leaves it out
        (
            "cypher",
            "CALL nod() YIELD n MATCH (x:P) CALL (x, n) { MATCH (y:P) WHERE y.k = x.k AND (x)-[:F]->(n) RETURN y } DETACH DELETE y",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 3}) CALL (x, n) { MATCH (x) WHERE (x)-[:F]->(n) RETURN 1 AS i } DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 3}) CALL (x, n) { WITH x MATCH (x) WHERE (x)-[:F]->(n) RETURN 1 AS i } DETACH DELETE x",
            &[1, 3, 4],
        ),
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 3}) CALL (*) { WITH x MATCH (x) WHERE (x)-[:F]->(n) RETURN 1 AS i } DETACH DELETE x",
            &[1, 3, 4],
        ),
        // A name of the subquery or the comprehension around it is its own
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 1}) WITH x MATCH (x) WHERE EXISTS { MATCH (x)-[:F]->(n) WHERE (n)-[:F]->() } DETACH DELETE x",
            &[3, 4],
        ),
        (
            "cypher",
            "MATCH (x:P), (n:P {k: 1}) WITH x MATCH (x) WHERE size([(x)-[:F]->(n) WHERE (n)-[:F]->() | 1]) > 0 DETACH DELETE x",
            &[3, 4],
        ),
        // A name that nothing gives is a new variable, as before
        (
            "cypher",
            "MATCH (x:P) WHERE (x)-[:F]->(z) DETACH DELETE x",
            &[4],
        ),
        (
            "cypher",
            "MATCH (x:P) WITH x MATCH (x) WHERE (x)-[:F]->(z) DETACH DELETE x",
            &[4],
        ),
        // The same in a list, behind a call and a WITH
        (
            "cypher",
            "CALL nod() MATCH (x:P) WITH x MATCH (x) WHERE any(i IN [1] WHERE (x)-[:F]->(z)) DETACH DELETE x",
            &[4],
        ),
        (
            "cypher",
            "CALL nod() MATCH (x:P) CALL (*) { WITH x WITH x MATCH (x) WHERE any(i IN [1] WHERE (x)-[:F]->(z)) RETURN 1 AS i } DETACH DELETE x",
            &[4],
        ),
        (
            "cypher",
            "CALL nod() MATCH (x:P) CALL (*) { WITH x UNWIND [(x)-[:F]->(z)] AS h WITH h WHERE h RETURN 1 AS i } DETACH DELETE x",
            &[4],
        ),
        (
            "gql",
            "CALL nod() MATCH (x:P) CALL (x) { MATCH (x) WHERE any(i IN [1] WHERE EXISTS { (x)-[:F]->(z) }) RETURN 1 AS i } DETACH DELETE x",
            &[4],
        ),
        (
            "cypher",
            "CALL nod() MATCH (x:P) CALL (*) { WITH x WHERE any(i IN [1] WHERE (x)-[:F]->(n)) RETURN 1 AS i } DETACH DELETE x",
            &[1, 3, 4],
        ),
    ]);
}
