//! A column of a procedure called without `YIELD` that has the name of a variable of the query:
//! the query cannot read such a column by its name, so each statement does what it does with the
//! column under another name, `YIELD n AS other`. Until 0.6.5 a write after such a call could
//! change the node the procedure gave, not the one the pattern matched.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main call_column_names::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_common::utils::gqlstatus::GqlStatus;
use grafeo_engine::GrafeoDB;

fn database() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for statement in [
        "INSERT (:P {k: 1})-[:F]->(:P {k: 2})-[:F]->(:P {k: 3})",
        "CREATE PROCEDURE nod() RETURNS (n NODE) AS { MATCH (n:P {k: 3}) RETURN n }",
        "CREATE PROCEDURE edg() RETURNS (n EDGE) AS { MATCH (:P {k: 2})-[n:F]->() RETURN n }",
        "CREATE PROCEDURE one() RETURNS (n INT64) AS { RETURN 7 AS n }",
        "CREATE PROCEDURE oth() RETURNS (o INT64) AS { RETURN 7 AS o }",
        "CREATE PROCEDURE three() RETURNS (n INT64) AS { UNWIND [1, 2, 3] AS n RETURN n }",
    ] {
        db.execute(statement).unwrap();
    }
    db
}

type Outcome = (Result<Vec<Vec<Value>>, String>, String);

/// The rows of `query`, or its error's code, and the graph after it.
fn outcome(query: &str, language: &str) -> Outcome {
    outcome_in(&database(), query, language)
}

fn outcome_in(db: &GrafeoDB, query: &str, language: &str) -> Outcome {
    let rows = db
        .execute_language(query, language, None)
        .map(|result| result.rows().to_vec())
        .map_err(|error| GqlStatus::from(&error).as_str().to_string());
    let after = |query| format!("{:?}", db.execute(query).unwrap().rows());
    let graph = [
        "MATCH (x) RETURN labels(x), x.k, x.hit, x.c ORDER BY x.k, id(x)",
        "MATCH (a)-[:F]->(b) RETURN a.k, b.k ORDER BY a.k, b.k",
    ];
    (rows, graph.map(after).join(" "))
}

/// Each of `statements`, with `{c}` as a call without `YIELD`, whose rows and graph `right` does
/// not take, given those of the same statement with the column named apart.
fn wrong(statements: &[&str], right: impl Fn(&Outcome, &Outcome) -> bool) -> Vec<String> {
    let (mut ran, mut wrong) = (0, Vec::new());
    for language in ["gql", "cypher"] {
        for procedure in ["nod", "one", "three"] {
            for statement in statements {
                let with = |call: &str| outcome(&statement.replace("{c}", call), language);
                let named = with(&format!("CALL {procedure}() YIELD n AS other"));
                let plain = with(&format!("CALL {procedure}()"));
                ran += usize::from(named.0.is_ok());
                if !right(&plain, &named) {
                    wrong.push(format!(
                        "{language}, {procedure}: {statement}\n  {plain:?}\n  not {named:?}"
                    ));
                }
            }
        }
    }
    assert!(ran >= statements.len() * 3, "only {ran} statements ran");
    wrong
}

/// Statements that bind `n` before the call.
const BOUND_BEFORE: &[&str] = &[
    "MATCH (n:P {k: 1}) {c} RETURN n.k",
    "MATCH (n:P {k: 1}) {c} WITH n RETURN n.k",
    "MATCH (n:P {k: 1}) {c} WITH n AS q RETURN q.k",
    "MATCH (n:P {k: 1}) {c} RETURN DISTINCT n.k",
    "MATCH (n:P {k: 1}) {c} RETURN count(*)",
    "MATCH (n:P {k: 1}) {c} WITH * RETURN count(*)",
    "MATCH (n:P {k: 1}) {c} WITH DISTINCT * RETURN count(*)",
    "MATCH (n:P {k: 1}) {c} RETURN COUNT { MATCH (n)-[:F]->(m) }",
    "MATCH (n:P {k: 1}) {c} MATCH (n)-[:F]->(m) RETURN m.k",
    "MATCH (n:P {k: 1}) {c} SET n.hit = true",
    "MATCH (n:P {k: 1}) {c} WITH n SET n.hit = true",
    "MATCH (n:P {k: 1}) {c} WITH * SET n.hit = true",
    "MATCH (n:P {k: 1}) {c} CALL { WITH * SET n.hit = true }",
    "MATCH (n:P {k: 1}) {c} CALL { WITH n SET n.hit = true }",
    "MATCH (n:P {k: 1}) {c} DETACH DELETE n",
    "MATCH (n:P {k: 1}) {c} WITH n DETACH DELETE n",
    "MATCH (n:P {k: 1}) {c} WITH * DETACH DELETE n",
    "MATCH (n:P {k: 1}) {c} WITH n AS q DETACH DELETE q",
    "MATCH (n:P {k: 1}) {c} MATCH (n)-[e:F]->(m) DELETE e",
    "MATCH (n:P {k: 1}) {c} FILTER n.k = 3 DETACH DELETE n",
    "MATCH (n:P {k: 1}) {c} WITH n WHERE n.k = 3 DETACH DELETE n",
    "MATCH (n:P {k: 2}) {c} INSERT (:L {k: n.k})",
    "MATCH (n:P {k: 2}) {c} CREATE (:L {k: n.k})",
    "MATCH (n:P {k: 1}) {c} CALL one() RETURN n.k",
    "MATCH (n:P {k: 1}) {c} WITH n ORDER BY n.k LIMIT 1 SET n.hit = true",
    "MATCH (n:P {k: 1}) {c} MERGE (:P {k: n.k + 10})",
    "MATCH (n:P {k: 1}) {c} SET n.c = n.k",
    "MATCH (n:P) {c} WITH n WHERE n.k IS NULL OR n.k > 2 MATCH (a:P {k: 1}) DETACH DELETE a",
    "MATCH (n:P) {c} WITH n WHERE NOT EXISTS { MATCH (n)-[:F]->(m) } DETACH DELETE n",
    "MATCH (n:P {k: 1}) {c} CALL three() WITH n DETACH DELETE n",
];

/// Statements that bind `n` after the call, or in a subquery.
const BOUND_AFTER: &[&str] = &[
    "{c} MATCH (n:P {k: 1}) RETURN n.k",
    "{c} MATCH (n:P) RETURN n.k",
    "{c} MATCH (a:P {k: 2}), (n:P {k: 1}) RETURN n.k",
    "{c} MATCH (a:P {k: 1})-[:F]->(n) RETURN n.k",
    "{c} MATCH (a:P {k: 1})-[n:F]->(b) RETURN b.k",
    "{c} MATCH p = (n:P {k: 1})-[:F]->(b) RETURN length(p), b.k",
    "{c} OPTIONAL MATCH (n:P {k: 1}) RETURN n.k",
    "{c} WITH * MATCH (n:P {k: 1}) RETURN n.k",
    "{c} MATCH (n:P {k: 1}) SET n.hit = true",
    "{c} MATCH (a:P {k: 1})-[:F]->(n) SET n.hit = true",
    "{c} OPTIONAL MATCH (n:P {k: 1}) SET n.hit = true",
    "{c} MATCH (n:P) DETACH DELETE n",
    "{c} MATCH (n:P {k: 1}) DETACH DELETE n",
    "{c} MATCH (a:P {k: 1})-[:F]->(n) DETACH DELETE n",
    "{c} INSERT (n:P {k: 9}) SET n.hit = true",
    "{c} CREATE (n:P {k: 9}) SET n.hit = true",
    "{c} MERGE (n:P {k: 2}) SET n.hit = true",
    "{c} UNWIND [5] AS n RETURN n",
    "{c} UNWIND [5] AS n WITH DISTINCT * RETURN count(*)",
    "{c} WITH DISTINCT * MATCH (n:P {k: 1}) SET n.hit = true",
    "{c} WITH DISTINCT * MERGE (n:P {k: 2}) SET n.hit = true",
    "{c} WITH DISTINCT * CREATE (n:P {k: 9}) SET n.hit = true",
    "{c} WITH DISTINCT * OPTIONAL MATCH (n:P {k: 1}) SET n.hit = true",
    "{c} UNWIND [5] AS n CREATE (:P {k: n})",
    "{c} LET n = 5 INSERT (:P {k: n})",
    "{c} MATCH (a:P {k: 1}) LET n = a DETACH DELETE n",
    "{c} MATCH (a:P {k: 1}) WITH a AS n DETACH DELETE n",
    "{c} FOREACH (x IN [1] | MERGE (n:P {k: 1}) SET n.hit = true)",
    "{c} MATCH (a:P {k: 1}) FOREACH (n IN [a] | SET n.hit = true)",
    "{c} CALL { MATCH (n:P {k: 1}) SET n.hit = true }",
    "{c} CALL { WITH * MATCH (n:P {k: 1}) SET n.hit = true }",
    "{c} CALL (*) { MATCH (n:P {k: 1}) SET n.hit = true }",
    "{c} MATCH (a:P {k: 1}) CALL (a) { MATCH (a)-[:F]->(n) RETURN count(*) AS c } WITH a, c WHERE c = 0 DETACH DELETE a",
    "{c} MATCH (a:P {k: 1}) CALL (*) { MATCH (a)-[:F]->(n) RETURN count(*) AS c } WITH a, c WHERE c = 0 DETACH DELETE a",
    "{c} MATCH (a:P {k: 1}) WITH a, [(a)-[:F]->(n) | n.k] AS l WHERE size(l) = 0 DETACH DELETE a",
    "MATCH (a:P) {c} FILTER NOT EXISTS { MATCH (a)-[:F]->(b) WHERE EXISTS { MATCH (b)-[:F]->(n) } } DETACH DELETE a",
    "MATCH (a:P) {c} FILTER COUNT { MATCH (a)-[:F]->(b) WHERE COUNT { MATCH (b)-[:F]->(n) } > 0 } = 0 DETACH DELETE a",
    "MATCH (a:P) {c} FILTER VALUE { MATCH (a)-[:F]->(n) RETURN count(n) } = 0 DETACH DELETE a",
    "MATCH (a:P) {c} FILTER NOT EXISTS { MATCH (a)-[:F]->(n) WHERE n.k > 2 } DETACH DELETE a",
    "MATCH (a:P) {c} FILTER size([(a)-[:F]->(n) | n.k]) = 0 DETACH DELETE a",
    "{c} UNWIND [2] AS n RETURN COUNT { MATCH (y:P) WHERE y.k <= n } AS a",
    "{c} LET n = 2 RETURN COUNT { MATCH (y:P) WHERE y.k <= n } AS a",
    "{c} WITH *, 2 AS n RETURN COUNT { MATCH (y:P) WHERE y.k <= n } AS a",
    "{c} MATCH (n:P {k: 2}) RETURN COUNT { MATCH (y:P) WHERE y.k <= n.k } AS a",
    "{c} WITH 2 AS n MATCH (x:P) WHERE COUNT { MATCH (y:P) WHERE y.k <= n } = 1 DETACH DELETE x",
    "MATCH (a:P) {c} FILTER NOT EXISTS { MATCH (a)-[:F]->(n) } DETACH DELETE a",
    "MATCH (a:P) {c} WITH a WHERE NOT EXISTS { MATCH (a)-[:F]->(n) } DETACH DELETE a",
    "MATCH (a:P) {c} WITH * WHERE NOT EXISTS { MATCH (a)-[:F]->(n) } DETACH DELETE a",
    "MATCH (a:P) {c} FILTER COUNT { MATCH (a)-[:F]->(n) } = 0 DETACH DELETE a",
    "MATCH (a:P) {c} OPTIONAL MATCH (a)-[:F]->(n) WITH a, n WHERE n IS NULL DETACH DELETE a",
];

#[test]
fn a_statement_reads_its_own_variable_after_a_call() {
    for statements in [BOUND_BEFORE, BOUND_AFTER] {
        let wrong = wrong(statements, |plain, named| plain == named);
        assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
    }
}

/// What a subquery reads of the column by its name is right or an error, never a null: a null
/// makes `NOT EXISTS` true and the `DELETE` after it take every node.
#[test]
fn a_subquery_reads_the_column_or_fails() {
    const READS: &[&str] = &[
        "{c} CALL { WITH * MATCH (x:P) WITH x WHERE NOT EXISTS { MATCH (x)-[:F]->(y) WHERE y.k > {n} } DETACH DELETE x }",
        "{c} CALL { WITH * MATCH (x:P) WITH DISTINCT x WHERE NOT EXISTS { MATCH (x)-[:F]->(y) WHERE y.k > {n} } DETACH DELETE x }",
        "{c} CALL { WITH * MATCH (x:P) WITH x WHERE COUNT { MATCH (x)-[:F]->(y) WHERE y.k > {n} } = 0 DETACH DELETE x }",
        "{c} CALL { WITH * MATCH (x:P) WITH x WHERE size([(x)-[:F]->(y) WHERE y.k > {n} | y.k]) = 0 DETACH DELETE x }",
        "{c} MATCH (x:P) WITH x WHERE NOT EXISTS { MATCH (x)-[:F]->(y) WHERE y.k > {n} } DETACH DELETE x",
        "{c} MATCH (x:P) WITH * WHERE NOT EXISTS { MATCH (x)-[:F]->(y) WHERE y.k > {n} } DETACH DELETE x",
        "{c} MATCH (x:P) WHERE NOT EXISTS { MATCH (x)-[:F]->(y) WHERE y.k > {n} } DETACH DELETE x",
        "{c} MATCH (x:P) WHERE NOT EXISTS { MATCH (x)-[:F]->({k: {n}}) } DETACH DELETE x",
        "{c} MATCH (x:P) WHERE COUNT { MATCH (x)-[:F]->(y) WHERE y.k > {n} } = 0 DETACH DELETE x",
        "{c} MATCH (x:P) WHERE size([(x)-[:F]->(y) WHERE y.k > {n} | y.k]) = 0 DETACH DELETE x",
        "{c} MATCH (x:P) SET x.hit = NOT EXISTS { MATCH (x)-[:F]->(y) WHERE y.k > {n} }",
        "{c} MATCH (x:P) RETURN COUNT { MATCH (x)-[:F]->(y) WHERE y.k > {n} } AS c",
        "{c} MATCH (x:P) RETURN x.k AS k ORDER BY COUNT { MATCH (y:P) WHERE y.k < {n} }, k",
        "{c} MATCH (x:P) RETURN COUNT { MATCH (y:P) WHERE y.k < {n} } AS typo, 1 AS n",
        "MATCH (x:P) {c} WITH x WHERE NOT EXISTS { MATCH (x)-[:F]->(y) WHERE y.k > {n} } DETACH DELETE x",
        "MATCH (a:P {k: 1}) {c} MATCH (x:P) WITH x WHERE NOT EXISTS { MATCH (x)-[:F]->(y) WHERE y.k > {n} } DETACH DELETE x",
        "{c} CREATE (n:Q {v: {n}})",
        "{c} INSERT (n:Q {v: {n}})",
        "{c} INSERT (:Q {v: {n}})",
    ];
    let untouched = outcome("RETURN 1", "gql").1;
    // The column; a name nothing has; a property of one.
    for name in ["n", "typo", "typo.k"] {
        let (mut ran, mut wrong) = (0, Vec::new());
        for language in ["gql", "cypher"] {
            for read in READS {
                let with = |call: &str| {
                    let statement = read.replace("{c}", call).replace("{n}", name);
                    outcome(&statement, language)
                };
                let (plain, named) = (with("CALL one()"), with("CALL one() YIELD n"));
                ran += usize::from(plain.0.is_ok());
                let right = if name == "n" { &named.1 } else { &untouched };
                let refused = plain.0.is_err() && plain.1 == untouched;
                if !refused && (name != "n" || plain != named) {
                    wrong.push(format!(
                        "{language}, {name}: {read}\n  {plain:?}\n  not {right:?}"
                    ));
                }
            }
        }
        assert!(name != "n" || ran > 10, "only {ran} statements ran");
        assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
    }
}

/// The statement gives the name to something else, in another row than the one with the column: a
/// subquery still reads the column, as one that reads `other` after `YIELD n AS other`.
#[test]
fn a_name_given_in_another_row_hides_no_column() {
    const READS: &[&str] = &[
        "{c} RETURN {count} AS n",
        "{c} WITH {count} AS n RETURN n",
        "{c} RETURN {count} AS a, 1 AS n",
        "{c} MATCH (x:P) RETURN {count} AS n",
        "{c} MATCH (x:P) WHERE {count} = 1 RETURN x.k AS n",
        "{c} MATCH (x:P) WHERE {count} = 1 RETURN x.k AS n ORDER BY n LIMIT 2",
        "{c} MATCH (x:P) WHERE {count} = 1 RETURN count(*) AS n",
        "{c} MATCH (x:P) WHERE {count} = 1 WITH x.k AS n RETURN n",
        "{c} MATCH (x:P) WHERE {count} = 1 WITH x AS n RETURN n.k",
        "{c} MATCH (x:P) WHERE {count} = 1 WITH count(*) AS n RETURN n",
        "{c} MATCH (x:P) WHERE {count} = 1 WITH x MATCH (n:P) RETURN x.k AS a, n.k AS b",
        "{c} MATCH (x:P) WHERE {count} = 1 WITH x MATCH (x)-[:F]->(n) SET n.hit = true",
        "{c} MATCH (x:P) WHERE {count} = 1 CALL { MATCH (z:P {k: 1}) RETURN z.k AS n } RETURN x.k",
        "{c} MATCH (x:P) WHERE NOT EXISTS { MATCH (x)-[:F]->(y) WHERE y.k > {n} } WITH x AS n DETACH DELETE n",
        "{c} MATCH (x:P) WHERE NOT EXISTS { MATCH (x)-[:F]->(y) WHERE y.k > {n} } MATCH (n:P) DETACH DELETE x",
        "MATCH (n:P {k: 1}) WITH n.k AS q {c} MATCH (x:P) WHERE {count} = q RETURN x.k",
        "MATCH (n:P {k: 1}) WITH n.k AS q {c} WITH q, {count} AS a RETURN a",
        "CALL { MATCH (n:P {k: 1}) RETURN n.k AS q } {c} MATCH (x:P) WHERE {count} = q RETURN x.k",
        "MATCH (n:P {k: 1}) CALL { {c} MATCH (x:P) RETURN {count} AS a } SET n.hit = true RETURN n.k, a",
        "MATCH (n:P {k: 1}) CALL () { {c} MATCH (x:P) RETURN {count} AS a } RETURN n.k, a",
        "CALL { {c} MATCH (x:P) RETURN {count} AS a UNION ALL MATCH (n:P {k: 2}) RETURN n.k AS a } RETURN a",
        "{c} MATCH (x:P) WHERE {count} = 1 RETURN x.k AS a NEXT MATCH (n:P) RETURN a, n.k AS b",
        "MATCH (n:P {k: 1}) RETURN n.k AS q NEXT {c} MATCH (x:P) WHERE {count} = q RETURN x.k AS a",
    ];
    let mut wrong = Vec::new();
    for language in ["gql", "cypher"] {
        // The node is read where a lower row has a node under the same name.
        for (procedure, property) in [("one", ""), ("three", ""), ("nod", ".k")] {
            // Cypher has no NEXT, and a body in GQL reads the `n` before it (the test below).
            let other = if language == "gql" {
                "MATCH (n:P {k: 1}) CALL {"
            } else {
                "NEXT"
            };
            for read in READS.iter().filter(|read| !read.contains(other)) {
                for first in [
                    "",
                    "MATCH (u:P {k: 1}) ",
                    "UNWIND [1] AS u ",
                    "UNWIND [1] AS u WITH * ",
                ] {
                    let with = |call: &str, name: &str| {
                        let count = "COUNT { MATCH (y:P) WHERE y.k <= {n} }";
                        let read = read.replace("{count}", count);
                        let statement = read.replace("{n}", &format!("{name}{property}"));
                        let call = format!("{first}CALL {procedure}(){call}");
                        outcome(&statement.replace("{c}", &call), language)
                    };
                    let plain = with("", "n");
                    let named = with(" YIELD n AS other", "other");
                    if named.0.is_err() || plain != named {
                        wrong.push(format!(
                            "{language}, {procedure}, {first}: {read}\n  {plain:?}\n  not {named:?}"
                        ));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
}

/// The same with a clause before the `CALL`: a condition whose subquery reads the column stays
/// below the clause that gives the name to something else.
#[test]
fn a_condition_that_reads_the_column_stays_below_the_clause_that_takes_its_name() {
    const FIRST: &[&str] = &[
        "",
        "MATCH (a:P {k: 1}) ",
        "MATCH (a:P {k: 1}), (b:P {k: 2}) ",
        "UNWIND [1] AS u ",
        "UNWIND [1] AS u WITH * ",
        "CALL one() YIELD n AS m ",
        "CALL () { RETURN 1 AS u } ",
    ];
    const CONDITIONS: &[&str] = &[
        "MATCH (x:P) WHERE {read}",
        "MATCH (x:P) WITH * WHERE {read}",
        "MATCH (x:P)-[:F]->(z:P) WHERE {read} AND z.k > x.k",
    ];
    const SUBQUERIES: &[&str] = &[
        "NOT EXISTS { MATCH (x)-[:F]->(y) WHERE y.k * 3 > {n} }",
        "COUNT { MATCH (x)-[:F]->(y) WHERE y.k * 3 > {n} } = 0",
        "NOT EXISTS { MATCH (x)-[:F]->(y) WHERE EXISTS { MATCH (w:P) WHERE w.k = y.k AND w.k * 3 > {n} } }",
    ];
    const LATER: &[&str] = &[
        "MATCH (n:P)",
        "MATCH (n:P {k: 2})",
        "MATCH (x)-[:F]->(n)",
        "MATCH (x)<-[:F]-(n)",
        "MATCH (x)-[:F]->(q)-[:F]->(n)",
        "MATCH (x)-[n:F]->()",
        "MATCH n = (x)-[:F]->()",
        "MATCH (q:P), (n:P {k: q.k})",
    ];
    const ENDS: &[&str] = &["DETACH DELETE x", "RETURN x.k AS k"];
    let (mut ran, mut wrong) = (0, Vec::new());
    for language in ["gql", "cypher"] {
        for first in FIRST {
            for condition in CONDITIONS {
                for subquery in SUBQUERIES {
                    for later in LATER {
                        for end in ENDS {
                            let read = condition.replace("{read}", subquery);
                            let rest = format!("{read} {later} {end}");
                            let with = |call: &str, name: &str| {
                                let rest = rest.replace("{n}", name);
                                outcome(&format!("{first}CALL {call} {rest}"), language)
                            };
                            let plain = with("one()", "n");
                            let named = with("one() YIELD n AS other", "other");
                            ran += 1;
                            if named.0.is_err() || plain != named {
                                wrong.push(format!(
                                    "{language}: {first}CALL one() {rest}\n  {plain:?}\n  not {named:?}"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    wrong.truncate(20);
    assert!(wrong.is_empty(), "of {ran}:\n{}", wrong.join("\n"));
}

/// A bare pattern brings in no name, so one that is a column of the call is that column. A name of
/// nothing in it still stands for any element.
#[test]
fn a_bare_pattern_reads_the_column() {
    const PATTERNS: &[(&str, &str)] = &[
        ("nod", "(x)-[:F]->({n})"),
        ("nod", "({n})<-[:F]-(x)"),
        ("nod", "(x)-[:F]->()-[:F]->({n})"),
        ("nod", "(x)-[:F*1..2]->({n})"),
        ("nod", "(x)-[:F]->({n})-[:F]->(zz)"),
        ("nod", "(x)-[:F]->(zz)"),
        ("nod", "(x)-[:F]->()"),
        ("nod", "(x)-[:F]->(:P {k: 2})"),
        ("edg", "(x)-[{n}:F]->()"),
        ("edg", "(x)-[{n}:F]->(zz)"),
    ];
    const CONDITIONS: &[&str] = &[
        "{p}",
        "NOT {p}",
        "exists({p})",
        "NOT {p} AND x.k > 1",
        "{p} OR x.k = 3",
        "EXISTS { MATCH (x) WHERE {p} }",
        "NOT EXISTS { MATCH (x) WHERE NOT {p} }",
        "COUNT { MATCH (w:P) WHERE w.k = 1 AND {p} } = 1",
    ];
    let mut wrong = Vec::new();
    for (procedure, pattern) in PATTERNS {
        for condition in CONDITIONS {
            for first in ["", "MATCH (a:P {k: 1}) ", "UNWIND [1] AS u "] {
                for rest in [
                    "MATCH (x:P) WHERE {c} DETACH DELETE x",
                    "MATCH (x:P) WITH * WHERE {c} RETURN x.k",
                    "MATCH (x:P) WHERE {c} MATCH (n:P {k: 2}) DETACH DELETE x",
                    "MATCH (x:P) WITH x, {c} AS hit SET x.hit = hit",
                ] {
                    let rest = rest.replace("{c}", condition).replace("{p}", pattern);
                    let with = |call: &str, name: &str| {
                        let rest = rest.replace("{n}", name);
                        outcome(&format!("{first}CALL {procedure}(){call} {rest}"), "cypher")
                    };
                    let (plain, named) = (with("", "n"), with(" YIELD n AS other", "other"));
                    if named.0.is_err() || plain != named {
                        wrong.push(format!(
                            "{first}CALL {procedure}() {}\n  {plain:?}\n  not {named:?}",
                            rest.replace("{n}", "n")
                        ));
                    }
                }
            }
        }
    }
    let count = wrong.len();
    wrong.truncate(20);
    assert!(wrong.is_empty(), "{count}:\n{}", wrong.join("\n"));
}

/// The same where the pattern stands beside an `OPTIONAL MATCH`, a `WITH` that drops the column, a
/// list expression that gives the name, or in a clause that takes only a pattern of one edge:
/// `{n}` is the column, and a plain `n` or `zz` is not. Each runs after a procedure with a column
/// `n` and after one without.
#[test]
fn a_bare_pattern_reads_the_column_wherever_it_stands() {
    const RESTS: &[&str] = &[
        "MATCH (x:P {k: 2}) OPTIONAL MATCH (x)-[:F]->(y) WHERE NOT (x)-[:F]->({n}) DETACH DELETE y",
        "MATCH (x:P {k: 1}) OPTIONAL MATCH (x)-[:F]->(y) WHERE (x)-[:F]->({n}) DETACH DELETE y",
        "MATCH (x:P) OPTIONAL MATCH (x)-[:F]->(y) WHERE y.k > 1 AND (x)-[:F]->({n}) RETURN x.k, y.k",
        "MATCH (x:P) OPTIONAL MATCH (x)-[:F]->(y) WHERE (x)-[:F]->(zz) RETURN x.k, y.k",
        "MATCH (x:P) OPTIONAL MATCH (n:P {k: 2}) WHERE (x)-[:F]->(n) RETURN x.k, n.k",
        "MATCH (x:P) OPTIONAL MATCH (x)-[:F]->(y) WHERE EXISTS { MATCH (q:P) WHERE q.k < {n}.k AND q.k = y.k } DETACH DELETE y",
        "MATCH (x:P) OPTIONAL MATCH (x)-[:F]->(y) WHERE COUNT { MATCH (q:P) WHERE q.k < {n}.k } = 2 DETACH DELETE y",
        "MATCH (x:P) OPTIONAL MATCH (x)-[:F]->(y) WHERE EXISTS { MATCH (x)-[:F]->(q) WHERE q.k = 2 } DETACH DELETE y",
        "MATCH (x:P) WITH x WHERE (x)-[:F]->({n}) DETACH DELETE x",
        "MATCH (x:P) WITH x WHERE NOT (x)-[:F]->({n}) DETACH DELETE x",
        "MATCH (x:P) WITH x WHERE any(i IN [1] WHERE (x)-[:F]->({n})) DETACH DELETE x",
        "MATCH (x:P) WITH x ORDER BY none(i IN [1] WHERE (x)-[:F]->({n})), x.k LIMIT 1 DETACH DELETE x",
        "MATCH (x:P) WITH DISTINCT x WHERE (x)-[:F]->({n}) DETACH DELETE x",
        "MATCH (x:P) WITH x.k AS k, x WHERE (x)-[:F]->({n}) RETURN *",
        "MATCH (x:P) WITH x WHERE (x)-[:F]->({n}) WITH x ORDER BY x.k RETURN x.k",
        "MATCH (x:P) WITH x WHERE (x)-[:F]->(zz) DETACH DELETE x",
        "MATCH (x:P), (q:P {k: 2}) WITH x, q AS n WHERE (x)-[:F]->(n) DETACH DELETE x",
        "MATCH (x:P) WITH x ORDER BY (x)-[:F]->({n}), x.k LIMIT 1 DETACH DELETE x",
        "MATCH (x:P) WITH x ORDER BY (x)-[:F]->({n}) DESC, x.k LIMIT 1 DETACH DELETE x",
        "MATCH (x:P) WITH x ORDER BY (x)-[:F]->(zz), x.k LIMIT 1 DETACH DELETE x",
        "MATCH (x:P) RETURN x.k AS k, size([(x)-[:F]->(y) WHERE (x)-[:F]->({n}) | y.k]) AS s",
        "MATCH (x:P) RETURN x.k AS k, size([(x)-[:F]->(y) WHERE (x)-[:F]->(zz) | y.k]) AS s",
        "MATCH (x:P) WITH x, size([(x)-[:F]->(y) WHERE (x)-[:F]->({n}) | y.k]) AS h SET x.hit = h",
        "MATCH (x:P), (q:P {k: 2}) WITH * WHERE any(n IN [q] WHERE (x)-[:F]->(n)) DETACH DELETE x",
        "MATCH (x:P), (q:P {k: 2}) WITH * WHERE all(n IN [q] WHERE (x)-[:F]->(n)) DETACH DELETE x",
        "MATCH (x:P), (q:P {k: 2}) RETURN x.k AS k, size([n IN [q] WHERE (x)-[:F]->(n)]) AS s",
        "MATCH (x:P), (q:P {k: 2}) RETURN x.k AS k, [n IN [q] | (x)-[:F]->(n)] AS s",
        "MATCH (x:P), (q:P {k: 2}) RETURN x.k AS k, reduce(a = false, n IN [q] | a OR (x)-[:F]->(n)) AS s",
        "MATCH (x:P) WHERE any(i IN [1] WHERE (x)-[:F]->(zz)) DETACH DELETE x",
        "MATCH (x:P) WITH x WHERE any(i IN [1] WHERE (x)-[:F]->(zz)) DETACH DELETE x",
        "MATCH (x:P) WITH x ORDER BY any(i IN [1] WHERE (x)-[:F]->(zz)), x.k LIMIT 1 DETACH DELETE x",
        "MATCH (x:P) SET x.hit = (x)-[:F]->(zz)",
        "MATCH (x:P) WHERE any(i IN [1] WHERE (x)-[:F]->(zz) AND NOT (x)<-[:F]-(zz)) DETACH DELETE x",
        "MATCH (x:P) CREATE (:Q {k: x.k, hit: (x)-[:F]->(zz)})",
        "MATCH (x:P) UNWIND [(x)-[:F]->(zz)] AS h RETURN x.k AS k, h",
    ];
    let mut wrong = Vec::new();
    for procedure in ["nod", "oth"] {
        for first in ["", "MATCH (a:P {k: 1}) ", "UNWIND [1] AS u "] {
            for rest in RESTS {
                let column = rest.contains("{n}");
                if column && procedure == "oth" {
                    continue;
                }
                let with = |call: &str, name: &str| {
                    let rest = rest.replace("{n}", name);
                    outcome(&format!("{first}CALL {procedure}(){call} {rest}"), "cypher")
                };
                let given = if procedure == "nod" { "n" } else { "o" };
                let plain = with("", "n");
                let named = with(&format!(" YIELD {given} AS other"), "other");
                // Without a clause before the call, a WITH cannot tell which names it drops.
                let refused = first.is_empty()
                    && rest.contains(" WITH ")
                    && !rest.contains(" WITH *")
                    && plain.0.as_ref().is_err_and(|code| code == "42000");
                if named.0.is_err() || (plain != named && !refused) {
                    wrong.push(format!(
                        "{first}CALL {procedure}() {rest}\n  {plain:?}\n  not {named:?}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
}

/// The same in every place that starts from another row: the body of a `CALL` subquery, one in a
/// body, `FOREACH`, and each branch of a `UNION`, also one in a body. Only where the row has the
/// column is `n` that column: in the others it is a name of the pattern.
#[test]
fn a_bare_pattern_in_a_body_or_a_branch_reads_the_column_only_where_it_is() {
    /// Where `{p}` stands, and whether its row has the column.
    const PLACES: &[(&str, bool)] = &[
        ("{c} CALL { {p} RETURN y.k AS k } RETURN k", false),
        ("{c} CALL { {p} RETURN y } DETACH DELETE y", false),
        (
            "{c} MATCH (x:P) CALL (x) { {p} RETURN y.k AS k } RETURN x.k, k",
            false,
        ),
        (
            "{c} MATCH (x:P) CALL (*) { {p} RETURN y.k AS k } RETURN x.k, k",
            true,
        ),
        (
            "{c} MATCH (x:P) CALL (*) { {p} RETURN y.k AS k } WITH x, k WHERE x.k = k DETACH DELETE x",
            true,
        ),
        (
            "{c} MATCH (x:P) WITH x CALL (*) { {p} RETURN y.k AS k } RETURN x.k, k",
            false,
        ),
        // A body in a body
        (
            "{c} CALL (*) { CALL (*) { {p} RETURN y } RETURN y } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (x:P) CALL (*) { WITH x CALL (*) { {p} RETURN y.k AS k } RETURN k } RETURN x.k, k",
            true,
        ),
        (
            "{c} MATCH (x:P) CALL (*) { WITH x WITH x CALL (*) { WITH x {p} RETURN y } RETURN y } WITH y DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (x:P) CALL (*) { WITH x CALL (x) { {p} RETURN y.k AS k } RETURN k } RETURN x.k, k",
            false,
        ),
        (
            "{c} MATCH (x:P) CALL (x) { CALL (*) { {p} RETURN y.k AS k } RETURN k } RETURN x.k, k",
            false,
        ),
        // A branch
        ("{c} RETURN 0 AS k UNION ALL {p} RETURN y.k AS k", false),
        (
            "{c} CALL (*) { RETURN 0 AS k UNION ALL {p} RETURN y.k AS k } RETURN k",
            true,
        ),
        (
            "{c} CALL (*) { {p} RETURN y UNION ALL MATCH (y:P {k: 9}) RETURN y } DETACH DELETE y",
            true,
        ),
        (
            "CALL { {c} RETURN 0 AS k UNION ALL {p} RETURN y.k AS k } RETURN k",
            false,
        ),
        // After a body that has a call, and after one that does not take the row
        ("CALL { {c} RETURN 1 AS o } {p} DETACH DELETE y", false),
        (
            "CALL { {c} RETURN 1 AS o } CALL (*) { {p} RETURN y } DETACH DELETE y",
            false,
        ),
    ];
    const PARTS: &[&str] = &[
        "MATCH (y:P) WHERE {b}",
        "MATCH (y:P) WITH y WHERE {b}",
        "MATCH (y:P) WITH y WHERE NOT {b}",
        "MATCH (y:P) WITH * WHERE {b}",
        "MATCH (y:P) WITH y WITH y WHERE {b}",
        "MATCH (y:P) WITH y MATCH (y) WHERE {b}",
        "MATCH (y:P) WITH DISTINCT y WHERE {b}",
        "MATCH (y:P) WITH y, 1 AS r WHERE {b} AND r = 1",
        "MATCH (y:P) WITH y ORDER BY {b}, y.k LIMIT 1",
        "MATCH (y:P) WITH y WHERE any(i IN [1] WHERE {b})",
        "MATCH (y:P) UNWIND [{b}] AS h WITH y, h WHERE h",
        "MATCH (y:P) WITH y, count(*) AS r WHERE {b}",
        "MATCH (y:P) WITH y, count(*) AS r WHERE NOT {b}",
        "MATCH (y:P) WITH y, count(*) AS r MATCH (y) WHERE {b}",
        "MATCH (y:P) WITH y, count(*) AS r WITH y WHERE {b}",
        "MATCH (y:P) WITH y, count(*) AS r ORDER BY r WHERE {b}",
        "MATCH (y:P) WITH y, count(*) AS r ORDER BY {b}, y.k LIMIT 1",
        "MATCH (y:P) WITH y, count(*) AS r WHERE any(i IN [1] WHERE {b})",
        "MATCH (y:P) WITH *, count(*) AS r WHERE {b}",
        "MATCH (y:P) WITH *, count(*) AS r MATCH (y) WHERE NOT {b}",
        "MATCH (y:P) WITH *, count(*) AS r WITH y WHERE {b}",
    ];
    const STATEMENTS: &[(&str, bool)] = &[
        // A body whose first clause is the WITH
        (
            "{c} MATCH (y:P) CALL (*) { WITH y WHERE {b} RETURN 1 AS o } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, 1 AS o WHERE NOT {b} RETURN o } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y CALL (*) { WITH y WHERE {b} RETURN 1 AS o } RETURN o } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (y) { WITH y WHERE {b} RETURN 1 AS o } DETACH DELETE y",
            false,
        ),
        (
            "{c} MATCH (y:P) CALL { WITH y WITH y WHERE {b} RETURN 1 AS o } DETACH DELETE y",
            false,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, count(*) AS r WHERE {b} RETURN r } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH *, count(*) AS r WHERE {b} RETURN r } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL { WITH * WITH y, count(*) AS r WHERE {b} RETURN r } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, count(*) AS r CALL (*) { WITH y WHERE {b} RETURN 1 AS o } RETURN o } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { MATCH (z:Q) WITH count(*) AS r WHERE r = 0 AND {b} RETURN r } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) WITH y CALL (*) { WITH y, count(*) AS r WHERE {b} RETURN r } DETACH DELETE y",
            false,
        ),
        // A name the body gave a value itself is not the column again once a WITH leaves it out
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, 1 AS {e} WITH y WHERE size([(y)-[:F]->(z) WHERE z = {e} | 1]) = 0 RETURN 1 AS o } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, 1 AS {e} WITH y MATCH (y) WHERE {b} RETURN 1 AS o } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, 1 AS {e} WITH y WITH y WHERE NOT {b} RETURN 1 AS o } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, 1 AS {e} WITH y, count(*) AS r WHERE {b} RETURN r } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, 1 AS {e} WITH y WITH y, count(*) AS r WHERE {b} RETURN r } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, 1 AS {e} WITH y CALL (*) { WITH y WHERE {b} RETURN 1 AS o } RETURN o } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, 1 AS {e} WITH y UNWIND [{b}] AS h WITH h WHERE h RETURN h } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { UNWIND [1] AS {e} WITH y WITH y WHERE {b} RETURN 1 AS o } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, 1 AS {e} RETURN 1 AS o } WITH * WHERE {b} DETACH DELETE y",
            true,
        ),
        (
            "UNWIND [1] AS {e} MATCH (y:P) WITH y {c} WITH * WHERE {b} DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, 1 AS {e} WITH y CALL oth() WITH y, count(*) AS r WHERE {b} RETURN r } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, 1 AS {e} WITH y, count(*) AS r CALL oth() MATCH (y) WHERE {b} RETURN r } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, 1 AS {e} WITH y, count(*) AS r CALL oth() UNWIND [{b}] AS h WITH h WHERE h RETURN h } DETACH DELETE y",
            true,
        ),
        (
            "{c} CALL (*) { MATCH (y:Q) WITH y, 1 AS {e} RETURN y UNION ALL MATCH (y:P) WITH y WHERE {b} RETURN y } DETACH DELETE y",
            true,
        ),
        (
            "CALL nod() MATCH (y:P) CALL (*) { WITH y, 1 AS {e} WITH y {c} MATCH (y) WHERE {b} RETURN 1 AS o } DETACH DELETE y",
            true,
        ),
        // The variables of a FOREACH end with it, and no column
        (
            "{c} MATCH (y:P) CALL (*) { FOREACH ({e} IN [1] | SET y.c = 1) WITH y WITH y WHERE {b} RETURN 1 AS o } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { FOREACH ({e} IN [1] | SET y.c = 1) WITH y, count(*) AS r WHERE {b} RETURN r } DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { FOREACH (i IN [1] | FOREACH ({e} IN [1] | SET y.c = 1)) WITH y MATCH (y) WHERE NOT {b} RETURN 1 AS o } DETACH DELETE y",
            true,
        ),
        // The call in the body
        (
            "CALL { {c} MATCH (y:P) WHERE {b} RETURN y } DETACH DELETE y",
            true,
        ),
        (
            "MATCH (x:P) CALL (x) { {c} MATCH (y:P) WITH * WHERE {b} RETURN y.k AS k } RETURN x.k, k",
            true,
        ),
        // A WITH that left the column out, but in a body, which keeps what it takes
        ("{c} MATCH (y:P) WITH y SET y.hit = {b}", false),
        (
            "{c} MATCH (y:P) WITH y FOREACH (i IN [1] | SET y.hit = {b})",
            false,
        ),
        (
            "{c} MATCH (y:P) WITH y, count(*) AS r SET y.hit = {b}",
            false,
        ),
        (
            "{c} MATCH (y:P) WITH y UNWIND [{b}] AS h WITH y, h WHERE h DETACH DELETE y",
            false,
        ),
        (
            "CALL { {c} MATCH (y:P) WITH y UNWIND [{b}] AS h RETURN y, h } WITH y, h WHERE h DETACH DELETE y",
            false,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y UNWIND [{b}] AS h RETURN h } WITH y, h WHERE h DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y, count(*) AS r UNWIND [{b}] AS h RETURN h } WITH y, h WHERE h DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) CALL (*) { WITH y RETURN count(*) AS r } SET y.hit = {b}",
            true,
        ),
        // Around a body or a FOREACH the row is the same as before it
        (
            "{c} MATCH (y:P) CALL (y) { WITH y RETURN 1 AS o } WITH * WHERE {b} DETACH DELETE y",
            true,
        ),
        (
            "{c} MATCH (y:P) FOREACH (i IN [1] | SET y.hit = i) WITH * WHERE {b} DETACH DELETE y",
            true,
        ),
        ("{c} MATCH (y:P) FOREACH (i IN [1] | SET y.hit = {b})", true),
        (
            "{c} MATCH (y:P) FOREACH (i IN [1] | FOREACH (j IN [1] | SET y.hit = {b}))",
            true,
        ),
        (
            "MATCH (y:P) FOREACH (i IN [1] | SET y.hit = {b}) WITH y {c} RETURN y.k",
            false,
        ),
    ];
    let placed = PLACES.iter().flat_map(|(place, has_column)| {
        let fill = |part: &&str| (place.replace("{p}", part), *has_column);
        PARTS.iter().map(fill)
    });
    let whole =
        (STATEMENTS.iter()).map(|(statement, has_column)| (statement.to_string(), *has_column));
    let mut wrong = Vec::new();
    for (statement, has_column) in placed.chain(whole) {
        // A list and a SET take only a pattern of names the row has, as outside a body
        // As without the call, a * beside an aggregate may not know its names
        let star = statement.contains("WITH *, count(*)");
        let by_its_row = statement.contains("size([")
            || !statement.contains("{e}")
                && (["[{b}]", "any(", "hit = {b}"].iter()).any(|at| statement.contains(at));
        // The body's own value, which the WITH that aggregates leaves out: an error either way
        let dropped = statement.contains("1 AS {e} WITH y, count(*) AS r WHERE");
        for first in ["", "UNWIND [1] AS u "] {
            for (end, renamed) in [("n", "other"), ("zz", "zz")] {
                let with = |call: &str, end: &str| {
                    let call = format!("{first}CALL nod(){call}");
                    let pattern = format!("(y)-[:F]->({end})");
                    outcome(
                        &(statement.replace("{c}", &call).replace("{b}", &pattern))
                            .replace("{e}", end),
                        "cypher",
                    )
                };
                let plain = with("", end);
                let named = with(" YIELD n AS other", if has_column { renamed } else { end });
                let refused = plain.0.is_err() && (star || has_column && by_its_row && end == "n");
                if named.0.is_err() != dropped || (plain != named && !refused) {
                    wrong.push(format!(
                        "{first}{statement} ({end})\n  {plain:?}\n  not {named:?}"
                    ));
                }
            }
        }
    }
    let count = wrong.len();
    wrong.truncate(40);
    assert!(wrong.is_empty(), "{count}:\n{}", wrong.join("\n"));
}

/// A condition after an aggregate cannot read the name the `WITH` leaves out: an error as after
/// `YIELD`, not a read of the column.
#[test]
fn a_condition_beside_an_aggregate_reads_no_column_for_a_name_of_the_body() {
    let unchanged = outcome("RETURN 1 AS o", "cypher").1;
    for (call, end) in [("", "n"), ("", "zz"), (" YIELD n AS other", "other")] {
        let query = format!(
            "CALL nod(){call} MATCH (y:P) CALL (*) {{ WITH y, 1 AS {end} WITH y, count(*) AS r WHERE size([(y)-[:F]->(z) WHERE z = {end} | 1]) = 0 RETURN r }} DETACH DELETE y"
        );
        let error = Err("42002".to_string());
        assert_eq!(
            outcome(&query, "cypher"),
            (error, unchanged.clone()),
            "{query}"
        );
    }
}

/// Of two columns, a body that gives one name a value itself still reads the other one.
#[test]
fn a_name_given_in_a_body_ends_only_the_column_of_that_name() {
    let left = |call: &str, body: &str, read: &str| {
        let db = database();
        let two = "MATCH (n:P {k: 3}), (m:P {k: 2}) RETURN n, m";
        db.execute(&format!(
            "CREATE PROCEDURE two() RETURNS (n NODE, m NODE) AS {{ {two} }}"
        ))
        .unwrap();
        let query = format!(
            "{call} MATCH (y:P) CALL (*) {{ {body} WHERE (y)-[:F]->({read}) RETURN 1 AS o }} DETACH DELETE y"
        );
        db.execute_language(&query, "cypher", None)
            .unwrap_or_else(|error| panic!("{query}: {error}"));
        let rows = db.execute("MATCH (y:P) RETURN y.k ORDER BY y.k").unwrap();
        (rows.rows().iter().flatten().cloned()).collect::<Vec<_>>()
    };
    for body in [
        "WITH y, 1 AS {g} WITH y",
        "WITH y, 1 AS {g} WITH y, count(*) AS r",
        "WITH y, 1 AS {g} WITH y WITH y, count(*) AS r MATCH (y)",
        "WITH y, 1 AS {g} WITH y CALL oth() WITH y, count(*) AS r",
        "UNWIND [1] AS {g} WITH y, count(*) AS r WITH y",
    ] {
        // `n` is node 3 and `m` node 2: only the node before each has an edge to it
        for (given, read, stay) in [("m", "n", [1, 3]), ("n", "m", [2, 3])] {
            let body = body.replace("{g}", given);
            assert_eq!(
                left("CALL two()", &body, read),
                stay.map(Value::Int64),
                "{body}, {read}"
            );
        }
    }
}

/// A column of a procedure, or a variable, may have any name in backquotes: none is taken for a
/// name the engine makes for itself.
#[test]
fn a_name_in_backquotes_is_no_name_of_the_engine() {
    const NAMES: [&str; 5] = ["*", "!n", "_hidden n", "_hidden *", "_hidden !n"];
    // `{m}` is the second column: node 2, and `n` is node 3
    let of_a_column = [
        "CALL two() MATCH (x:P) CALL (*) { WITH x WHERE (x)-[:F]->(n) WITH x WHERE (x)-[:F]->({m}) RETURN 1 AS i } DETACH DELETE x",
        "CALL two() MATCH (x:P) CALL (*) { WITH x, 1 AS n WITH x WITH x WHERE (x)-[:F]->({m}) RETURN 1 AS i } DETACH DELETE x",
        "CALL two() MATCH (x:P) CALL (*) { WITH x, count(*) AS c WHERE (x)-[:F]->({m}) RETURN c } DETACH DELETE x",
        "CALL two() MATCH (x:P) CALL (*) { WITH x, 1 AS {m} WITH x WITH x WHERE (x)-[:F]->(n) RETURN 1 AS i } DETACH DELETE x",
        "CALL two() MATCH (x:P) WHERE (x)-[:F]->(n) OR (x)-[:F]->({m}) DETACH DELETE x",
        "MATCH (n:P {k: 1}) CALL two() MATCH (x:P) WHERE EXISTS { MATCH (x)-[:F]->(y) WHERE y.k = {m}.k } DETACH DELETE x",
        "CALL two() MATCH (x:P) WHERE EXISTS { MATCH (x)-[:F]->(y) WHERE y.k = {m}.k AND y.k < n.k } DETACH DELETE x",
        "MATCH ({m}:P {k: 1}) CALL two() RETURN {m}.k AS k",
        "MATCH ({m}:P {k: 1}) CALL two() DETACH DELETE {m}",
        "CALL two() MATCH (x:P) WHERE (x)-[:F]->({m}) DETACH DELETE x",
        "CALL two() MATCH (x:P) WITH * WHERE (x)-[:F]->({m}) DETACH DELETE x",
        "CALL two() RETURN *",
        "CALL two() WITH * RETURN *",
    ];
    let of_a_variable = [
        "CALL nod() MATCH (x:P) CALL (*) { WITH x, 1 AS n, x AS {m} WITH x WITH x WHERE (x)-[:F]->({m}) RETURN 1 AS i } DETACH DELETE x",
        "CALL nod() MATCH (x:P) CALL (*) { WITH x, 1 AS n, 5 AS {m} WITH x RETURN * } RETURN *",
        "CALL nod() MATCH (x:P) WITH x, 5 AS {m} RETURN x.k AS k, {m} AS o",
    ];
    let mut wrong = Vec::new();
    for language in ["cypher", "gql"] {
        for statement in of_a_column.iter().chain(&of_a_variable) {
            let with = |name: &str| {
                let db = database();
                db.execute(&format!(
                    "CREATE PROCEDURE two() RETURNS (n NODE, `{name}` NODE) AS {{ MATCH (n:P {{k: 3}}), (m:P {{k: 2}}) RETURN n, m AS `{name}` }}"
                ))
                .unwrap();
                outcome_in(
                    &db,
                    &statement.replace("{m}", &format!("`{name}`")),
                    language,
                )
            };
            let plain = with("mm");
            assert!(
                language == "gql" || plain.0.is_ok(),
                "{statement}: {plain:?}"
            );
            for name in NAMES {
                let named = with(name);
                if named != plain {
                    wrong.push(format!(
                        "{language}, {name}: {statement}\n  {named:?}\n  not {plain:?}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
}

/// A clause reads a column `*` by the name `YIELD` gives it; without `YIELD` it is an error, as for
/// any other column.
#[test]
fn a_clause_reads_a_column_called_star_after_yield() {
    for rest in [
        "RETURN {n} AS s",
        "RETURN DISTINCT {n} AS s",
        "RETURN count({n}) AS s",
        "WITH {n} RETURN {n} AS s",
        "WITH {n} RETURN {n}.k AS s",
        "WITH {n} AS s RETURN s.k AS k",
        "UNWIND [{n}] AS s RETURN s",
        "MATCH (x:P) RETURN x.k AS k, {n} AS s",
        "MATCH (x:P) WITH x, {n} RETURN x.k AS k, {n} AS s",
        "MATCH (x:P) WHERE x = {n} RETURN x.k AS k",
        "MATCH (x:P) WITH x, {n} WHERE EXISTS { MATCH (x)-[:F]->({n}) } RETURN x.k AS k",
    ] {
        for language in ["cypher", "gql"] {
            let rows = |call: &str, name: &str| {
                let db = database();
                db.execute("CREATE PROCEDURE star() RETURNS (`*` NODE) AS { MATCH (m:P {k: 2}) RETURN m AS `*` }")
                    .unwrap();
                let query = format!("{call} {}", rest.replace("{n}", name));
                outcome_in(&db, &query, language)
            };
            let expected = rows("CALL star() YIELD `*` AS mm", "mm");
            assert!(expected.0.is_ok(), "{language}: {rest}: {expected:?}");
            let kept = rows("CALL star() YIELD `*`", "`*`");
            assert_eq!(kept, expected, "{language}: {rest}");
            let bare = rows("CALL star()", "`*`");
            assert_eq!(
                bare,
                (Err("42002".to_string()), expected.1),
                "{language}: {rest}"
            );
        }
    }
}

/// A name `*` that nothing gives is unknown in every clause, never a null.
#[test]
fn a_star_that_nothing_gives_is_refused() {
    let mut let_through = Vec::new();
    for before in ["", "CALL nod() ", "CALL nod() YIELD n "] {
        for (rest, languages) in [
            ("WHERE `*` IS NULL DETACH DELETE x", &["cypher", "gql"][..]),
            (
                "WHERE coalesce(`*`, 0) < x.k DETACH DELETE x",
                &["cypher", "gql"],
            ),
            (
                "WHERE EXISTS { MATCH (y:P) WHERE `*` IS NULL } DETACH DELETE x",
                &["cypher", "gql"],
            ),
            ("RETURN `*` AS s", &["cypher", "gql"]),
            ("RETURN `*` IS NULL AS s", &["cypher", "gql"]),
            ("RETURN count(`*`) AS s", &["cypher", "gql"]),
            ("WITH x, `*` AS s RETURN s", &["cypher", "gql"]),
            (
                "WITH x WHERE `*` IS NULL DETACH DELETE x",
                &["cypher", "gql"],
            ),
            ("RETURN x.k AS k ORDER BY `*`", &["cypher", "gql"]),
            (
                "RETURN x.k AS k ORDER BY coalesce(`*`, 0)",
                &["cypher", "gql"],
            ),
            ("SET x.k = `*`", &["cypher", "gql"]),
            ("SET x.k = coalesce(`*`, 0)", &["cypher", "gql"]),
            ("SET x = {k: `*`}", &["cypher", "gql"]),
            ("CREATE (:Z {k: `*`})", &["cypher"]),
            ("MERGE (:Z {k: coalesce(`*`, 0)})", &["cypher"]),
            ("INSERT (:Z {k: `*`})", &["gql"]),
            ("UNWIND [`*`] AS s RETURN s", &["cypher", "gql"]),
        ] {
            for language in languages {
                let db = database();
                let query = format!("{before}MATCH (x:P) {rest}");
                let (rows, graph) = outcome_in(&db, &query, language);
                if rows.is_ok() || graph != outcome("RETURN 1 AS one", "gql").1 {
                    let_through.push(format!("{language}: {query}: {rows:?}"));
                }
            }
        }
    }
    assert!(let_through.is_empty(), "{}", let_through.join("\n"));
}

/// EXPLAIN, PROFILE and the names of a result hold no control character of the engine's own names.
#[test]
fn a_plan_and_a_result_show_no_control_character() {
    for statement in [
        "CALL nod() MATCH (x:P) WHERE (x)-[:F]->(n) RETURN *",
        "CALL nod() MATCH (x:P) WHERE NOT (x)-[:F]->(n) AND size([(x)-[:F]->(n) | 1]) = 0 RETURN x",
        "MATCH (n:P) CALL nod() WITH * WHERE n.k = 1 RETURN *",
        "CALL nod() MATCH (x:P) CALL (*) { WITH x, 1 AS o WITH x MATCH (x) WHERE (x)-[:F]->(n) RETURN 1 AS i } RETURN *",
        "CALL nod() MATCH (x:P) CALL (*) { WITH x, 1 AS o WITH x, count(*) AS c WHERE (x)-[:F]->(n) RETURN * } RETURN *",
        "MATCH (x:P) SET x = {k: 1}",
        "MATCH (x:P) SET x += {c: 1}",
        "MATCH (x:P) RETURN *",
        "MATCH (x:P) CALL (*) { WITH * RETURN x.k AS i } RETURN i",
        "MATCH (x:P) RETURN x {.*} AS m",
    ] {
        for before in ["", "EXPLAIN ", "PROFILE "] {
            let query = format!("{before}{statement}");
            let result = database()
                .execute_language(&query, "cypher", None)
                .unwrap_or_else(|error| panic!("{query}: {error}"));
            let cells = result.rows().iter().flatten();
            let texts = cells.filter_map(|cell| Some(cell.as_str()?.to_string()));
            for text in texts.chain(result.columns.iter().cloned()) {
                let shown = text.lines().all(|line| !line.contains(char::is_control));
                assert!(shown, "{query}: {text:?}");
            }
        }
    }
}

/// A body in GQL reads every variable before it, so its subquery reads that `n`, not the column.
#[test]
fn a_body_reads_the_variable_it_imports() {
    let read = "RETURN COUNT { MATCH (y:P) WHERE y.k <= n.k } AS c";
    for procedure in ["nod", "one", "three"] {
        let query = format!("MATCH (n:P {{k: 2}}) CALL {{ CALL {procedure}() {read} }} RETURN c");
        let calls = if procedure == "three" { 3 } else { 1 };
        let rows = vec![vec![Value::Int64(2)]; calls];
        assert_eq!(outcome(&query, "gql").0, Ok(rows), "{procedure}");
    }
}

/// A body that reads the column and then matches a pattern through its name: as after `YIELD n`, or
/// an error, never a null.
#[test]
fn a_body_that_reads_and_binds_the_name_is_right_or_fails() {
    let untouched = outcome("RETURN 1", "gql").1;
    let reads = [
        "EXISTS { MATCH (y:P) WHERE y.k < {n} MATCH (n)-[:F]->(z) }",
        "COUNT { MATCH (y:P) WHERE y.k < {n} MATCH (n)-[:F]->(z) } > 0",
    ];
    let mut wrong = Vec::new();
    for language in ["gql", "cypher"] {
        for (procedure, n) in [("one", "n"), ("nod", "n.k")] {
            for read in reads {
                let with = |call: &str| {
                    let read = read.replace("{n}", n);
                    let query =
                        format!("MATCH (x:P) {call} WITH * WHERE NOT {read} DETACH DELETE x");
                    outcome(&query, language)
                };
                let plain = with(&format!("CALL {procedure}()"));
                let named = with(&format!("CALL {procedure}() YIELD n"));
                if plain != named && !(plain.0.is_err() && plain.1 == untouched) {
                    wrong.push(format!(
                        "{language}, {procedure}: {read}\n  {plain:?}\n  not {named:?}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
}

/// A name in one branch of a set operation says nothing of a call in another.
#[test]
fn a_branch_reads_the_column_of_its_own_call() {
    let read = "CALL three() MATCH (x:P {k: 1}) RETURN COUNT { MATCH (y:P) WHERE y.k <= n } AS c";
    for language in ["gql", "cypher"] {
        let query = format!("{read} UNION ALL MATCH (n:P {{k: 1}}) RETURN n.k + 6 AS c");
        let counts = [1, 2, 3, 7].map(|count| vec![Value::Int64(count)]).to_vec();
        assert_eq!(outcome(&query, language).0, Ok(counts), "{language}");
    }
}

/// A star beside an aggregate is refused in Cypher after such a call, and right in GQL.
#[test]
fn a_star_beside_an_aggregate_changes_no_node_of_the_procedure() {
    let untouched = outcome("RETURN 1", "gql").1;
    let wrong = wrong(
        &[
            "{c} WITH *, count(*) AS c MATCH (n:P {k: 1}) SET n.hit = true",
            "{c} WITH *, count(*) AS c MERGE (n:P {k: 2}) SET n.hit = true",
            "{c} WITH *, count(*) AS c CREATE (n:P {k: 9}) SET n.hit = true",
            "{c} WITH *, count(*) AS c OPTIONAL MATCH (n:P {k: 1}) SET n.hit = true",
        ],
        |plain, named| plain == named || (plain.0.is_err() && plain.1 == untouched),
    );
    assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
}

/// A `WHERE` right after such a call reads the statement's own variable too.
#[test]
fn a_where_after_a_call_reads_the_matched_node() {
    let first = Ok(vec![vec![Value::Int64(1)]]);
    for language in ["gql", "cypher"] {
        for call in ["nod()", "one()"] {
            let run = |rest: &str| {
                let query = format!("MATCH (n:P {{k: 1}}) CALL {call} WHERE {rest}");
                outcome(&query, language)
            };
            let untouched = outcome("RETURN 1", language).1;
            let (rows, graph) = run("n.k = 3 DETACH DELETE n");
            assert!(rows.is_ok(), "{language}, {call}: {rows:?}");
            assert_eq!(graph, untouched, "{language}, {call}");
            let rows = run("n.k = 1 RETURN n.k").0;
            assert_eq!(rows, first, "{language}, {call}");
            let graph = run("n.k = 1 DETACH DELETE n").1;
            let right = outcome("MATCH (n:P {k: 1}) DETACH DELETE n", language).1;
            assert_eq!(graph, right, "{language}, {call}");
        }
    }
}

/// A star gives the statement's own variable, and the column where the row has no other `n`.
#[test]
fn a_star_has_each_name_once() {
    let labels = "MATCH (label:P {k: 1}) CALL grafeo.labels()";
    for (query, columns, rows) in [
        ("CALL three() RETURN *", "n", 3),
        ("CALL three()", "n", 3),
        ("CALL nod() RETURN *", "n", 1),
        ("CALL nod()", "n", 1),
        ("MATCH (n:P {k: 1}) CALL three() RETURN *", "n", 3),
        ("MATCH (n:P {k: 1}) CALL three()", "n", 3),
        ("MATCH (n:P {k: 1}) CALL nod()", "n", 1),
        ("MATCH (a:P {k: 1}) CALL three()", "a, n", 3),
        (
            "MATCH (a:P {k: 1}) CALL three() WITH * WHERE EXISTS { MATCH (a)-[:F]->(n) } RETURN *",
            "a, n",
            3,
        ),
        (
            "MATCH (n:P {k: 1}) CALL three() WITH DISTINCT * RETURN *",
            "n",
            3,
        ),
        ("CALL nod() UNWIND [{k: 1}] AS n RETURN *", "n", 1),
        (
            "CALL nod() UNWIND [{k: 1}] AS n WITH DISTINCT * RETURN *",
            "n",
            1,
        ),
        (labels, "label", 1),
        (&format!("{labels} RETURN *"), "label", 1),
    ] {
        for language in ["gql", "cypher"] {
            // A GQL query that starts with a MATCH ends with a RETURN.
            if language == "gql" && query.starts_with("MATCH") && query.ends_with("()") {
                continue;
            }
            let result = database()
                .execute_language(query, language, None)
                .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
            assert_eq!(result.columns.join(", "), columns, "{language}: {query}");
            assert_eq!(result.row_count(), rows, "{language}: {query}");
            let record = matches!(result.rows()[0][0], Value::Map(_));
            assert_eq!(
                record,
                !query.starts_with("CALL three"),
                "{language}: {query}"
            );
        }
    }
}

/// Names a condition reads that are no column of its row (a path, a local of a list, a name of
/// an outer row) keep their meaning after such a call.
#[test]
fn names_that_are_no_column_are_no_error() {
    let mut ran = 0;
    for statement in [
        "MATCH p = (a:P)-[:F*1..2]->(b) WHERE length(p) > 1 RETURN a.k, b.k",
        "MATCH p = (a:P)-[:F*1..2]->(b) WHERE size(nodes(p)) = 3 RETURN a.k, b.k",
        "MATCH p = (a:P)-[:F*1..2]->(b) WHERE size(relationships(p)) = 2 RETURN a.k, b.k",
        "MATCH p = (a:P)-[:F]->{1,2}(b) WHERE p IS NOT NULL RETURN count(*)",
        "MATCH p = shortestPath((a:P {k: 1})-[:F*]->(b:P {k: 3})) WHERE length(p) > 1 RETURN length(p)",
        "MATCH p = ANY SHORTEST (a:P {k: 1})-[:F]->+(b:P {k: 3}) WHERE length(p) > 1 RETURN length(p)",
        "MATCH (a:P)-[e:F]->{1,2}(b) WHERE size(e) = 2 RETURN a.k, b.k",
        "MATCH (a:P)-[e:F WHERE e.w IS NULL]->{1,2}(b) RETURN count(*)",
        "MATCH (a:P) ((x)-[e:F]->(y) WHERE x.k < y.k){1,2} (b) RETURN count(*)",
        "MATCH (a:P)-[e:F*1..2]->(b) WHERE all(x IN e WHERE x.w IS NULL) RETURN count(*)",
        "MATCH (a:P) WHERE any(x IN [1, 2] WHERE x > a.k) RETURN a.k",
        "MATCH (a:P) WHERE reduce(s = 0, x IN [1, 2] | s + x + a.k) > 6 RETURN a.k",
        "MATCH (a:P) WHERE size([x IN [1, 2, 3] WHERE x > a.k | x * 2]) > 0 RETURN a.k ORDER BY a.k",
        "MATCH (a:P) WHERE EXISTS { MATCH (a)-[:F]->(b) WHERE any(x IN [3] WHERE x > b.k + a.k - 1) } RETURN a.k",
        "MATCH (a:P) WHERE EXISTS { MATCH (a)-[:F]->(b) WHERE EXISTS { MATCH (b)-[:F]->(c) WHERE c.k > a.k } } RETURN a.k",
        "MATCH (a:P) WHERE COUNT { MATCH (a)-[:F]->(b) WHERE COUNT { MATCH (b)-[:F]->(c) WHERE c.k = a.k + 2 } = 1 } = 1 RETURN a.k",
        "MATCH (a:P) WHERE VALUE { MATCH (b:P) WHERE b.k = VALUE { MATCH (c:P) WHERE c.k = a.k RETURN max(c.k) } RETURN max(b.k) } > 2 RETURN a.k",
        "MATCH (a:P) OPTIONAL MATCH (a)-[:F]->(b) WHERE b.k > a.k + 5 RETURN a.k, b.k ORDER BY a.k",
        "MATCH (a:P) WITH a.k AS q ORDER BY a.k WHERE q > 2 RETURN q",
        "MATCH (`a b`:P), (_x:P) WHERE `a b`.k > 2 AND _x.k > 2 RETURN `a b`.k, _x.k",
    ] {
        for language in ["gql", "cypher"] {
            let alone = outcome(statement, language).0;
            ran += usize::from(alone.is_ok());
            for call in ["CALL grafeo.labels()", "CALL one()"] {
                let after = outcome(&format!("{call} {statement}"), language).0;
                assert_eq!(after, alone, "{language}: {call} {statement}");
            }
        }
    }
    assert!(ran >= 32, "only {ran} statements ran");
}

/// A statement with such a call runs with the values of each execution.
#[test]
fn a_parameter_is_read_each_time() {
    let db = database();
    let query = "CALL one() MATCH (n:P) WHERE n.k = $k RETURN n.k";
    for language in ["gql", "cypher"] {
        for k in [1, 2, 1] {
            let values = [("k".to_string(), Value::Int64(k))].into();
            let result = db.execute_language(query, language, Some(values)).unwrap();
            assert_eq!(result.rows(), [[Value::Int64(k)]], "{language}, {k}");
        }
    }
}
