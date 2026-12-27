//! A name that `UNWIND`, `FOR`, `LET`, `FOREACH` or `LOAD DATA` gives again
//! means the new value in everything after it. The oracle of most tests is the
//! same query with a name the row does not have yet: `@` in a query stands for
//! the name, `m` where the row has it already and `k` where it does not.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main names_given_again::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_engine::GrafeoDB;

const GQL: &[&str] = &["gql"];
const CYPHER: &[&str] = &["cypher"];
const BOTH: &[&str] = &["gql", "cypher"];

/// Three nodes in a circle of edges, a fourth beside it, and a procedure with
/// one row.
fn database() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for statement in [
        "INSERT (a:W {i: 1})-[:E {k: 1}]->(b:W {i: 2})-[:E {k: 2}]->(c:W {i: 3}), \
         (b)-[:E {k: 3}]->(:Q {i: 9}), (c)-[:E {k: 4}]->(a)",
        "CREATE PROCEDURE one() RETURNS (o INTEGER) AS { RETURN 1 AS o }",
    ] {
        db.execute(statement).unwrap();
    }
    db
}

/// The rows of `query`, sorted by their text, or its error.
fn rows(db: &GrafeoDB, language: &str, query: &str) -> Result<Vec<String>, String> {
    let result = db
        .execute_language(query, language, None)
        .map_err(|error| error.to_string())?;
    let mut rows: Vec<String> = result.rows().iter().map(|row| format!("{row:?}")).collect();
    rows.sort();
    Ok(rows)
}

/// Every node and edge with what the queries here write to them.
fn graph(db: &GrafeoDB) -> [Vec<String>; 2] {
    [
        "MATCH (n) RETURN labels(n) AS l, n.i AS i, n.hit AS h, n.also AS a",
        "MATCH (a)-[r]->(b) RETURN a.i AS a, type(r) AS t, r.k AS k, r.hit AS h, b.i AS b",
    ]
    .map(|query| rows(db, "gql", query).unwrap())
}

/// What `query` returns and leaves in the graph.
fn outcome(language: &str, query: &str) -> Result<(Vec<String>, [Vec<String>; 2]), String> {
    let db = database();
    let rows = rows(&db, language, query)?;
    Ok((rows, graph(&db)))
}

/// Compares each of `queries` under the used name with the new name.
fn check(queries: &[(&[&str], String)]) {
    let mut wrong = Vec::new();
    for (languages, query) in queries {
        for language in *languages {
            let [used, new] = ["m", "k"].map(|name| query.replace('@', name));
            let expected = outcome(language, &new)
                .unwrap_or_else(|error| panic!("{language} `{new}`: {error}"));
            let found = outcome(language, &used);
            if found.as_ref() != Ok(&expected) {
                wrong.push(format!(
                    "{language} `{used}`\n  gives    {found:?}\n  expected {expected:?}"
                ));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {} wrong:\n{}",
        wrong.len(),
        queries.len(),
        wrong.join("\n")
    );
}

/// The row before the clause: `m` is a node, an edge, a value, a list and a
/// path.
const ROWS: [&str; 5] = [
    "MATCH (n:W {i: 1}), (z:W {i: 2}), (m:W {i: 3})",
    "MATCH (n:W {i: 1}), (z:W {i: 2}), (:W {i: 3})-[m:E]->(:W {i: 1})",
    "MATCH (n:W {i: 1}), (z:W {i: 2}) WITH n, z, 5 AS m",
    "MATCH (n:W {i: 1}), (z:W {i: 2}) WITH n, z, [n] AS m",
    "MATCH (n:W {i: 1}), (z:W {i: 2}) MATCH m = (:W {i: 3})-[:E]->(:W {i: 1})",
];

/// The clauses that give the node `z` a name.
const CLAUSES: [(&[&str], &str); 4] = [
    (BOTH, "UNWIND [z] AS @"),
    (GQL, "FOR @ IN [z]"),
    (GQL, "LET @ = z"),
    (GQL, "WITH n, z, m LET @ = z"),
];

/// What a query writes to a node.
const WRITES: [(&[&str], &str); 11] = [
    (BOTH, "SET @.hit = 1"),
    (BOTH, "SET @ += {hit: 1}"),
    (BOTH, "SET @:Z"),
    (BOTH, "SET n.hit = @.i"),
    (BOTH, "REMOVE @.i"),
    (BOTH, "REMOVE @:W"),
    (BOTH, "DETACH DELETE @"),
    (BOTH, "MERGE (@)-[:R]->(n)"),
    (BOTH, "MERGE (n)-[:R]->(@)"),
    (GQL, "INSERT (@)-[:R]->(n)"),
    (CYPHER, "CREATE (@)-[:R]->(n)"),
];

/// What a query reads of a node, each with one column `r`.
const READS: [(&[&str], &str); 20] = [
    (BOTH, "RETURN @.i AS r"),
    (BOTH, "RETURN @.i AS r ORDER BY @.i"),
    (GQL, "FILTER @.i = 2 RETURN @.i AS r"),
    (BOTH, "WITH * WHERE @.i = 2 RETURN @.i AS r"),
    (BOTH, "WITH DISTINCT @ RETURN @.i AS r"),
    (BOTH, "WITH @, count(*) AS c RETURN @.i + c AS r"),
    (GQL, "RETURN @.i AS r, count(*) AS c GROUP BY r"),
    (BOTH, "MATCH (@)-[:E]->(q) RETURN q.i AS r"),
    (BOTH, "MATCH (q)-[:E]->(@) RETURN q.i AS r"),
    (BOTH, "MATCH (n)-[x:E]->(@) RETURN x.k AS r"),
    (BOTH, "MATCH (n)-[:E]->(@)-[:E]->(q) RETURN q.i AS r"),
    (BOTH, "OPTIONAL MATCH (@)-[:E]->(q:Q) RETURN q.i AS r"),
    (
        GQL,
        "MATCH p = ANY SHORTEST (n)-[:E]->{1,4}(@) RETURN path_length(p) AS r",
    ),
    (
        CYPHER,
        "MATCH p = shortestPath((n)-[:E*1..4]->(@)) RETURN length(p) AS r",
    ),
    (BOTH, "RETURN EXISTS { MATCH (@)-[:E]->(q) } AS r"),
    (
        BOTH,
        "RETURN EXISTS { MATCH (@)-[:E]->(q) WHERE q.i = 3 } AS r",
    ),
    (BOTH, "RETURN COUNT { MATCH (@)-[:E]->(q) } AS r"),
    (
        BOTH,
        "RETURN COUNT { MATCH (@)-[:E]->(q) WHERE q.i = 3 } AS r",
    ),
    (CYPHER, "RETURN [(@)-[:E]->(q:Q) | q.i] AS r"),
    (
        BOTH,
        "CALL (@) { MATCH (@)-[:E]->(q) RETURN q.i AS o } RETURN o AS r",
    ),
];

/// The languages of both `one` and `other`.
fn shared(one: &[&str], other: &[&str]) -> &'static [&'static str] {
    match [GQL[0], CYPHER[0]].map(|name| one.contains(&name) && other.contains(&name)) {
        [true, true] => BOTH,
        [true, false] => GQL,
        [false, true] => CYPHER,
        [false, false] => &[],
    }
}

/// `make` of each clause with each of `uses`.
fn each(
    uses: &[(&'static [&'static str], &str)],
    make: impl Fn(&str, &str) -> String,
) -> Vec<(&'static [&'static str], String)> {
    let mut queries = Vec::new();
    for (clause_languages, clause) in CLAUSES {
        for (languages, then) in uses {
            queries.push((shared(clause_languages, languages), make(clause, then)));
        }
    }
    queries
}

#[test]
fn writes_go_to_the_new_value() {
    for row in ROWS {
        check(&each(&WRITES, |clause, write| {
            format!("{row} {clause} {write}")
        }));
    }
}

#[test]
fn reads_see_the_new_value() {
    for row in ROWS {
        check(&each(&READS, |clause, read| {
            format!("{row} {clause} {read}")
        }));
    }
}

#[test]
fn so_they_do_in_the_body_of_a_call() {
    let row = ROWS[0];
    let mut queries = each(&WRITES, |clause, write| {
        format!("{row} CALL (n, z, m) {{ {clause} {write} }}")
    });
    queries.extend(each(&READS, |clause, read| {
        format!("{row} CALL (n, z, m) {{ {clause} {read} }} RETURN r")
    }));
    check(&queries);
}

/// The columns of a `CALL` without `YIELD` are not known when the query is
/// translated, so neither is every name of the row.
#[test]
fn so_they_do_after_a_call_without_yield() {
    for row in ROWS {
        let mut queries = each(&WRITES, |clause, write| {
            format!("{row} CALL one() {clause} {write}")
        });
        queries.extend(each(&READS, |clause, read| {
            format!("{row} CALL one() {clause} {read}")
        }));
        check(&queries);
    }
}

#[test]
fn a_foreach_writes_to_its_own_variable() {
    let mut queries: Vec<(&[&str], String)> = Vec::new();
    for call in ["", "CALL one()"] {
        for row in ROWS {
            for (languages, write) in WRITES {
                if languages.contains(&"cypher") {
                    queries.push((CYPHER, format!("{row} {call} FOREACH (@ IN [z] | {write})")));
                }
            }
        }
        let row = format!("{} {call}", ROWS[0]);
        queries.extend(
            [
                "FOREACH (@ IN [z] | FOREACH (@ IN [n] | SET @.hit = 1) SET @.also = 1)",
                "FOREACH (@ IN [z] | FOREACH (x IN [@] | SET x.hit = @.i))",
                // The row has its own `m` back after it
                "FOREACH (@ IN [z] | SET @.hit = 1) SET m.also = 1",
                "FOREACH (@ IN [z] | SET @.hit = 1) RETURN m.i AS r",
                "CALL (z, m) { FOREACH (@ IN [z] | DETACH DELETE @) }",
                "CALL (*) { FOREACH (@ IN [z] | DETACH DELETE @) }",
            ]
            .map(|then| (CYPHER, format!("{row} {then}"))),
        );
    }
    check(&queries);
}

/// The reported queries, with the nodes they leave.
#[test]
fn the_node_with_the_old_name_is_not_deleted() {
    for (languages, clauses) in [
        (CYPHER, "FOREACH (m IN [z] | DETACH DELETE m)"),
        (BOTH, "UNWIND [z] AS m DETACH DELETE m"),
        (GQL, "FOR m IN [z] DETACH DELETE m"),
        (GQL, "LET m = z DETACH DELETE m"),
        (GQL, "CALL one() LET m = z DETACH DELETE m"),
    ] {
        for language in languages {
            let db = database();
            let query = format!("{} {clauses}", ROWS[0]);
            rows(&db, language, &query).unwrap();
            let left = db
                .execute("MATCH (n:W) RETURN n.i AS i ORDER BY i")
                .unwrap();
            let left: Vec<_> = left.rows().iter().map(|row| row[0].as_int64()).collect();
            assert_eq!(left, [Some(1), Some(3)], "{language} `{query}`");
        }
    }
}

/// The expression still reads the variable that had the name.
#[test]
fn the_new_value_may_come_from_the_old_one() {
    let row = ROWS[0];
    check(&[
        (GQL, format!("{row} LET @ = m.i + 1 RETURN @ AS r")),
        (BOTH, format!("{row} UNWIND [m, z] AS @ SET @.hit = 1")),
        (
            BOTH,
            format!("{row} UNWIND [m.i, 7] AS @ RETURN @ AS r ORDER BY r"),
        ),
        (
            BOTH,
            format!("{row} WITH n, [z, m] AS m UNWIND m AS @ SET @.hit = n.i"),
        ),
        (
            CYPHER,
            format!("{row} WITH n, [z, m] AS m FOREACH (@ IN m | SET @.hit = n.i)"),
        ),
        (
            BOTH,
            format!("{row} UNWIND range(1, m.i) AS @ RETURN @ AS r"),
        ),
        // Again and again
        (
            GQL,
            format!("{row} LET @ = z LET @ = @.i LET @ = @ + 1 RETURN @ AS r"),
        ),
        (
            BOTH,
            format!("{row} UNWIND [z, n] AS @ UNWIND [@.i, 10] AS @ RETURN @ AS r"),
        ),
        (GQL, format!("{row} LET @ = z, y = @ SET y.hit = @.i")),
        (
            GQL,
            format!("{row} WITH n, z, m LET @ = z, y = @ SET y.hit = @.i"),
        ),
        (
            GQL,
            format!("{row} WITH n, z, m LET @ = z ORDER BY @.i RETURN @.i AS r"),
        ),
    ]);
}

/// Each clause of a chain reads the last value of the name, and a name given
/// once keeps its own, also one that starts with `_`, as what is kept of a path.
#[test]
fn a_chain_of_clauses_gives_a_name_again_and_again() {
    let db = database();
    for (languages, again, once) in [
        (BOTH, "UNWIND [m + 1] AS m", "UNWIND [m] AS _x#"),
        (GQL, "FOR m IN [m + 1]", "FOR _x# IN [m]"),
        (GQL, "LET m = m + 1", "LET _x# = m"),
    ] {
        let chain: String = (0..30)
            .map(|number| format!("{again} {once} ").replace('#', &number.to_string()))
            .collect();
        let query = format!("UNWIND [0] AS m {chain} RETURN m + 100 * _x0 + 10000 * _x29");
        for language in languages {
            assert_eq!(values(&db, language, &query), [Some(300_130)], "{query}");
        }
    }
}

/// An edge is written to as well, and no longer once the name is another's.
#[test]
fn an_edge_may_be_the_new_value() {
    let row = "MATCH (n:W {i: 1})-[y:E]->(z:W {i: 2}), (:W {i: 3})-[m:E]->(:W {i: 1})";
    let mut queries: Vec<(&[&str], String)> = Vec::new();
    for (languages, clause) in [
        (BOTH, "UNWIND [y] AS @"),
        (GQL, "FOR @ IN [y]"),
        (GQL, "LET @ = y"),
    ] {
        for then in [
            "SET @.hit = 1",
            "REMOVE @.k",
            "DELETE @",
            "RETURN type(@) AS t, @.k AS r",
            "MATCH (a)-[@]->(b) RETURN a.i AS a, b.i AS b",
        ] {
            queries.push((languages, format!("{row} {clause} {then}")));
        }
    }
    check(&queries);
}

#[test]
fn the_position_of_a_for_may_take_the_name() {
    let mut queries: Vec<(&[&str], String)> = Vec::new();
    for row in ROWS {
        for position in ["ORDINALITY", "OFFSET"] {
            for then in [
                "RETURN x.i AS x, @ AS r",
                "SET x.hit = @",
                "WITH x, @ WHERE @ < 2 RETURN x.i AS x, @ AS r",
            ] {
                queries.push((
                    GQL,
                    format!("{row} FOR x IN [z, n] WITH {position} @ {then}"),
                ));
            }
        }
    }
    check(&queries);

    // Both names of one FOR
    let db = database();
    let query = format!(
        "{} WITH n, z, m, 1 AS o FOR m IN [z, n] WITH ORDINALITY o SET m.hit = o",
        ROWS[0]
    );
    db.execute(&query).unwrap();
    let hits = rows(
        &db,
        "gql",
        "MATCH (n:W) WHERE n.hit IS NOT NULL RETURN n.i AS i, n.hit AS h",
    );
    let expected = rows(
        &db,
        "gql",
        "FOR x IN [[2, 1], [1, 2]] RETURN x[0] AS i, x[1] AS h",
    );
    assert_eq!(hits, expected);
}

/// A row has one column of the name, so `RETURN *` can name it.
#[test]
fn a_star_has_the_name_once() {
    let db = database();
    for row in ROWS {
        for (languages, clause) in CLAUSES {
            for language in languages {
                let query = format!("{row} {clause} RETURN *").replace('@', "m");
                let result = db
                    .execute_language(&query, language, None)
                    .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
                let mut columns = result.columns.clone();
                columns.sort();
                assert_eq!(columns, ["m", "n", "z"], "{language} `{query}`");
                let at = |name| result.columns.iter().position(|column| column == name);
                let row = &result.rows()[0];
                assert_eq!(
                    row[at("m").unwrap()],
                    row[at("z").unwrap()],
                    "{language} `{query}`"
                );
            }
        }
    }
}

/// The other variables of the row stay what they were: a path, the edges of a
/// quantified one, and a name that starts as the engine's own do.
#[test]
fn the_other_variables_pass_on() {
    let gql = "MATCH p = (a:W {i: 1})-[e:E]->{1,2}(b), (m:W {i: 3}) LET _anon_0 = 4";
    let cypher = "MATCH p = (a:W {i: 1})-[e:E*1..2]->(b), (m:W {i: 3}) WITH *, 4 AS _anon_0";
    check(&[
        (
            GQL,
            format!(
                "{gql} LET @ = b RETURN path_length(p) AS l, size(e) AS s, sum(e.k) AS k, \
                 @.i + _anon_0 AS r, a.i AS a"
            ),
        ),
        (
            GQL,
            format!("{gql} FOR @ IN nodes(p) RETURN path_length(p) AS l, @.i + _anon_0 AS r"),
        ),
        (
            CYPHER,
            format!(
                "{cypher} UNWIND nodes(p) AS @ \
                 RETURN length(p) AS l, size(e) AS s, @.i + _anon_0 AS r, a.i AS a"
            ),
        ),
        (
            CYPHER,
            format!("{cypher} FOREACH (@ IN nodes(p) | SET @.hit = _anon_0)"),
        ),
    ]);
}

/// A row of a file is a value too.
#[test]
fn a_loaded_row_may_take_the_name() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("cities.csv");
    std::fs::write(&file, "city\nAmsterdam\nPrague\n").unwrap();
    let file = file.to_string_lossy().replace('\\', "/");
    let row = ROWS[0];
    check(&[
        (
            GQL,
            format!(
                "{row} LOAD DATA FROM '{file}' FORMAT CSV WITH HEADERS AS @ RETURN @.city AS r"
            ),
        ),
        (
            GQL,
            format!(
                "{row} LOAD DATA FROM '{file}' FORMAT CSV WITH HEADERS AS @ SET z.hit = @.city"
            ),
        ),
    ]);
    // It is no node to write to, whatever had the name before
    let db = database();
    let before = graph(&db);
    let query = format!("{row} LOAD DATA FROM '{file}' FORMAT CSV WITH HEADERS AS m SET m.hit = 1");
    assert!(rows(&db, "gql", &query).is_err(), "`{query}` wrote to `m`");
    assert_eq!(graph(&db), before);
}

/// The first column of `query`, in the order of its rows.
fn values(db: &GrafeoDB, language: &str, query: &str) -> Vec<Option<i64>> {
    let result = db
        .execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
    result.rows().iter().map(|row| row[0].as_int64()).collect()
}

/// Two writes to one name on either side of the clause are to two nodes.
#[test]
fn a_write_before_the_clause_is_to_the_old_value() {
    for call in ["", "CALL one()"] {
        for clause in ["LET m = z", "FOR m IN [z]", "UNWIND [z] AS m"] {
            let db = database();
            let query = format!(
                "MATCH (m:W {{i: 1}}), (z:W {{i: 2}}) {call} SET m.hit = 1 {clause} SET m.hit = 2"
            );
            db.execute(&query).unwrap();
            let hits = values(&db, "gql", "MATCH (n:W) RETURN n.hit AS h ORDER BY n.i");
            assert_eq!(hits, [Some(1), Some(2), None], "`{query}`");
        }
    }
}

/// An imported variable stays in scope after a `WITH` that leaves it out, but
/// not once its name has a new value, as after `WITH 7 AS m`.
#[test]
fn an_import_ends_with_its_name() {
    let db = database();
    let row = "MATCH (m:W {i: 3})";
    for (languages, clause) in [
        (BOTH, "UNWIND [7] AS m"),
        (GQL, "FOR m IN [7]"),
        (GQL, "FOR x IN [7] WITH OFFSET m"),
        (GQL, "LET m = 7"),
        (BOTH, "WITH 7 AS m"),
    ] {
        for with in ["WITH 1 AS y", "WITH count(*) AS y"] {
            for language in languages {
                let query = format!("{row} CALL (m) {{ {clause} {with} RETURN m AS j }} RETURN j");
                let error = rows(&db, language, &query).unwrap_err();
                assert!(
                    error.contains("Undefined variable 'm'"),
                    "{language} `{query}`: {error}"
                );
            }
        }
    }
    // The variable of a FOREACH ends with it, so the import does not
    let query = format!(
        "{row} CALL (m) {{ FOREACH (m IN [1] | CREATE (:New {{i: m}})) WITH 1 AS y RETURN m.i AS j }} \
         RETURN j"
    );
    assert_eq!(values(&db, "cypher", &query), [Some(3)], "`{query}`");
}

/// `WITH DISTINCT *` compares the new value only.
#[test]
fn a_distinct_star_compares_the_new_value() {
    let db = database();
    for (languages, clause) in [
        (BOTH, "UNWIND [7] AS m"),
        (GQL, "FOR m IN [7]"),
        (GQL, "LET m = 7"),
    ] {
        for language in languages {
            let query = format!("MATCH (m:W) {clause} WITH DISTINCT * RETURN m");
            assert_eq!(
                values(&db, language, &query),
                [Some(7)],
                "{language} `{query}`"
            );
        }
    }
}

/// The item and the position of a `FOR` are two variables (ISO/IEC 39075,
/// 14.8 SR 10 c).
#[test]
fn a_for_gives_two_names() {
    let db = database();
    for position in ["ORDINALITY", "OFFSET"] {
        let query = format!("FOR x IN [5, 6] WITH {position} x RETURN x");
        let error = rows(&db, "gql", &query).unwrap_err();
        assert!(
            error.contains("needs another name than its item, 'x'"),
            "`{query}`: {error}"
        );
    }
}

/// What `length(m)` reads goes with a path `m`, and that of another path stays.
#[test]
fn a_path_ends_with_its_name() {
    let db = database();
    let two = "(:W {i: 1})-[:E]->(:W {i: 2})-[:E]->(:W {i: 3})";
    for (path, call) in [
        (two, ""),
        ("(:W {i: 1})-[:E]->{2,2}(:W {i: 3})", ""),
        (two, "CALL one()"),
        ("(:W {i: 1})-[:E]->{2,2}(:W {i: 3})", "CALL one()"),
    ] {
        for clause in ["LET m = 'abc'", "FOR m IN ['abc']", "UNWIND ['abc'] AS m"] {
            let query = format!("MATCH m = {path} {call} {clause} RETURN length(m)");
            assert_eq!(values(&db, "gql", &query), [Some(3)], "`{query}`");
            let query = format!("MATCH p = {path} MATCH (m:Q) {call} {clause} RETURN length(p)");
            assert_eq!(values(&db, "gql", &query), [Some(2)], "`{query}`");
        }
    }
}

/// A refusal is the same as with a new name, and names the variable the query
/// wrote.
#[test]
fn a_refusal_says_the_name() {
    let mut wrong = Vec::new();
    for (languages, clause) in [
        (BOTH, "UNWIND [7] AS @"),
        (GQL, "FOR @ IN [7]"),
        (GQL, "LET @ = 7"),
    ] {
        for then in [
            "SET @.hit = 1",
            "DELETE @",
            "MATCH (@)-[:E]->(q) RETURN q.i AS r",
            "MATCH (a)-[@]->(b) RETURN a.i AS r",
            "MERGE (@)-[:R]->(n)",
            "RETURN @.i.j.k + nowhere AS r",
        ] {
            for language in languages {
                let [used, new] = ["m", "fresh"]
                    .map(|name| format!("{} {clause} {then}", ROWS[0]).replace('@', name))
                    .map(|query| outcome(language, &query).map_err(|error| (query, error)));
                let new = new.map_err(|(_, error)| error.replace("fresh", "m"));
                let used = used.map_err(|(query, error)| {
                    if error.contains("_anon_") {
                        wrong.push(format!("{language} `{query}`: {error}"));
                    }
                    error
                });
                if used != new {
                    wrong.push(format!(
                        "{language} `{clause} {then}`: {used:?}, expected {new:?}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A `LET` right after a `WITH` reads the rows the whole `WITH` gives, after
/// its `WHERE` and its `DISTINCT`, and one definition after another.
#[test]
fn a_let_after_a_with_is_a_clause_of_its_own() {
    let db = database();
    for (query, expected) in [
        (
            "MATCH (m:W) WITH m WHERE m.i = 3 LET m = 5 RETURN m",
            vec![Some(5)],
        ),
        (
            "MATCH (n:W {i: 1}) WITH n LET a = 1, b = a RETURN b",
            vec![Some(1)],
        ),
        (
            "MATCH (n:W) WITH DISTINCT n.i AS x LET x = 1 RETURN x",
            vec![Some(1); 3],
        ),
        (
            "MATCH (n:W) WITH n, n.i AS x WHERE EXISTS { MATCH (n)-[:E]->(:Q) } \
             LET y = 10 / (x - 3) RETURN y",
            vec![Some(-10)],
        ),
        (
            "MATCH (n:W) WITH n.i AS x LET y = 0 - x ORDER BY y RETURN x",
            vec![Some(3), Some(2), Some(1)],
        ),
        (
            "MATCH (n:W) WITH count(*) AS c LET d = c + 1 RETURN d",
            vec![Some(4)],
        ),
    ] {
        assert_eq!(values(&db, "gql", query), expected, "`{query}`");
    }
}

/// A `CALL` without `YIELD` may have given the row a second column of the
/// name already, a value or a node: the new value takes the place of both.
#[test]
fn a_procedure_may_have_given_the_name_too() {
    let db = database();
    for procedure in [
        "CREATE PROCEDURE three() RETURNS (m INTEGER) AS { UNWIND [1, 2, 3] AS m RETURN m }",
        "CREATE PROCEDURE circle() RETURNS (m ANY) AS { MATCH (m:W) RETURN m }",
    ] {
        db.execute(procedure).unwrap();
    }
    for procedure in ["three", "circle"] {
        for (languages, clause) in [
            (GQL, "LET m = z"),
            (GQL, "FOR m IN [z]"),
            (BOTH, "UNWIND [z] AS m"),
        ] {
            for language in languages {
                let row =
                    format!("MATCH (z:W {{i: 2}}), (m:W {{i: 3}}) CALL {procedure}() {clause}");
                let query = format!("{row} RETURN m.i");
                assert_eq!(
                    values(&db, language, &query),
                    [Some(2); 3],
                    "{language} `{query}`"
                );
                let query = format!("{row} SET m.hit = 5");
                rows(&db, language, &query).unwrap();
                let hits = values(&db, "gql", "MATCH (n:W) RETURN n.hit AS h ORDER BY n.i");
                assert_eq!(hits, [None, Some(5), None], "{language} `{query}`");
                db.execute("MATCH (n:W) REMOVE n.hit").unwrap();
            }
        }
    }
}

/// What a procedure gives stays in the row, named by a `YIELD` or not, also
/// where the clause gives another name again.
#[test]
fn the_columns_of_a_procedure_pass_on() {
    let db = database();
    db.execute(
        "CREATE PROCEDURE three() RETURNS (m INTEGER) AS { UNWIND [1, 2, 3] AS m RETURN m }",
    )
    .unwrap();
    for (languages, clause) in [
        (GQL, "LET z = 5"),
        (GQL, "FOR z IN [5]"),
        (BOTH, "UNWIND [5] AS z"),
    ] {
        for (call, name, expected) in [
            ("CALL three() YIELD m", "m", vec![1, 2, 3]),
            ("CALL three() YIELD m AS k", "k", vec![1, 2, 3]),
            ("CALL three() YIELD m WHERE m > 1", "m", vec![2, 3]),
        ] {
            for language in languages {
                let query = format!("MATCH (z:W {{i: 2}}) {call} {clause} RETURN {name}, z");
                let expected: Vec<String> = expected
                    .iter()
                    .map(|value| format!("[Int64({value}), Int64(5)]"))
                    .collect();
                assert_eq!(
                    rows(&db, language, &query),
                    Ok(expected),
                    "{language} `{query}`"
                );
            }
        }
        let query = format!("MATCH (z:W {{i: 2}}) CALL three() {clause} RETURN *");
        for language in languages {
            let result = db.execute_language(&query, language, None).unwrap();
            let mut columns = result.columns.clone();
            columns.sort();
            assert_eq!(columns, ["m", "z"], "{language} `{query}`");
        }
    }
    let query = "MATCH (z:W {i: 2}) CALL three() YIELD m \
                 FOREACH (z IN [1] | CREATE (:New {i: m})) RETURN m";
    assert_eq!(rows(&db, "cypher", query).unwrap().len(), 3, "`{query}`");
    let written = values(&db, "gql", "MATCH (n:New) RETURN n.i AS i ORDER BY i");
    assert_eq!(written, [Some(1), Some(2), Some(3)], "`{query}`");
}

/// A name that only a procedure gave is given again like any other, also in
/// the body of a `CALL` or of a `FOREACH`.
#[test]
fn a_name_of_a_procedure_may_be_given_again() {
    let db = database();
    db.execute(
        "CREATE PROCEDURE three() RETURNS (m INTEGER) AS { UNWIND [1, 2, 3] AS m RETURN m }",
    )
    .unwrap();
    for call in [
        "CALL three()",
        "CALL three() YIELD m",
        "CALL three() YIELD m WHERE m < 3",
    ] {
        for (languages, then) in [
            (GQL, "LET m = z SET m.hit = 3"),
            (GQL, "FOR m IN [z] SET m.hit = 3"),
            (BOTH, "UNWIND [z] AS m SET m.hit = 3"),
            (GQL, "CALL { FOR m IN [z] SET m.hit = 3 }"),
            (CYPHER, "FOREACH (m IN [z] | SET m.hit = 3)"),
            (
                CYPHER,
                "FOREACH (x IN [1] | FOREACH (m IN [z] | SET m.hit = 3))",
            ),
        ] {
            for language in languages {
                let query = format!("MATCH (z:W {{i: 2}}) {call} {then}");
                rows(&db, language, &query)
                    .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
                let hits = values(&db, "gql", "MATCH (n:W) RETURN n.hit AS h ORDER BY n.i");
                assert_eq!(hits, [None, Some(3), None], "{language} `{query}`");
                db.execute("MATCH (n:W) REMOVE n.hit").unwrap();
            }
        }
    }
    // A loaded row too
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("cities.csv");
    std::fs::write(&file, "city\nAmsterdam\n").unwrap();
    let file = file.to_string_lossy().replace('\\', "/");
    for call in ["CALL three()", "CALL three() YIELD m"] {
        let query = format!(
            "MATCH (z:W {{i: 2}}) {call} LOAD DATA FROM '{file}' FORMAT CSV WITH HEADERS AS m \
             FILTER m.city = 'Amsterdam' RETURN m.city"
        );
        assert_eq!(
            rows(&db, "gql", &query).map(|rows| rows.len()),
            Ok(3),
            "`{query}`"
        );
    }
}

/// Nothing of the old value stays in the row for a star to compare.
#[test]
fn a_distinct_star_after_two_clauses_compares_the_last_value() {
    let db = database();
    for row in ["", "MATCH (n:W)", "MATCH (z:W {i: 2}) CALL one()"] {
        let query = format!("{row} UNWIND [7, 8] AS n LET n = 1 WITH DISTINCT * RETURN n");
        let query = query.trim_start();
        assert_eq!(values(&db, "gql", query), [Some(1)], "`{query}`");
    }
}

/// The kind of the new value counts: a node with edges stays when the name is
/// an edge's by now, and the reverse; and null matches nothing.
#[test]
fn a_name_may_change_its_kind() {
    let mut queries: Vec<(&[&str], String)> = Vec::new();
    for call in ["", "CALL one()"] {
        for (languages, to_edge, to_node, to_null) in [
            (GQL, "LET @ = y", "LET @ = q", "LET @ = null"),
            (
                BOTH,
                "UNWIND [y] AS @",
                "UNWIND [q] AS @",
                "UNWIND [null] AS @",
            ),
        ] {
            let row = format!("MATCH (m:W {{i: 1}})-[y:E]->(:W {{i: 2}}) {call}");
            queries.push((languages, format!("{row} {to_edge} DELETE @")));
            queries.push((
                languages,
                format!("CREATE (:Lone) WITH 1 AS one MATCH (q:Lone), (:W {{i: 1}})-[m:E]->() {call} {to_node} DELETE @"),
            ));
            queries.push((
                languages,
                format!("{row} {to_null} MATCH (a)-[:E]->(@) RETURN a.i AS r"),
            ));
        }
    }
    check(&queries);
}

/// Every kind of value replaces every kind: a path over a node, a list over a
/// path and so on.
#[test]
fn a_value_of_any_kind_replaces_one_of_any_kind() {
    let mut queries: Vec<(&[&str], String)> = Vec::new();
    for row in ROWS {
        let row = format!("{row} MATCH p = (:W {{i: 1}})-[y:E]->(:W {{i: 2}})-[:E]->(:W {{i: 3}})");
        for (value, reads) in [
            (
                "p",
                "RETURN length(@) AS l, size(nodes(@)) AS n, size(edges(@)) AS e",
            ),
            ("z", "SET @.hit = 1 RETURN @.i AS i"),
            ("y", "SET @.hit = 1 RETURN @.k AS k"),
            ("[z, z]", "RETURN size(@) AS s"),
            ("'abc'", "RETURN @ AS v"),
            ("null", "RETURN @ AS v"),
        ] {
            queries.push((BOTH, format!("{row} UNWIND [{value}] AS @ {reads}")));
            queries.push((GQL, format!("{row} FOR @ IN [{value}] {reads}")));
            queries.push((GQL, format!("{row} LET @ = {value} {reads}")));
            queries.push((
                GQL,
                format!("{row} WITH n, z, m, p, y LET @ = {value} {reads}"),
            ));
        }
        queries.push((GQL, format!("{row} LET @ = p RETURN path_length(@) AS l")));
        queries.push((
            GQL,
            format!("{row} LET @ = path(z) RETURN path_length(@) AS l"),
        ));
    }
    check(&queries);
}

/// A pattern does not give a name again: a path variable the row holds as
/// something else is an error still, and an inner path has the name of the
/// outer one beside its own.
#[test]
fn a_pattern_refuses_a_path_name_that_holds_something_else() {
    let db = database();
    let inner = "(p = (:W {i: 1})-[:E]->(:W)){1,2}";
    let whole = "(:W {i: 1})-[:E]->(:W)-[:E]->(:W)";
    for (row, holds) in [
        ("MATCH (m:W {i: 3})", "is a node"),
        ("MATCH ()-[m:E {k: 1}]->()", "is an edge"),
        ("LET m = 5", "holds a value"),
        ("MATCH (n:W {i: 1}) LET m = [n]", "holds a list"),
    ] {
        for pattern in [inner, whole] {
            let query = format!("{row} MATCH m = {pattern} RETURN 1 AS one");
            let error = rows(&db, "gql", &query).unwrap_err();
            assert!(
                error.contains(&format!("Variable 'm' {holds}")),
                "{query}: {error}"
            );
        }
    }
    for (pattern, lengths) in [
        // Each step starts at the node with `i` 1
        ("(p = (:W {i: 1})-[:E]->(:W)){1,2}", vec![1]),
        ("(p = (:W)-[:E]->(:W {i: 3})){1,2}", vec![1]),
        ("(:W {i: 1})(p = (:W)-[:E]->(:W)){1,2}", vec![1, 2]),
        ("(p = (:W {i: 1})-[:E]->(:W)-[:E]->(:W))", vec![2]),
        ("(p = (:W {i: 1}))", vec![0]),
        (
            "(p = ((:W {i: 1})-[:E]->(:W) | (:W {i: 2})<-[:E]-(:W)))",
            vec![1, 1],
        ),
    ] {
        for read in [
            "length(@)",
            "path_length(@)",
            "size(edges(@))",
            "size(nodes(@)) - 1",
        ] {
            for name in ["m", "p"] {
                let query = format!(
                    "MATCH m = {pattern} RETURN {} AS l",
                    read.replace('@', name)
                );
                let mut found = values(&db, "gql", &query);
                found.sort_unstable();
                let expected: Vec<Option<i64>> = lengths.iter().copied().map(Some).collect();
                assert_eq!(found, expected, "{query}");
            }
        }
    }
}

/// A match on the new value keeps no condition on the old one.
#[test]
fn a_match_after_a_filter_on_the_old_value() {
    let row = "MATCH (z:W {i: 2}), (m:W {i: 1})";
    let optional = "OPTIONAL MATCH (@)-[:E]->(q:W)";
    check(&[
        (
            GQL,
            format!(
                "{row} CALL (m, z) {{ LET @ = z MATCH (@)-[:E]->(q) RETURN count(q) AS c, sum(q.i) AS s }} RETURN c, s"
            ),
        ),
        (
            GQL,
            format!("{row} LET @ = z {optional} FILTER @.i = 2 RETURN q.i AS i"),
        ),
        (
            GQL,
            format!("{row} FILTER m.i = 1 LET @ = z {optional} RETURN q.i AS i"),
        ),
        (
            BOTH,
            format!("{row} WHERE m.i = 1 UNWIND [z] AS @ {optional} WHERE q.i = 3 RETURN q.i AS i"),
        ),
    ]);
}

/// `length(m)` reads the new value in a filter as well.
#[test]
fn a_filter_reads_the_new_value_of_a_path() {
    let db = database();
    let query = "MATCH m = (:W {i: 1})-[:E]->{2,2}(:W {i: 3}) LET m = 'abc' \
                 FILTER length(m) = 3 RETURN length(m)";
    assert_eq!(values(&db, "gql", query), [Some(3)]);
}

/// An `ORDER BY` after `WITH ... LET` reads what the `WITH` returns, whole
/// expressions of an aggregating or `DISTINCT` one included, as long as the
/// `LET` gives none of their names a new value.
#[test]
fn an_order_by_after_a_let_reads_the_with() {
    let db = database();
    // The nodes 1, 2 and 3 have 2, 3 and 2 edges.
    let grouped = "MATCH (n:W)-[:E]-() WITH n.i AS x, count(*) AS c";
    let distinct = "MATCH (n:W)-[:E]-() WITH DISTINCT n.i AS x";
    for (query, expected) in [
        (
            format!("{grouped} LET y = 1 ORDER BY count(*) DESC, x RETURN x"),
            [2, 1, 3],
        ),
        (
            format!("{grouped} LET y = 1 ORDER BY n.i DESC RETURN x"),
            [3, 2, 1],
        ),
        (
            format!("{grouped} LET y = 1 ORDER BY count(*) * 10 + n.i DESC RETURN x"),
            [2, 3, 1],
        ),
        (
            format!("{grouped} LET y = 0 - x ORDER BY y RETURN x"),
            [3, 2, 1],
        ),
        (
            format!("{grouped} LET y = 0 - x ORDER BY y + count(*) * 10 RETURN x"),
            [3, 1, 2],
        ),
        (
            format!("{grouped} LET n = 9 ORDER BY x DESC RETURN x"),
            [3, 2, 1],
        ),
        // `n` is the number 9, which has no `i`
        (
            format!("{grouped} LET n = 9 ORDER BY n.i DESC, x RETURN x"),
            [1, 2, 3],
        ),
        (
            format!("{grouped} LET n = 0 - x ORDER BY n RETURN x"),
            [3, 2, 1],
        ),
        (
            format!("{grouped} LET c = 0 - c ORDER BY c, x RETURN x"),
            [2, 1, 3],
        ),
        (
            format!("{grouped} LET c = 0 - c ORDER BY n.i DESC RETURN x"),
            [3, 2, 1],
        ),
        (
            format!("{distinct} LET y = 1 ORDER BY n.i DESC RETURN x"),
            [3, 2, 1],
        ),
        (
            format!("{distinct} LET x = 0 - x ORDER BY x RETURN 0 - x AS x"),
            [3, 2, 1],
        ),
    ] {
        assert_eq!(values(&db, "gql", &query), expected.map(Some), "{query}");
    }
    let query = format!("{grouped} LET y = 1 ORDER BY count(*) DESC, x LIMIT 1 RETURN x");
    assert_eq!(values(&db, "gql", &query), [Some(2)]);

    for query in [
        // The expression's column has another value by now
        format!("{grouped} LET c = 0 - c ORDER BY count(*) DESC, x RETURN x"),
        format!("{grouped} LET x = 0 - x ORDER BY n.i RETURN x"),
        format!("{distinct} LET x = 0 - x ORDER BY n.i RETURN x"),
        "MATCH (n:W)-[:E]-() WITH n.i AS x, count(n) AS c LET n = 9 ORDER BY count(n) RETURN x"
            .to_string(),
        // Only the clause right after the WITH hands its columns on
        format!("{grouped} LET y = 1 LET z = 2 ORDER BY n.i RETURN x"),
        format!("{grouped} LET y = 1 FILTER y = 1 ORDER BY n.i RETURN x"),
        "MATCH (n:W) WITH n.i AS x LET y = 1 ORDER BY n.i RETURN x".to_string(),
    ] {
        let found = rows(&db, "gql", &query);
        assert!(found.is_err(), "{query}: {found:?}");
    }
}

/// The definitions of a `LET` that do not read one another are one step of the
/// plan, so there may be any number; a chain of them has the plan's limit.
#[test]
fn a_let_may_be_long() {
    let db = database();
    let definitions = |size: usize| {
        let all: Vec<String> = (0..size).map(|i| format!("a{i} = {i}")).collect();
        all.join(", ")
    };
    for with in ["", "WITH n"] {
        for (size, last) in [(200, 199), (5_000, 4_999)] {
            let query = format!(
                "MATCH (n:W {{i: 1}}) {with} LET {} RETURN a{last}",
                definitions(size)
            );
            assert_eq!(values(&db, "gql", &query), [Some(last)], "{with} {size}");
        }
        let chain = |size: usize| {
            let all: Vec<String> = (1..size)
                .map(|i| format!("a{i} = a{} + 1", i - 1))
                .collect();
            format!(
                "MATCH (n:W {{i: 1}}) {with} LET a0 = 0, {} RETURN a99",
                all.join(", ")
            )
        };
        assert_eq!(values(&db, "gql", &chain(100)), [Some(99)], "{with}");
        for size in [5_000, 20_000] {
            let error = rows(&db, "gql", &chain(size)).unwrap_err();
            assert!(
                error.contains("plan depth limit of 128"),
                "{with} {size}: {error}"
            );
        }
    }
}

/// A definition reads the ones before it, in a subquery too.
#[test]
fn a_definition_reads_the_ones_before_it() {
    let db = database();
    let row = "MATCH (m:W {i: 1}), (z:W {i: 2})";
    for (query, expected) in [
        ("LET a = z, b = COUNT { MATCH (a)-[:E]->() } RETURN b", 2),
        ("LET m = z, b = COUNT { MATCH (m)-[:E]->() } RETURN b", 2),
        (
            "LET m = z, b = COUNT { MATCH (z)-[:E]->(q) WHERE m.i = 2 } RETURN b",
            2,
        ),
        (
            "LET m = z, b = VALUE { MATCH (q:W) WHERE q.i = m.i RETURN q.i } RETURN b",
            2,
        ),
        ("LET m = 'abc', b = length(m) RETURN b", 3),
        ("LET a = 1, a = a + 1, a = a + 1 RETURN a", 3),
        ("LET b = m.i, m = z, c = m.i RETURN b + c", 3),
    ] {
        let query = format!("{row} {query}");
        assert_eq!(values(&db, "gql", &query), [Some(expected)], "`{query}`");
    }
}
