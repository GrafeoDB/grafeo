//! A leading named procedure call in GQL is a call query statement, one of the simple statements
//! of a linear query statement (ISO/IEC 39075 14.3), so any simple statement may follow its
//! YIELD, not only RETURN. The class test takes every procedure of the registry and every kind of
//! following statement; Deriva's query is the case that found it.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main call_followed_by_statements::
//! ```

#![cfg(feature = "gql")]

use grafeo_common::utils::gqlstatus::GqlStatus;
use grafeo_engine::GrafeoDB;

/// One statement of each kind that may follow a call, none naming the yielded column except
/// through `{col}`.
#[cfg(feature = "algos")]
const FOLLOWERS: [&str; 9] = [
    "MATCH (n) RETURN count(*) AS c",
    "OPTIONAL MATCH (n) RETURN count(*) AS c",
    "FILTER true RETURN count(*) AS c",
    "LET z = 1 RETURN count(z) AS c",
    "FOR z IN [1, 2] RETURN count(z) AS c",
    "ORDER BY {col} LIMIT 1 RETURN {col}",
    "CALL grafeo.relationshipTypes() YIELD relationshipType AS t RETURN count(t) AS c",
    "MATCH (n) SET n.seen = true RETURN count(*) AS c",
    "INSERT (:Seen) RETURN count(*) AS c",
];

/// Every registered procedure that yields a column, followed by every kind of statement, parses:
/// the plan is given, or the statement fails for another reason (an argument, under the
/// argument rules), never with a syntax error. A procedure added later is covered with no change.
/// The algorithms give the registry most of its procedures.
#[cfg(feature = "algos")]
#[test]
fn every_statement_kind_may_follow_every_procedure() {
    use grafeo_engine::procedures::BuiltinProcedures;

    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:P {name: 'Alix'})-[:K]->(:P {name: 'Gus'})")
        .unwrap();
    let mut wrong = Vec::new();
    let mut checked = 0;
    for procedure in BuiltinProcedures::new().list() {
        let Some(column) = procedure.output_columns.first() else {
            continue;
        };
        for follower in FOLLOWERS {
            let follower = follower.replace("{col}", column);
            let query = format!(
                "EXPLAIN CALL {}() YIELD {column} {follower}",
                procedure.name
            );
            checked += 1;
            if let Err(error) = db.execute(&query) {
                let status = GqlStatus::from(&error).as_str().to_string();
                if status == "42001" {
                    wrong.push(format!("{query}: {error}"));
                }
            }
        }
    }
    assert!(checked > 100, "only {checked} statements checked");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Deriva's query, as written: a load procedure, its YIELD, then a MATCH over what it loaded,
/// in GQL; and inside a transaction that is rolled back, which leaves nothing.
#[test]
fn derivas_load_then_match_runs_in_gql() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("people.csv");
    std::fs::write(&file, "name\nHans\nShosanna\n").unwrap();
    let path = file.to_string_lossy().replace('\\', "/");
    let query = format!(
        "CALL grafeo.load_nodes_csv({{path: '{path}', labels: ['Leak']}}) YIELD rows \
         MATCH (n:Leak) RETURN rows, n.name AS name ORDER BY name"
    );

    let db = GrafeoDB::new_in_memory();
    let result = db
        .execute(&query)
        .unwrap_or_else(|error| panic!("{query}: {error}"));
    let rows: Vec<String> = result
        .rows()
        .iter()
        .map(|row| format!("{} {}", row[0], row[1]))
        .collect();
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert!(
        rows[0].contains("Hans") && rows[1].contains("Shosanna") && rows[0].starts_with('2'),
        "{rows:?}"
    );

    let db = GrafeoDB::new_in_memory();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    assert_eq!(session.execute(&query).unwrap().rows().len(), 2);
    session.rollback().unwrap();
    assert_eq!(
        db.execute("MATCH (n:Leak) RETURN n").unwrap().rows().len(),
        0,
        "a rolled-back load left nodes"
    );
}

fn labelled() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Person {name: 'Alix'})-[:WORKS_AT]->(:Company {name: 'Grafeo OSS'})")
        .unwrap();
    db
}

/// `LIMIT $k` after a leading CALL takes each call's value, also when the same text runs again
/// from the plan cache with another value, in either order.
#[test]
fn a_limit_parameter_after_a_call_takes_each_value() {
    let query = "CALL db.labels() YIELD label RETURN label ORDER BY label LIMIT $k";
    for order in [[1, 2], [2, 1]] {
        let db = labelled();
        for k in order {
            let params = [("k".to_string(), grafeo_common::types::Value::Int64(k))].into();
            let rows = db
                .execute_with_params(query, params)
                .unwrap_or_else(|error| panic!("{query} with k = {k}: {error}"))
                .rows()
                .len();
            assert_eq!(rows, usize::try_from(k).unwrap(), "k = {k} after {order:?}");
        }
    }
}

/// A write after a leading CALL runs once per yielded row and ends the statement without a
/// result; in a transaction that is rolled back it leaves nothing; in a READ ONLY transaction
/// it is refused as read-only and writes nothing.
#[test]
fn a_write_after_a_leading_call() {
    let write = "CALL db.labels() YIELD label INSERT (:Tag {name: label})";
    let tags = |db: &GrafeoDB| {
        db.execute("MATCH (t:Tag) RETURN t.name ORDER BY t.name")
            .unwrap()
            .rows()
            .iter()
            .map(|row| row[0].to_string())
            .collect::<Vec<_>>()
    };

    let db = labelled();
    let result = db
        .execute(write)
        .unwrap_or_else(|error| panic!("{write}: {error}"));
    assert!(result.columns.is_empty(), "no result: {:?}", result.columns);
    assert_eq!(tags(&db).len(), 2, "one Tag per label: {:?}", tags(&db));

    let db = labelled();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session.execute(write).unwrap();
    session.rollback().unwrap();
    assert_eq!(tags(&db), Vec::<String>::new(), "a rollback left Tags");

    let db = labelled();
    let session = db.session();
    session.execute("START TRANSACTION READ ONLY").unwrap();
    let error = session.execute(write).unwrap_err();
    assert_eq!(GqlStatus::from(&error).as_str(), "25G03", "{error}");
    session.execute("ROLLBACK").unwrap();
    assert_eq!(tags(&db), Vec::<String>::new(), "a refused write left Tags");
}

/// A call without `YIELD` of a procedure that gives one row changes no count after it. The
/// patterns after it use each other's names again (0.6.5): below such a call they bound them anew,
/// so a write after them wrote a row for every pair. Every first pattern meets every second one,
/// right after it, after a `WITH *` and in a `CALL` body.
#[test]
fn a_call_that_gives_one_row_changes_no_count_after_it() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {k: 1})-[:F]->(b:P {k: 2})-[:F]->(c:P {k: 3}), (a)-[:F]->(d:P {k: 4})-[:F]->(c)",
    )
    .unwrap();
    db.execute("CREATE PROCEDURE one() RETURNS (n INTEGER) AS { RETURN 1 AS n }")
        .unwrap();
    let languages: &[(&str, [&str; 2])] = &[
        ("gql", ["-[e:F]->{1,2}", "ANY SHORTEST (c)-[:F]->+(d)"]),
        #[cfg(feature = "cypher")]
        ("cypher", ["-[e:F*1..2]->", "shortestPath((c)-[:F*]->(d))"]),
    ];
    let (mut counted, mut wrong) = (0, Vec::new());
    for (language, [repeated, shortest]) in languages {
        let firsts = [
            "MATCH (a)-[e:F]->(b)".to_string(),
            "OPTIONAL MATCH (a)-[e:F]->(b)".to_string(),
            "OPTIONAL MATCH (a:Nope)".to_string(),
            "MATCH p = (a)-[:F]->(b)".to_string(),
            format!("MATCH (a){repeated}(b)"),
        ];
        let seconds = [
            "MATCH (a)".to_string(),
            "MATCH (c)-[e:F]->(d)".to_string(),
            "MATCH (c)-[e:F]-(d)".to_string(),
            "MATCH (c)-[:F]->(b)".to_string(),
            "MATCH (a)-[:F]->(b)".to_string(),
            "MATCH (b)-[:F]->(c)<-[:F]-(d)<-[:F]-(a)".to_string(),
            "MATCH (c)-[e:F]->(d), (d)-[:F]->(x)".to_string(),
            "MATCH p = (c)-[:F]->(d)".to_string(),
            "MATCH (c)-[:F]->(d), p = (c)-[:F]->(d)".to_string(),
            "OPTIONAL MATCH (c)-[e:F]->(b)".to_string(),
            format!("MATCH (c){repeated}(d)"),
            format!("MATCH p = {shortest}"),
        ];
        for (first, second) in firsts
            .iter()
            .flat_map(|f| seconds.iter().map(move |s| (f, s)))
        {
            for body in [
                format!("{first} {second}"),
                format!("{first} WITH * {second}"),
                format!("{first} CALL {{ WITH * {second} RETURN 1 AS one }}"),
                format!(
                    "{first} CALL {{ WITH * {second} RETURN 1 AS one \
                     UNION ALL WITH * {second} RETURN 2 AS one }}"
                ),
                format!("{first} {second} SET a.seen = true"),
            ] {
                let count = |call: &str| {
                    db.execute_language(
                        &format!("{call}{body} RETURN count(*) AS c"),
                        language,
                        None,
                    )
                    .map(|result| result.rows()[0][0].clone())
                    .map_err(|error| GqlStatus::from(&error).as_str().to_string())
                };
                let (alone, after_a_call) = (count(""), count("CALL one() "));
                counted += usize::from(alone.is_ok());
                if alone != after_a_call {
                    wrong.push(format!(
                        "{language}: {body}: {after_a_call:?}, not {alone:?}"
                    ));
                }
            }
        }
    }
    assert!(counted > 200, "only {counted} queries gave a count");
    assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
}

/// Three nodes, the first with an edge to the second.
fn numbered() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:P {k: 1})-[:F]->(:P {k: 2}), (:P {k: 3})")
        .unwrap();
    db
}

/// The rows of `query`, each written out, in order.
fn written_out(db: &GrafeoDB, language: &str, query: &str) -> Vec<String> {
    let result = (db.execute_language(query, language, None))
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
    let mut rows: Vec<String> = (result.rows().iter())
        .map(|row| (row.iter().map(ToString::to_string).collect::<Vec<_>>()).join(" "))
        .collect();
    rows.sort_unstable();
    rows
}

/// The WHERE after a YIELD reads the variables of the row the call runs for, as a FILTER after
/// it does. In GQL a plain read of one was an error, and a pattern bound it anew: the condition
/// held for every row, and a DELETE after it took them all.
#[test]
fn a_where_after_a_yield_reads_the_row_of_the_call() {
    let conditions: [(&str, &[&str]); 9] = [
        ("n.k > 1", &["2", "3"]),
        ("label = 'P' AND n.k > 1", &["2", "3"]),
        ("label = 'Q' OR n.k = 3", &["3"]),
        ("EXISTS { MATCH (n)-[:F]->(y) }", &["1"]),
        ("NOT EXISTS { (n)-[:F]->() }", &["2", "3"]),
        ("COUNT { MATCH (n)-[:F]->(y) } = 0", &["2", "3"]),
        ("EXISTS { MATCH (y:P) WHERE y.k > n.k }", &["1", "2"]),
        ("any(x IN [2, 3] WHERE x = n.k)", &["2", "3"]),
        ("label = 'P'", &["1", "2", "3"]),
    ];
    let call = "CALL grafeo.labels() YIELD label WHERE";
    let languages = [
        "gql",
        #[cfg(feature = "cypher")]
        "cypher",
    ];
    for language in languages {
        for (condition, kept) in conditions {
            let mut before = vec![
                format!("MATCH (n:P) {call} {condition}"),
                format!("MATCH (n:P) CALL (n) {{ {call} {condition} RETURN label }}"),
                format!("CALL {{ MATCH (n:P) {call} {condition} RETURN n }}"),
            ];
            if language == "gql" {
                before.push(format!("MATCH (n:P) RETURN n NEXT {call} {condition}"));
                before.push(format!("MATCH (n:P) LET m = n {call} {condition}"));
            }
            for query in before {
                let read = format!("{query} RETURN n.k AS k");
                assert_eq!(
                    written_out(&numbered(), language, &read),
                    kept,
                    "{language} `{read}`"
                );
                let db = numbered();
                written_out(&db, language, &format!("{query} DETACH DELETE n"));
                let left: Vec<&str> = (["1", "2", "3"].into_iter())
                    .filter(|k| !kept.contains(k))
                    .collect();
                assert_eq!(
                    written_out(&db, "gql", "MATCH (n:P) RETURN n.k AS k"),
                    left,
                    "{language} `{query} DETACH DELETE n`"
                );
            }
        }
    }
}

/// The WHERE of an OPTIONAL CALL reads the row as well, and stays on the optional side: a row for
/// which it keeps nothing goes on with nulls.
#[test]
fn a_where_after_an_optional_call_keeps_the_row_it_reads() {
    let call = "OPTIONAL CALL grafeo.labels() YIELD label WHERE";
    for (condition, rows) in [
        ("n.k > 1", ["1 NULL", "2 \"P\"", "3 \"P\""]),
        (
            "label = 'P' AND EXISTS { MATCH (n)-[:F]->(y) }",
            ["1 \"P\"", "2 NULL", "3 NULL"],
        ),
        (
            "NOT EXISTS { (n)-[:F]->() }",
            ["1 NULL", "2 \"P\"", "3 \"P\""],
        ),
        ("label = 'Q'", ["1 NULL", "2 NULL", "3 NULL"]),
        ("label = 'P'", ["1 \"P\"", "2 \"P\"", "3 \"P\""]),
    ] {
        for before in ["MATCH (n:P)", "MATCH (n:P) RETURN n NEXT"] {
            let query = format!("{before} {call} {condition} RETURN n.k AS k, label");
            assert_eq!(written_out(&numbered(), "gql", &query), rows, "`{query}`");
        }
    }
}

/// A name that is bound before the call is no name for the YIELD, whatever its WHERE reads.
#[test]
fn a_where_does_not_let_a_yield_take_a_bound_name() {
    let of_both = [
        "MATCH (n:P) WITH n, n.k AS label CALL grafeo.labels() YIELD label WHERE label = 'P'",
        "MATCH (n:P) CALL grafeo.labels() YIELD label AS n WHERE n = 'P'",
    ];
    let of_gql = [
        "MATCH (n:P) LET label = n.k CALL grafeo.labels() YIELD label WHERE label = 'P'",
        "MATCH (n:P) LET label = n.k OPTIONAL CALL grafeo.labels() YIELD label WHERE label = 'P'",
        "MATCH (n:P) RETURN n, n.k AS label NEXT CALL grafeo.labels() YIELD label WHERE label = 'P'",
    ];
    let refused = |language: &str, start: &str| {
        for more in ["", " AND n.k > 1", " AND EXISTS { MATCH (n)-[:F]->(y) }"] {
            let query = format!("{start}{more} RETURN 1 AS one");
            let result = numbered().execute_language(&query, language, None);
            let error = result.expect_err(&query).to_string();
            assert!(
                error.contains("GRAFEO-Q002") && error.contains("is already"),
                "{language} `{query}`: {error}"
            );
        }
    };
    for start in of_both.into_iter().chain(of_gql) {
        refused("gql", start);
    }
    #[cfg(feature = "cypher")]
    for start in of_both {
        refused("cypher", start);
    }
}

/// A WHERE that reads only what the call yields is asked of the call's rows, once for all rows
/// before it, and one that names nothing known is an error.
#[test]
fn a_where_on_the_yield_alone_stays_with_the_call() {
    let db = numbered();
    for optional in ["", "OPTIONAL "] {
        let call = format!("MATCH (n:P) {optional}CALL grafeo.labels() YIELD label WHERE");
        let plan = written_out(
            &db,
            "gql",
            &format!("EXPLAIN {call} label = 'P' RETURN n.k AS k"),
        )
        .join("\n");
        let at = |operator: &str| {
            (plan.find(operator)).unwrap_or_else(|| panic!("no {operator} in {plan}"))
        };
        assert!(at("Apply") < at("Filter"), "{plan}");
        assert!(at("Filter") < at("CallProcedure"), "{plan}");

        let unknown = format!("{call} other = 'P' RETURN n.k AS k");
        let error = db.execute(&unknown).unwrap_err().to_string();
        assert!(
            error.contains("Undefined variable 'other'"),
            "`{unknown}`: {error}"
        );
    }
}
