//! A name that the body of an `EXISTS`, `COUNT` or `VALUE` reads and the statement gives no
//! variable is an error there, as it is outside a subquery. It was null in Cypher, so a condition
//! on a misspelled name held for no row, and its `NOT EXISTS` for every one.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main unknown_names_in_subqueries::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:Person {name: 'Alix', age: 30})-[:KNOWS]->(g:Person {name: 'Gus', age: 40}), \
         (a)-[:LIVES_IN]->(:City {name: 'Oslo'}), (:Person {name: 'Mia', age: 50})",
    )
    .unwrap();
    db
}

/// The rows of `query` on a graph of its own, or its error.
fn outcome(language: &str, query: &str) -> Result<Vec<Vec<Value>>, String> {
    people()
        .execute_language(query, language, None)
        .map(|result| result.rows().to_vec())
        .map_err(|error| error.to_string())
}

/// Every way a statement gives a name that a body reads.
#[test]
fn a_name_the_statement_gives_is_read_in_a_subquery() {
    for (languages, query, mut want) in [
        (
            "gql cypher",
            "MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]->(q) WHERE EXISTS { MATCH (z:City) WHERE z.name <> q.name } } RETURN p.name AS n",
            vec![vec![Value::from("Alix")]],
        ),
        (
            "gql cypher",
            "MATCH (p:Person) WHERE EXISTS { MATCH (q:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]->(q) } } RETURN p.name AS n",
            vec![vec![Value::from("Alix")]],
        ),
        (
            "gql cypher",
            "MATCH (p:Person) WHERE EXISTS { MATCH (q:Person) WHERE any(x IN [40] WHERE x = q.age) AND q.name = p.name } RETURN p.name AS n",
            vec![vec![Value::from("Gus")]],
        ),
        (
            "gql cypher",
            "MATCH (p:Person) WHERE EXISTS { MATCH (q:Person) WHERE size([x IN [1, 2] WHERE x > 1 | x]) = 1 AND q.name = p.name } RETURN p.name AS n",
            vec![
                vec![Value::from("Alix")],
                vec![Value::from("Gus")],
                vec![Value::from("Mia")],
            ],
        ),
        (
            "gql cypher",
            "MATCH (p:Person) WHERE EXISTS { MATCH (q:Person) WHERE reduce(s = 0, x IN [20, 20] | s + x) = q.age AND q.name = p.name } RETURN p.name AS n",
            vec![vec![Value::from("Gus")]],
        ),
        (
            "cypher",
            "MATCH (p:Person) WHERE EXISTS { MATCH (q:Person) WHERE size([(q)-->(w) | w.name]) = 2 AND q.name = p.name } RETURN p.name AS n",
            vec![vec![Value::from("Alix")]],
        ),
        (
            "gql",
            "MATCH (p:Person) LET v = p.age FILTER EXISTS { MATCH (q:Person) WHERE q.age > v } RETURN p.name AS n",
            vec![vec![Value::from("Alix")], vec![Value::from("Gus")]],
        ),
        (
            "gql",
            "FOR v IN [35, 60] RETURN v AS n, COUNT { MATCH (q:Person) WHERE q.age > v } AS c",
            vec![
                vec![Value::Int64(35), Value::Int64(2)],
                vec![Value::Int64(60), Value::Int64(0)],
            ],
        ),
        (
            "gql cypher",
            "MATCH (p:Person) WITH p, p.age AS v WHERE EXISTS { MATCH (q:Person) WHERE q.age > v } RETURN p.name AS n",
            vec![vec![Value::from("Alix")], vec![Value::from("Gus")]],
        ),
        (
            "gql cypher",
            "UNWIND [35, 60] AS v RETURN v AS n, COUNT { MATCH (q:Person) WHERE q.age > v } AS c",
            vec![
                vec![Value::Int64(35), Value::Int64(2)],
                vec![Value::Int64(60), Value::Int64(0)],
            ],
        ),
        (
            "gql cypher",
            "MATCH (p:Person) WITH count(*) AS c WHERE EXISTS { MATCH (q:Person) WHERE q.age > c } RETURN c AS n",
            vec![vec![Value::Int64(3)]],
        ),
        (
            "gql cypher",
            "MATCH (p:Person) RETURN p.name AS n ORDER BY COUNT { MATCH (q:Person) WHERE q.age > p.age }, n",
            vec![
                vec![Value::from("Mia")],
                vec![Value::from("Gus")],
                vec![Value::from("Alix")],
            ],
        ),
        (
            "cypher",
            "MATCH (p:Person) WITH p.name AS n WHERE EXISTS { MATCH (q:Person) WHERE q.age > p.age } RETURN n",
            vec![vec![Value::from("Alix")], vec![Value::from("Gus")]],
        ),
        (
            "gql",
            "MATCH (p:Person) RETURN p.name AS n, VALUE { MATCH (q:Person) WHERE q.age > p.age RETURN count(*) } AS c",
            vec![
                vec![Value::from("Alix"), Value::Int64(2)],
                vec![Value::from("Gus"), Value::Int64(1)],
                vec![Value::from("Mia"), Value::Int64(0)],
            ],
        ),
        (
            "gql",
            "MATCH (p:Person) RETURN p.name AS n, VALUE { MATCH (q:Person) WHERE q.age > p.age RETURN max(q.age) AS m } AS c",
            vec![
                vec![Value::from("Alix"), Value::Int64(50)],
                vec![Value::from("Gus"), Value::Int64(50)],
                vec![Value::from("Mia"), Value::Null],
            ],
        ),
        (
            "gql",
            "MATCH (p:Person) RETURN p.name AS n, VALUE { MATCH (q:Person) RETURN q.name ORDER BY q.age DESC LIMIT 1 } AS c",
            vec![
                vec![Value::from("Alix"), Value::from("Mia")],
                vec![Value::from("Gus"), Value::from("Mia")],
                vec![Value::from("Mia"), Value::from("Mia")],
            ],
        ),
        (
            "gql cypher",
            "MATCH (p:Person)-[r:KNOWS]->(q) WHERE EXISTS { MATCH (x)-[r]->(y) WHERE y.age > p.age } RETURN p.name AS n",
            vec![vec![Value::from("Alix")]],
        ),
        (
            "cypher",
            "MATCH (p:Person) WHERE EXISTS { MATCH t = (p)-[:KNOWS]->(q) WHERE length(t) = 1 } RETURN p.name AS n",
            vec![vec![Value::from("Alix")]],
        ),
        (
            "gql",
            "MATCH (p:Person) WHERE EXISTS { MATCH (p)-[e:KNOWS]->{1,2}(q) WHERE size(e) = 1 } RETURN p.name AS n",
            vec![vec![Value::from("Alix")]],
        ),
        (
            "gql cypher",
            "MATCH (p:Person) OPTIONAL MATCH (p)-[:KNOWS]->(q) WHERE EXISTS { MATCH (x:Person) WHERE x.age > p.age } RETURN p.name AS n",
            vec![
                vec![Value::from("Alix")],
                vec![Value::from("Gus")],
                vec![Value::from("Mia")],
            ],
        ),
        (
            "cypher",
            "MATCH (p:Person) WHERE EXISTS { OPTIONAL MATCH (p)-[:KNOWS]->(q) } RETURN p.name AS n",
            vec![
                vec![Value::from("Alix")],
                vec![Value::from("Gus")],
                vec![Value::from("Mia")],
            ],
        ),
        (
            "gql cypher",
            "MATCH (p:Person) CALL { MATCH (c:City) RETURN c.name AS town } WITH p, town WHERE EXISTS { MATCH (z:City) WHERE z.name = town } RETURN p.name AS n",
            vec![
                vec![Value::from("Alix")],
                vec![Value::from("Gus")],
                vec![Value::from("Mia")],
            ],
        ),
        (
            "gql",
            "INSERT (w:Person {name: 'Tom', age: 45}) RETURN w.name AS n, COUNT { MATCH (q:Person) WHERE q.age > w.age } AS c",
            vec![vec![Value::from("Tom"), Value::Int64(1)]],
        ),
        (
            "cypher",
            "CREATE (w:Person {name: 'Tom', age: 45}) WITH w RETURN w.name AS n, COUNT { MATCH (q:Person) WHERE q.age > w.age } AS c",
            vec![vec![Value::from("Tom"), Value::Int64(1)]],
        ),
        (
            "gql cypher",
            "MATCH (`my p`:Person) WHERE EXISTS { MATCH (q:Person) WHERE q.age > `my p`.age } RETURN `my p`.name AS n",
            vec![vec![Value::from("Alix")], vec![Value::from("Gus")]],
        ),
        (
            "gql cypher",
            "MATCH (_p:Person) WHERE EXISTS { MATCH (q:Person) WHERE q.age > _p.age } RETURN _p.name AS n",
            vec![vec![Value::from("Alix")], vec![Value::from("Gus")]],
        ),
        (
            "cypher",
            "MATCH (p:Person) RETURN p.name AS n, [(p)-->(w) | COUNT { MATCH (q) WHERE q.name = w.name }] AS l",
            vec![
                vec![
                    Value::from("Alix"),
                    Value::List(vec![Value::Int64(1), Value::Int64(1)].into()),
                ],
                vec![Value::from("Gus"), Value::List(vec![].into())],
                vec![Value::from("Mia"), Value::List(vec![].into())],
            ],
        ),
        (
            "gql cypher",
            "CALL grafeo.labels() YIELD label RETURN label, COUNT { MATCH (q:Person) WHERE label IN labels(q) } AS c",
            vec![
                vec![Value::from("City"), Value::Int64(0)],
                vec![Value::from("Person"), Value::Int64(3)],
            ],
        ),
        (
            "gql cypher",
            "CALL grafeo.labels() YIELD label AS f RETURN f, COUNT { MATCH (q:Person) WHERE f IN labels(q) } AS c",
            vec![
                vec![Value::from("City"), Value::Int64(0)],
                vec![Value::from("Person"), Value::Int64(3)],
            ],
        ),
        (
            "gql",
            "FOR v IN [1, 2] WITH ORDINALITY o RETURN v, COUNT { MATCH (q:Person) WHERE q.age > o } AS c",
            vec![
                vec![Value::Int64(1), Value::Int64(3)],
                vec![Value::Int64(2), Value::Int64(3)],
            ],
        ),
        (
            "gql",
            "FOR v IN [1, 2] WITH OFFSET o RETURN v, COUNT { MATCH (q:Person) WHERE q.age > o } AS c",
            vec![
                vec![Value::Int64(1), Value::Int64(3)],
                vec![Value::Int64(2), Value::Int64(3)],
            ],
        ),
        (
            "gql cypher",
            "MERGE (m:Person {name: 'Alix'}) RETURN COUNT { MATCH (q:Person) WHERE q.age > m.age } AS c",
            vec![vec![Value::Int64(2)]],
        ),
        (
            "gql cypher",
            "MATCH (p:Person) CALL (p) { MATCH (q:Person) WHERE EXISTS { MATCH (z:Person) WHERE z.age > p.age AND z.age > q.age } RETURN count(q) AS c } RETURN p.name AS n, c",
            vec![
                vec![Value::from("Alix"), Value::Int64(2)],
                vec![Value::from("Gus"), Value::Int64(2)],
                vec![Value::from("Mia"), Value::Int64(0)],
            ],
        ),
        (
            "cypher",
            "MATCH (p:Person) WHERE size([(p)-->(w) WHERE w.age > p.age | 1]) = 0 RETURN p.name AS n",
            vec![vec![Value::from("Gus")], vec![Value::from("Mia")]],
        ),
    ] {
        want.sort_by_key(|row| format!("{row:?}"));
        for language in languages.split(' ') {
            let mut found = outcome(language, query);
            if let Ok(rows) = &mut found {
                rows.sort_by_key(|row| format!("{row:?}"));
            }
            assert_eq!(found, Ok(want.clone()), "{language}: {query}");
        }
    }
}

#[test]
fn a_name_the_statement_does_not_give_is_an_error_in_a_subquery() {
    for (languages, query, name) in [
        (
            "gql cypher",
            "MATCH (p:Person) WHERE NOT EXISTS { MATCH (q:Person) WHERE q.age > pp.age } RETURN p.name AS n",
            "pp",
        ),
        (
            "gql cypher",
            "MATCH (p:Person) WHERE EXISTS { MATCH (q:Person) WHERE q.age > zzz } RETURN p.name AS n",
            "zzz",
        ),
        (
            "gql cypher",
            "MATCH (p:Person) WHERE NOT EXISTS { MATCH (p)-[:KNOWS]->(q) WHERE q.age > pp.age } RETURN p.name AS n",
            "pp",
        ),
        (
            "gql cypher",
            "MATCH (p:Person) WHERE NOT EXISTS { MATCH (q:Person {age: zzz}) } RETURN p.name AS n",
            "zzz",
        ),
        (
            "gql cypher",
            "MATCH (p:Person) WHERE COUNT { MATCH (q:Person) WHERE q.age > zzz } = 0 RETURN p.name AS n",
            "zzz",
        ),
        (
            "gql cypher",
            "MATCH (p:Person) RETURN p.name AS n, COUNT { MATCH (q:Person) WHERE q.age > zzz } AS c",
            "zzz",
        ),
        (
            "gql",
            "MATCH (p:Person) RETURN p.name AS n, VALUE { MATCH (q:Person) RETURN max(zzz.age) AS m } AS c",
            "zzz",
        ),
        (
            "gql cypher",
            "MATCH (p:Person) WHERE EXISTS { MATCH (q:Person) WHERE EXISTS { MATCH (c:City) WHERE c.name = zzz.name } } RETURN p.name AS n",
            "zzz",
        ),
        (
            "gql cypher",
            "MATCH (p:Person) WHERE NOT EXISTS { MATCH (q:Person) WHERE q.age > zzz.age } DETACH DELETE p",
            "zzz",
        ),
        (
            "gql cypher",
            "MATCH (p:Person) SET p.c = COUNT { MATCH (q:Person) WHERE q.age > zzz.age }",
            "zzz",
        ),
        // beside a subquery in the body, and in the second of two bodies
        (
            "gql cypher",
            "MATCH (p:Person) WHERE EXISTS { MATCH (q:Person) WHERE q.age > zzz.age AND NOT EXISTS { MATCH (q)-[:KNOWS]->(p) } } RETURN p.name AS n",
            "zzz",
        ),
        (
            "gql cypher",
            "MATCH (p:Person) WHERE EXISTS { MATCH (p)-->() } AND NOT EXISTS { MATCH (q:Person) WHERE q.age > zzz.age } RETURN p.name AS n",
            "zzz",
        ),
        (
            "gql cypher",
            "MATCH (p:Person) WHERE EXISTS { MATCH (q:Person) WHERE any(x IN [40] WHERE x = zzz.age) } RETURN p.name AS n",
            "zzz",
        ),
        // Read only by a subquery in a list expression of the body
        (
            "gql cypher",
            "MATCH (p:Person) WHERE NOT EXISTS { MATCH (q:Person) WHERE any(x IN [40] WHERE EXISTS { MATCH (c:Person) WHERE c.age = zzz.age }) } DETACH DELETE p",
            "zzz",
        ),
    ] {
        for language in languages.split(' ') {
            let error = outcome(language, query).expect_err(query);
            assert!(
                error.contains(&format!("Undefined variable '{name}' in subquery")),
                "{language}: {query}: {error}"
            );
        }
    }
}

/// The list of a comprehension has no order, so it is sorted here.
#[test]
fn a_subquery_in_the_where_of_a_pattern_comprehension_reads_its_pattern() {
    let rows = outcome(
        "cypher",
        "MATCH (p:Person) RETURN p.name AS n, \
         [(p)-->(w) WHERE EXISTS { MATCH (q) WHERE q.name = w.name } | w.name] AS l",
    )
    .unwrap();
    let mut found: Vec<(String, Vec<String>)> = rows
        .iter()
        .map(|row| {
            let Value::List(names) = &row[1] else {
                panic!("no list: {row:?}");
            };
            let mut names: Vec<String> = names.iter().map(Value::to_string).collect();
            names.sort();
            (row[0].to_string(), names)
        })
        .collect();
    found.sort();
    let text = |name: &str| Value::from(name).to_string();
    assert_eq!(
        found,
        [
            (text("Alix"), vec![text("Gus"), text("Oslo")]),
            (text("Gus"), vec![]),
            (text("Mia"), vec![]),
        ]
    );
}

/// The variable of a list expression is no unknown name in a subquery of its body.
#[test]
fn a_list_variable_is_known_in_a_subquery_of_the_list_expression() {
    let query = "MATCH (p:Person) WHERE EXISTS { MATCH (q:Person) \
                 WHERE any(x IN [40] WHERE EXISTS { MATCH (c:Person) WHERE c.age = x }) } \
                 RETURN p.name AS n ORDER BY n";
    for language in ["gql", "cypher"] {
        match outcome(language, query) {
            Ok(rows) => {
                let want = ["Alix", "Gus", "Mia"].map(|name| vec![Value::from(name)]);
                assert_eq!(rows, want, "{language}");
            }
            // A subquery in a list expression has no plan yet
            Err(error) => assert!(
                error.contains("an EXISTS or COUNT subquery is supported here only when"),
                "{language}: {error}"
            ),
        }
    }
}

/// The error names the variable that was meant, and nothing is deleted.
#[test]
fn a_misspelled_name_in_not_exists_deletes_nothing() {
    for language in ["gql", "cypher"] {
        let db = people();
        let error = db
            .execute_language(
                "MATCH (person:Person) WHERE NOT EXISTS { \
                 MATCH (q:Person) WHERE q.age > persn.age } DETACH DELETE person",
                language,
                None,
            )
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Undefined variable 'persn' in subquery"),
            "{error}"
        );
        assert!(error.contains("Did you mean 'person'"), "{error}");
        let left = db.execute("MATCH (p:Person) RETURN count(*)").unwrap();
        assert_eq!(left.rows()[0][0], Value::Int64(3), "{language}");
    }
}

/// A pattern comprehension in a WHERE is a subquery too. The right name is the control: Alix, whom
/// it keeps, knows someone older.
#[test]
fn a_misspelled_name_in_a_pattern_comprehension_of_a_where_deletes_nothing() {
    for (name, left) in [("p", 1), ("persn", 3)] {
        let db = people();
        let found = db.execute_language(
            &format!(
                "MATCH (p:Person) WHERE size([(p)-->(w) WHERE w.age > {name}.age | 1]) = 0 \
                 DETACH DELETE p"
            ),
            "cypher",
            None,
        );
        if name == "p" {
            found.unwrap();
        } else {
            let error = found.unwrap_err().to_string();
            assert!(
                error.contains("Undefined variable 'persn' in subquery"),
                "{error}"
            );
        }
        let rows = db.execute("MATCH (p:Person) RETURN count(*)").unwrap();
        assert_eq!(rows.rows()[0][0], Value::Int64(left), "{name}");
    }
}

/// A name given in another part of the statement than the body can see is not told apart yet.
#[test]
fn a_name_given_out_of_scope_is_not_called_undefined() {
    for (languages, query) in [
        (
            "gql cypher",
            "MATCH (p:Person) WHERE EXISTS { MATCH (q:Person) WHERE q.age > c.age } MATCH (c:City) RETURN p.name AS n",
        ),
        (
            "gql",
            "MATCH (p:Person) WITH p.name AS n WHERE EXISTS { MATCH (q:Person) WHERE q.age > p.age } RETURN n",
        ),
        (
            "gql",
            "MATCH (p:Person) WHERE EXISTS { MATCH t = (p)-[:KNOWS]->(q) WHERE path_length(t) = 1 } RETURN p.name AS n",
        ),
    ] {
        for language in languages.split(' ') {
            if let Err(error) = outcome(language, query) {
                assert!(
                    !error.contains("Undefined variable"),
                    "{language}: {query}: {error}"
                );
            }
        }
    }
}

/// A variable that nothing binds is legal in SPARQL: the comparison is an error, so the filter
/// drops the solution. The processor checks the names of its plans, a session does not.
#[test]
#[cfg(all(feature = "sparql", feature = "triple-store"))]
#[allow(
    deprecated,
    reason = "the test reaches the row-group store itself, which only the deprecated GrafeoDB::store() gives, until 0.7.0 removes it"
)]
fn a_sparql_variable_nothing_binds_is_no_error_in_exists() {
    use grafeo_common::types::rdf::Term;
    use grafeo_engine::query::{QueryLanguage, QueryProcessor};

    let text = |value: &Value| match value {
        Value::RdfTerm(term) => match term.as_ref() {
            Term::Iri(iri) => iri.as_str().to_string(),
            Term::Literal(literal) => literal.value().to_string(),
            other => format!("{other:?}"),
        },
        other => other.to_string(),
    };
    let db = GrafeoDB::new_in_memory();
    db.execute_sparql("INSERT DATA { <http://ex/alix> <http://ex/age> 30 }")
        .unwrap();
    let processor = QueryProcessor::with_rdf(db.store().unwrap(), db.rdf_store());
    for (query, want) in [
        (
            "SELECT ?s WHERE { ?s <http://ex/age> ?a FILTER NOT EXISTS { ?t <http://ex/age> ?b FILTER(?b > ?missing) } }",
            vec!["http://ex/alix"],
        ),
        (
            "SELECT ?s WHERE { ?s <http://ex/age> ?a FILTER EXISTS { ?t <http://ex/age> ?b FILTER(?b > ?missing) } }",
            vec![],
        ),
        (
            "SELECT ?a WHERE { VALUES ?a { 1 2 } FILTER NOT EXISTS { VALUES ?x { 2 } FILTER(?x = ?missing) } }",
            vec!["1", "2"],
        ),
        (
            "SELECT ?a WHERE { BIND(1 AS ?a) FILTER NOT EXISTS { BIND(2 AS ?x) FILTER(?x = ?missing) } }",
            vec!["1"],
        ),
        (
            "SELECT ?a WHERE { VALUES ?a { 1 2 } FILTER NOT EXISTS { FILTER(BOUND(?missing)) } }",
            vec!["1", "2"],
        ),
        (
            "ASK { FILTER NOT EXISTS { VALUES ?x { 2 } FILTER(?x = ?missing) } }",
            vec!["true"],
        ),
    ] {
        for (route, found) in [
            ("session", db.execute_sparql(query)),
            (
                "processor",
                processor.process(query, QueryLanguage::Sparql, None),
            ),
        ] {
            let found = found.unwrap_or_else(|error| panic!("{route}: {query}: {error}"));
            let mut found: Vec<String> = found.rows().iter().map(|row| text(&row[0])).collect();
            found.sort();
            assert_eq!(found, want, "{route}: {query}");
        }
    }
}
