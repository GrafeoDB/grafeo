//! A variable name used again after its variable is out of scope (dropped by a
//! `WITH`, or bound inside a subquery) names a new variable: nothing the first
//! one held, an edge, a value or a list, says what the new one holds. A write
//! to a node named as an earlier edge once changed or deleted the edge with the
//! node's id, so each statement here runs twice, with the name used again and
//! with a fresh name, and must give the same rows and leave the same graph.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main reused_variable_names::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_engine::GrafeoDB;

/// Three nodes and three edges, so each id names a node and an edge:
/// Alix `-[:KNOWS]->` Gus `-[:LIVES_IN]->` Amsterdam `-[:HOSTS]->` Alix.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:Person {name: 'Alix'})-[:KNOWS {w: 3}]->(:Person {name: 'Gus'})\
         -[:LIVES_IN {w: 19}]->(:City {name: 'Amsterdam'})-[:HOSTS {w: 1}]->(a)",
    )
    .unwrap();
    db
}

/// The rows of `query`, each value written out and sorted, or the GQLSTATUS
/// of its error.
fn outcome(db: &GrafeoDB, language: &str, query: &str) -> Result<Vec<Vec<String>>, String> {
    db.execute_language(query, language, None)
        .map(|result| {
            let mut rows: Vec<Vec<String>> = result
                .rows()
                .iter()
                .map(|row| row.iter().map(|value| format!("{value:?}")).collect())
                .collect();
            rows.sort();
            rows
        })
        .map_err(|error| {
            grafeo_common::utils::gqlstatus::GqlStatus::from(&error)
                .as_str()
                .to_string()
        })
}

/// Every node and every edge with its labels or type and its properties.
fn graph(db: &GrafeoDB) -> [Vec<Vec<String>>; 2] {
    [
        "MATCH (n) RETURN labels(n) AS l, properties(n) AS p",
        "MATCH (a)-[r]->(b) RETURN type(r) AS t, properties(r) AS p, a.name AS f, b.name AS g",
    ]
    .map(|query| outcome(db, "cypher", query).unwrap())
}

/// Runs `statement` with `{old}` as `x`, the name it binds again later, and as
/// a name of its own, and asserts both give the same rows and graph. Returns
/// what both gave.
fn assert_as_with_a_fresh_name(
    language: &str,
    statement: &str,
) -> Result<Vec<Vec<String>>, String> {
    let run = |name: &str| {
        let db = people();
        let rows = outcome(&db, language, &statement.replace("{old}", name));
        (rows, graph(&db))
    };
    let fresh = run("first");
    assert_eq!(run("x"), fresh, "{language}: {statement}");
    fresh.0
}

/// Clauses that bind `{old}` to an edge, a list of edges or a value and end
/// its scope, one row each, with the languages that have them.
const ENDED: &[(&str, &str)] = &[
    ("gql cypher", "MATCH (p)-[{old}:KNOWS]->(q) WITH p"),
    (
        "gql cypher",
        "MATCH (p)-[{old}:KNOWS]->(q) WITH count({old}) AS n",
    ),
    (
        "gql cypher",
        "MATCH (p)-[{old}:KNOWS]->(q) WITH DISTINCT p ORDER BY p.name LIMIT 1",
    ),
    (
        "cypher",
        "MATCH (p:Person {name: 'Alix'})-[{old}:KNOWS*1..2]->(q) WITH p",
    ),
    (
        "gql cypher",
        "MATCH (c:City) WITH c.name AS {old} WITH 1 AS n",
    ),
    (
        "gql cypher",
        "MATCH (p:Person {name: 'Alix'}) WHERE EXISTS { MATCH (p)-[{old}:KNOWS]->(q)-[:LIVES_IN]->() }",
    ),
    (
        "gql cypher",
        "MATCH (p:Person {name: 'Alix'}) WHERE COUNT { MATCH (p)-[{old}:KNOWS]->(q) } = 1",
    ),
    (
        "gql cypher",
        "CALL { MATCH (p)-[{old}:KNOWS]->(q) RETURN count(*) AS n }",
    ),
    (
        "gql cypher",
        "CALL { MATCH ()-[{old}:KNOWS]->() RETURN 1 AS n UNION MATCH (c:City) RETURN 1 AS n }",
    ),
    (
        "cypher",
        "MATCH (p:Person {name: 'Alix'}) CALL { MATCH ()-[{old}:KNOWS]->() SET {old}.w = 4 }",
    ),
];

/// Clauses that bind `x` to the node Amsterdam.
const NODE: &[(&str, &str)] = &[
    ("gql cypher", "MATCH (x:City)"),
    (
        "gql cypher",
        "MATCH (:Person {name: 'Gus'})-[:LIVES_IN]->(x)",
    ),
    ("gql cypher", "OPTIONAL MATCH (x:City)"),
    ("gql cypher", "MATCH (c:City) WITH c AS x"),
    ("gql cypher", "MATCH (c:City) UNWIND [c] AS x"),
    (
        "gql cypher",
        "MATCH (c:City) WITH collect(c) AS cs UNWIND cs AS x",
    ),
    ("gql cypher", "CALL { MATCH (c:City) RETURN c AS x }"),
    ("gql", "MATCH (c:City) LET x = c"),
    ("cypher", "MERGE (x:City {name: 'Amsterdam'})"),
];

/// Clauses that bind `x` to the edge `LIVES_IN`.
const EDGE: &[(&str, &str)] = &[
    ("gql cypher", "MATCH ()-[x:LIVES_IN]->()"),
    ("gql cypher", "OPTIONAL MATCH ()-[x:LIVES_IN]->()"),
    ("gql cypher", "MATCH ()-[r:LIVES_IN]->() WITH r AS x"),
    ("gql cypher", "MATCH ()-[r:LIVES_IN]->() UNWIND [r] AS x"),
    (
        "gql cypher",
        "MATCH ()-[r:LIVES_IN]->() WITH collect(r) AS rs UNWIND rs AS x",
    ),
    (
        "gql cypher",
        "CALL { MATCH ()-[r:LIVES_IN]->() RETURN r AS x }",
    ),
];

/// What a statement ends with: a write to `x`, or a read of it.
const USES: &[(&str, &str)] = &[
    ("gql cypher", "DETACH DELETE x"),
    ("gql cypher", "SET x.seen = 1"),
    ("cypher", "SET x = {seen: 1}"),
    ("cypher", "SET x += {seen: 1}"),
    ("gql cypher", "REMOVE x.name, x.w"),
    ("gql cypher", "RETURN x"),
    ("gql cypher", "RETURN x.name AS name, x.w AS w"),
];

/// Each combination of one of `first`, `binds` and `uses` as a statement, with
/// its language.
fn statements(
    first: &'static [(&str, &str)],
    binds: &'static [(&str, &str)],
    uses: &'static [(&str, &str)],
) -> impl Iterator<Item = (&'static str, String)> {
    ["gql", "cypher"].into_iter().flat_map(move |language| {
        let of = move |clauses: &'static [(&str, &str)]| {
            clauses
                .iter()
                .filter(move |(languages, _)| languages.contains(language))
                .map(|(_, clause)| *clause)
        };
        of(first).flat_map(move |first| {
            of(binds).flat_map(move |binds| {
                of(uses).map(move |uses| (language, format!("{first} {binds} {uses}")))
            })
        })
    })
}

#[test]
fn a_node_named_as_an_earlier_variable_is_the_node() {
    for (language, statement) in statements(ENDED, NODE, USES) {
        let rows = assert_as_with_a_fresh_name(language, &statement);
        assert!(rows.is_ok(), "{language}: {statement}: {rows:?}");
    }
}

#[test]
fn an_edge_named_as_an_earlier_variable_is_the_edge() {
    const ENDED_NODE: &[(&str, &str)] = &[
        (
            "gql cypher",
            "MATCH ({old}:Person {name: 'Alix'}) WITH 1 AS n",
        ),
        (
            "gql cypher",
            "CALL { MATCH ({old}:City) RETURN count(*) AS n }",
        ),
        (
            "gql cypher",
            "MATCH (p:City) WHERE EXISTS { MATCH (p)-[:HOSTS]->({old})-[:KNOWS]->() }",
        ),
    ];
    for first in [ENDED, ENDED_NODE] {
        for (language, statement) in statements(first, EDGE, USES) {
            let rows = assert_as_with_a_fresh_name(language, &statement);
            assert!(rows.is_ok(), "{language}: {statement}: {rows:?}");
        }
    }
}

/// The writes only a node takes: an edge cannot have a label, and a node with
/// edges needs DETACH.
#[test]
fn a_label_and_a_plain_delete_go_to_the_node() {
    const NODE_USES: &[(&str, &str)] = &[
        ("gql cypher", "SET x:Seen"),
        ("gql cypher", "REMOVE x:City"),
        ("gql cypher", "DELETE x"),
    ];
    for (language, statement) in statements(&ENDED[..1], NODE, NODE_USES) {
        let rows = assert_as_with_a_fresh_name(language, &statement);
        assert_eq!(
            rows.is_err(),
            statement.ends_with("DELETE x"),
            "{language}: {statement}: {rows:?}"
        );
    }
}

/// The reported statements, with the graph they leave written out.
#[test]
fn a_city_named_as_an_earlier_edge_is_deleted_and_no_edge_of_its_id() {
    for language in ["gql", "cypher"] {
        let db = people();
        outcome(
            &db,
            language,
            "MATCH (p)-[x:KNOWS]->(q) WITH p MATCH (x:City) DETACH DELETE x",
        )
        .unwrap();
        assert_eq!(
            outcome(&db, "cypher", "MATCH (n) RETURN n.name AS name"),
            Ok(vec![
                vec!["String(\"Alix\")".into()],
                vec!["String(\"Gus\")".into()]
            ]),
            "{language}"
        );
        assert_eq!(
            outcome(&db, "cypher", "MATCH ()-[r]->() RETURN type(r) AS t"),
            Ok(vec![vec!["String(\"KNOWS\")".into()]]),
            "{language}"
        );

        let db = people();
        outcome(
            &db,
            language,
            "MATCH (p)-[x:KNOWS]->(q) WITH p MATCH (x:City) SET x.seen = 1",
        )
        .unwrap();
        assert_eq!(
            outcome(&db, "cypher", "MATCH (n {seen: 1}) RETURN n.name AS name"),
            Ok(vec![vec!["String(\"Amsterdam\")".into()]]),
            "{language}"
        );
        assert_eq!(
            outcome(&db, "cypher", "MATCH ()-[r {seen: 1}]->() RETURN r"),
            Ok(Vec::new()),
            "{language}"
        );
    }
}

/// A `WITH` reads every variable as it was before it, so one can take the name
/// of another, and two can change places.
#[test]
fn a_with_gives_a_name_of_its_input_to_another_variable() {
    const HOSTS: &str = "MATCH (c:City)-[r:HOSTS]->(p)";
    for language in ["gql", "cypher"] {
        for (renamed, fresh) in [
            ("WITH c AS r SET r.seen = 1", "WITH c AS n SET n.seen = 1"),
            ("WITH c AS r DETACH DELETE r", "WITH c AS n DETACH DELETE n"),
            ("WITH r AS c DELETE c", "WITH r AS e DELETE e"),
            (
                "WITH c AS r, r AS c SET r.seen = 1, c.seen = 2",
                "WITH c AS n, r AS e SET n.seen = 1, e.seen = 2",
            ),
            (
                "WITH r AS c, c AS r SET r.seen = 1, c.seen = 2",
                "WITH r AS e, c AS n SET n.seen = 1, e.seen = 2",
            ),
            ("WITH c AS r, r AS c DELETE c", "WITH r AS e DELETE e"),
            ("WITH c AS r, r AS c RETURN r, c", "RETURN c, r"),
            ("WITH 1 AS r, r AS c RETURN r, c", "RETURN 1 AS one, r"),
            ("WITH c AS r, [r] AS c RETURN r, c", "RETURN c, [r] AS rs"),
        ] {
            let run = |clauses: &str| {
                let db = people();
                let rows = outcome(&db, language, &format!("{HOSTS} {clauses}"));
                assert!(rows.is_ok(), "{language}: {clauses}: {rows:?}");
                (rows, graph(&db))
            };
            assert_eq!(run(renamed), run(fresh), "{language}: {renamed}");
        }
    }
}

/// What a subquery binds ends with it, and the row's own variables keep what
/// they hold: one the subquery does not import, or reads after an aggregation
/// that leaves it out.
#[test]
fn a_variable_keeps_its_kind_past_a_subquery() {
    let seen_edge = "MATCH ()-[r]->() WHERE r.seen = 1 RETURN type(r) AS t";
    let seen_node = "MATCH (n) WHERE n.seen = 1 RETURN n.name AS t";
    let knows = "MATCH (:Person {name: 'Alix'})-[x:KNOWS]->()";
    for (language, statement, read, found) in [
        // The subquery's own names do not change the row's `x`.
        (
            "gql cypher",
            "MATCH (x:City) CALL { MATCH (p)-[r:KNOWS]->(q) RETURN count(*) AS n } SET x.seen = n"
                .to_string(),
            seen_node,
            "Amsterdam",
        ),
        (
            "gql cypher",
            format!("{knows} CALL {{ MATCH (c:City) RETURN count(*) AS n }} SET x.seen = n"),
            seen_edge,
            "KNOWS",
        ),
        (
            "gql cypher",
            format!("{knows} WHERE EXISTS {{ MATCH (c:City)-[r:HOSTS]->() }} SET x.seen = 1"),
            seen_edge,
            "KNOWS",
        ),
        // Read after an aggregation inside the subquery.
        (
            "gql cypher",
            format!(
                "{knows} CALL (x) {{ MATCH (c:City) WITH count(c) AS n SET x.seen = n RETURN n AS m }} \
                 RETURN m"
            ),
            seen_edge,
            "KNOWS",
        ),
        // Not imported: the subquery's `x` is a node of its own.
        (
            "cypher",
            format!(
                "{knows} CALL {{ MATCH (x:City) SET x.seen = 1 RETURN count(*) AS n }} RETURN n"
            ),
            seen_node,
            "Amsterdam",
        ),
    ] {
        for language in language.split(' ') {
            let db = people();
            let rows = outcome(&db, language, &statement);
            assert!(rows.is_ok(), "{language}: {statement}: {rows:?}");
            assert_eq!(
                outcome(&db, "cypher", read),
                Ok(vec![vec![format!("String({found:?})")]]),
                "{language}: {statement}"
            );
        }
    }
}

/// A subquery that imports nothing of its row gives what it bound itself,
/// also under a name of the row's: alone, in a list, in a map and as the
/// result of an aggregate.
#[test]
fn a_subquery_gives_its_own_variable_of_a_name_its_row_has() {
    let city = people().execute("MATCH (x:City) RETURN x AS n").unwrap();
    for bound in [
        "MATCH (p:Person)-[{old}:KNOWS]->(q)",
        "MATCH {old} = (p:Person)-[:KNOWS]->()",
    ] {
        for value in ["x", "[x]", "{k: x}", "max(x)"] {
            // GQL's `CALL { }` sees the variables of its row, Cypher's none.
            for (language, call) in [
                ("gql", "CALL ()"),
                ("cypher", "CALL ()"),
                ("cypher", "CALL"),
            ] {
                let statement =
                    format!("{bound} {call} {{ MATCH (x:City) RETURN {value} AS n }} RETURN n");
                let rows = assert_as_with_a_fresh_name(language, &statement);
                if value == "x" {
                    let alone = format!("{:?}", city.rows()[0][0]);
                    assert_eq!(rows, Ok(vec![vec![alone]]), "{language}: {statement}");
                }
            }
        }
    }
}

/// A subquery gives a variable it imports as the row has it, also after a
/// `WITH` that leaves it out.
#[test]
fn a_subquery_gives_the_variable_it_imports_after_a_with_without_it() {
    let db = people();
    for bound in [
        "MATCH (:Person {name: 'Alix'})-[x:KNOWS]->()",
        "MATCH x = (:Person {name: 'Alix'})-[:KNOWS]->()",
        "MATCH (x:City)",
    ] {
        for language in ["gql", "cypher"] {
            let statement = format!(
                "{bound} CALL (x) {{ MATCH (c:City) WITH count(c) AS n RETURN x AS m }} RETURN m"
            );
            assert_eq!(
                outcome(&db, language, &statement).map(|rows| rows.len()),
                Ok(1),
                "{language}: {statement}"
            );
            assert_eq!(
                outcome(&db, language, &statement),
                outcome(&db, language, &format!("{bound} RETURN x AS m")),
                "{language}: {statement}"
            );
        }
    }
}

/// A `SET` after a `MATCH` or a `MERGE` writes the node or edge its variable
/// names, never the edge or node with the same id.
#[test]
fn a_set_goes_to_the_kind_its_variable_holds() {
    let edge = [vec![], vec!["String(\"LIVES_IN\")".to_string()]];
    let node = [vec!["String(\"Gus\")".to_string()], vec![]];
    for (statement, written) in [
        ("MATCH (a)-[r:LIVES_IN]->(b) SET r.seen = 1", &edge),
        (
            "MATCH (a {name: 'Gus'}), (b {name: 'Amsterdam'}) \
             MERGE (a)-[r:LIVES_IN]->(b) SET r.seen = 1",
            &edge,
        ),
        ("MATCH (n {name: 'Gus'}) SET n.seen = 1", &node),
    ] {
        for language in ["gql", "cypher"] {
            let db = people();
            outcome(&db, language, statement).unwrap();
            let seen = [
                "MATCH (n) WHERE n.seen = 1 RETURN n.name",
                "MATCH ()-[r]->() WHERE r.seen = 1 RETURN type(r)",
            ]
            .map(|query| outcome(&db, "cypher", query).unwrap().concat());
            assert_eq!(&seen, written, "{language}: {statement}");
        }
    }
}

/// A name may be a node in one body and an edge in another, or in the row
/// around a body once its scope has ended: each is a variable of its own.
#[test]
fn a_name_may_be_of_another_kind_in_another_scope() {
    for (languages, statement) in [
        (
            "gql cypher",
            "MATCH (s) WHERE NOT EXISTS { MATCH ({old})-[:KNOWS]->(s) } \
             AND NOT EXISTS { MATCH (s)-[x:HOSTS]->() } DETACH DELETE s",
        ),
        (
            "gql cypher",
            "MATCH (s) WHERE EXISTS { MATCH (s)-[{old}:KNOWS]->() } \
             MATCH (x:City) DETACH DELETE x",
        ),
        (
            "gql cypher",
            "MATCH ()-[{old}:HOSTS]->(s) WITH s MATCH (s) \
             WHERE EXISTS { MATCH (s)-[:KNOWS]->(x) } DETACH DELETE s",
        ),
        (
            "gql cypher",
            "MATCH (s) RETURN s.name AS n, COUNT { MATCH (s)-[{old}]->() } AS o, \
             COUNT { MATCH (x)-[]->(s) } AS i",
        ),
        (
            "gql cypher",
            "MATCH (s) WHERE EXISTS { MATCH (s)-[]->(a) \
             WHERE EXISTS { MATCH (a)-[{old}:LIVES_IN]->() } AND EXISTS { MATCH (a)-[]->(x) } } \
             DETACH DELETE s",
        ),
        (
            "cypher",
            "MATCH (s) RETURN s.name AS n, size([(s)-[{old}]->() | 1]) AS o, \
             size([(x)-->(s) | 1]) AS i",
        ),
    ] {
        for language in languages.split(' ') {
            let rows = assert_as_with_a_fresh_name(language, statement);
            assert!(rows.is_ok(), "{language}: {statement}: {rows:?}");
        }
    }
}

/// A path search and a repeated part give a name one kind too, also with what another pattern
/// of the statement gives it.
#[test]
fn a_search_and_a_repeated_part_give_a_name_one_kind() {
    for (statement, wanted) in [
        (
            "MATCH ANY SHORTEST (a)-[:KNOWS]->(k)-[:KNOWS]->(b), ()-[k:KNOWS]->() RETURN id(k)",
            Err(["is a node", "is an edge"]),
        ),
        (
            "MATCH ()-[k:KNOWS]->() MATCH ANY SHORTEST (a)-[:KNOWS]->(k)-[:KNOWS]->(b) RETURN id(k)",
            Err(["is an edge, so it cannot also be a node"; 2]),
        ),
        (
            "MATCH (k:Person) MATCH ANY SHORTEST (a)-[k:KNOWS]->(b) RETURN id(k)",
            Err(["is a node, so it cannot also be an edge"; 2]),
        ),
        (
            "MATCH p = (a) ((x)-[:KNOWS]->(p)){1,2} (b) RETURN p",
            Err(["is a path, so it cannot also be a node"; 2]),
        ),
        (
            "MATCH p = (a) ((x)-[p:KNOWS]->(y)){1,2} (b) RETURN p",
            Err(["is a path, so it cannot also be an edge"; 2]),
        ),
        (
            "MATCH (a)-[k:KNOWS]->(b) MATCH ANY SHORTEST (a)-[k:KNOWS]->(b) RETURN DISTINCT 1",
            Ok(()),
        ),
        (
            "MATCH (k:Person)-[:KNOWS]->() MATCH ANY SHORTEST (a)-[f:KNOWS WHERE id(f) = id(k)]->(b) \
             RETURN count(*)",
            Ok(()),
        ),
    ] {
        let found = people()
            .execute(statement)
            .map_err(|error| error.to_string());
        match (&found, wanted) {
            (Ok(result), Ok(())) => assert_eq!(result.rows().len(), 1, "{statement}"),
            (Err(error), Err(messages)) => assert!(
                messages.iter().any(|message| error.contains(message)),
                "{statement}: {error}"
            ),
            (found, _) => panic!(
                "{statement}: {:?}",
                found.as_ref().map(|result| result.rows())
            ),
        }
    }
}

/// A path search whose relationship is bound before finds the path of that relationship. A null and
/// an empty list have none, and a list, a value or a node is no relationship of it.
#[test]
fn a_path_search_takes_one_bound_edge() {
    let alix = "MATCH (a:Person {name: 'Alix'})";
    let search = |edge: &str| format!("MATCH p = shortestPath((a)-[{edge}]->(b)) RETURN length(p)");
    for (rows, edge, wanted) in [
        ("MATCH (a)-[r]->(b)", "r", vec!["Int64(1)"]),
        ("MATCH (a)-[r]->(b)", "r*", vec!["Int64(1)"]),
        ("WITH a, null AS r", "r", vec![]),
        ("WITH a, null AS r", "r*", vec![]),
        ("WITH a, [] AS r", "r*", vec![]),
        ("WITH a, [x IN [a] WHERE x.name = 'Gus'] AS r", "r*", vec![]),
    ] {
        let query = format!("{alix} {rows} {}", search(edge));
        let wanted: Vec<_> = wanted
            .into_iter()
            .map(|length| vec![length.to_string()])
            .collect();
        assert_eq!(outcome(&people(), "cypher", &query), Ok(wanted), "{query}");
    }
    for (rows, edge, message) in [
        ("MATCH (a)-[r*2]->(b)", "r*", "matches a list of edges"),
        ("WITH a, 5 AS r", "r*", "so it cannot be an edge"),
        ("WITH a, 5 AS r", "r", "so it cannot be an edge"),
        ("UNWIND [a] AS r", "r", "an edge"),
    ] {
        let query = format!("{alix} {rows} {}", search(edge));
        let error = people().execute_cypher(&query).unwrap_err().to_string();
        assert!(error.contains(message), "{query}: {error}");
    }
}

/// The relationships a path search binds with `*` are a list, which a later pattern may match.
#[test]
fn the_edges_a_path_search_binds_are_a_list() {
    let query = "MATCH p = shortestPath((a:Person {name: 'Alix'})-[r*1..2]->(b:City)) \
                 OPTIONAL MATCH q = (a)-[r*]->(b) RETURN length(q)";
    let found = outcome(&people(), "cypher", query);
    assert_eq!(found, Ok(vec![vec!["Int64(2)".to_string()]]));
}

/// A pattern comprehension in a sort key keeps its names to itself: the next key may give one to
/// another kind, so the error is the one of any comprehension there.
#[test]
fn a_comprehension_in_a_sort_key_keeps_its_names() {
    for name in ["b", "z"] {
        let query = format!(
            "MATCH (p:Person) RETURN p.name AS c \
             ORDER BY size([(p)-->({name}) | 1]), COUNT {{ MATCH ()-[b]->() }}, c"
        );
        let error = people().execute_cypher(&query).unwrap_err().to_string();
        assert!(error.contains("not supported here yet"), "{query}: {error}");
    }
}

/// The patterns of a sort key may give the name of a returned value to a variable of their own:
/// each subquery to another kind, but one subquery to one kind.
#[test]
fn a_sort_key_gives_the_name_of_a_returned_value_one_kind() {
    let sorted = |keys: &str| format!("MATCH (a:Person) RETURN 1 AS b ORDER BY {keys}");
    for keys in [
        "COUNT { MATCH (a)-->(b) }, COUNT { MATCH (a)-[b]->() }",
        "COUNT { MATCH b = (a)-->() }, COUNT { MATCH (a)-->(b) }",
        "COUNT { MATCH (a)-->(b) WHERE EXISTS { MATCH (b)-->() } }",
    ] {
        for language in ["gql", "cypher"] {
            let found = outcome(&people(), language, &sorted(keys));
            let wanted = vec![vec!["Int64(1)".to_string()]; 2];
            assert_eq!(found, Ok(wanted), "{language}: {keys}");
        }
    }
    for (keys, message) in [
        ("COUNT { MATCH (a)-[b]->(b) }", "so it cannot also be"),
        (
            "COUNT { MATCH b = (a)-->() WHERE EXISTS { MATCH (b)-->() } }",
            "is a path, so it cannot also be a node",
        ),
    ] {
        for language in ["gql", "cypher"] {
            let query = sorted(keys);
            let error = people().execute_language(&query, language, None);
            let error = error
                .map(|result| result.rows().len())
                .unwrap_err()
                .to_string();
            assert!(error.contains(message), "{language}: {keys}: {error}");
        }
    }
}

/// A path may not take the name of a repeated part's list, whichever stands first: compared with
/// the list the path is never the same, so the MATCH had no rows and a `NOT EXISTS` held for all.
#[test]
fn a_path_may_not_have_the_name_of_a_list() {
    let part = "MATCH (c) ((x)-[:KNOWS]->(p)){1,2} (d)";
    let path = "p = (a)-[:KNOWS]->(b)";
    for query in [
        format!("{part} MATCH {path} RETURN p"),
        format!("{part}, {path} RETURN p"),
        format!("MATCH {path}, (c) ((x)-[:KNOWS]->(p)){{1,2}} (d) RETURN p"),
        format!("{} MATCH {path} RETURN p", part.replace("{1,2}", "{1}")),
        format!("{part} WITH p AS q MATCH q = (a)-[:KNOWS]->(b) RETURN q"),
        format!("{part} RETURN p NEXT MATCH {path} RETURN p"),
        format!("{part} MATCH ANY SHORTEST {path} RETURN p"),
        format!("{part} OPTIONAL MATCH {path} RETURN p"),
        format!("{part} CALL (p) {{ MATCH {path} RETURN 1 AS one }} RETURN one"),
        format!("MATCH (v) WHERE NOT EXISTS {{ {part} MATCH p = (v)-->(b) }} DETACH DELETE v"),
        format!("MATCH (v) WHERE NOT EXISTS {{ {part}, p = (v)-->(b) }} DETACH DELETE v"),
    ] {
        let db = people();
        let before = graph(&db);
        assert_eq!(
            outcome(&db, "gql", &query),
            Err("42000".to_string()),
            "{query}"
        );
        assert_eq!(graph(&db), before, "{query}");
    }
    for (rest, wanted) in [
        ("RETURN size(p)", "Int64(1)"),
        ("RETURN p[0].name", "String(\"Gus\")"),
        (
            "FOR n IN p MATCH (n)-[:LIVES_IN]->(e) RETURN e.name",
            "String(\"Amsterdam\")",
        ),
        (
            "WITH p AS q MATCH r = (a)-[:KNOWS]->(b) RETURN size(q)",
            "Int64(1)",
        ),
        ("WITH d MATCH p = (d)-->(b) RETURN length(p)", "Int64(1)"),
        (
            "WHERE EXISTS { MATCH p = (d)-->(b) } RETURN count(*)",
            "Int64(1)",
        ),
        (
            "CALL (d) { MATCH p = (d)-->(b) RETURN length(p) AS l } RETURN l",
            "Int64(1)",
        ),
    ] {
        let found = outcome(&people(), "gql", &format!("{part} {rest}"));
        assert_eq!(found, Ok(vec![vec![wanted.to_string()]]), "{rest}");
    }
}
