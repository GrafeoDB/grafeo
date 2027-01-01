//! `PROFILE` names the operators it ran (#435, the operator-name baseline).
//!
//! One statement per physical operator of the LPG engine, each of which `PROFILE` must show by
//! its name. While the engine moves to one push pipeline (#435), an operator's push version
//! reports the name its pull version reported (decided item 2), so plan-shape tests that read
//! `PROFILE` (`plan_shapes.rs`'s `NOT_PLAIN` among them) keep matching.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main engine_operator_names::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::testing::with_execution_chunk_size;
use grafeo_engine::GrafeoDB;
use grafeo_engine::query::profile::OperatorProfile;

#[derive(Clone, Copy, Debug)]
enum Language {
    Gql,
    Cypher,
}

#[cfg(feature = "testing-physical-shape")]
impl Language {
    fn name(self) -> &'static str {
        match self {
            Gql => "gql",
            Cypher => "cypher",
        }
    }
}

use Language::{Cypher, Gql};

/// Each operator, a statement whose plan runs it, and the statement's language. Not listed, as
/// `PROFILE` shows no plan that runs them today: `CreateNode` and `CreateEdge` (`INSERT` runs
/// `Create`), `MergeRelationship` (an openCypher `MERGE` of a relationship plans as `Apply` over
/// `Otherwise`), `LeapfrogJoin` (no plan of this engine has one). Nor `MapCollect`, which only
/// Gremlin's `groupCount` plans.
const OPERATORS: &[(&str, Language, &str)] = &[
    ("Scan", Gql, "MATCH (p:Person) RETURN p.name"),
    (
        "Filter",
        Gql,
        "MATCH (p:Person) WHERE p.age + 1 > 31 RETURN p.name",
    ),
    ("Project", Gql, "MATCH (p:Person) RETURN p.name, p.age * 2"),
    (
        "Expand",
        Gql,
        "MATCH (a:Person)-[:KNOWS]->(b) RETURN a.name, b.name",
    ),
    (
        "IntersectExpand",
        Gql,
        "MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(c), (a)-[:KNOWS]->(c) RETURN a.name, b.name, c.name",
    ),
    (
        "EdgeCount",
        Gql,
        "MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(c) RETURN count(*)",
    ),
    ("LabelCount", Gql, "MATCH (p:Person) RETURN count(p)"),
    (
        "VariableLengthExpand",
        Gql,
        "MATCH (a:Person {name: 'Alix'})-[:KNOWS]->{1,3}(b) RETURN b.name",
    ),
    (
        "ShortestPath",
        Cypher,
        "MATCH p = shortestPath((a:Person {name: 'Alix'})-[:KNOWS*]->(b:Person {name: 'Jules'})) RETURN length(p)",
    ),
    (
        "NodeList",
        Gql,
        "MATCH (p:Person {name: 'Alix'}) RETURN p.age",
    ),
    (
        "NodeSeek",
        Gql,
        "MATCH (a:Person)-[:KNOWS]->(b:Person) MATCH (c:Person) WHERE c.name = b.name RETURN c.age",
    ),
    (
        "RangeScan",
        Gql,
        "MATCH (p:Person) WHERE p.age > 40 RETURN p.name",
    ),
    (
        "KeyColumnScan",
        Gql,
        "MATCH (c:City) WHERE c.name = 'Lyon' RETURN c.name",
    ),
    (
        "HashAggregate",
        Gql,
        "MATCH (p:Person) RETURN p.city AS city, count(*) AS n",
    ),
    ("SimpleAggregate", Gql, "MATCH (p:Person) RETURN sum(p.age)"),
    (
        "Sort",
        Gql,
        "MATCH (p:Person) RETURN p.name AS name ORDER BY name",
    ),
    ("Limit", Gql, "MATCH (p:Person) RETURN p.name LIMIT 2"),
    ("Skip", Gql, "MATCH (p:Person) RETURN p.name SKIP 2"),
    (
        "Distinct",
        Gql,
        "MATCH (p:Person)-[:KNOWS]->(q) RETURN DISTINCT q.name",
    ),
    (
        "Union",
        Gql,
        "MATCH (p:Person) RETURN p.name AS name UNION ALL MATCH (c:City) RETURN c.name AS name",
    ),
    (
        "Except",
        Gql,
        "MATCH (p:Person) RETURN p.name AS name EXCEPT MATCH (p:Person) WHERE p.age > 40 RETURN p.name AS name",
    ),
    (
        "Intersect",
        Gql,
        "MATCH (p:Person) RETURN p.name AS name INTERSECT MATCH (p:Person) WHERE p.age > 40 RETURN p.name AS name",
    ),
    (
        "Otherwise",
        Gql,
        "MATCH (p:Person {name: 'Nobody'}) RETURN p.name AS name OTHERWISE MATCH (c:City) RETURN c.name AS name",
    ),
    (
        "HashJoin",
        Gql,
        "MATCH (a:Person), (c:City) WHERE a.city = c.name RETURN a.name, c.name",
    ),
    (
        "NestedLoopJoin",
        Gql,
        "MATCH (a:Person), (b:Person) WHERE a.age < b.age RETURN count(*)",
    ),
    (
        "Apply",
        Gql,
        "MATCH (p:Person) CALL (p) { MATCH (p)-[:KNOWS]->(q) RETURN count(q) AS k } RETURN p.name, k",
    ),
    ("Unwind", Gql, "UNWIND [1, 2, 3] AS i RETURN i"),
    ("SingleRow", Gql, "RETURN 1 AS one"),
    ("Create", Gql, "INSERT (:Tag {name: 'new'})"),
    (
        "Create",
        Gql,
        "MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Mia'}) INSERT (a)-[:KNOWS]->(b)",
    ),
    ("Delete", Gql, "MATCH (c:City {name: 'Lyon'}) DELETE c"),
    (
        "Delete",
        Gql,
        "MATCH (:Person {name: 'Butch'})-[k:KNOWS]->() DELETE k",
    ),
    (
        "SetProperty",
        Gql,
        "MATCH (p:Person {name: 'Gus'}) SET p.age = 29",
    ),
    (
        "AddLabel",
        Gql,
        "MATCH (p:Person {name: 'Gus'}) SET p:Friend",
    ),
    (
        "RemoveLabel",
        Gql,
        "MATCH (p:Person {name: 'Gus'}) REMOVE p:Friend",
    ),
    ("Merge", Cypher, "MERGE (c:City {name: 'Utrecht'})"),
    // Three matches of one pattern, and two paths of one pair.
    ("Merge", Cypher, "MERGE (c:City) RETURN c.name"),
    (
        "ShortestPath",
        Cypher,
        "MATCH p = allShortestPaths((a:Person {name: 'Gus'})-[:KNOWS*]-(b:Person {name: 'Jules'})) RETURN length(p)",
    ),
    ("UserProcedure", Gql, "CALL people() YIELD name RETURN name"),
    (
        "TopK",
        Gql,
        "MATCH (p:Person) RETURN p.name ORDER BY p.age LIMIT 2",
    ),
    (
        "RangeFold",
        Gql,
        "MATCH (p:Person) WHERE p.born > 1980 RETURN count(*), sum(p.born)",
    ),
    (
        "FactorizedAggregate",
        Gql,
        "CALL grafeo.procedures() MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(c) RETURN count(*)",
    ),
    (
        "HorizontalAggregate",
        Gql,
        "MATCH (a:Person {name: 'Alix'})-[e:KNOWS]->{1,3}(b) RETURN b.name, sum(e.since)",
    ),
    (
        "StaticResult",
        Gql,
        "CALL grafeo.procedures() YIELD name RETURN name",
    ),
    (
        "ProcedureCall",
        Gql,
        "CALL grafeo.pagerank() YIELD score RETURN score",
    ),
    (
        "Empty",
        Gql,
        "MATCH (p:Person) WHERE p.born = 1000 RETURN p.name",
    ),
    (
        "ParameterScan",
        Gql,
        "MATCH (p:Person) CALL (p) { RETURN p.age AS k } RETURN p.name, k",
    ),
    (
        "DelimScan",
        Gql,
        "MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]->(q) WHERE q.age > 30 } RETURN p.name",
    ),
    // Two subqueries in one filter
    (
        "Steps",
        Gql,
        "MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]->(q) WHERE q.age > 30 } AND NOT EXISTS { MATCH (p)<-[:KNOWS]-(q) WHERE q.age > 40 } RETURN p.name",
    ),
    #[cfg(feature = "vector-index")]
    (
        "VectorScan",
        Gql,
        "MATCH (d:Doc) WHERE cosine_similarity(d.emb, [1.0, 0.0]) > 0.5 RETURN d.name",
    ),
    #[cfg(feature = "text-index")]
    (
        "TextScan(BM25)",
        Gql,
        "MATCH (d:Doc) WHERE text_match(d.body, 'graph') RETURN d.name",
    ),
    // From here on each statement also runs an operator without a line of its own, whose chunks
    // the operator above it passes on. A projection that finishes its sort:
    ("Sort", Gql, "MATCH (p:Person) RETURN p ORDER BY p.age"),
    // The check that a value is a node, for a node with one edge: an `Apply` without a line may
    // give the rows of several together.
    (
        "Unwind",
        Gql,
        "MATCH (a:Person {name: 'Gus'}) UNWIND [a, null] AS x OPTIONAL MATCH (x)-[:KNOWS]->(b) RETURN a.name, b.name",
    ),
    // `Eager`, below a RETURN and below a MERGE:
    (
        "SetProperty",
        Gql,
        "MATCH (p:Person) SET p.age = p.age + 1 RETURN p.name, p.age",
    ),
    (
        "Merge",
        Cypher,
        "MATCH (p:Person) SET p.age = p.age + 1 WITH p WHERE p.age > 30 MERGE (c:City {name: p.city}) RETURN c.name",
    ),
    // `OneRowAtATime`, below two writes:
    (
        "SetProperty",
        Gql,
        "MATCH (p:Person) SET p.age = p.age + 1, p.born = p.age RETURN p.name",
    ),
];

fn graph() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for city in ["Amsterdam", "Prague", "Lyon"] {
        db.execute(&format!("INSERT (:City {{name: '{city}'}})"))
            .unwrap();
    }
    for (name, age, city) in [
        ("Alix", 34, "Amsterdam"),
        ("Gus", 28, "Prague"),
        ("Vincent", 45, "Lyon"),
        ("Jules", 31, "Amsterdam"),
        ("Mia", 26, "Prague"),
        ("Butch", 52, "Lyon"),
    ] {
        db.execute(&format!(
            "INSERT (:Person {{name: '{name}', age: {age}, born: {}, city: '{city}'}})",
            2027 - age
        ))
        .unwrap();
    }
    for (from, to) in [
        ("Alix", "Gus"),
        ("Alix", "Vincent"),
        ("Gus", "Vincent"),
        ("Vincent", "Jules"),
        ("Jules", "Alix"),
        ("Mia", "Alix"),
        ("Butch", "Mia"),
    ] {
        db.execute(&format!(
            "MATCH (a:Person {{name: '{from}'}}), (b:Person {{name: '{to}'}}) INSERT (a)-[:KNOWS {{since: 2020}}]->(b)"
        ))
        .unwrap();
    }
    db.execute("CREATE INDEX person_name FOR (p:Person) ON (p.name)")
        .unwrap();
    db.execute("CREATE INDEX person_age FOR (p:Person) ON (p.age)")
        .unwrap();
    db.execute(
        "CREATE PROCEDURE people() RETURNS (name STRING) AS { MATCH (p:Person) RETURN p.name AS name }",
    )
    .unwrap();
    for (name, emb) in [
        ("plan", "[1.0, 0.0]"),
        ("notes", "[0.9, 0.1]"),
        ("draft", "[0.8, 0.2]"),
        ("index", "[0.7, 0.3]"),
    ] {
        db.execute(&format!(
            "INSERT (:Doc {{name: '{name}', emb: vector({emb}), body: 'graph {name}'}})"
        ))
        .unwrap();
    }
    #[cfg(feature = "vector-index")]
    db.create_vector_index("Doc", "emb", Some(2), Some("cosine"), None, None, None)
        .unwrap();
    #[cfg(feature = "text-index")]
    db.create_text_index("Doc", "body").unwrap();
    db
}

fn profile(db: &GrafeoDB, language: Language, query: &str) -> Result<OperatorProfile, String> {
    let text = format!("PROFILE {query}");
    let session = db.session();
    let result = match language {
        Gql => session.execute(&text),
        Cypher => session.execute_cypher(&text),
    }
    .map_err(|error| error.to_string())?;
    Ok(result.profile.expect("PROFILE gives a profile").root)
}

/// The operators of a profile, each before the ones it reads from.
fn names(node: &OperatorProfile) -> Vec<&str> {
    std::iter::once(node.operator.as_str())
        .chain(node.children.iter().flat_map(names))
        .collect()
}

/// Each statement's `PROFILE` shows its operator by name, on a database of its own (some write).
#[test]
fn profile_names_every_operator() {
    let mut wrong = Vec::new();
    for (name, language, query) in OPERATORS {
        match profile(&graph(), *language, query) {
            Ok(plan) if names(&plan).contains(name) => {}
            Ok(plan) => wrong.push(format!(
                "{name} ({language:?}): {query}: {:?}",
                names(&plan)
            )),
            Err(error) => wrong.push(format!("{name} ({language:?}): {query}: {error}")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
}

/// Under a test's execution chunk size every operator keeps its chunks to it: `PROFILE` fails for
/// one that does not (`grafeo_core::execution::profile` names those known not to). An operator
/// that never reads the size would make every chunk-boundary test over it pass without testing
/// anything.
#[test]
fn every_operator_keeps_its_chunks_to_the_execution_chunk_size() {
    let mut wrong = Vec::new();
    for rows in [1, 2, 3] {
        for (name, language, query) in OPERATORS {
            let db = graph();
            if let Err(error) = with_execution_chunk_size(rows, || profile(&db, *language, query)) {
                wrong.push(format!("{name} in chunks of {rows}: {query}: {error}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The physical shape of a statement is the tree of operators its `PROFILE` ran, and taking it
/// runs nothing.
#[cfg(feature = "testing-physical-shape")]
#[test]
fn the_physical_shape_is_the_tree_profile_ran() {
    fn shape_tree(node: &grafeo_engine::query::physical_shape::ShapeNode) -> String {
        let below: Vec<String> = node.children().iter().map(shape_tree).collect();
        format!("{}({})", node.kind_name(), below.join(", "))
    }
    fn profile_tree(node: &grafeo_engine::query::profile::OperatorProfile) -> String {
        let below: Vec<String> = node.children.iter().map(profile_tree).collect();
        format!("{}({})", node.operator, below.join(", "))
    }
    let elements = |db: &GrafeoDB| (db.node_count().unwrap(), db.edge_count().unwrap());

    let mut wrong = Vec::new();
    for (name, language, query) in OPERATORS {
        let db = graph();
        let before = elements(&db);
        let session = db.session();
        let shape = match session.physical_shape(query, language.name(), None) {
            Ok(shape) => shape_tree(shape.root()),
            Err(error) => {
                wrong.push(format!("{name}: {query}: {error}"));
                continue;
            }
        };
        if elements(&db) != before {
            wrong.push(format!("{name}: {query}: taking the shape wrote"));
        }
        let ran = session
            .execute_language(&format!("PROFILE {query}"), language.name(), None)
            .unwrap();
        let ran = profile_tree(&ran.profile.as_ref().unwrap().root);
        if shape != ran {
            wrong.push(format!("{name}: {query}\n  shape {shape}\n  ran   {ran}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
