//! `inf`, `infinity` and `nan`, in any case, are floating-point numbers where
//! no variable has the name, and the variable where one does (reported by
//! weeksie in #879: `MATCH (inf:Person) RETURN inf` gave the number).
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main names_that_read_as_numbers::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:P {name: 'Alix', age: 30})-[:R]->(:P {name: 'Gus', age: 40})")
        .unwrap();
    db
}

/// `query` with each of the words for `NAME` gives what it gives with a name
/// that is no such word.
fn reads_the_variable(languages: &[&str], query: &str) {
    let db = people();
    for language in languages {
        let rows = |name: &str| {
            let query = query.replace("NAME", name);
            db.execute_language(&query, language, None)
                .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
                .rows()
                .to_vec()
        };
        let expected = rows("other");
        assert_ne!(expected, Vec::<Vec<Value>>::new(), "{language} `{query}`");
        for name in ["inf", "Infinity", "NaN", "nan"] {
            assert_eq!(rows(name), expected, "{language} `{query}` with {name}");
        }
    }
}

/// Every clause and expression that binds a variable.
#[test]
fn a_bound_name_is_the_variable() {
    for query in [
        "MATCH (NAME:P) RETURN NAME ORDER BY NAME.age",
        "MATCH (NAME:P) WHERE NAME.age > 30 RETURN NAME.name",
        "MATCH (a)-[NAME:R]->(b) RETURN type(NAME), NAME",
        "MATCH NAME = (:P)-[:R]->(:P) RETURN length(NAME)",
        "MATCH (a)-[NAME:R*1..2]->(b) RETURN size(NAME)",
        "MATCH (p:P) RETURN p.age AS NAME ORDER BY NAME DESC",
        "MATCH (p:P) WITH p, p.age AS NAME WHERE NAME > 30 RETURN p.name, NAME",
        "MATCH (NAME:P) WITH NAME ORDER BY NAME.age LIMIT 1 RETURN NAME.name",
        "MATCH (p:P) OPTIONAL MATCH (p)-[:R]->(NAME) RETURN p.name, NAME ORDER BY p.name",
        "UNWIND [3, 4] AS NAME RETURN NAME, NAME + 1",
        "RETURN [NAME IN [1, 2, 3] WHERE NAME > 1 | NAME * 2]",
        "RETURN any(NAME IN [1, 2] WHERE NAME = 2), all(NAME IN [1, 2] WHERE NAME = 2)",
        "RETURN reduce(NAME = 0, x IN [1, 2] | NAME + x), reduce(s = 0, NAME IN [1, 2] | s + NAME)",
        "MATCH (p:P) WHERE EXISTS { MATCH (p)-[:R]->(NAME) WHERE NAME.age = 40 } RETURN p.name",
        "MATCH (NAME:P) WHERE NOT EXISTS { MATCH (NAME)-[:R]->() } RETURN NAME.name",
        "MATCH (NAME:P) CALL (NAME) { MATCH (NAME)-[:R]->(b) RETURN b.age AS age } RETURN NAME.name, age",
        "CALL { MATCH (p:P) RETURN max(p.age) AS NAME } RETURN NAME",
        "CALL db.labels() YIELD label AS NAME RETURN NAME",
        "MATCH (NAME:P) RETURN COUNT { MATCH (b:P) WHERE b.age > NAME.age } AS n ORDER BY n",
        "MATCH (a:P) WITH a.age AS NAME WHERE NOT EXISTS { MATCH (b:P) WHERE b.age > NAME } RETURN NAME",
        "MATCH (p:P) RETURN p.age AS NAME UNION ALL MATCH (NAME:P) RETURN NAME.age AS NAME",
    ] {
        let languages: &[&str] = if query.contains("*1..2") {
            &["cypher"]
        } else {
            &["gql", "cypher"]
        };
        reads_the_variable(languages, query);
    }
    for query in [
        "FOR NAME IN [3, 4] RETURN NAME",
        "FOR x IN [3, 4] WITH ORDINALITY NAME RETURN x, NAME",
        "LET NAME = 3, y = NAME + 1 RETURN NAME, y",
        "RETURN LET NAME = 3 IN NAME + 1 END AS x",
        "MATCH (a:P)-[NAME:R]->{1,2}(b) RETURN size(NAME)",
        "MATCH (a:P WHERE a.age < 40)-[NAME:R WHERE NAME.w IS NULL]->(b WHERE a.age < b.age) RETURN NAME",
        "MATCH (p:P) RETURN VALUE { MATCH (p)-[:R]->(NAME) RETURN max(NAME.age) } AS age ORDER BY age",
        "MATCH (p:P) RETURN p.name AS NAME NEXT RETURN NAME ORDER BY NAME",
    ] {
        reads_the_variable(&["gql"], query);
    }
    reads_the_variable(
        &["cypher"],
        "MATCH (a:P) WITH a ORDER BY a.age RETURN [(a)-[:R]->(NAME) WHERE NAME.age > 30 | NAME.name]",
    );
}

/// The row of a loaded file has the name.
#[test]
fn a_loaded_row_may_have_the_name() {
    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("ages.csv");
    std::fs::write(&file, "age\n30\n40\n").unwrap();
    let file = file.display().to_string().replace('\\', "/");
    let csv = format!("LOAD CSV WITH HEADERS FROM '{file}' AS NAME RETURN NAME.age, NAME");
    reads_the_variable(&["gql", "cypher"], &csv);
    let data = format!("LOAD DATA FROM '{file}' FORMAT CSV WITH HEADERS AS NAME RETURN NAME.age");
    reads_the_variable(&["gql"], &data);
}

/// A write that reads the name changes what it says.
#[test]
fn a_write_reads_the_variable() {
    for language in ["gql", "cypher"] {
        for name in ["inf", "Infinity", "NaN"] {
            let left = |write: &str| {
                let db = people();
                let write = write.replace("NAME", name);
                db.execute_language(&write, language, None)
                    .unwrap_or_else(|error| panic!("{language} `{write}`: {error}"));
                db.execute("MATCH (p:P) RETURN p.name, p.seen ORDER BY p.name")
                    .unwrap()
                    .rows()
                    .to_vec()
            };
            let row = |person: &str, seen: Value| vec![Value::from(person), seen];
            assert_eq!(
                left("MATCH (NAME:P) WHERE NAME.age > 30 DETACH DELETE NAME"),
                [row("Alix", Value::Null)]
            );
            assert_eq!(
                left("MATCH (p:P) WITH p, p.age AS NAME WHERE NAME < 35 DETACH DELETE p"),
                [row("Gus", Value::Null)]
            );
            assert_eq!(
                left("MATCH (p:P) WITH p, p.age AS NAME SET p.seen = NAME"),
                [row("Alix", Value::Int64(30)), row("Gus", Value::Int64(40))]
            );
            if language == "cypher" {
                assert_eq!(
                    left("MATCH (p:P) FOREACH (NAME IN [p.age] | SET p.seen = NAME)"),
                    [row("Alix", Value::Int64(30)), row("Gus", Value::Int64(40))]
                );
            }
        }
    }
}

/// Without a variable of that very name in scope, the word is the number.
#[test]
fn an_unbound_name_is_the_number() {
    let db = people();
    let infinite = Value::Float64(f64::INFINITY);
    for language in ["gql", "cypher"] {
        let rows = |query: &str| {
            db.execute_language(query, language, None)
                .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
                .rows()
                .to_vec()
        };
        let count =
            |query: &str| assert_eq!(rows(query), [[Value::Int64(2)]], "{language} `{query}`");
        count("MATCH (p:P) WHERE p.age < inf RETURN count(p)");
        count("MATCH (p:P) WHERE p.age > -Infinity RETURN count(p)");
        // Names are read with their case
        count("MATCH (inf:P) WHERE inf.age < Infinity AND inf.age < INF RETURN count(inf)");
        // An alias is no name for the items beside it, nor for its own
        assert_eq!(
            rows("RETURN inf AS inf, inf AS x"),
            [[infinite.clone(), infinite.clone()]],
            "{language}"
        );
        // The variable of a list or of a subquery ends with it
        assert_eq!(
            rows("RETURN size([inf IN [1, 2] | inf]), inf"),
            [[Value::Int64(2), infinite.clone()]],
            "{language}"
        );
        assert_eq!(
            rows(
                "MATCH (p:P) WHERE EXISTS { MATCH (p)-[:R]->(inf) } AND p.age < inf RETURN p.name"
            ),
            [[Value::from("Alix")]],
            "{language}"
        );
        // So does one of the other side of a UNION
        assert_eq!(
            rows(
                "MATCH (inf:P) RETURN count(inf) AS n UNION ALL MATCH (p:P) WHERE p.age < inf RETURN count(p) AS n"
            ),
            [[Value::Int64(2)], [Value::Int64(2)]],
            "{language}"
        );
        // The parameter, the property and the label of that name bind none
        assert_eq!(
            rows("MATCH (p:P) WHERE p.inf IS NULL AND NOT p:inf AND p.age < inf RETURN count(p)"),
            [[Value::Int64(2)]],
            "{language}"
        );
        let parameters = [("inf".to_string(), Value::Int64(1))].into();
        assert_eq!(
            db.execute_language("RETURN $inf, inf", language, Some(parameters))
                .unwrap()
                .rows(),
            [[Value::Int64(1), infinite.clone()]],
            "{language}"
        );
    }
    assert_eq!(
        db.execute("RETURN LET inf = 3 IN inf END, inf")
            .unwrap()
            .rows(),
        [[Value::Int64(3), infinite]]
    );
}
