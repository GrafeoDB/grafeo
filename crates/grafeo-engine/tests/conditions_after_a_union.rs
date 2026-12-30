//! A condition with a subquery after a union of path patterns (`|`, `|+|`). A
//! name that only one side binds is null in the rows of the others, and the
//! rows of one side say nothing about the kind of the next: with the side
//! without the name first, its nodes were read as numbers, so an EXISTS found
//! nothing and a DELETE after a NOT EXISTS removed the wrong nodes. The oracle
//! is the union with its sides the other way round.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main conditions_after_a_union::
//! ```

#![cfg(feature = "gql")]

use grafeo_engine::GrafeoDB;

const LEFT: &str = "(d)-[e:R]->(b)";
const RIGHT: &str = "(d)-[f:S]->(a)";

/// D 1 has an R edge to a Q, D 2 an S edge to a P with a T edge to a Z, D 3
/// an S edge to a Q. `more` further D have an R edge.
fn database(more: usize) -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for query in [
        "INSERT (:D {k: 1})-[:R]->(:Q {k: 11}), (:D {k: 2})-[:S]->(:P {k: 12})-[:T]->(:Z {k: 99}), \
         (:D {k: 3})-[:S]->(:Q {k: 13})"
            .to_string(),
        format!("UNWIND range(1, {more}) AS i INSERT (:D {{k: 1000 + i}})-[:R]->(:Q)"),
    ] {
        db.execute(&query).unwrap();
    }
    db
}

/// The first column of `query`, integers, sorted.
fn column(db: &GrafeoDB, query: &str) -> Vec<i64> {
    let result = db
        .execute(query)
        .unwrap_or_else(|error| panic!("`{query}`: {error}"));
    let mut values: Vec<i64> = result
        .rows()
        .iter()
        .map(|row| row[0].as_int64().unwrap())
        .collect();
    values.sort_unstable();
    values
}

/// The unions of the two patterns: both kinds, both orders.
fn unions() -> impl Iterator<Item = String> {
    ["|", "|+|"].into_iter().flat_map(|union| {
        [(LEFT, RIGHT), (RIGHT, LEFT)].map(|(first, then)| format!("MATCH {first} {union} {then}"))
    })
}

/// A body, and the `k` of the D whose row it finds something for. The rows of
/// the side without `a` and `f` have null there, which finds nothing.
const BODIES: [(&str, &[i64]); 13] = [
    ("(a:P)", &[2]),
    ("(a)", &[2, 3]),
    ("(a)-[:T]->(z)", &[2]),
    ("(a)-[:T]->(z) WHERE z.k > d.k", &[2]),
    ("(a:Q) WHERE a.k > d.k", &[3]),
    ("(d)-[:S]->(a)", &[2, 3]),
    ("()-[f]->(:P)", &[2]),
    ("(d)-[f]->(a:Q)", &[3]),
    ("(b)<-[:R]-(d)", &[1]),
    // One of the two is null in every row
    ("(a), (b)", &[]),
    // An expand from `d` carries the `a` of every side along
    ("(d)-[]->(z), (a:P)", &[2]),
    ("(d)-[]->{1,2}(z), (a:P)", &[2]),
    ("(d)-[]->(z), (a) WHERE a.k = z.k", &[2, 3]),
];

#[test]
fn a_condition_reads_the_nodes_and_edges_of_every_side() {
    let db = database(0);
    for union in unions() {
        for (body, found) in BODIES {
            let others: Vec<i64> = (1..=3).filter(|k| !found.contains(k)).collect();
            for (test, expected) in [
                (format!("EXISTS {{ MATCH {body} }}"), found),
                (format!("NOT EXISTS {{ MATCH {body} }}"), &others[..]),
                (format!("COUNT {{ MATCH {body} }} > 0"), found),
                (format!("d.k = 7 OR EXISTS {{ MATCH {body} }}"), found),
                (
                    format!("d.k = 7 OR NOT EXISTS {{ MATCH {body} }}"),
                    &others[..],
                ),
            ] {
                let query = format!("{union} WHERE {test} RETURN d.k");
                assert_eq!(column(&db, &query), expected, "`{query}`");
            }
        }
    }
}

/// The side without the name fills more than one chunk before the other
/// begins, and the other way round.
#[test]
fn a_side_of_more_than_a_chunk() {
    let db = database(5_000);
    for union in unions() {
        for (test, expected) in [
            ("EXISTS { MATCH (a:P) }", vec![2]),
            ("d.k = 7 OR EXISTS { MATCH (d)-[:S]->(a) }", vec![2, 3]),
        ] {
            let query = format!("{union} WHERE {test} RETURN d.k");
            assert_eq!(column(&db, &query), expected, "`{query}`");
        }
        let query = format!("{union} WHERE NOT EXISTS {{ MATCH (a:P) }} RETURN count(*)");
        assert_eq!(column(&db, &query), [5_002], "`{query}`");
        // A pattern that starts at `d` carries the `a` of every side along
        let query = format!("{union} MATCH (d)-[]->(z) RETURN count(a)");
        assert_eq!(column(&db, &query), [2], "`{query}`");
        // An OPTIONAL MATCH reads them through another join
        let query = format!("{union} OPTIONAL MATCH (a)-[:T]->(z) RETURN count(z)");
        assert_eq!(column(&db, &query), [1], "`{query}`");
    }
}

#[test]
fn a_write_after_such_a_condition_changes_the_right_nodes() {
    for union in unions() {
        for (write, query, expected) in [
            (
                "WHERE NOT EXISTS { MATCH (a:P) } DETACH DELETE d",
                "MATCH (d:D) RETURN d.k",
                vec![2],
            ),
            (
                "WHERE EXISTS { MATCH (a:P) } DETACH DELETE d",
                "MATCH (d:D) RETURN d.k",
                vec![1, 3],
            ),
            (
                "WHERE EXISTS { MATCH (d)-[:S]->(a) WHERE a.k < 13 } SET d.hit = 1",
                "MATCH (d:D {hit: 1}) RETURN d.k",
                vec![2],
            ),
            (
                "WHERE NOT EXISTS { MATCH ()-[f]->(:P) } SET d.hit = 1",
                "MATCH (d:D {hit: 1}) RETURN d.k",
                vec![1, 3],
            ),
        ] {
            let db = database(0);
            db.execute(&format!("{union} {write}")).unwrap();
            assert_eq!(column(&db, query), expected, "`{union} {write}`");
        }
    }
}
