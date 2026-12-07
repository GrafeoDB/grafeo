//! A CONSTRUCT applies its solution modifiers before its template (SPARQL 1.1 section 15): the
//! triples of `ORDER BY ... LIMIT n` are those of the first n solutions in that order, whatever
//! order the store holds them in, and GROUP BY, HAVING and OFFSET apply as in a SELECT.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main sparql_construct_modifiers::
//! ```

#![cfg(all(feature = "sparql", feature = "triple-store"))]

use grafeo_engine::GrafeoDB;

/// Four subjects, inserted in another order than their names sort in; `a` has two objects.
fn shuffled() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute_sparql(
        r#"INSERT DATA {
            <http://x/c> <http://x/p> "c" .
            <http://x/a> <http://x/p> "a" .
            <http://x/d> <http://x/p> "d" .
            <http://x/b> <http://x/p> "b" .
            <http://x/a> <http://x/q> "a2" .
        }"#,
    )
    .unwrap();
    db
}

/// The subjects of the triples `query` constructs, in their order, as the letter after
/// `http://x/`.
fn subjects(db: &GrafeoDB, query: &str) -> Vec<String> {
    let result = db
        .execute_sparql(query)
        .unwrap_or_else(|error| panic!("{query}: {error}"));
    result
        .rows()
        .iter()
        .map(|row| {
            let subject = format!("{:?}", row[0]);
            let start = subject
                .find("http://x/")
                .unwrap_or_else(|| panic!("{subject}"));
            subject[start + 9..start + 10].to_string()
        })
        .collect()
}

#[test]
fn order_by_and_limit_keep_the_first_solutions_in_order() {
    let db = shuffled();
    assert_eq!(
        subjects(
            &db,
            "CONSTRUCT { ?s <http://x/p> ?o } WHERE { ?s <http://x/p> ?o } ORDER BY ?s LIMIT 2"
        ),
        ["a", "b"]
    );
    assert_eq!(
        subjects(
            &db,
            "CONSTRUCT { ?s <http://x/p> ?o } WHERE { ?s <http://x/p> ?o } ORDER BY ?s"
        ),
        ["a", "b", "c", "d"]
    );
}

#[test]
fn a_descending_order_and_an_offset_apply_before_the_template() {
    let db = shuffled();
    assert_eq!(
        subjects(
            &db,
            "CONSTRUCT { ?s <http://x/p> ?o } WHERE { ?s <http://x/p> ?o } \
             ORDER BY DESC(?s) OFFSET 1 LIMIT 2"
        ),
        ["c", "b"]
    );
}

#[test]
fn group_by_and_having_keep_the_groups_they_select() {
    let db = shuffled();
    assert_eq!(
        subjects(
            &db,
            "CONSTRUCT { ?s <http://x/many> true } WHERE { ?s ?p ?o } \
             GROUP BY ?s HAVING (COUNT(*) > 1)"
        ),
        ["a"]
    );
}

#[test]
fn a_trailing_values_restricts_the_solutions() {
    let db = shuffled();
    let mut found = subjects(
        &db,
        "CONSTRUCT { ?s <http://x/p> ?o } WHERE { ?s <http://x/p> ?o } \
         VALUES ?o { \"b\" \"d\" }",
    );
    found.sort();
    assert_eq!(found, ["b", "d"]);
}

/// A trailing VALUES joins the groups, after GROUP BY and HAVING (18.2.4.3): `?n` then binds in
/// every group, and the template makes a triple for each. Joined into the WHERE before the
/// grouping, `?n` is no group key, the groups lose it, and the template makes nothing.
#[test]
fn a_trailing_values_joins_the_groups() {
    let db = shuffled();
    let mut found = subjects(
        &db,
        "CONSTRUCT { ?s <http://x/count> ?n } WHERE { ?s ?p ?o } GROUP BY ?s VALUES ?n { 2 }",
    );
    found.sort();
    assert_eq!(found, ["a", "b", "c", "d"]);
    assert_eq!(
        subjects(
            &db,
            "CONSTRUCT { ?s <http://x/two> true } WHERE { ?s ?p ?o } \
             GROUP BY ?s HAVING (COUNT(*) > 1) VALUES ?s { <http://x/a> <http://x/b> }"
        ),
        ["a"]
    );
}

/// A HAVING alone groups the solutions into one group (18.2.4.1): the template is written once
/// when it holds, and not at all when it does not. It was ignored, so the template was written
/// once per solution.
#[test]
fn a_having_alone_makes_one_group() {
    let db = shuffled();
    let construct = |having: &str| {
        subjects(
            &db,
            &format!(
                "CONSTRUCT {{ <http://x/z> <http://x/many> true }} WHERE {{ ?s ?p ?o }} \
                 HAVING ({having})"
            ),
        )
    };
    assert_eq!(construct("COUNT(*) > 4"), ["z"]);
    assert_eq!(construct("COUNT(*) > 5"), Vec::<String>::new());
}
