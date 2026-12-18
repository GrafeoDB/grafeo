//! A pattern that names an edge bound before matches that edge only: the
//! rows of the same pattern with a fresh edge filtered to equal it.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main bound_edges::
//! ```

use grafeo_common::types::Value;
use grafeo_common::utils::gqlstatus::GqlStatus;
use grafeo_engine::GrafeoDB;

/// Alix, Gus, Vincent and Mia, and Amsterdam. Edges with `w` 1 to 6: KNOWS
/// Alix->Gus (1), Gus->Vincent (2), Vincent->Alix (3), a second KNOWS
/// Alix->Gus (4), LIVES_IN Alix->Amsterdam (5) and a LIKES loop on Mia (6).
/// The parallel edges tell a check on the edge from one on its endpoints.
fn graph() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (alix:Person {name: 'Alix'}), (gus:Person {name: 'Gus'}), \
         (vincent:Person {name: 'Vincent'}), (mia:Person {name: 'Mia'}), \
         (ams:City {name: 'Amsterdam'}), \
         (alix)-[:KNOWS {w: 1}]->(gus), (gus)-[:KNOWS {w: 2}]->(vincent), \
         (vincent)-[:KNOWS {w: 3}]->(alix), (alix)-[:KNOWS {w: 4}]->(gus), \
         (alix)-[:LIVES_IN {w: 5}]->(ams), (mia)-[:LIKES {w: 6}]->(mia)",
    )
    .unwrap();
    db
}

/// The rows of `result` as text, sorted.
fn rows(
    result: grafeo_common::utils::error::Result<grafeo_engine::database::QueryResult>,
) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = result
        .unwrap()
        .rows()
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| match value {
                    Value::String(text) => text.to_string(),
                    Value::Int64(number) => number.to_string(),
                    Value::Null => "null".to_string(),
                    other => panic!("unexpected value {other:?}"),
                })
                .collect()
        })
        .collect();
    rows.sort();
    rows
}

/// `rows` for literal text cells.
fn expected(rows: &[&[&str]]) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = rows
        .iter()
        .map(|row| row.iter().map(|cell| (*cell).to_string()).collect())
        .collect();
    rows.sort();
    rows
}

/// Runs `query` as GQL and, with the `cypher` feature, as Cypher, and checks
/// both against `want`.
fn assert_both(db: &GrafeoDB, query: &str, want: &[&[&str]]) {
    assert_eq!(rows(db.execute(query)), expected(want), "GQL: {query}");
    #[cfg(feature = "cypher")]
    assert_eq!(
        rows(db.execute_cypher(query)),
        expected(want),
        "Cypher: {query}"
    );
}

#[test]
fn a_later_match_through_a_bound_edge_matches_that_edge() {
    let db = graph();
    assert_both(
        &db,
        "MATCH ()-[r]->() MATCH (x)-[r]->(y) RETURN r.w, x.name, y.name",
        &[
            &["1", "Alix", "Gus"],
            &["2", "Gus", "Vincent"],
            &["3", "Vincent", "Alix"],
            &["4", "Alix", "Gus"],
            &["5", "Alix", "Amsterdam"],
            &["6", "Mia", "Mia"],
        ],
    );
    assert_both(
        &db,
        "MATCH ()-[r]->() MATCH ()-[r]->() RETURN count(*)",
        &[&["6"]],
    );
}

/// With both ends bound too, the parallel KNOWS edges Alix->Gus each match
/// once, not twice.
#[test]
fn a_bound_edge_between_bound_nodes_matches_once() {
    let db = graph();
    assert_both(
        &db,
        "MATCH (a)-[r]->(b) MATCH (a)-[r]->(b) RETURN r.w",
        &[&["1"], &["2"], &["3"], &["4"], &["5"], &["6"]],
    );
    assert_both(
        &db,
        "MATCH (a)-[r]->(b) MATCH (a)-[r]->(c) RETURN r.w, c.name",
        &[
            &["1", "Gus"],
            &["2", "Vincent"],
            &["3", "Alix"],
            &["4", "Gus"],
            &["5", "Amsterdam"],
            &["6", "Mia"],
        ],
    );
}

/// The bound edge keeps its direction: read backwards its ends swap, and
/// from its own source backwards only the loop matches.
#[test]
fn a_bound_edge_keeps_its_direction() {
    let db = graph();
    assert_both(
        &db,
        "MATCH (a)-[r]->(b) MATCH (x)<-[r]-(y) RETURN r.w, x.name, y.name",
        &[
            &["1", "Gus", "Alix"],
            &["2", "Vincent", "Gus"],
            &["3", "Alix", "Vincent"],
            &["4", "Gus", "Alix"],
            &["5", "Amsterdam", "Alix"],
            &["6", "Mia", "Mia"],
        ],
    );
    assert_both(
        &db,
        "MATCH (a)-[r]->(b) MATCH (a)<-[r]-(b) RETURN r.w",
        &[&["6"]],
    );
    assert_both(
        &db,
        "MATCH (a)-[r:KNOWS {w: 2}]->(b) MATCH (x)-[r]-(y) RETURN x.name, y.name",
        &[&["Gus", "Vincent"], &["Vincent", "Gus"]],
    );
}

/// A type or a property map on the later pattern applies to the bound edge.
#[test]
fn a_type_or_property_on_the_later_pattern_checks_the_bound_edge() {
    let db = graph();
    assert_both(
        &db,
        "MATCH ()-[r:KNOWS]->() MATCH ()-[r:LIVES_IN]->() RETURN count(*)",
        &[&["0"]],
    );
    assert_both(
        &db,
        "MATCH ()-[r]->() MATCH ()-[r:KNOWS]->() RETURN r.w",
        &[&["1"], &["2"], &["3"], &["4"]],
    );
    assert_both(
        &db,
        "MATCH ()-[r]->() MATCH (x)-[r {w: 3}]->(y) RETURN x.name, y.name",
        &[&["Vincent", "Alix"]],
    );
}

/// The same edge twice in one path can only be a loop.
#[test]
fn the_same_edge_twice_in_a_path_is_a_loop() {
    let db = graph();
    assert_eq!(
        rows(db.execute("MATCH (a)-[r]->(b)-[r]->(c) RETURN a.name, b.name, c.name")),
        expected(&[&["Mia", "Mia", "Mia"]])
    );
}

/// A named path through the bound edge has that edge only.
#[test]
fn a_named_path_through_a_bound_edge() {
    let db = graph();
    assert_both(
        &db,
        "MATCH ()-[r:KNOWS]->() MATCH p = (x)-[r]->(y) RETURN r.w, length(p)",
        &[&["1", "1"], &["2", "1"], &["3", "1"], &["4", "1"]],
    );
}

/// A variable-length pattern that names the edge list of an earlier one
/// matches that list: each two-hop KNOWS walk once.
#[test]
fn a_bound_edge_list_matches_the_same_walk() {
    let db = graph();
    assert_both(&db, "MATCH ()-[r:KNOWS*2]->() RETURN count(*)", &[&["5"]]);
    assert_both(
        &db,
        "MATCH ()-[r:KNOWS*2]->() MATCH (x)-[r:KNOWS*2]->(y) RETURN count(*)",
        &[&["5"]],
    );
}

/// The edge stays bound through WITH, ORDER BY and LIMIT.
#[cfg(feature = "cypher")]
#[test]
fn a_bound_edge_after_an_ordered_cut() {
    let db = graph();
    assert_eq!(
        rows(db.execute_cypher(
            "MATCH ()-[r]->() WITH r ORDER BY r.w LIMIT 2 MATCH (x)-[r]->(y) \
             RETURN r.w, x.name, y.name"
        )),
        expected(&[&["1", "Alix", "Gus"], &["2", "Gus", "Vincent"]])
    );
}

/// A subquery that imports the edge, by name or with `WITH *`, matches it.
#[test]
fn a_subquery_matches_the_edge_it_imports() {
    let db = graph();
    let want: &[&[&str]] = &[
        &["1", "Gus"],
        &["2", "Vincent"],
        &["3", "Alix"],
        &["4", "Gus"],
        &["5", "Amsterdam"],
        &["6", "Mia"],
    ];
    assert_both(
        &db,
        "MATCH ()-[r]->() CALL { WITH r MATCH (x)-[r]->(y) RETURN y.name AS target } \
         RETURN r.w, target",
        want,
    );
    assert_both(
        &db,
        "MATCH ()-[r]->() CALL { WITH * MATCH (x)-[r]->(y) RETURN y.name AS target } \
         RETURN r.w, target",
        want,
    );
}

/// The edge stays bound across a subquery that returns other columns.
#[test]
fn a_bound_edge_after_a_subquery() {
    let db = graph();
    assert_both(
        &db,
        "MATCH ()-[r]->() CALL { RETURN 1 AS one } MATCH (x)-[r]->(y) RETURN count(*)",
        &[&["6"]],
    );
}

/// OPTIONAL MATCH joins on the bound edge: the KNOWS edges find themselves,
/// the others none.
#[test]
fn an_optional_match_through_a_bound_edge() {
    let db = graph();
    assert_both(
        &db,
        "MATCH ()-[r]->() OPTIONAL MATCH (x)-[r:KNOWS]->(y) RETURN r.w, y.name",
        &[
            &["1", "Gus"],
            &["2", "Vincent"],
            &["3", "Alix"],
            &["4", "Gus"],
            &["5", "null"],
            &["6", "null"],
        ],
    );
}

// A bound element that is null: no row matches it, and the null rows do not
// scan the nodes once each.

/// The people and the edge each `LIVES_IN`: Alix's to Amsterdam, null for Gus,
/// Vincent and Mia.
const LIVES_IN: &str = "MATCH (p:Person) OPTIONAL MATCH (p)-[r:LIVES_IN]->()";

/// A null bound edge matches nothing, whichever way the later pattern reads it.
#[test]
fn a_null_bound_edge_matches_nothing() {
    let db = graph();
    assert_both(
        &db,
        &format!("{LIVES_IN} MATCH (x)-[r]->(y) RETURN p.name, x.name, y.name"),
        &[&["Alix", "Alix", "Amsterdam"]],
    );
    assert_both(
        &db,
        &format!("{LIVES_IN} MATCH (x)<-[r]-(y) RETURN p.name, x.name, y.name"),
        &[&["Alix", "Amsterdam", "Alix"]],
    );
    assert_both(
        &db,
        &format!("{LIVES_IN} MATCH (x)-[r]-(y) RETURN p.name, x.name, y.name"),
        &[
            &["Alix", "Alix", "Amsterdam"],
            &["Alix", "Amsterdam", "Alix"],
        ],
    );
}

/// OPTIONAL MATCH through a null bound edge keeps the row, its new variables null.
#[test]
fn an_optional_match_through_a_null_bound_edge_keeps_the_row() {
    let db = graph();
    assert_both(
        &db,
        &format!("{LIVES_IN} OPTIONAL MATCH (x)-[r]->(y) RETURN p.name, x.name, y.name"),
        &[
            &["Alix", "Alix", "Amsterdam"],
            &["Gus", "null", "null"],
            &["Mia", "null", "null"],
            &["Vincent", "null", "null"],
        ],
    );
}

/// A null bound target node: a MATCH to it finds nothing, an OPTIONAL MATCH keeps the row.
#[test]
fn a_null_bound_target_matches_nothing() {
    let db = graph();
    let cities = "MATCH (p:Person) OPTIONAL MATCH (p)-[:LIVES_IN]->(c)";
    assert_both(
        &db,
        &format!("{cities} MATCH (x)-[:LIVES_IN]->(c) RETURN p.name, x.name"),
        &[&["Alix", "Alix"]],
    );
    assert_both(
        &db,
        &format!("{cities} OPTIONAL MATCH (x)-[:LIVES_IN]->(c) RETURN p.name, x.name"),
        &[
            &["Alix", "Alix"],
            &["Gus", "null"],
            &["Mia", "null"],
            &["Vincent", "null"],
        ],
    );
}

/// A null bound edge list matches no walk: Mia starts none of two KNOWS hops.
#[test]
fn a_null_bound_edge_list_matches_nothing() {
    let db = graph();
    assert_both(
        &db,
        "MATCH (p:Person) OPTIONAL MATCH (p)-[r:KNOWS*2]->() \
         MATCH (x)-[r:KNOWS*2]->(y) RETURN p.name",
        &[&["Alix"], &["Alix"], &["Gus"], &["Vincent"], &["Vincent"]],
    );
}

/// A bound value that is no edge or node is still refused, beside a null or alone, and
/// not dropped as a null is. A literal is refused when the query is bound; a property's
/// value is known only per row, so it reaches the element test below the null check, also
/// when the null rows come first (Alix, the one with a value, last).
#[test]
fn a_bound_integer_is_still_refused() {
    let db = graph();
    let lives_in_w = "UNWIND ['Vincent', 'Mia', 'Gus', 'Alix'] AS n MATCH (p:Person {name: n}) \
         OPTIONAL MATCH (p)-[l:LIVES_IN]->() WITH l.w AS";
    // The values the cases bind: three nulls, then Alix's integer.
    assert_eq!(
        rows(db.execute(format!("{lives_in_w} w RETURN w").as_str())),
        vec![
            vec!["5".to_string()],
            vec!["null".to_string()],
            vec!["null".to_string()],
            vec!["null".to_string()]
        ],
    );
    let alix_w = "MATCH (:Person {name: 'Alix'})-[l:LIVES_IN]->() WITH l.w AS";
    let cases = [
        (
            "42000",
            "holds a value",
            "UNWIND [1] AS r MATCH (x)-[r]->(y) RETURN count(*)".to_string(),
        ),
        (
            "42000",
            "holds a value",
            "UNWIND [null, 1] AS r MATCH (x)-[r]->(y) RETURN count(*)".to_string(),
        ),
        (
            "42000",
            "holds a value",
            "UNWIND [1] AS c MATCH (x)-[:LIVES_IN]->(c) RETURN count(*)".to_string(),
        ),
        (
            "22G12",
            "is needed here",
            format!("{alix_w} r MATCH (x)-[r]->(y) RETURN count(*)"),
        ),
        (
            "22G12",
            "is needed here",
            format!("{lives_in_w} r MATCH (x)-[r]->(y) RETURN count(*)"),
        ),
        (
            "22G12",
            "is needed here",
            format!("{alix_w} c MATCH (x)-[:LIVES_IN]->(c) RETURN count(*)"),
        ),
        (
            "22G12",
            "is needed here",
            format!("{lives_in_w} c MATCH (x)-[:LIVES_IN]->(c) RETURN count(*)"),
        ),
    ];
    // Every case is run and every miss listed, so a change shows each case it breaks.
    let mut misses = Vec::new();
    for (status, text, query) in cases {
        let query = query.as_str();
        let mut results = vec![("GQL", db.execute(query))];
        #[cfg(feature = "cypher")]
        results.push(("Cypher", db.execute_cypher(query)));
        for (language, result) in results {
            match result {
                Err(error)
                    if GqlStatus::from(&error).as_str() == status
                        && error.to_string().contains(text) => {}
                Err(error) => misses.push(format!("{language}: {query}: {error}")),
                Ok(_) => misses.push(format!("{language}: {query}: no error")),
            }
        }
    }
    assert!(misses.is_empty(), "{misses:#?}");
}

/// A LIMIT or SKIP before the later MATCH counts the null rows too: the null check stays
/// above them. Ordered, the rows are Alix 1, Alix 4, Gus 2, Mia null and Vincent 3.
#[cfg(feature = "cypher")]
#[test]
fn a_cut_before_the_later_match_counts_the_null_rows() {
    let db = graph();
    let ordered =
        "MATCH (p:Person) OPTIONAL MATCH (p)-[r:KNOWS]->() WITH p, r ORDER BY p.name, r.w";
    for (cut, want) in [
        ("LIMIT 4", expected(&[&["1"], &["4"], &["2"]])),
        ("SKIP 3 LIMIT 1", expected(&[])),
    ] {
        let query = format!("{ordered} {cut} MATCH (x)-[r]->(y) RETURN r.w");
        assert_eq!(rows(db.execute_cypher(&query)), want, "{query}");
    }
}

/// The text of the plan `EXPLAIN` gives for `query`.
fn plan(db: &GrafeoDB, cypher: bool, query: &str) -> String {
    let query = format!("EXPLAIN {query}");
    let result = if cypher {
        db.execute_cypher(&query)
    } else {
        db.execute(&query)
    };
    result
        .unwrap_or_else(|error| panic!("{query}: {error}"))
        .rows()
        .iter()
        .map(|row| match &row[0] {
            Value::String(text) => text.to_string(),
            other => format!("{other:?}"),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Whether `lower` is in the subtree of `upper` in `plan`, the operators read without
/// their indentation and pushdown hint.
fn below(plan: &str, upper: &str, lower: &str) -> bool {
    fn operator(line: &str) -> &str {
        let line = line.trim();
        match line.rfind(" [") {
            Some(hint) if line.ends_with(']') => &line[..hint],
            _ => line,
        }
    }
    fn indent(line: &str) -> usize {
        line.len() - line.trim_start().len()
    }
    let lines: Vec<&str> = plan.lines().collect();
    (0..lines.len()).any(|at| {
        operator(lines[at]) == upper
            && (at + 1..lines.len())
                .take_while(|&later| indent(lines[later]) > indent(lines[at]))
                .any(|later| operator(lines[later]) == lower)
    })
}

/// The null check runs on the rows below the scan that each row runs, where a null row
/// skips the scan; a plan that scans no nodes per row has no such check, and neither has a
/// variable the rows always bind: a node of an earlier MATCH, also passed on by WITH. The
/// edge of a questioned hop (`->?`) is null on the path of no hop, so it keeps the check.
#[test]
fn a_null_bound_element_is_checked_below_the_scan_per_row() {
    let db = graph();
    let mut languages = vec![false];
    if cfg!(feature = "cypher") {
        languages.push(true);
    }
    for cypher in languages {
        for (query, scan, check) in [
            (
                format!("{LIVES_IN} MATCH (x)-[r]->(y) RETURN x.name"),
                "NodeScan (x:*)",
                "Filter (IsNotNull r)",
            ),
            (
                "MATCH (p:Person) OPTIONAL MATCH (p)-[r:KNOWS*2]->() \
                 MATCH (x)-[r:KNOWS*2]->(y) RETURN p.name"
                    .to_string(),
                "NodeScan (x:*)",
                "Filter (IsNotNull r)",
            ),
        ] {
            let plan = plan(&db, cypher, &query);
            assert!(
                below(&plan, scan, check),
                "cypher {cypher}: {query}\n{plan}"
            );
        }
        for query in [
            "MATCH (a)-[:KNOWS]->(b)-[:KNOWS]->(c)-[:KNOWS]->(a) RETURN a.name",
            "MATCH (a)-[:KNOWS]->(b) MATCH (b)-[:KNOWS]->(a) RETURN a.name",
            "MATCH (a)-[:KNOWS]->(b) WITH a, b MATCH (b)-[:KNOWS]->(a) RETURN a.name",
        ] {
            let plan = plan(&db, cypher, query);
            assert!(
                !plan.contains("IsNotNull"),
                "cypher {cypher}: {query}\n{plan}"
            );
        }
    }
    let query = "MATCH (p:Person)-[r:LIVES_IN]->?(c) MATCH (x)-[r]->(y) RETURN x.name";
    let plan = plan(&db, false, query);
    assert!(
        below(&plan, "NodeScan (x:*)", "Filter (IsNotNull r)"),
        "{query}\n{plan}"
    );
}
