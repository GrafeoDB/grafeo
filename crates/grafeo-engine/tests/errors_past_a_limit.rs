//! A row that a run row by row would not reach never raises, so a result never depends on how
//! many rows the engine reads at a time. A `LIMIT` filled before the failing row ends the query
//! without its error and one that needs the row fails with it, also when the failing row is
//! the first or the last of the input; `DISTINCT` hands on the rows it has not seen, so a
//! `LIMIT` above it ends it as early as above a scan; a filter between the failing row and the
//! `LIMIT` counts only the rows it keeps; a filter below the failing expression keeps it from
//! its rows; and an operator that reads its whole input (a sort, an aggregate) fails whatever
//! the `LIMIT`. `LIMIT 0` reads nothing, and every operator that collects rows answers on empty
//! input. GQL and Cypher.
//!
//! Today a chunk is evaluated whole, so a row the `LIMIT` does not need raises when it shares a
//! chunk with one it needs: expected failures for #435.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main errors_past_a_limit::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::testing::with_execution_chunk_size;
use grafeo_common::types::Value;
use grafeo_common::utils::gqlstatus::GqlStatus;
use grafeo_engine::GrafeoDB;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// The one row whose `v` is 0, inside the second storage chunk; the rows before it are
/// `0..FAILING`.
const FAILING: i64 = 3001;

const ROWS: i64 = 5000;

const DIVISION_BY_ZERO: &str = "22012";

/// [`ROWS`] `:R` rows in `i` order, `v` 1 on every row but `failing`.
fn db_failing_at(failing: i64) -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(&format!(
        "UNWIND range(0, {}) AS i INSERT (:R {{i: i, v: CASE WHEN i = {failing} THEN 0 ELSE 1 END}})",
        ROWS - 1
    ))
    .unwrap();
    db
}

fn db() -> GrafeoDB {
    db_failing_at(FAILING)
}

/// Fails when `observed` is `right` (the expectation holds now: remove the expected failure)
/// or anything but `wrong`, the known outcome until `issue` is fixed.
pub(crate) fn xfail<T: PartialEq + std::fmt::Debug>(
    spec: &str,
    issue: &str,
    observed: T,
    right: T,
    wrong: T,
) {
    assert_ne!(
        observed, right,
        "XPASS: {spec} ({issue}) holds now; remove the xfail"
    );
    assert_eq!(
        observed, wrong,
        "{spec} ({issue}): neither the known outcome nor the right one"
    );
}

/// The `i` column of `query`'s rows, or the status it fails with.
pub(crate) fn run(db: &GrafeoDB, language: &str, query: &str) -> Result<Vec<i64>, String> {
    db.execute_language(query, language, None)
        .map(|result| {
            result
                .rows()
                .iter()
                .map(|row| row[0].as_int64().expect("an `i` first"))
                .collect()
        })
        .map_err(|error| GqlStatus::from(&error).as_str().to_string())
}

/// The chunk sizes the guards run at: the engine's own and the smallest, where most rows are at
/// a chunk's edge.
pub(crate) const SIZES: [Option<usize>; 4] = [None, Some(1), Some(2), Some(3)];

/// What `query` gives in chunks of `size` rows.
pub(crate) fn in_chunks_of<T>(size: Option<usize>, query: impl FnOnce() -> T) -> T {
    match size {
        Some(rows) => with_execution_chunk_size(rows, query),
        None => query(),
    }
}

/// Whether row `failing` shares a chunk of `size` rows with one of the first `needed`: today
/// its error then raises although the rows needed come before it.
pub(crate) fn shares_a_chunk(size: Option<usize>, failing: i64, needed: i64) -> bool {
    let size = i64::try_from(size.unwrap_or(2048)).unwrap();
    failing / size * size < needed
}

/// Queries that each project the division below a `LIMIT {k}`, in `i` order. The last divides
/// above a sort, which may hand on its whole result as one chunk.
const PROJECTED: [&str; 4] = [
    "MATCH (n:R) RETURN n.i AS i, 10 / n.v AS x LIMIT {k}",
    "MATCH (n:R) WITH n.i AS i, 10 / n.v AS x RETURN i, x LIMIT {k}",
    "MATCH (n:R) RETURN DISTINCT n.i AS i, 10 / n.v AS x LIMIT {k}",
    "MATCH (n:R) WITH n ORDER BY n.i RETURN n.i AS i, 10 / n.v AS x LIMIT {k}",
];

/// The same with the division in a filter.
const FILTERED: [&str; 1] = ["MATCH (n:R) WHERE 10 / n.v > 0 RETURN n.i AS i LIMIT {k}"];

/// The queries of `shapes` that raise the error of a row they do not need, and those whose last
/// row shares a chunk with the failing one. Each other query answers with the rows before the
/// failing one, and fails when its `LIMIT` needs one row more.
fn raised_past_the_limit(
    db: &GrafeoDB,
    shapes: &[&str],
    error: &str,
) -> (Vec<String>, Vec<String>) {
    let mut raises = Vec::new();
    let mut in_its_chunk = Vec::new();
    for size in SIZES {
        for language in LANGUAGES {
            for shape in shapes {
                for k in [1, FAILING - 1, FAILING] {
                    let query = shape.replace("{k}", &k.to_string());
                    let place = format!("{language} in chunks of {size:?} `{query}`");
                    match in_chunks_of(size, || run(db, language, &query)) {
                        Err(status) if status == error => raises.push(place.clone()),
                        answer => assert_eq!(answer, Ok((0..k).collect()), "{place}"),
                    }
                    if shares_a_chunk(size, FAILING, k) {
                        in_its_chunk.push(place);
                    }
                }
                let query = shape.replace("{k}", &(FAILING + 1).to_string());
                assert_eq!(
                    in_chunks_of(size, || run(db, language, &query)),
                    Err(error.to_string()),
                    "{language} in chunks of {size:?} `{query}`"
                );
            }
        }
    }
    (raises, in_its_chunk)
}

/// A `LIMIT` over rows that each evaluate the division: filled by the rows before the failing
/// one, the query answers with them; one row more, and it fails.
#[test]
fn a_limit_filled_before_the_failing_row_ends_without_its_error() {
    let (raises, in_its_chunk) = raised_past_the_limit(&db(), &PROJECTED, DIVISION_BY_ZERO);
    xfail(
        "#435: a LIMIT filled before the row a projection fails on ends the query without its error",
        "fix in 0.6.6",
        raises,
        vec![],
        in_its_chunk,
    );
}

/// The same where a filter evaluates the division.
#[test]
fn a_limit_filled_before_the_row_a_filter_fails_on_ends_without_its_error() {
    let (raises, in_its_chunk) = raised_past_the_limit(&db(), &FILTERED, DIVISION_BY_ZERO);
    xfail(
        "#435: a LIMIT filled before the row a filter fails on ends the query without its error",
        "fix in 0.6.6",
        raises,
        vec![],
        in_its_chunk,
    );
}

/// A filter above the division counts only the rows it keeps: the even rows before the failing
/// (odd) one fill a `LIMIT` of their number without reaching it, and one more needs it.
#[test]
fn a_filter_between_the_failing_row_and_the_limit_counts_what_it_keeps() {
    let db = db();
    let shape = "MATCH (n:R) WITH n.i AS i, 10 / n.v AS x WHERE i % 2 = 0 RETURN i, x LIMIT {k}";
    let kept_before = (FAILING + 1) / 2;
    for size in SIZES {
        for language in LANGUAGES {
            let run = |k: i64| {
                let query = shape.replace("{k}", &k.to_string());
                in_chunks_of(size, || run(&db, language, &query))
            };
            let place = format!("{language} in chunks of {size:?} `{shape}`");
            assert_eq!(run(1), Ok(vec![0]), "{place}");
            let kept = Ok((0..kept_before).map(|j| 2 * j).collect());
            if shares_a_chunk(size, FAILING, FAILING) {
                xfail(
                    "#435: a LIMIT above a filter counts the rows the filter keeps, not the failing row it drops",
                    "fix in 0.6.6",
                    run(kept_before),
                    kept,
                    Err(DIVISION_BY_ZERO.to_string()),
                );
            } else {
                assert_eq!(run(kept_before), kept, "{place}");
            }
            assert_eq!(
                run(kept_before + 1),
                Err(DIVISION_BY_ZERO.to_string()),
                "{place}"
            );
        }
    }
}

/// A filter below the division keeps the failing row from it, whatever the `LIMIT`.
#[test]
fn a_filter_below_the_division_keeps_the_failing_row_out() {
    let db = db();
    for language in LANGUAGES {
        for limit in ["", " LIMIT 4000"] {
            let query =
                format!("MATCH (n:R) WHERE n.i % 2 = 0 RETURN n.i AS i, 10 / n.v AS x{limit}");
            assert_eq!(
                run(&db, language, &query),
                Ok((0..2500).map(|j| 2 * j).collect()),
                "{language} `{query}`"
            );
        }
    }
}

/// An operator that reads its whole input meets the failing row whatever the `LIMIT` above it.
#[test]
fn an_operator_that_reads_its_whole_input_fails_whatever_the_limit() {
    let db = db();
    for language in LANGUAGES {
        for query in [
            "MATCH (n:R) RETURN n.i AS i, 10 / n.v AS x ORDER BY x LIMIT 1",
            "MATCH (n:R) WITH n.i AS i, 10 / n.v AS x ORDER BY x DESC LIMIT 1 RETURN i",
            "MATCH (n:R) RETURN n.v AS i, sum(10 / n.v) AS s LIMIT 1",
            "MATCH (n:R) RETURN count(DISTINCT 10 / n.v) AS i LIMIT 1",
        ] {
            assert_eq!(
                run(&db, language, query),
                Err(DIVISION_BY_ZERO.to_string()),
                "{language} `{query}`"
            );
        }
    }
}

/// The failing row as the first row of the input: a `LIMIT 1` needs it and fails. As the last
/// row, in the last chunk: the query fails without a `LIMIT` and under a sort, and a `LIMIT`
/// filled by the rows before it answers.
#[test]
fn the_failing_row_first_or_last_in_the_input() {
    let first = db_failing_at(0);
    let last = db_failing_at(ROWS - 1);
    let fails = Err(DIVISION_BY_ZERO.to_string());
    let shapes = || PROJECTED.into_iter().chain(FILTERED);
    for size in SIZES {
        for language in LANGUAGES {
            let at = |db: &GrafeoDB, shape: &str, k: i64| {
                let query = shape.replace("{k}", &k.to_string());
                in_chunks_of(size, || run(db, language, &query))
            };
            for shape in shapes() {
                let place = format!("{language} in chunks of {size:?} `{shape}`");
                assert_eq!(at(&first, shape, 1), fails, "{place}");
                assert_eq!(at(&last, shape, ROWS), fails, "{place}");
            }
            let before = Ok((0..ROWS - 1).collect::<Vec<_>>());
            if !shares_a_chunk(size, ROWS - 1, ROWS - 1) {
                for shape in shapes() {
                    let place = format!("{language} in chunks of {size:?} `{shape}`");
                    assert_eq!(at(&last, shape, ROWS - 1), before, "{place}");
                }
                continue;
            }
            for shape in PROJECTED {
                xfail(
                    "#435: a LIMIT filled by the rows before the last, which a projection fails on, answers",
                    "fix in 0.6.6",
                    at(&last, shape, ROWS - 1),
                    before.clone(),
                    fails.clone(),
                );
            }
            for shape in FILTERED {
                xfail(
                    "#435: a LIMIT filled by the rows before the last, which a filter fails on, answers",
                    "fix in 0.6.6",
                    at(&last, shape, ROWS - 1),
                    before.clone(),
                    fails.clone(),
                );
            }
        }
    }
    for language in LANGUAGES {
        for db in [&first, &last] {
            for query in [
                "MATCH (n:R) RETURN n.i AS i, 10 / n.v AS x",
                "MATCH (n:R) RETURN n.i AS i, 10 / n.v AS x ORDER BY x LIMIT 1",
            ] {
                assert_eq!(run(db, language, query), fails, "{language} `{query}`");
            }
        }
    }
}

/// `DISTINCT` under a `LIMIT` reads as many rows as the same query without it, when the rows it
/// keeps come first.
#[test]
fn distinct_under_a_limit_reads_what_the_limit_needs() {
    let db = db();
    let scanned = |language: &str, query: &str| {
        db.execute_language(query, language, None)
            .unwrap()
            .rows_scanned()
    };
    for language in LANGUAGES {
        let plain = scanned(language, "MATCH (n:R) RETURN n.i AS i LIMIT 5");
        let distinct = scanned(language, "MATCH (n:R) RETURN DISTINCT n.i AS i LIMIT 5");
        assert!(
            plain.is_some_and(|rows| rows < ROWS.unsigned_abs()),
            "{language}: {plain:?}"
        );
        assert_eq!(distinct, plain, "{language}");
    }
}

/// `LIMIT 0` answers with no row and reads none, so the failing row never raises; nor does what
/// is below it run, a sort or an aggregate that reads its whole input included.
#[test]
fn limit_zero_reads_nothing() {
    let db = db();
    // Each query with the rows it reads today in GQL and in openCypher.
    for (query, today) in [
        (
            "MATCH (n:R) RETURN n.i AS i, 10 / n.v AS x LIMIT 0",
            [2048, 0],
        ),
        (
            "MATCH (n:R) RETURN n.i AS i ORDER BY n.v, i LIMIT 0",
            [5000, 0],
        ),
        (
            "MATCH (n:R) RETURN n.v AS v, sum(n.i) AS s LIMIT 0",
            [5000, 0],
        ),
        ("MATCH (n:R) RETURN DISTINCT n.v AS v LIMIT 0", [2048, 0]),
    ] {
        for (language, today) in LANGUAGES.into_iter().zip(today) {
            let result = db.execute_language(query, language, None).unwrap();
            assert_eq!(result.row_count(), 0, "{language} `{query}`");
            if today == 0 {
                assert_eq!(result.rows_scanned(), Some(0), "{language} `{query}`");
            } else {
                xfail(
                    "#435: LIMIT 0 reads no row, whatever is below it",
                    "fix in 0.6.6",
                    result.rows_scanned(),
                    Some(0),
                    Some(today),
                );
            }
        }
    }
}

/// A write below a `LIMIT 0` still writes every row it matches, `FINISH` included.
#[test]
fn a_write_below_limit_zero_still_writes() {
    for (language, write) in [
        ("gql", "MATCH (n:R) SET n.y = n.i RETURN n.i AS i LIMIT 0"),
        (
            "cypher",
            "MATCH (n:R) SET n.y = n.i RETURN n.i AS i LIMIT 0",
        ),
        ("gql", "MATCH (n:R) SET n.y = n.i FINISH"),
    ] {
        let db = db();
        let result = db.execute_language(write, language, None).unwrap();
        assert_eq!(result.row_count(), 0, "{language} `{write}`");
        let check = "MATCH (n:R) WHERE n.y = n.i RETURN count(n) AS i";
        assert_eq!(
            run(&db, "gql", check),
            Ok(vec![ROWS]),
            "{language} `{write}`"
        );
    }
}

/// Every operator that collects rows answers on empty input: an aggregate without groups with
/// one row, the others with none.
#[test]
fn every_collecting_operator_answers_on_empty_input() {
    let db = db();
    for language in LANGUAGES {
        let query = "MATCH (n:Ghost) RETURN count(n) AS c, collect(n.v) AS l";
        let result = db.execute_language(query, language, None).unwrap();
        assert_eq!(
            result.rows(),
            [vec![Value::Int64(0), Value::List(vec![].into())]],
            "{language} `{query}`"
        );
        for query in [
            "MATCH (n:Ghost) RETURN n.v AS g, count(n) AS c",
            "MATCH (n:Ghost) RETURN n.v AS x ORDER BY x",
            "MATCH (n:Ghost) RETURN n.v AS x ORDER BY x LIMIT 3",
            "MATCH (n:Ghost) RETURN DISTINCT n.v AS x",
            "MATCH (n:Ghost), (m:R) WHERE n.v = m.v RETURN m.i AS i",
            "MATCH (m:R), (n:Ghost) WHERE n.v = m.v RETURN m.i AS i",
        ] {
            let result = db.execute_language(query, language, None).unwrap();
            assert_eq!(result.row_count(), 0, "{language} `{query}`");
        }
    }
}

/// [`ROWS`] `:R` rows in `i` order, each with a self edge, so a pattern from a node matches and a
/// row's value in a node column is the only thing that makes a query fail.
fn db_with_self_edges() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(&format!(
        "UNWIND range(0, {}) AS i INSERT (:R {{i: i}})",
        ROWS - 1
    ))
    .unwrap();
    db.execute("MATCH (r:R) INSERT (r)-[:E]->(r)").unwrap();
    db
}

/// A value where a subquery's pattern needs a node, found as the query runs, is refused (22G12,
/// `ElementCheckOperator`) in row order, by each of the three routes a value reaches the check:
/// a single-edge `EXISTS` answered inline, a `NOT EXISTS` over an empty relation planned as a
/// hash semi-join, and a `COUNT` lifted to a correlated apply. A `LIMIT` filled before the
/// offending row ends without the error, unless that row shares a chunk with one the limit needs.
/// Every row but `FAILING` holds a node with a self edge, so each pattern matches; `FAILING` holds
/// an integer. Same chunk-wise behaviour as the division cases above, so the same expected
/// failures for #435.
#[test]
fn a_value_used_as_a_node_is_refused_in_row_order() {
    let column = format!("CASE WHEN n.i = {FAILING} THEN n.i ELSE n END AS x");
    let inline = format!(
        "MATCH (n:R) WITH n, {column} WHERE EXISTS {{ MATCH (x)-[:E]->() }} \
         RETURN n.i AS i LIMIT {{k}}"
    );
    let semi_join = format!(
        "MATCH (n:R) WITH n, {column} \
         WHERE NOT EXISTS {{ MATCH (x)-[:NONE]->() }} AND EXISTS {{ MATCH (n)-[:E]->() }} \
         RETURN n.i AS i LIMIT {{k}}"
    );
    let apply = format!(
        "MATCH (n:R) WITH n, {column} \
         WHERE COUNT {{ MATCH (x)-[:E]->(m) WHERE x.i = -1 }} = 0 \
         RETURN n.i AS i LIMIT {{k}}"
    );
    let shapes = [inline.as_str(), semi_join.as_str(), apply.as_str()];
    let (raises, in_its_chunk) = raised_past_the_limit(&db_with_self_edges(), &shapes, "22G12");
    xfail(
        "#435: a LIMIT filled before the row with a value used as a node ends the query without its error",
        "fix in 0.6.6",
        raises,
        vec![],
        in_its_chunk,
    );
}

/// Two columns of the wrong kind in one row: a node column wrong at row 20, an edge column wrong at
/// row 10. `ElementCheckOperator` checks its node columns before its edge columns, each from the
/// top down, so the message depends on the chunk. Row by row (chunks of 1, 2 or 3) the first
/// offending row wins, the edge at row 10; in one chunk the node column wins, the node at row 20,
/// although row 10 comes before it. The refusal should name the lowest offending row, the edge at
/// row 10, whatever the chunk size, so the engine's own chunk is an expected failure for #435. Both
/// outcomes are 22G12; only the message tells them apart. The edge `e` is a real self edge on the
/// rows that keep it.
#[test]
fn the_lowest_wrong_row_sets_the_refusal() {
    let db = db_with_self_edges();
    let query = "MATCH (n:R)-[e:E]->() \
                 WITH n, e, CASE WHEN n.i = 20 THEN n.i ELSE n END AS x, \
                         CASE WHEN n.i = 10 THEN n.i ELSE e END AS y \
                 WHERE EXISTS { MATCH (x)-[y]->() } RETURN n.i AS i LIMIT 100";
    let named = |message: &str| {
        if message.contains("node is needed") {
            "node"
        } else if message.contains("edge is needed") {
            "edge"
        } else {
            "other"
        }
    };
    for language in LANGUAGES {
        let refusal = |size| {
            let error = in_chunks_of(size, || db.execute_language(query, language, None))
                .expect_err("a value of the wrong kind is refused");
            assert_eq!(
                GqlStatus::from(&error).as_str(),
                "22G12",
                "{language} {size:?}"
            );
            error.to_string()
        };
        for size in [Some(1), Some(2), Some(3)] {
            assert_eq!(
                named(&refusal(size)),
                "edge",
                "{language} in chunks of {size:?}: the first offending row is the edge at row 10"
            );
        }
        xfail(
            "#435: the lowest offending row sets a multi-column refusal, not the first node column of the chunk",
            "fix in 0.6.6",
            named(&refusal(None)),
            "edge",
            "node",
        );
    }
}
