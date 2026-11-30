//! SPARQL `ORDER BY` under the query memory limit (0.6.3 sweep, finding 1).
//!
//! `ORDER BY ... LIMIT n` (`OFFSET m`) keeps at most `m + n` rows and a chunk, so it runs under a
//! limit smaller than its input, and answers as a full sort followed by the slice, ties in input
//! order. A full sort past the limit spills to disk when the database has a spill path, and
//! answers as in memory: the same rows in the same order, ties included. Without a spill path, or
//! past the spill limit, it refuses with `GRAFEO-S001` naming the bound (and a top-k of every row
//! refuses too). The order is SPARQL 1.1's (section 15.1) and does not change. A build without
//! `spill` spills nothing, so there every case with a spill path refuses as without one.
//!
//! The result counts against the query memory limit too, and SPARQL has no streamed result, so
//! a spilled full sort is read through an `OFFSET` that leaves its last five rows (no `LIMIT`,
//! so no top-k): the sort holds every row, the result five. That the sort spilled is shown by
//! its pair, the same query under the same limit without a spill path, which refuses. A result
//! that alone passes the limit refuses with a spill path too, and answers under a higher limit.
//!
//! The oracle is the same query on the same data without a limit.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test sparql_order_under_limit
//! ```

#![cfg(all(feature = "sparql", feature = "triple-store"))]

use grafeo_core::graph::rdf::{Term, Triple};
use grafeo_engine::{Config, GrafeoDB};

const KIB: usize = 1024;
const MIB: usize = 1024 * KIB;

const EX: &str = "http://ex.org/";
const XSD: &str = "http://www.w3.org/2001/XMLSchema#";
const PREFIXES: &str = "PREFIX ex: <http://ex.org/> ";

fn iri(local: &str) -> Term {
    Term::iri(format!("{EX}{local}"))
}

fn integer(n: i64) -> Term {
    Term::typed_literal(n.to_string(), format!("{XSD}integer"))
}

/// `count` subjects `ex:s<i>`, each with `ex:v` an integer whose order is not the subjects'.
fn numbers(count: i64) -> Vec<Triple> {
    (0..count)
        .map(|i| {
            Triple::new(
                iri(&format!("s{i}")),
                iri("v"),
                integer((i * 7_919) % count),
            )
        })
        .collect()
}

/// The objects of every SPARQL order-key kind, by subject number: blank nodes, IRIs, plain,
/// language-tagged and `xsd:string` literals, integers, decimals and doubles (numerics of three
/// types in one column), dates, date-times and booleans, many of them equal (ties).
fn object_of(i: i64) -> Term {
    let n = i % 97;
    match i % 12 {
        0 => Term::blank(format!("b{n}")),
        1 => iri(&format!("o{n}")),
        2 => Term::literal(format!("text {n}")),
        3 => Term::lang_literal(format!("text {n}"), "en"),
        4 => Term::lang_literal(format!("text {n}"), "fr"),
        5 => Term::typed_literal(format!("text {n}"), format!("{XSD}string")),
        6 => integer(n - 40),
        7 => Term::typed_literal(format!("{}.5", n - 40), format!("{XSD}decimal")),
        8 => Term::typed_literal(format!("{}e0", n - 40), format!("{XSD}double")),
        9 => Term::typed_literal(
            format!("2026-{:02}-{:02}", n % 12 + 1, n % 28 + 1),
            format!("{XSD}date"),
        ),
        10 => Term::typed_literal(
            format!("2026-11-{:02}T{:02}:00:00Z", n % 28 + 1, n % 24),
            format!("{XSD}dateTime"),
        ),
        _ => Term::typed_literal(
            if n % 2 == 0 { "true" } else { "false" },
            format!("{XSD}boolean"),
        ),
    }
}

/// `count` subjects with `ex:v` of every kind, a small `ex:k` (ties), and `ex:w` on a third of
/// them only (unbound for the rest, through OPTIONAL).
fn every_kind(count: i64) -> Vec<Triple> {
    let mut triples = Vec::new();
    for i in 0..count {
        let subject = iri(&format!("s{i}"));
        triples.push(Triple::new(subject.clone(), iri("v"), object_of(i)));
        triples.push(Triple::new(subject.clone(), iri("k"), integer(i % 4)));
        if i % 3 == 0 {
            triples.push(Triple::new(subject, iri("w"), integer((i * 31) % 50)));
        }
    }
    triples
}

/// A database holding `triples`, under `limit` (a query memory limit) and with a spill path when
/// `spill` holds one.
fn database(triples: &[Triple], limit: Option<usize>, spill: Option<&std::path::Path>) -> GrafeoDB {
    let mut config = Config::in_memory();
    if let Some(limit) = limit {
        config = config.with_query_memory_limit(limit);
    }
    if let Some(path) = spill {
        config = config.with_spill_path(path);
    }
    let db = GrafeoDB::with_config(config).unwrap();
    db.batch_insert_rdf(triples.iter().cloned()).unwrap();
    db
}

/// `order` (a full sort) through an `OFFSET` that leaves the last five of its `rows` rows.
fn tail(order: &str, rows: usize) -> String {
    format!("{order} OFFSET {}", rows - 5)
}

/// The last five of `rows`.
fn last_five(rows: &[String]) -> Vec<String> {
    rows[rows.len() - 5..].to_vec()
}

/// The rows of `query`, in their order, as text.
fn ordered(db: &GrafeoDB, query: &str) -> Result<Vec<String>, String> {
    db.execute_sparql(&format!("{PREFIXES}{query}"))
        .map(|result| result.rows().iter().map(|row| format!("{row:?}")).collect())
        .map_err(|error| format!("{} {error}", error.error_code().as_str()))
}

fn unlimited(triples: &[Triple], query: &str) -> Vec<String> {
    let db = database(triples, None, None);
    ordered(&db, query).unwrap_or_else(|error| panic!("{query}, unlimited: {error}"))
}

/// `result` is the S001 refusal naming the query memory limit and its setting.
fn assert_refused(result: Result<Vec<String>, String>, what: &str) {
    let error = result.expect_err(what);
    assert!(error.starts_with("GRAFEO-S001"), "{what}: {error}");
    assert!(
        error.contains("query memory limit"),
        "{what}: names the bound: {error}"
    );
    assert!(
        error.contains("with_query_memory_limit"),
        "{what}: names the setting: {error}"
    );
}

/// A sort past the limit with a spill path: with spilling built in, it answers as `want`;
/// without it, it refuses as with no spill path.
fn assert_spilled(result: Result<Vec<String>, String>, want: &[String], what: &str) {
    #[cfg(feature = "spill")]
    assert_eq!(result.as_deref(), Ok(want), "{what}");
    #[cfg(not(feature = "spill"))]
    {
        let _ = want;
        assert_refused(result, what);
    }
}

/// Whether `result` is what [`assert_spilled`] wants.
fn spilled_as(result: &Result<Vec<String>, String>, want: &[String]) -> bool {
    if cfg!(feature = "spill") {
        result.as_deref() == Ok(want)
    } else {
        result
            .as_ref()
            .is_err_and(|error| error.starts_with("GRAFEO-S001"))
    }
}

/// The sweep's three cases: the two top-k answer as the unlimited run; the full sort over the
/// limit refuses naming it without a spill path, and with one spills and answers as the unlimited
/// run (its last five rows), leaving no file behind.
#[test]
fn the_sweeps_cases_under_the_limit() {
    let small = numbers(3_000);
    let query = "SELECT ?s ?o WHERE { ?s ex:v ?o } ORDER BY DESC(?o) LIMIT 2";
    assert_eq!(
        ordered(&database(&small, Some(64 * KIB), None), query),
        Ok(unlimited(&small, query)),
        "a top-k of 2 over 3,000 triples under 64 KiB"
    );

    let large = numbers(20_000);
    let query = "SELECT ?s ?o WHERE { ?s ex:v ?o } ORDER BY ?o LIMIT 3";
    assert_eq!(
        ordered(&database(&large, Some(MIB), None), query),
        Ok(unlimited(&large, query)),
        "a top-k of 3 over 20,000 triples under 1 MiB"
    );

    let order = "SELECT ?s ?o WHERE { ?s ex:v ?o } ORDER BY ?o";
    let full = unlimited(&large, order);
    assert_eq!(full.len(), 20_000, "without a limit the full sort answers");
    let query = tail(order, full.len());
    assert_refused(
        ordered(&database(&large, Some(MIB), None), &query),
        "a full sort of 20,000 triples under 1 MiB",
    );
    let dir = tempfile::tempdir().unwrap();
    let spilling = database(&large, Some(MIB), Some(dir.path()));
    assert_spilled(
        ordered(&spilling, &query),
        &last_five(&full),
        "a full sort of 20,000 triples under 1 MiB, with a spill path",
    );
    assert_eq!(files_under(dir.path()), 0, "no spill file is left");
}

/// The files under `dir`, in its subdirectories too.
fn files_under(dir: &std::path::Path) -> usize {
    std::fs::read_dir(dir).map_or(0, |entries| {
        entries
            .flatten()
            .map(|entry| {
                if entry.path().is_dir() {
                    files_under(&entry.path())
                } else {
                    1
                }
            })
            .sum()
    })
}

/// The orders of the key-kind class test: one key of every kind both ways, an unbound key, an
/// expression key, and two keys with ties on the first (an expression of few values, then the
/// mixed kinds descending).
const ORDERS: &[&str] = &[
    "SELECT ?s ?o WHERE { ?s ex:v ?o } ORDER BY ?o",
    "SELECT ?s ?o WHERE { ?s ex:v ?o } ORDER BY DESC(?o)",
    "SELECT ?s ?w WHERE { ?s ex:v ?o OPTIONAL { ?s ex:w ?w } } ORDER BY ?w",
    "SELECT ?s ?w WHERE { ?s ex:v ?o OPTIONAL { ?s ex:w ?w } } ORDER BY DESC(?w)",
    "SELECT ?s ?o WHERE { ?s ex:v ?o } ORDER BY STR(?o)",
    "SELECT ?s ?o WHERE { ?s ex:v ?o } ORDER BY STRLEN(STR(?o)) DESC(?o)",
    "SELECT ?s ?k WHERE { ?s ex:k ?k } ORDER BY ?k",
];

/// The limits the key-kind class test chooses from, smallest first.
const CLASS_LIMITS: [usize; 9] = [
    256 * KIB,
    320 * KIB,
    384 * KIB,
    448 * KIB,
    512 * KIB,
    640 * KIB,
    768 * KIB,
    MIB,
    2 * MIB,
];

/// The top-k and the spilled full sort order every key kind as the full sort in memory does.
/// Each order runs under a limit of its own from [`CLASS_LIMITS`]: the smallest at least a
/// quarter above the smallest its pattern fits in without `ORDER BY` (read through the same
/// `OFFSET`, so its result is five rows; an `OPTIONAL` needs more than a single pattern), so the
/// top-k has room for its rows and a chunk. There, with no spill path, the full sort must be past
/// the limit (refused), so neither the order's top 5 after 17 rows nor the full sort with a spill
/// path, which must equal the unlimited sort's last five rows, ties included, can come from a
/// full sort that happened to fit in memory.
#[test]
fn every_key_kind_orders_as_in_memory_in_a_top_k_and_spilled() {
    let triples = every_kind(12_000);
    let capped: Vec<(usize, GrafeoDB)> = CLASS_LIMITS
        .iter()
        .map(|&limit| (limit, database(&triples, Some(limit), None)))
        .collect();
    let dir = tempfile::tempdir().unwrap();
    let spilling: Vec<GrafeoDB> = CLASS_LIMITS
        .iter()
        .enumerate()
        .map(|(index, &limit)| {
            database(
                &triples,
                Some(limit),
                Some(&dir.path().join(index.to_string())),
            )
        })
        .collect();
    let mut wrong = Vec::new();
    for order in ORDERS {
        let full = unlimited(&triples, order);
        let pattern = tail(order.split(" ORDER BY").next().unwrap(), full.len());
        let sorted = tail(order, full.len());
        let Some(fits) = capped
            .iter()
            .find(|(_, db)| ordered(db, &pattern).is_ok())
            .map(|(limit, _)| *limit)
        else {
            wrong.push(format!(
                "{order}: the pattern alone fits under none of {CLASS_LIMITS:?}"
            ));
            continue;
        };
        let Some(position) = capped
            .iter()
            .position(|(limit, _)| *limit >= fits + fits / 4)
        else {
            wrong.push(format!(
                "{order}: no limit of {CLASS_LIMITS:?} is a quarter above {fits}"
            ));
            continue;
        };
        let (limit, db) = &capped[position];
        match ordered(db, &sorted) {
            Err(error) if error.starts_with("GRAFEO-S001") => {}
            other => wrong.push(format!(
                "{order}: the full sort is not past {limit} bytes, where the pattern fits: {:?}",
                other.map(|rows| rows.len())
            )),
        }
        let spilled = ordered(&spilling[position], &sorted);
        if !spilled_as(&spilled, &last_five(&full)) {
            wrong.push(format!(
                "{sorted} spilled under {limit} bytes: {spilled:?}, want the last five of the {} rows in memory",
                full.len()
            ));
        }
        let query = format!("{order} LIMIT 5 OFFSET 17");
        let want: Vec<String> = full.iter().skip(17).take(5).cloned().collect();
        match ordered(db, &query) {
            Ok(got) if got == want => {}
            other => wrong.push(format!(
                "{query} under {limit} bytes: {other:?}, want {want:?}"
            )),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The orders of the top-k test, each with the unlimited full sort as its oracle: one total
/// order (`?s` breaks every tie), one of ties only (`ex:k` has four values, so a slice is
/// decided by input order alone, which a heap that does not keep it gets wrong), and a
/// descending one over the mixed kinds.
const TOP_K_ORDERS: &[&str] = &[
    "SELECT ?s ?o WHERE { ?s ex:v ?o } ORDER BY ?o ?s",
    "SELECT ?s ?k WHERE { ?s ex:k ?k } ORDER BY ?k",
    "SELECT ?s ?o WHERE { ?s ex:v ?o } ORDER BY DESC(?o)",
];

/// The top-k equals a full sort and the slice for `k` (offset plus limit) of 0, 1 and a few,
/// with and without `OFFSET`, under a limit far below the input and with no spill path (a
/// top-k needs none). A `k` near the row count, at it or past it, outgrows the limit: without a
/// spill path it refuses as the full sort does, offsets at and past the row count included; with
/// one its kept rows and the rest of its input spill, and it answers as the slice, as it does with
/// no limit, when the slice is small (an offset near the row count). A slice of every row is a
/// result past the limit, which refuses with a spill path too (it counts while it is produced),
/// and under a raised limit is the slice.
/// In the order of ties only, the switch to the spill falls inside a run of ties.
#[test]
fn a_top_k_equals_the_full_sort_and_the_slice() {
    let triples = every_kind(6_000);
    let capped = database(&triples, Some(128 * KIB), None);
    let dir = tempfile::tempdir().unwrap();
    let capped_with_a_spill_path = database(&triples, Some(128 * KIB), Some(dir.path()));
    let raised_dir = tempfile::tempdir().unwrap();
    let raised = database(&triples, Some(16 * MIB), Some(raised_dir.path()));
    let free = database(&triples, None, None);
    let mut wrong = Vec::new();
    for order in TOP_K_ORDERS {
        let full = unlimited(&triples, order);
        let rows = full.len();
        assert_eq!(rows, 6_000, "{order}: one row per subject");
        // The oracle of ties is the input order: two databases loaded alike give the same one.
        assert_eq!(
            unlimited(&triples, order),
            full,
            "{order}: the unlimited order is one"
        );
        let slice = |limit: usize, offset: usize| -> Vec<String> {
            full.iter().skip(offset).take(limit).cloned().collect()
        };
        for (limit, offset) in [(0, 0), (0, 17), (1, 0), (5, 0), (5, 17)] {
            let query = format!("{order} LIMIT {limit} OFFSET {offset}");
            match ordered(&capped, &query) {
                Ok(got) if got == slice(limit, offset) => {}
                Ok(got) => wrong.push(format!(
                    "{query}: {} rows, want {}; first difference at {:?}",
                    got.len(),
                    limit,
                    got.iter()
                        .zip(&slice(limit, offset))
                        .position(|(a, b)| a != b)
                )),
                Err(error) => wrong.push(format!("{query}: {error}")),
            }
        }
        for (limit, offset) in [
            (1, rows - 1),
            (3, rows),
            (3, rows + 5),
            (rows, 0),
            (rows + 10, 0),
            (rows, 5),
        ] {
            let query = format!("{order} LIMIT {limit} OFFSET {offset}");
            match ordered(&capped, &query) {
                Err(error)
                    if error.starts_with("GRAFEO-S001") && error.contains("query memory limit") => {
                }
                other => wrong.push(format!(
                    "{query} under the limit: {:?}, want S001",
                    other.map(|rows| rows.len())
                )),
            }
            let spilled = ordered(&capped_with_a_spill_path, &query);
            if slice(limit, offset).len() > 5 {
                if !spilled
                    .as_ref()
                    .is_err_and(|error| error.starts_with("GRAFEO-S001"))
                {
                    wrong.push(format!(
                        "{query} under the limit with a spill path: {:?}, want S001 (the result)",
                        spilled.map(|rows| rows.len())
                    ));
                }
                // Under a raised limit the same query gives the whole slice.
                if ordered(&raised, &query).as_ref() != Ok(&slice(limit, offset)) {
                    wrong.push(format!("{query} under a raised limit: not the slice"));
                }
            } else if !spilled_as(&spilled, &slice(limit, offset)) {
                wrong.push(format!(
                    "{query} under the limit with a spill path: not the slice"
                ));
            }
            if ordered(&free, &query).as_ref() != Ok(&slice(limit, offset)) {
                wrong.push(format!("{query} without a limit: not the slice"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A full sort past the limit refuses with `GRAFEO-S001` naming the query memory limit and its
/// setting without a spill path (GQL's sort of as many rows is the reference refusal), spills
/// with one and room on it (its last five rows), and past the spill limit refuses naming that.
/// Its whole result, 20,000 rows, is past the limit alone: it refuses with the spill path too,
/// naming the query memory limit, and a higher limit lets it through (SPARQL has no streamed
/// result to read it without holding it).
#[test]
fn a_full_sort_past_the_limit_spills_or_refuses() {
    let triples = numbers(20_000);
    let order = "SELECT ?s ?o WHERE { ?s ex:v ?o } ORDER BY ?o";
    let query = &tail(order, 20_000);
    let db = database(&triples, Some(MIB), None);
    #[cfg(feature = "gql")]
    {
        let gql = db
            .execute("UNWIND range(1, 200000) AS i RETURN i ORDER BY i")
            .expect_err("GQL, no spill path: refused");
        assert_eq!(gql.error_code().as_str(), "GRAFEO-S001", "{gql}");
        assert!(gql.to_string().contains("query memory limit"), "GQL: {gql}");
    }
    assert_refused(ordered(&db, query), "no spill path");

    let dir = tempfile::tempdir().unwrap();
    let db = GrafeoDB::with_config(
        Config::in_memory()
            .with_query_memory_limit(MIB)
            .with_spill_path(dir.path())
            .with_unlimited_spill(),
    )
    .unwrap();
    db.batch_insert_rdf(triples.iter().cloned()).unwrap();
    let higher = database(&triples, Some(512 * MIB), None);
    let whole = ordered(&higher, order).expect("a higher limit lets the whole result through");
    assert_eq!(whole.len(), 20_000);
    assert_spilled(
        ordered(&db, query),
        &last_five(&whole),
        "a spill path with room",
    );
    assert_refused(
        ordered(&db, order),
        "the whole result under 1 MiB, with a spill path",
    );
    a_full_sort_past_the_spill_limit_refuses(&triples, query);
}

/// Past the spill limit a spilling sort refuses naming it, and leaves no file.
#[cfg(feature = "spill")]
fn a_full_sort_past_the_spill_limit_refuses(triples: &[Triple], query: &str) {
    let dir = tempfile::tempdir().unwrap();
    let db = GrafeoDB::with_config(
        Config::in_memory()
            .with_query_memory_limit(MIB)
            .with_spill_path(dir.path())
            .with_spill_limit(64 * KIB as u64),
    )
    .unwrap();
    db.batch_insert_rdf(triples.iter().cloned()).unwrap();
    let error = ordered(&db, query).expect_err("past the spill limit");
    assert!(error.starts_with("GRAFEO-S001"), "{error}");
    assert!(
        error.contains("spill limit"),
        "names the spill limit: {error}"
    );
    assert_eq!(files_under(dir.path()), 0, "no spill file is left");
}

/// Without spilling built in there is no spill limit to pass.
#[cfg(not(feature = "spill"))]
fn a_full_sort_past_the_spill_limit_refuses(_triples: &[Triple], _query: &str) {}
