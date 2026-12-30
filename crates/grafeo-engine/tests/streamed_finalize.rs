//! A spilled GQL sort hands its merged rows to the operators after it as it
//! makes them: a limit, a filter and an aggregate after it give the rows of
//! the same query on a database with room for the whole sort (the oracle),
//! and leave no spill file, on success and on an error. How much it holds is
//! measured in `streamed_finalize_peak.rs` (a counting allocator); that the
//! merge stops at a limit, and the pipeline's own rules, in `grafeo-core`.
//!
//! A limit directly after the sort runs as one top-k: within the query memory
//! limit it needs no spill, and past it the top-k goes on as the spilling sort
//! and a limit. The other queries here take no top-k (a filter or an aggregate
//! follows the sort) and spill: without a spill path they refuse at the query
//! memory limit.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main streamed_finalize::
//! ```

#![cfg(all(feature = "gql", feature = "spill"))]

use std::path::{Path, PathBuf};

use grafeo_common::types::Value;
use grafeo_engine::{Config, GrafeoDB};

const MIB: usize = 1024 * 1024;
const PEOPLE: i64 = 30_000;

/// 30,000 people, their ages a permutation of 0..30,000.
fn people(config: Config) -> GrafeoDB {
    let db = GrafeoDB::with_config(config).unwrap();
    let cities = ["Amsterdam", "Berlin", "Paris", "Prague", "Utrecht"];
    for i in 0..PEOPLE {
        let city = cities[usize::try_from(i % 5).unwrap()];
        db.create_node_with_props(
            &["Person"],
            [
                ("name", Value::from(format!("Person {i:05}"))),
                ("age", Value::Int64(i * 7919 % PEOPLE)),
                ("city", Value::from(city)),
            ],
        )
        .unwrap();
    }
    db
}

/// A database that spills at 1 MiB, one that cannot spill at 1 MiB, and the
/// oracle, with room for the whole sort.
struct Databases {
    spill: tempfile::TempDir,
    spilling: GrafeoDB,
    without_a_spill_path: GrafeoDB,
    oracle: GrafeoDB,
}

fn databases() -> Databases {
    let spill = tempfile::tempdir().unwrap();
    let spilling = people(
        Config::in_memory()
            .with_query_memory_limit(MIB)
            .with_spill_path(spill.path()),
    );
    Databases {
        spill,
        spilling,
        without_a_spill_path: people(Config::in_memory().with_query_memory_limit(MIB)),
        oracle: people(Config::in_memory().with_query_memory_limit(512 * MIB)),
    }
}

/// The files under `dir`, but the owner lock of a spill directory.
fn files_left(dir: &Path) -> Vec<PathBuf> {
    let mut left = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            left.extend(files_left(&path));
        } else if entry.file_name() != "owner.lock" {
            left.push(path);
        }
    }
    left
}

fn rows(db: &GrafeoDB, query: &str) -> Vec<Vec<Value>> {
    db.execute(query)
        .unwrap_or_else(|error| panic!("{query}: {error}"))
        .rows()
        .to_vec()
}

/// `query` spills on `dbs.spilling`, and gives the oracle's rows in the
/// oracle's order there, leaving no spill file.
fn assert_oracle_rows(dbs: &Databases, query: &str) {
    let refused = dbs.without_a_spill_path.execute(query);
    assert!(refused.is_err(), "{query}: spills ({refused:?})");
    let want = rows(&dbs.oracle, query);
    assert!(!want.is_empty(), "{query}");
    assert_eq!(rows(&dbs.spilling, query), want, "{query}");
    assert_eq!(
        files_left(dbs.spill.path()),
        Vec::<PathBuf>::new(),
        "{query}"
    );
}

/// A limit directly after the sort, behind an augmenting projection (the sort key is not
/// returned), runs as one top-k: a limit within the first merged chunk and one past it (3,000
/// rows, over two chunks of 2,048) keep their rows within the query memory limit, without a
/// spill path, and give the oracle's rows.
#[test]
fn a_top_k_within_the_limit_needs_no_spill() {
    let dbs = databases();
    for query in [
        "MATCH (n:Person) RETURN n.name ORDER BY n.age LIMIT 10",
        "MATCH (n:Person) RETURN n.city ORDER BY n.age DESC LIMIT 3000",
    ] {
        assert_eq!(
            rows(&dbs.without_a_spill_path, query),
            rows(&dbs.oracle, query),
            "{query}"
        );
    }
}

/// A top-k whose rows outgrow the statement's memory goes on as the spilling sort and a limit:
/// with a spill path it gives the oracle's rows in the oracle's order (ties in the order the
/// rows came, as the sort keeps them) and leaves no spill file; without one it fails with
/// `GRAFEO-S001`, as the sort does. The skip keeps the top-k's rows and leaves ten, so the
/// result, which counts against the query memory limit too, stays small.
#[test]
fn a_top_k_past_the_limit_spills_as_the_sort_does() {
    let dbs = databases();
    for query in [
        "MATCH (n:Person) RETURN n.name ORDER BY n.age SKIP 29990 LIMIT 10",
        "MATCH (n:Person) RETURN n.name ORDER BY n.age DESC SKIP 19990 LIMIT 10",
        "MATCH (n:Person) RETURN n.name ORDER BY n.city SKIP 24990 LIMIT 10",
    ] {
        let refused = dbs
            .without_a_spill_path
            .execute(query)
            .expect_err("past the query memory limit without a spill path");
        assert!(
            refused.to_string().contains("GRAFEO-S001"),
            "{query}: {refused}"
        );
        assert_oracle_rows(&dbs, query);
    }
}

/// A RETURN whose properties are read after the limit, over a sort key it gives or does not give,
/// and a RETURN over a sorted `WITH`: the sort below them spills as it does right under a RETURN
/// (#890), and the rows and their order are the oracle's. The skips go from none to nearly every
/// row, so the rows the sort keeps lie on both sides of the limit.
#[test]
fn a_sort_below_a_later_projection_spills_as_the_sort_does() {
    let dbs = databases();
    let returns = [
        "MATCH (n:Person) RETURN n.name ORDER BY n.age",
        "MATCH (n:Person) RETURN n.name AS name, n.city AS city ORDER BY n.age DESC",
        "MATCH (n:Person) RETURN n.name AS name, n.age AS age ORDER BY age",
        "MATCH (n:Person) RETURN n.name AS name, n.city AS city ORDER BY city, n.age",
    ];
    for query in returns {
        for (skip, limit) in [
            (0, 100),
            (3000, 10),
            (5000, 2000),
            (9000, 10),
            (12_000, 10),
            (20_000, 100),
            (29_995, 10),
            (30_000, 10),
        ] {
            let query = format!("{query} SKIP {skip} LIMIT {limit}");
            assert_eq!(
                rows(&dbs.spilling, &query),
                rows(&dbs.oracle, &query),
                "{query}"
            );
        }
        assert_eq!(files_left(dbs.spill.path()), Vec::<PathBuf>::new());
        assert_oracle_rows(&dbs, &format!("{query} SKIP 29990 LIMIT 10"));
    }
    for query in [
        "MATCH (n:Person) WITH n.name AS name, n.age AS age ORDER BY age SKIP 29990 RETURN upper(name) AS name",
        "MATCH (n:Person) WITH n.name AS name, n.age AS age ORDER BY age SKIP 29990 LIMIT 5 RETURN upper(name) AS name, age",
    ] {
        assert_oracle_rows(&dbs, query);
    }
}

/// Nodes, edges, paths and lists of nodes come back from the spill files as they went in.
#[test]
fn elements_below_a_later_projection_come_back_from_a_spilled_sort() {
    let dbs = databases();
    for db in [&dbs.spilling, &dbs.without_a_spill_path, &dbs.oracle] {
        for start in [0, 2000, 4000] {
            let end = start + 1999;
            db.execute(&format!(
                "UNWIND range({start}, {end}) AS i INSERT (:Stop {{name: 'Mia ' || toString(i)}})\
                 -[:NEXT {{at: (i * 7919) % 6000}}]->(:Stop {{name: 'Gus ' || toString(i)}})"
            ))
            .unwrap();
        }
    }
    let sorted = "MATCH p = (a:Stop)-[r:NEXT]->(b) WITH a, r, p, [a, b] AS l ORDER BY r.at \
                  SKIP 5950 LIMIT 40";
    for returned in [
        "a, r, p, l",
        "l, p AS path, r AS edge, size(relationships(p)) AS hops",
    ] {
        assert_oracle_rows(&dbs, &format!("{sorted} RETURN {returned}"));
    }
}

/// A plain LIMIT whose top-k outgrows the limit by its sort keys, which the RETURN does not give.
#[test]
fn a_top_k_below_a_later_projection_spills() {
    let root = tempfile::tempdir().unwrap();
    let with_bios = |config: Config| {
        let db = GrafeoDB::with_config(config).unwrap();
        for i in 0..8000_i64 {
            let bio = format!("{:05} {}", i * 7919 % 8000, "x".repeat(100));
            db.create_node_with_props(
                &["Person"],
                [("bio", Value::from(bio)), ("age", Value::Int64(i))],
            )
            .unwrap();
        }
        db
    };
    let limited = || Config::in_memory().with_query_memory_limit(MIB);
    let dbs = Databases {
        spilling: with_bios(limited().with_spill_path(root.path())),
        without_a_spill_path: with_bios(limited()),
        oracle: with_bios(Config::in_memory()),
        spill: root,
    };
    for query in [
        "MATCH (n:Person) RETURN n.age ORDER BY n.bio LIMIT 6000",
        "MATCH (n:Person) RETURN n.age AS age ORDER BY n.bio DESC LIMIT 5000",
    ] {
        assert_oracle_rows(&dbs, query);
    }
}

/// An error in the projection after the spilled rows fails the query and leaves no spill file;
/// the same error for a row the limit drops is none. So does one in the sort's input, at a row
/// that comes after the sort began to spill.
#[test]
fn an_error_after_a_spilled_sort_leaves_no_file_and_one_past_the_limit_is_none() {
    let dbs = databases();
    let query = |divisor: i64| {
        format!(
            "MATCH (n:Person) WITH n.name AS name, n.age AS age ORDER BY age SKIP 20000 LIMIT 10 \
             RETURN name, 10 / (age - {divisor}) AS x"
        )
    };
    assert!(dbs.oracle.execute(&query(20_004)).is_err());
    let error = dbs
        .spilling
        .execute(&query(20_004))
        .expect_err("a division by zero");
    assert!(!error.to_string().contains("GRAFEO-S001"), "{error}");
    assert_eq!(files_left(dbs.spill.path()), Vec::<PathBuf>::new());
    assert_oracle_rows(&dbs, &query(20_010));
    assert_oracle_rows(&dbs, &query(29_000));
    // Row 25,000 has the age 5,000
    let below = "MATCH (n:Person) WITH n.name AS name, 10 / (n.age - 5000) AS x ORDER BY name \
                 SKIP 5 LIMIT 5 RETURN upper(name) AS name, x";
    let error = dbs.spilling.execute(below).expect_err("a division by zero");
    assert!(!error.to_string().contains("GRAFEO-S001"), "{error}");
    assert_eq!(files_left(dbs.spill.path()), Vec::<PathBuf>::new());
}

/// The same through a saved plan: every call with its own parameter spills and gives the oracle's
/// rows, also after a write between two calls.
#[test]
fn a_saved_plan_with_a_sort_below_a_later_projection_spills() {
    let dbs = databases();
    let query = "MATCH (n:Person) WHERE n.age >= $from \
                 RETURN n.name AS name ORDER BY n.age SKIP 25000 LIMIT 10";
    let call = |db: &GrafeoDB, from: i64| {
        let parameters =
            std::collections::HashMap::from([("from".to_string(), Value::Int64(from))]);
        db.execute_with_params(query, parameters)
            .unwrap_or_else(|error| panic!("{from}: {error}"))
            .rows()
            .to_vec()
    };
    for from in [0, 7, 0, 4995] {
        let want = call(&dbs.oracle, from);
        assert!(!want.is_empty(), "{from}");
        assert_eq!(call(&dbs.spilling, from), want, "{from}");
        for db in [&dbs.oracle, &dbs.spilling] {
            db.execute(&format!(
                "MATCH (n:Person {{age: {}}}) SET n.name = 'Mia'",
                25_001 + from
            ))
            .unwrap();
        }
    }
    assert_eq!(files_left(dbs.spill.path()), Vec::<PathBuf>::new());
}

/// A statement that writes before or after such a sort or limit makes every change, whatever the
/// limit keeps.
#[test]
fn a_write_around_a_limit_below_a_projection_is_made_in_full() {
    let count = |db: &GrafeoDB, property: &str| {
        rows(
            db,
            &format!("MATCH (n:Person) WHERE n.{property} = 1 RETURN count(*) AS c"),
        )[0][0]
            .clone()
    };
    for (query, property, changed, given) in [
        (
            "MATCH (n:Person) SET n.a = 1 WITH n LIMIT 3 RETURN n.name AS name",
            "a",
            PEOPLE,
            3,
        ),
        (
            "MATCH (n:Person) SET n.b = 1 WITH n LIMIT 0 RETURN n.name AS name",
            "b",
            PEOPLE,
            0,
        ),
        (
            "MATCH (n:Person) SET n.c = 1 WITH n ORDER BY n.age SKIP 2 LIMIT 3 RETURN n.name AS name",
            "c",
            PEOPLE,
            3,
        ),
        (
            "MATCH (n:Person) SET n.d = 1 RETURN n.name AS name, n.age AS age ORDER BY age SKIP 2 LIMIT 3",
            "d",
            PEOPLE,
            3,
        ),
        (
            "MATCH (n:Person) WITH n ORDER BY n.age SKIP 2 LIMIT 30 SET n.e = 1 RETURN n.name AS name",
            "e",
            30,
            30,
        ),
        (
            "MATCH (n:Person) SET n.f = 1 WITH n LIMIT 1 RETURN n.f + 0 AS f",
            "f",
            PEOPLE,
            1,
        ),
        (
            "MATCH (n:Person) SET n.g = 1 RETURN n.name AS name LIMIT 0",
            "g",
            PEOPLE,
            0,
        ),
        (
            "MATCH (n:Person) SET n.h = 1 WITH n ORDER BY n.age LIMIT 0 RETURN n.name AS name",
            "h",
            PEOPLE,
            0,
        ),
        (
            "MATCH (n:Person) SET n.i = 1 RETURN n.name AS name ORDER BY n.age SKIP 1 LIMIT 0",
            "i",
            PEOPLE,
            0,
        ),
        (
            "MATCH (n:Person) INSERT (:Copy {name: n.name}) WITH n LIMIT 1 RETURN n.age + 0 AS age",
            "copies",
            PEOPLE,
            1,
        ),
        (
            "MATCH (n:Person) WITH n, n.age AS age DELETE n WITH age LIMIT 1 RETURN age + 0 AS age",
            "deleted",
            PEOPLE,
            1,
        ),
    ] {
        let db = people(Config::in_memory());
        assert_eq!(rows(&db, query).len(), given, "{query}");
        let made = match property {
            "copies" => rows(&db, "MATCH (c:Copy) RETURN count(*) AS c")[0][0].clone(),
            "deleted" => {
                let left = &rows(&db, "MATCH (n:Person) RETURN count(*) AS c")[0][0];
                Value::Int64(PEOPLE - left.as_int64().unwrap())
            }
            property => count(&db, property),
        };
        assert_eq!(made, Value::Int64(changed), "{query}");
    }
}

/// Below a `LIMIT 0` a SET, an INSERT and a DELETE are made in full, straight in the RETURN,
/// behind a `WITH`, with an `ORDER BY` and under a `count(*)`; a write that fails still fails and
/// changes nothing, and one after `LIMIT 0` has no rows to run for.
#[test]
fn a_write_below_a_limit_of_none_is_made_in_full() {
    let database = || {
        let db = GrafeoDB::new_in_memory();
        db.execute("UNWIND range(1, 5000) AS i INSERT (:P {k: i})")
            .unwrap();
        db
    };
    // Nodes left, nodes with `x`, copies.
    let state = |db: &GrafeoDB| -> Vec<i64> {
        ["(p:P)", "(p:P WHERE p.x = 1)", "(p:Copy)"]
            .iter()
            .map(|pattern| {
                rows(db, &format!("MATCH {pattern} RETURN count(*) AS c"))[0][0]
                    .as_int64()
                    .unwrap()
            })
            .collect()
    };
    for (write, want) in [
        ("SET p.x = 1", [5000, 5000, 0]),
        ("INSERT (:Copy {k: p.k})", [5000, 0, 5000]),
        ("DELETE p", [0, 0, 0]),
    ] {
        for tail in [
            "RETURN k LIMIT 0",
            "RETURN k ORDER BY k LIMIT 0",
            "RETURN k ORDER BY k SKIP 1 LIMIT 0",
            "RETURN count(*) AS c LIMIT 0",
            "WITH k LIMIT 0 RETURN k + 1 AS k",
            "WITH k ORDER BY k LIMIT 0 RETURN k + 1 AS k",
            "WITH count(*) AS c LIMIT 0 RETURN c + 1 AS c",
        ] {
            let db = database();
            let query = format!("MATCH (p:P) WITH p, p.k AS k {write} {tail}");
            assert!(rows(&db, &query).is_empty(), "{query}");
            assert_eq!(state(&db), want, "{query}");
        }
    }
    for query in [
        "MATCH (p:P) CALL (p) { SET p.x = 1 RETURN p.k AS k } RETURN k LIMIT 0",
        "MATCH (p:P) CALL (p) { SET p.x = 1 RETURN p.k AS k LIMIT 0 } RETURN k",
        "MATCH (p:P) CALL (p) { SET p.x = 1 RETURN p.k AS k } WITH k LIMIT 0 RETURN k + 1 AS k",
    ] {
        let db = database();
        assert!(rows(&db, query).is_empty(), "{query}");
        assert_eq!(state(&db), [5000, 5000, 0], "{query}");
    }
    let db = database();
    let failing = "MATCH (p:P) SET p.x = 1 / (p.k - 3) RETURN p.k LIMIT 0";
    assert!(db.execute(failing).is_err(), "the write itself fails");
    assert_eq!(state(&db), [5000, 0, 0], "{failing}");
    let after = "MATCH (p:P) WITH p LIMIT 0 INSERT (:Copy {k: p.k})";
    db.execute(after).unwrap();
    assert_eq!(state(&db), [5000, 0, 0], "{after}");
}

/// A procedure that writes runs for every row below a `LIMIT 0`, alone, under a projection and
/// under a sort.
#[test]
fn a_procedure_that_writes_runs_below_a_limit_of_none() {
    for tail in [
        "RETURN done LIMIT 0",
        "WITH done LIMIT 0 RETURN done + 1 AS x",
        "WITH n ORDER BY n.i LIMIT 0 RETURN n.i AS i",
        "RETURN n.i AS i ORDER BY i SKIP 1 LIMIT 0",
    ] {
        let db = GrafeoDB::new_in_memory();
        for statement in [
            "UNWIND range(1, 2100) AS i INSERT (:W {i: i})",
            "INSERT (:Hub {v: 0})",
            "CREATE PROCEDURE inc() RETURNS (done INTEGER) AS \
             { MATCH (h:Hub) SET h.v = h.v + 1 RETURN 1 AS done }",
        ] {
            db.execute(statement).unwrap();
        }
        let query = format!("MATCH (n:W) CALL inc() YIELD done {tail}");
        assert!(rows(&db, &query).is_empty(), "{query}");
        let made = &rows(&db, "MATCH (h:Hub) RETURN h.v AS v")[0][0];
        assert_eq!(made, &Value::Int64(2100), "{query}");
    }
}

/// A stream whose sort or top-k outgrows the query memory limit goes on in the spilling sort
/// too, and one that is dropped after its first row leaves no file.
#[test]
fn a_streamed_sort_below_a_projection_spills() {
    let dbs = databases();
    for query in [
        "MATCH (n:Person) WITH n ORDER BY n.name, n.city, n.age LIMIT 20000 RETURN n.age AS age",
        "MATCH (n:Person) RETURN n.age AS age ORDER BY n.name, n.city LIMIT 20000",
        "MATCH (n:Person) RETURN n.age AS age, n.name AS name ORDER BY name, n.city LIMIT 20000",
        "MATCH (n:Person) WITH n ORDER BY n.city, n.name RETURN n.age AS age",
        "MATCH (n:Person) RETURN n.age AS age ORDER BY n.city SKIP 10 LIMIT 29000",
    ] {
        let ages = |db: &GrafeoDB| -> Vec<Value> {
            db.execute_streaming(query)
                .unwrap()
                .into_row_iter()
                .map(|row| row.unwrap_or_else(|error| panic!("{query}: {error}"))[0].clone())
                .collect()
        };
        assert_eq!(ages(&dbs.spilling), ages(&dbs.oracle), "{query}");
        let mut rows = dbs
            .spilling
            .execute_streaming(query)
            .unwrap()
            .into_row_iter();
        assert!(rows.next().unwrap().is_ok(), "{query}");
        drop(rows);
        assert_eq!(
            files_left(dbs.spill.path()),
            Vec::<PathBuf>::new(),
            "{query}"
        );
    }
}

/// In an open transaction the sort reads the transaction's own writes, and at an older epoch the
/// values of that epoch, spilled as in memory.
#[test]
fn a_spilled_sort_below_a_projection_reads_its_own_view() {
    let query = "MATCH (n:Person) RETURN n.name AS name ORDER BY n.age SKIP 29990 LIMIT 10";
    let spill = tempfile::tempdir().unwrap();
    let db = people(
        Config::in_memory()
            .with_query_memory_limit(MIB)
            .with_spill_path(spill.path())
            .with_history_retention(grafeo_engine::HistoryRetention::Forever),
    );
    let before = rows(&db, query);
    let epoch = db.current_epoch();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session
        .execute("MATCH (n:Person {age: 29995}) SET n.name = 'Mia'")
        .unwrap();
    let mut changed = before.clone();
    changed[5] = vec![Value::from("Mia")];
    assert_eq!(
        session.execute(query).unwrap().rows(),
        changed,
        "its own write"
    );
    assert_eq!(
        rows(&db, query),
        before,
        "another session, before the commit"
    );
    session.commit().unwrap();
    assert_eq!(rows(&db, query), changed, "after the commit");
    let old = db.execute_at_epoch(query, epoch).unwrap();
    assert_eq!(old.rows(), before, "the older epoch");
}

/// A column that holds a node, an edge and a number keeps each value's kind through a projection
/// over a sort, alone and with a LIMIT or a DISTINCT above it.
#[test]
fn a_column_of_several_kinds_keeps_them_below_a_limit_and_a_distinct() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:Person {name: 'Vincent'})-[:KNOWS {since: 1994}]->(:Person {name: 'Jules'})",
    )
    .unwrap();
    let mixed = "MATCH (a:Person)-[e:KNOWS]->(b:Person) \
                 UNWIND [[3, a], [1, e], [4, 7], [2, b], [5, 'Mia']] AS pair \
                 WITH pair[1] AS x, pair[0] AS k ORDER BY k";
    let all = rows(&db, &format!("{mixed} RETURN x, k"));
    let kinds: Vec<&str> = all
        .iter()
        .map(|row| match &row[0] {
            Value::Map(record) => {
                let text = format!("{record:?}");
                ["Vincent", "Jules", "1994"]
                    .into_iter()
                    .find(|part| text.contains(part))
                    .unwrap()
            }
            Value::Int64(7) => "7",
            Value::String(name) if name.as_str() == "Mia" => "Mia",
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(kinds, ["1994", "Jules", "Vincent", "7", "Mia"]);
    for (tail, want) in [
        ("RETURN x, k LIMIT 3", &all[..3]),
        ("SKIP 1 LIMIT 3 RETURN x, k", &all[1..4]),
        ("LIMIT 4 RETURN x, k SKIP 1", &all[1..4]),
        ("RETURN DISTINCT x, k", &all[..]),
        ("LIMIT 4 RETURN DISTINCT x, k", &all[..4]),
    ] {
        assert_eq!(rows(&db, &format!("{mixed} {tail}")), want, "{tail}");
    }
}

/// A filter and an aggregate after a spilled sort: the filter's rows in the
/// sort's order, the groups in the order the sort first gives them.
#[test]
fn a_spilled_sort_then_a_filter_or_an_aggregate_gives_the_oracle_rows() {
    let dbs = databases();
    for query in [
        "MATCH (n:Person) WITH n.name AS name, n.age AS age ORDER BY age WHERE age % 1000 = 0 RETURN name, age",
        "MATCH (n:Person) WITH n.city AS c, n.age AS a ORDER BY a RETURN c, count(*) AS k",
    ] {
        assert_oracle_rows(&dbs, query);
    }
}

/// A filter after a spilled sort that fails part way through the merged
/// rows (a division by zero at age 20,000) fails the query and leaves no
/// spill file.
#[test]
fn a_spilled_sort_then_a_failing_filter_leaves_no_file() {
    let dbs = databases();
    let query = "MATCH (n:Person) WITH n.name AS name, n.age AS age ORDER BY age \
                 WHERE 1 / (age - 20000) <= 1 RETURN name";
    assert!(dbs.oracle.execute(query).is_err(), "the oracle fails too");
    let error = dbs.spilling.execute(query).expect_err("division by zero");
    assert_eq!(
        files_left(dbs.spill.path()),
        Vec::<PathBuf>::new(),
        "{error}"
    );
}

/// A stop does not lose the rows that came with it: a limit that hands on its
/// last rows and stops in the same push, followed by a `DISTINCT`, still gives
/// those rows. The oracle is the same limit without the `DISTINCT`, made
/// distinct here.
#[test]
fn a_limit_before_a_distinct_keeps_the_rows_it_stopped_with() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    for i in 0..50 {
        session
            .execute(&format!(
                "INSERT (:Person {{name: 'Mia {i}', age: {}}})",
                i % 7
            ))
            .unwrap();
    }
    let limited = rows(&db, "MATCH (n:Person) WITH n.age AS a LIMIT 10 RETURN a");
    assert_eq!(limited.len(), 10, "the limit alone");
    let mut want: Vec<String> = limited.iter().map(|row| format!("{row:?}")).collect();
    want.sort();
    want.dedup();
    let mut got: Vec<String> = rows(
        &db,
        "MATCH (n:Person) WITH n.age AS a LIMIT 10 RETURN DISTINCT a",
    )
    .iter()
    .map(|row| format!("{row:?}"))
    .collect();
    got.sort();
    assert_eq!(got, want, "the distinct values of the limited rows");
}

/// The same in Cypher: `WITH ... LIMIT` followed by `RETURN DISTINCT` keeps the
/// rows the limit stopped with.
#[cfg(feature = "cypher")]
#[test]
fn a_cypher_limit_before_a_distinct_keeps_the_rows_it_stopped_with() {
    let db = GrafeoDB::new_in_memory();
    for i in 0..50 {
        db.execute_cypher(&format!(
            "CREATE (:Person {{name: 'Mia {i}', age: {}}})",
            i % 7
        ))
        .unwrap();
    }
    let cypher_rows = |query: &str| -> Vec<String> {
        db.execute_cypher(query)
            .unwrap_or_else(|error| panic!("{query}: {error}"))
            .rows()
            .iter()
            .map(|row| format!("{row:?}"))
            .collect()
    };
    let mut want = cypher_rows("MATCH (n:Person) WITH n.age AS a LIMIT 10 RETURN a");
    assert_eq!(want.len(), 10, "the limit alone");
    want.sort();
    want.dedup();
    let mut got = cypher_rows("MATCH (n:Person) WITH n.age AS a LIMIT 10 RETURN DISTINCT a");
    got.sort();
    assert_eq!(got, want, "the distinct values of the limited rows");
}
