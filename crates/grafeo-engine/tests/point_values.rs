//! A point (#534) in queries: a pruned read, an index and a filter answer as
//! the same comparison over plain values does, spilled groups keep equal
//! points together, `min`, `max`, `sum`, `avg` and `MERGE` take a point as
//! decided, and `POINT` is a type for `IS TYPED`, a procedure's parameter and
//! `schema()`, while type DDL refuses it.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main point_values::
//! ```

#![cfg(feature = "gql")]

use std::collections::HashMap;

use grafeo_common::types::{Crs, Point, Value};
use grafeo_engine::database::QueryResult;
use grafeo_engine::{GrafeoDB, SchemaInfo};

fn wgs(longitude: f64, latitude: f64) -> Value {
    Value::Point(Point::wgs84(longitude, latitude).unwrap())
}

fn flat(x: f64, y: f64) -> Value {
    Value::Point(Point::cartesian(x, y).unwrap())
}

fn params<const N: usize>(pairs: [(&str, Value); N]) -> HashMap<String, Value> {
    pairs
        .into_iter()
        .map(|(name, value)| (name.to_string(), value))
        .collect()
}

fn rows(result: grafeo_common::utils::error::Result<QueryResult>) -> Vec<Vec<Value>> {
    result.unwrap().rows().to_vec()
}

/// Reads over stored columns against the same comparison over a list of the
/// same values, which no index, zone map or chunk statistic touches.
#[cfg(all(feature = "cypher", feature = "grafeo-file", feature = "wal"))]
mod pruning {
    use super::*;

    use grafeo_engine::Config;

    /// Long enough that each run of one kind fills column chunks of its own.
    const RUN: usize = 2_500;

    #[allow(
        clippy::cast_precision_loss,
        reason = "`i` is below RUN, far under 2^53"
    )]
    fn nth_point(i: usize) -> Value {
        flat(i as f64, -1.0)
    }

    fn run(value: impl Fn(usize) -> Value) -> impl Iterator<Item = Value> {
        (0..RUN).map(value)
    }

    fn int(i: usize) -> Value {
        Value::Int64(i64::try_from(i).unwrap())
    }

    /// The values of the column `v`, one per item.
    fn columns() -> Vec<(&'static str, Vec<Value>)> {
        vec![
            ("one point", vec![wgs(4.9041, 52.3676)]),
            ("points only", run(nth_point).collect()),
            (
                "runs of integers, points, strings and nulls",
                run(int)
                    .chain(run(nth_point))
                    .chain(run(|i| Value::from(format!("stop {i:04}"))))
                    .chain(run(|_| Value::Null))
                    .chain(run(int))
                    .collect(),
            ),
            (
                "points among integers, strings and nulls",
                run(|i| match i % 5 {
                    0 => nth_point(i),
                    1 => int(i),
                    2 => Value::from(format!("stop {i:04}")),
                    3 => Value::Null,
                    _ => wgs(4.9041, 52.3676),
                })
                .collect(),
            ),
        ]
    }

    const FILTERS: [&str; 8] = [
        "V = $probe",
        "V <> $probe",
        "V < $probe",
        "V <= $probe",
        "V > $probe",
        "V >= $probe",
        "V IN [$probe, 7]",
        "NOT V IN [$probe, 7]",
    ];

    fn probes() -> Vec<Value> {
        vec![
            nth_point(17),
            flat(-5.0, -5.0),
            wgs(4.9041, 52.3676),
            Value::Int64(17),
            Value::from("stop 0017"),
        ]
    }

    /// Every filter with every probe, in both languages, over the items `k`
    /// with their values `v`, against the same filter over `values`.
    fn assert_reads(db: &GrafeoDB, values: &[Value], case: &str) {
        let pairs = Value::List(
            values
                .iter()
                .enumerate()
                .map(|(k, v)| Value::List(vec![int(k), v.clone()].into()))
                .collect::<Vec<_>>()
                .into(),
        );
        for filter in FILTERS {
            let stored = format!(
                "MATCH (n:Item) WHERE {} RETURN n.k AS k ORDER BY k",
                filter.replace('V', "n.v")
            );
            let listed = format!(
                "UNWIND $pairs AS pair WITH pair[0] AS k, pair[1] AS v WHERE {} \
                 RETURN k ORDER BY k",
                filter.replace('V', "v")
            );
            for probe in probes() {
                let with = || params([("probe", probe.clone()), ("pairs", pairs.clone())]);
                assert_eq!(
                    rows(db.execute_with_params(&stored, with())),
                    rows(db.execute_with_params(&listed, with())),
                    "GQL, {case}: {filter} with {probe}"
                );
                assert_eq!(
                    rows(db.execute_cypher_with_params(&stored, with())),
                    rows(db.execute_cypher_with_params(&listed, with())),
                    "Cypher, {case}: {filter} with {probe}"
                );
            }
        }
    }

    fn insert_items(db: &GrafeoDB, values: &[Value]) {
        let session = db.session();
        session.execute("START TRANSACTION").unwrap();
        for (k, v) in values.iter().enumerate() {
            session
                .execute_with_params(
                    "INSERT (:Item {k: $k, v: $v})",
                    params([("k", int(k)), ("v", v.clone())]),
                )
                .unwrap();
        }
        session.execute("COMMIT").unwrap();
    }

    /// The reads of `values` as written, with an index, and after a reopen
    /// with the index and without it.
    fn assert_in_every_state(values: &[Value], case: &str, write: impl FnOnce(&GrafeoDB)) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("items.grafeo");
        let open = || GrafeoDB::with_config(Config::persistent(&path)).unwrap();

        let db = open();
        write(&db);
        assert_reads(&db, values, &format!("{case}, as written"));
        db.create_property_index("v").unwrap();
        assert_reads(&db, values, &format!("{case}, indexed"));
        db.close().unwrap();
        drop(db);

        let db = open();
        assert_reads(&db, values, &format!("{case}, indexed and reopened"));
        assert!(db.drop_property_index("v").unwrap());
        assert_reads(&db, values, &format!("{case}, reopened"));
    }

    #[test]
    fn stored_points_filter_as_plain_values_do() {
        for (case, values) in columns() {
            assert_in_every_state(&values, case, |db| insert_items(db, &values));
        }
    }

    /// The bounds of a column go stale when its least and its greatest value
    /// change kind: the point that replaces a number, and the number that
    /// replaces a point, are both found.
    #[test]
    fn an_extreme_overwritten_across_kinds_is_still_found() {
        let mut values: Vec<Value> = run(int).chain(run(nth_point)).collect();
        let overwritten = [
            (0, nth_point(17)),
            (RUN - 1, flat(-5.0, -5.0)),
            (RUN, Value::Int64(-1)),
            (2 * RUN - 1, Value::Int64(1_000_000)),
        ];
        let before = values.clone();
        for (k, v) in &overwritten {
            values[*k] = v.clone();
        }
        assert_in_every_state(&values, "overwritten extremes", |db| {
            insert_items(db, &before);
            for (k, v) in overwritten {
                db.execute_with_params(
                    "MATCH (n:Item {k: $k}) SET n.v = $v",
                    params([("k", int(k)), ("v", v)]),
                )
                .unwrap();
            }
        });
    }
}

/// `-0.0` and `0.0` are one coordinate, also for groups that spill and are
/// compared again when they are read back.
#[cfg(feature = "spill")]
#[test]
fn spilled_groups_keep_equal_points_together() {
    use grafeo_common::memory::buffer::{MemoryRegion, PressureLevel};
    use grafeo_engine::Config;

    const POINTS: i32 = 1024;
    const ROUNDS: i64 = 11;

    let spill_root = tempfile::tempdir().unwrap();
    let db = GrafeoDB::with_config(
        Config::in_memory()
            .with_memory_limit(64 * 1024 * 1024)
            .with_spill_path(spill_root.path())
            .without_query_timeout(),
    )
    .unwrap();
    let manager = db.buffer_manager();
    let _pressure = manager
        .try_allocate(
            manager.config().budget * 9 / 10,
            MemoryRegion::ExecutionBuffers,
        )
        .unwrap();
    assert_eq!(manager.pressure_level(), PressureLevel::High);

    let listed: Vec<Value> = (0..ROUNDS)
        .flat_map(|_| (0..POINTS).flat_map(|i| [flat(0.0, f64::from(i)), flat(-0.0, f64::from(i))]))
        .collect();
    let given = params([("rows", Value::List(listed.into()))]);
    let groups = rows(db.execute_with_params(
        "UNWIND $rows AS p RETURN p, count(*) AS c ORDER BY p",
        given.clone(),
    ));
    let expected: Vec<Vec<Value>> = (0..POINTS)
        .map(|i| vec![flat(0.0, f64::from(i)), Value::Int64(2 * ROUNDS)])
        .collect();
    assert_eq!(groups, expected);
    assert_eq!(
        rows(db.execute_with_params("UNWIND $rows AS p RETURN count(DISTINCT p) AS d", given)),
        [[Value::Int64(POINTS.into())]]
    );
}

/// `min` and `max` take a point by the sort order, as they do a map;
/// `sum` and `avg` are for numbers and fail.
#[test]
fn aggregates_over_points() {
    let db = GrafeoDB::new_in_memory();
    let points = Value::List(vec![flat(1.0, 2.0), wgs(13.405, 52.52), wgs(4.9041, 52.3676)].into());
    assert_eq!(
        rows(db.execute_with_params(
            "UNWIND $points AS p RETURN min(p) AS least, max(p) AS greatest, count(p) AS n",
            params([("points", points.clone())]),
        )),
        [[wgs(4.9041, 52.3676), flat(1.0, 2.0), Value::Int64(3)]]
    );
    for aggregate in ["sum", "avg"] {
        let result = db.execute_with_params(
            &format!("UNWIND $points AS p RETURN {aggregate}(p) AS n"),
            params([("points", points.clone())]),
        );
        assert!(result.is_err(), "{aggregate}: {result:?}");
    }
}

/// A column of every kind sorts by kind: a point after every other one but the numbers, with
/// nodes and edges after the maps. They arrive turned around and rotated.
#[test]
fn a_point_sorts_between_the_other_kinds_and_the_numbers() {
    use grafeo_common::types::{Date, Duration, Time, Timestamp, ZonedDatetime};

    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:A)-[:K]->(:B)").unwrap();
    let noon = Time::from_hms(12, 0, 0).unwrap();
    let start = Timestamp::from_secs(0);
    let given = params([
        ("map", Value::Map(std::sync::Arc::default())),
        ("vector", Value::Vector(vec![1.0_f32, 2.0].into())),
        (
            "zoned_datetime",
            Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(start, 3600)),
        ),
        // Later than the zoned one: a sort compares the two as instants.
        ("datetime", Value::Timestamp(Timestamp::from_secs(60))),
        ("date", Value::Date(Date::from_ymd(2024, 1, 15).unwrap())),
        ("zoned_time", Value::Time(noon.with_offset(3600))),
        ("time", Value::Time(noon)),
        ("duration", Value::Duration(Duration::new(1, 0, 0))),
        ("bytes", Value::Bytes(vec![1_u8, 2].into())),
        ("berlin", wgs(13.405, 52.52)),
        ("corner", flat(1.0, 2.0)),
    ]);
    let mut kinds = [
        "$map",
        "a",
        "r",
        "[1]",
        "p",
        "$vector",
        "$zoned_datetime",
        "$datetime",
        "$date",
        "$zoned_time",
        "$time",
        "$duration",
        "$bytes",
        "'text'",
        "true",
        "$berlin",
        "$corner",
        "1",
    ];
    // As text: a path out of a mixed list holds its nodes and edges by id (fix in 0.6.4).
    let read = |tail: &str| -> Vec<String> {
        rows(db.execute_with_params(
            &format!("MATCH p = (a:A)-[r:K]->(:B) {tail}"),
            given.clone(),
        ))
        .iter()
        .map(|row| format!("{row:?}"))
        .collect()
    };
    let ascending: Vec<String> = kinds
        .iter()
        .flat_map(|kind| read(&format!("RETURN {kind} AS x")))
        .collect();
    assert_eq!(ascending.len(), kinds.len());
    let last_three: Vec<String> = ascending.iter().rev().take(3).cloned().collect();
    kinds.reverse();
    for rotation in 0..kinds.len() {
        kinds.rotate_left(1);
        let sorted = |order: &str| {
            let items = kinds.join(", ");
            read(&format!(
                "UNWIND [{items}] AS x WITH x ORDER BY x {order} RETURN x"
            ))
        };
        assert_eq!(sorted(""), ascending, "rotation {rotation}");
        assert_eq!(sorted("DESC LIMIT 3"), last_three, "rotation {rotation}");
    }
}

/// `MERGE` finds the node whose point is equal, and creates one for a point
/// of another system with the same numbers.
#[test]
fn merge_matches_a_point_by_value() {
    let db = GrafeoDB::new_in_memory();
    for at in [wgs(1.0, 0.0), wgs(1.0, -0.0), flat(1.0, 0.0), wgs(1.0, 0.0)] {
        db.execute_with_params("MERGE (:Place {at: $at})", params([("at", at)]))
            .unwrap();
    }
    assert_eq!(
        rows(db.execute("MATCH (p:Place) RETURN p.at AS at ORDER BY at")),
        [[wgs(1.0, 0.0)], [flat(1.0, 0.0)]]
    );
}

#[test]
fn is_typed_point() {
    let db = GrafeoDB::new_in_memory();
    assert_eq!(
        rows(db.execute_with_params(
            "RETURN $p IS TYPED POINT AS point, $p IS TYPED ANY AS any, $p IS TYPED MAP AS map, \
             $m IS TYPED POINT AS a_map, null IS TYPED POINT AS a_null, \
             $p IS NOT TYPED point AS not_point",
            params([
                ("p", wgs(4.9041, 52.3676)),
                ("m", Value::Map(std::sync::Arc::default())),
            ]),
        )),
        [[true, true, false, false, false, false].map(Value::Bool)]
    );
    let error = db
        .execute("RETURN [] IS TYPED LIST<POINT> AS points")
        .unwrap_err()
        .to_string();
    assert!(error.contains("is not a property type"), "{error}");
}

/// The catalog cannot check a `POINT` property yet, so a declaration is
/// refused and leaves nothing behind.
#[test]
fn type_ddl_refuses_point() {
    let db = GrafeoDB::new_in_memory();
    db.execute("CREATE NODE TYPE Stop (name STRING)").unwrap();
    db.execute("CREATE EDGE TYPE LEG (minutes INT64)").unwrap();
    let catalog = |db: &GrafeoDB| -> Vec<Vec<Vec<Value>>> {
        ["SHOW NODE TYPES", "SHOW EDGE TYPES", "SHOW GRAPH TYPES"]
            .map(|query| rows(db.execute(query)))
            .into()
    };
    let before = catalog(&db);
    for type_name in ["POINT", "point", "LIST<POINT>"] {
        for statement in [
            format!("CREATE NODE TYPE Place (at {type_name})"),
            format!("CREATE EDGE TYPE NEAR (at {type_name})"),
            format!("ALTER NODE TYPE Stop ADD at {type_name}"),
            format!("ALTER EDGE TYPE LEG ADD at {type_name}"),
            format!("CREATE GRAPH TYPE places (NODE TYPE Place (at {type_name}))"),
            format!("CREATE GRAPH TYPE routes ((:Place {{at {type_name}}}))"),
        ] {
            let error = db
                .execute(&statement)
                .expect_err(&statement)
                .to_string()
                .to_uppercase();
            assert!(
                error.contains("'POINT' IS NOT A PROPERTY TYPE"),
                "{statement}: {error}"
            );
        }
        #[cfg(feature = "cypher")]
        {
            let statement =
                format!("ALTER CURRENT GRAPH TYPE SET {{ (:Place {{at :: {type_name}}}) }}");
            assert!(db.execute_cypher(&statement).is_err(), "{statement}");
        }
    }
    assert_eq!(catalog(&db), before);
}

/// A procedure's `POINT` parameter takes a point or a null; it took any
/// value, as a type name the catalog does not know does.
#[test]
fn a_point_parameter_of_a_procedure_is_checked() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "CREATE PROCEDURE echo(loc POINT) RETURNS (at POINT) AS { \
         MATCH (o:One) RETURN $loc AS at }",
    )
    .unwrap();
    db.execute("INSERT (:One)").unwrap();
    let call = |value: Value| {
        db.execute_with_params(
            "CALL echo($value) YIELD at RETURN at",
            params([("value", value)]),
        )
    };
    for taken in [wgs(4.9041, 52.3676), flat(1.0, 2.0), Value::Null] {
        assert_eq!(rows(call(taken.clone())), [[taken]]);
    }
    for refused in [
        Value::Int64(3),
        Value::from("point({srid: 7203, x: 1.0, y: 2.0})"),
        Value::Map(std::sync::Arc::default()),
        Value::List(vec![flat(1.0, 2.0)].into()),
    ] {
        let error = call(refused.clone()).unwrap_err().to_string();
        assert!(
            error.contains("argument 'loc' of procedure 'echo'") && error.contains("not POINT"),
            "{refused}: {error}"
        );
    }
}

#[test]
fn the_schema_names_points() {
    let db = GrafeoDB::new_in_memory();
    db.execute_with_params(
        "INSERT (a:Place {at: $at, seen: $at})-[:NEAR {via: $at}]->(:Place {at: $at, seen: 3})",
        params([(
            "at",
            Value::Point(Point::new(Crs::Wgs84_3d, 6.8652, 45.8326, Some(4808.0)).unwrap()),
        )]),
    )
    .unwrap();
    let SchemaInfo::Lpg(schema) = db.schema().unwrap() else {
        panic!("expected an LPG schema");
    };
    let types = |properties: &[grafeo_engine::admin::PropertyInfo]| -> Vec<(String, Vec<String>)> {
        properties
            .iter()
            .map(|property| (property.name.clone(), property.types.clone()))
            .collect()
    };
    assert_eq!(
        types(&schema.labels[0].properties),
        [
            ("at".to_string(), vec!["POINT".to_string()]),
            (
                "seen".to_string(),
                vec!["INT64".to_string(), "POINT".to_string()]
            ),
        ]
    );
    assert_eq!(
        types(&schema.edge_types[0].properties),
        [("via".to_string(), vec!["POINT".to_string()])]
    );
}
