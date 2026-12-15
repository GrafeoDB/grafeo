//! The point functions (#534): `point`, `distance` and `withinBBox` in GQL and
//! Cypher, Cypher's dotted names, and the components a point has (`p.x`).
//! Expected distances come from fixed anchors and from a formula that is not
//! the engine's.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main point_functions::
//! ```

#![cfg(all(feature = "gql", feature = "cypher", feature = "spatial"))]

use std::collections::HashMap;
use std::f64::consts::PI;

use grafeo_common::types::{Crs, Point, Value};
use grafeo_engine::GrafeoDB;

const EARTH_RADIUS_METRES: f64 = 6_371_008.8;

/// Each language with the spellings of `distance` it takes.
const DISTANCE: [(&str, &str); 4] = [
    ("gql", "distance"),
    ("cypher", "distance"),
    ("cypher", "point.distance"),
    ("cypher", "Point.DISTANCE"),
];

/// Each language with the spellings of `withinBBox` it takes.
const WITHIN_BBOX: [(&str, &str); 3] = [
    ("gql", "withinBBox"),
    ("cypher", "withinBBox"),
    ("cypher", "point.withinBBox"),
];

fn wgs(longitude: f64, latitude: f64) -> Value {
    Value::Point(Point::wgs84(longitude, latitude).unwrap())
}

fn wgs3(longitude: f64, latitude: f64, height: f64) -> Value {
    Value::Point(Point::new(Crs::Wgs84_3d, longitude, latitude, Some(height)).unwrap())
}

fn flat(x: f64, y: f64) -> Value {
    Value::Point(Point::cartesian(x, y).unwrap())
}

fn flat3(x: f64, y: f64, z: f64) -> Value {
    Value::Point(Point::new(Crs::Cartesian3d, x, y, Some(z)).unwrap())
}

fn params<const N: usize>(pairs: [(&str, Value); N]) -> HashMap<String, Value> {
    pairs
        .into_iter()
        .map(|(name, value)| (name.to_string(), value))
        .collect()
}

/// The one value `RETURN expression` gives, or the error's text.
fn evaluate(
    language: &str,
    expression: &str,
    params: HashMap<String, Value>,
) -> Result<Value, String> {
    let db = GrafeoDB::new_in_memory();
    db.execute_language(&format!("RETURN {expression} AS v"), language, Some(params))
        .map(|result| {
            assert_eq!(result.rows().len(), 1, "{language}: {expression}");
            result.rows()[0][0].clone()
        })
        .map_err(|error| error.to_string())
}

fn value(language: &str, expression: &str, params: HashMap<String, Value>) -> Value {
    evaluate(language, expression, params)
        .unwrap_or_else(|error| panic!("{language}: {expression}: {error}"))
}

fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<Value>> {
    db.execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language}: {query}: {error}"))
        .rows()
        .to_vec()
}

fn float(value: &Value) -> f64 {
    let Value::Float64(number) = value else {
        panic!("{value:?} is no float");
    };
    *number
}

// ── point(map) ─────────────────────────────────────────────────────────

#[test]
fn point_reads_its_system_from_the_keys() {
    let cases = [
        (
            "point({longitude: 4.9041, latitude: 52.3676})",
            wgs(4.9041, 52.3676),
        ),
        (
            "point({latitude: 52.3676, longitude: 4.9041, height: 12})",
            wgs3(4.9041, 52.3676, 12.0),
        ),
        ("point({x: 1, y: -2.5})", flat(1.0, -2.5)),
        ("point({x: 1, y: 2, z: 3})", flat3(1.0, 2.0, 3.0)),
        ("POINT({x: 1.0, y: 2.0, crs: 'cartesian'})", flat(1.0, 2.0)),
        ("point({x: 1.0, y: 2.0, srid: 7203})", flat(1.0, 2.0)),
        (
            "point({longitude: 1, latitude: 2, crs: 'WGS-84', srid: 4326})",
            wgs(1.0, 2.0),
        ),
        (
            "point({longitude: 1, latitude: 2, height: 3, srid: 4979})",
            wgs3(1.0, 2.0, 3.0),
        ),
        // `x`, `y` and `z` in the system named
        (
            "point({x: 4.9041, y: 52.3676, srid: 4326})",
            wgs(4.9041, 52.3676),
        ),
        ("point({x: 1, y: -2, crs: 'wgs-84'})", wgs(1.0, -2.0)),
        (
            "point({x: 1, y: 2, z: 3, crs: 'wgs-84-3d', srid: 4979})",
            wgs3(1.0, 2.0, 3.0),
        ),
    ];
    for language in ["gql", "cypher"] {
        for (expression, expected) in &cases {
            assert_eq!(
                value(language, expression, params([])),
                *expected,
                "{language}: {expression}"
            );
        }
    }
}

/// The text of a point, run as a query, gives that point.
#[test]
fn the_text_of_a_point_reads_back_as_the_point() {
    for (x, y, z) in [
        (4.9041, 52.3676, 12.0),
        (-74.006, -33.8688, -0.5),
        (0.0, 0.0, 1e300),
        (4.9041_f64.next_up(), 1e-7, 1e-300),
        ((-180.0_f64).next_up(), 90.0_f64.next_down(), 0.1 + 0.2),
    ] {
        for crs in Crs::ALL {
            let point = Point::new(crs, x, y, crs.is_3d().then_some(z)).unwrap();
            for language in ["gql", "cypher"] {
                assert_eq!(
                    value(language, &point.to_string(), params([])),
                    Value::Point(point),
                    "{language}: {point}"
                );
            }
        }
    }
    // Cartesian coordinates have no bounds.
    for point in [flat(1e300, -1e300), flat3(-1e300, 1e16, 1.0)] {
        for language in ["gql", "cypher"] {
            let text = point.to_string();
            assert_eq!(value(language, &text, params([])), point, "{language}");
        }
    }
}

#[test]
fn point_of_a_null_or_with_a_null_is_null() {
    for language in ["gql", "cypher"] {
        for expression in [
            "point(null)",
            "point({x: null, y: 1})",
            "point({longitude: 4.9, latitude: null})",
            "point({longitude: 4.9, latitude: 52.4, height: null})",
            "point({x: 1, y: 2, crs: null})",
            "point({x: null, y: 52.4, srid: 4326})",
        ] {
            assert_eq!(
                value(language, expression, params([])),
                Value::Null,
                "{language}: {expression}"
            );
        }
    }
}

#[test]
fn a_point_that_cannot_be_is_an_error_that_names_the_reason() {
    let cases = [
        ("point({x: 1})", "`y`"),
        ("point({latitude: 52.4})", "`longitude`"),
        ("point({})", "longitude"),
        ("point({x: 1, latitude: 2})", "latitude"),
        ("point({longitude: 4.9, latitudes: 52.4})", "`latitudes`"),
        ("point({x: 181, y: 2, crs: 'wgs-84'})", "longitude 181"),
        ("point({x: 1, y: 2, srid: 4979})", "`z`"),
        ("point({x: 1, y: 2, z: 3, srid: 4326})", "`z`"),
        (
            "point({longitude: 1, latitude: 2, crs: 'cartesian'})",
            "cartesian",
        ),
        ("point({x: 1, y: 2, crs: 'wgs-84', srid: 7203})", "wgs-84"),
        ("point({x: 1, y: 2, crs: 'mercator'})", "mercator"),
        ("point({x: 1, y: 2, srid: 3857})", "3857"),
        ("point({longitude: 1, latitude: 2, srid: 4979})", "`height`"),
        ("point({longitude: 4.9, latitude: 90.5})", "90.5"),
        ("point({longitude: -180.5, latitude: 0})", "-180.5"),
        ("point({x: 'one', y: 2})", "`x`"),
        ("point({x: 1, y: $nan})", "`y`"),
        ("point({x: 1, y: $infinite})", "`y`"),
        ("point('4.9, 52.4')", "STRING"),
        ("point([4.9, 52.4])", "LIST"),
        ("point($here)", "POINT"),
    ];
    for language in ["gql", "cypher"] {
        for (expression, reason) in cases {
            let given = params([
                ("nan", Value::Float64(f64::NAN)),
                ("infinite", Value::Float64(f64::INFINITY)),
                ("here", flat(1.0, 2.0)),
            ]);
            let error = evaluate(language, expression, given)
                .expect_err(&format!("{language}: {expression}"));
            assert!(
                error.contains(reason),
                "{language}: {expression} names {reason}: {error}"
            );
        }
    }
}

/// A node or an edge is no map of coordinates, whatever properties it has.
#[test]
fn point_takes_no_node_or_edge() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Stop {x: 1.0, y: 2.0})-[:TO {x: 1.0, y: 2.0}]->(:Stop {x: 3.0, y: 4.0})")
        .unwrap();
    for language in ["gql", "cypher"] {
        for (query, kind) in [
            ("MATCH (s:Stop) RETURN point(s) AS p", "NODE"),
            ("MATCH ()-[t:TO]->() RETURN point(t) AS p", "EDGE"),
        ] {
            let error = db
                .execute_language(query, language, None)
                .expect_err(query)
                .to_string();
            assert!(error.contains("point"), "{language}: {query}: {error}");
            assert!(error.contains(kind), "{language}: {query}: {error}");
        }
    }
}

/// A point made by a write is stored, and a failing one stores nothing.
#[test]
fn a_write_stores_the_point_or_fails_whole() {
    for (language, create) in [("gql", "INSERT"), ("cypher", "CREATE")] {
        let db = GrafeoDB::new_in_memory();
        rows(
            &db,
            language,
            &format!("{create} (:Stop {{loc: point({{longitude: 4.9041, latitude: 52.3676}})}})"),
        );
        let bad = format!("{create} (:Stop {{loc: point({{longitude: 4.9041, latitude: 91}})}})");
        let error = db
            .execute_language(&bad, language, None)
            .expect_err(&bad)
            .to_string();
        assert!(error.contains("91"), "{language}: {error}");
        assert_eq!(
            rows(&db, language, "MATCH (s:Stop) RETURN s.loc AS loc"),
            [[wgs(4.9041, 52.3676)]],
            "{language}"
        );
        // From a row, where the coordinates are no constants.
        rows(
            &db,
            language,
            &format!("UNWIND [1, 2] AS i {create} (:Row {{loc: point({{x: i, y: -i}})}})"),
        );
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (r:Row) RETURN r.loc AS loc ORDER BY loc"
            ),
            [[flat(1.0, -1.0)], [flat(2.0, -2.0)]],
            "{language}"
        );
    }
}

// ── distance ───────────────────────────────────────────────────────────

/// The great-circle distance from the chord between two points on the sphere.
fn chord_distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    let unit = |(longitude, latitude): (f64, f64)| {
        let (longitude, latitude) = (longitude.to_radians(), latitude.to_radians());
        [
            latitude.cos() * longitude.cos(),
            latitude.cos() * longitude.sin(),
            latitude.sin(),
        ]
    };
    let (a, b) = (unit(a), unit(b));
    let chord = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
    2.0 * EARTH_RADIUS_METRES * (chord / 2.0).min(1.0).asin()
}

#[test]
fn distance_gives_the_anchors_in_every_spelling() {
    let half = PI * EARTH_RADIUS_METRES;
    let cases = [
        (wgs(0.0, 0.0), wgs(1.0, 0.0), 111_195.08, 0.01),
        (wgs(179.5, 0.0), wgs(-179.5, 0.0), 111_195.08, 0.01),
        (wgs(0.0, 90.0), wgs(0.0, -90.0), half, 1e-3),
        (wgs(4.9041, 52.3676), wgs(-175.0959, -52.3676), half, 1e-3),
        (wgs(4.9041, 52.3676), wgs(4.9041, 52.3676), 0.0, 0.0),
        (wgs3(4.9, 52.4, 0.0), wgs3(4.9, 52.4, 250.0), 250.0, 1e-9),
        (flat(0.0, 0.0), flat(3.0, 4.0), 5.0, 0.0),
        (flat3(1.0, 2.0, 3.0), flat3(3.0, 5.0, 9.0), 7.0, 0.0),
    ];
    for (language, distance) in DISTANCE {
        for (a, b, expected, tolerance) in &cases {
            let given = params([("a", a.clone()), ("b", b.clone())]);
            let actual = float(&value(language, &format!("{distance}($a, $b)"), given));
            assert!(
                (actual - expected).abs() <= *tolerance,
                "{language}: {distance}({a}, {b}) is {actual}, not {expected}"
            );
        }
    }
}

#[test]
fn distance_is_null_for_a_null_and_between_systems() {
    let points = [
        wgs(1.0, 2.0),
        wgs3(1.0, 2.0, 0.0),
        flat(1.0, 2.0),
        flat3(1.0, 2.0, 0.0),
    ];
    for (language, distance) in DISTANCE {
        let call = format!("{distance}($a, $b)");
        for (i, a) in points.iter().enumerate() {
            for (j, b) in points.iter().enumerate() {
                let given = params([("a", a.clone()), ("b", b.clone())]);
                let same = i == j;
                assert_eq!(
                    value(language, &call, given).is_null(),
                    !same,
                    "{language}: {distance}({a}, {b})"
                );
            }
        }
        // Before the kind of the other argument is looked at.
        for other in [flat(1.0, 2.0), Value::Int64(3), Value::Null] {
            for pair in [
                [("a", other.clone()), ("b", Value::Null)],
                [("a", Value::Null), ("b", other.clone())],
            ] {
                assert_eq!(value(language, &call, params(pair)), Value::Null);
            }
        }
    }
}

#[test]
fn distance_takes_only_points_and_names_the_vector_functions() {
    let vector = Value::Vector(vec![1.0, 2.0].into());
    for (language, distance) in DISTANCE {
        let call = format!("{distance}($a, $b)");
        for other in [
            Value::Int64(3),
            Value::from("here"),
            vector.clone(),
            Value::List(vec![Value::Float64(1.0), Value::Float64(2.0)].into()),
        ] {
            for pair in [
                [("a", flat(1.0, 2.0)), ("b", other.clone())],
                [("a", other.clone()), ("b", flat(1.0, 2.0))],
            ] {
                let error = evaluate(language, &call, params(pair)).expect_err(&call);
                assert!(
                    error.contains("takes a point") && error.contains(other.type_name()),
                    "{language}: {error}"
                );
                assert!(error.contains("distance takes"), "{language}: {error}");
                assert_eq!(
                    error.contains("cosine_distance") && error.contains("euclidean_distance"),
                    matches!(other, Value::Vector(_)),
                    "{language}: {error}"
                );
            }
        }
    }
}

/// A filter and a sort by distance over stored points, against the chord
/// formula over the same coordinates.
#[test]
fn stops_within_a_radius_are_those_the_oracle_finds() {
    // Amsterdam, Utrecht, Paris, Prague, Berlin, Barcelona, and two beside the antimeridian.
    let stops = [
        ("Amsterdam", (4.9041, 52.3676)),
        ("Utrecht", (5.1214, 52.0907)),
        ("Paris", (2.3522, 48.8566)),
        ("Prague", (14.4378, 50.0755)),
        ("Berlin", (13.4050, 52.5200)),
        ("Barcelona", (2.1686, 41.3874)),
        ("Taveuni", (-179.95, -16.85)),
        ("Vanua Levu", (179.40, -16.60)),
    ];
    let db = GrafeoDB::new_in_memory();
    for (name, (longitude, latitude)) in stops {
        db.execute_with_params(
            "INSERT (:Stop {name: $name, loc: $loc})",
            params([
                ("name", Value::from(name)),
                ("loc", wgs(longitude, latitude)),
            ]),
        )
        .unwrap();
    }
    db.execute(
        "INSERT (:Stop {name: 'nowhere'}), (:Stop {name: 'flat', loc: point({x: 4.9, y: 52.4})})",
    )
    .unwrap();
    for (_, center) in stops {
        for radius in [1.0, 40_000.0, 450_000.0, 1_300_000.0] {
            let mut expected: Vec<(&str, f64)> = stops
                .iter()
                .map(|&(name, at)| (name, chord_distance(center, at)))
                .filter(|&(_, distance)| distance <= radius)
                .collect();
            expected.sort_by(|a, b| a.1.total_cmp(&b.1));
            let expected: Vec<Vec<Value>> = expected
                .iter()
                .map(|&(name, _)| vec![Value::from(name)])
                .collect();
            for (language, distance) in DISTANCE {
                let query = format!(
                    "MATCH (s:Stop) WHERE {distance}(s.loc, $here) <= $radius \
                     RETURN s.name AS name ORDER BY {distance}(s.loc, $here)"
                );
                let given = params([
                    ("here", wgs(center.0, center.1)),
                    ("radius", Value::Float64(radius)),
                ]);
                let found = db.execute_language(&query, language, Some(given)).unwrap();
                assert_eq!(found.rows(), expected, "{language}: {center:?} {radius}");
            }
        }
    }
}

// ── withinBBox ─────────────────────────────────────────────────────────

#[test]
fn within_bbox_follows_the_matrix_in_every_spelling() {
    let yes = Value::Bool(true);
    let no = Value::Bool(false);
    let box_of = |low: Value, high: Value| (low, high);
    let cartesian = box_of(flat(0.0, 0.0), flat(10.0, 5.0));
    let pacific = box_of(wgs(170.0, -10.0), wgs(-170.0, 10.0));
    let space = box_of(flat3(0.0, 0.0, 0.0), flat3(1.0, 1.0, 1.0));
    let cases = [
        (flat(5.0, 2.0), &cartesian, &yes),
        (flat(0.0, 0.0), &cartesian, &yes),
        (flat(10.0, 5.0), &cartesian, &yes),
        (flat(0.0, 5.0), &cartesian, &yes),
        (flat(-0.1, 2.0), &cartesian, &no),
        (flat(10.1, 2.0), &cartesian, &no),
        (flat(5.0, -0.1), &cartesian, &no),
        (flat(5.0, 5.1), &cartesian, &no),
        (wgs(175.0, 0.0), &pacific, &yes),
        (wgs(180.0, 0.0), &pacific, &yes),
        (wgs(-175.0, 0.0), &pacific, &yes),
        (wgs(0.0, 0.0), &pacific, &no),
        (wgs(175.0, 10.1), &pacific, &no),
        (flat3(0.5, 0.5, 1.0), &space, &yes),
        (flat3(0.5, 0.5, 1.1), &space, &no),
        // Between systems, and for a null.
        (wgs(1.0, 1.0), &cartesian, &Value::Null),
        (flat(0.5, 0.5), &space, &Value::Null),
        (Value::Null, &cartesian, &Value::Null),
    ];
    for (language, within) in WITHIN_BBOX {
        let call = format!("{within}($p, $low, $high)");
        for (point, (low, high), expected) in &cases {
            let given = params([
                ("p", point.clone()),
                ("low", low.clone()),
                ("high", high.clone()),
            ]);
            assert_eq!(
                value(language, &call, given),
                **expected,
                "{language}: {within}({point}, {low}, {high})"
            );
        }
        // Turned around, a Cartesian box is empty; a null corner gives null.
        for (low, high, expected) in [
            (flat(10.0, 0.0), flat(0.0, 5.0), &no),
            (flat(0.0, 5.0), flat(10.0, 0.0), &no),
            (Value::Null, flat(10.0, 5.0), &Value::Null),
            (flat(0.0, 0.0), Value::Null, &Value::Null),
        ] {
            let given = params([("p", flat(5.0, 2.0)), ("low", low), ("high", high)]);
            assert_eq!(value(language, &call, given), *expected, "{language}");
        }
        for (argument, given) in [
            (
                "p",
                params([
                    ("p", Value::Int64(3)),
                    ("low", flat(0.0, 0.0)),
                    ("high", flat(1.0, 1.0)),
                ]),
            ),
            (
                "low",
                params([
                    ("p", flat(0.0, 0.0)),
                    ("low", Value::from("here")),
                    ("high", flat(1.0, 1.0)),
                ]),
            ),
            (
                "high",
                params([
                    ("p", flat(0.0, 0.0)),
                    ("low", flat(0.0, 0.0)),
                    ("high", Value::Bool(true)),
                ]),
            ),
        ] {
            let error = evaluate(language, &call, given).expect_err(argument);
            assert!(
                error.contains("takes a point"),
                "{language}: {argument}: {error}"
            );
        }
    }
}

// ── components ─────────────────────────────────────────────────────────

/// `(component, value)` of `point`, a component it lacks as a null.
fn components(point: &Value) -> Vec<(&'static str, Value)> {
    let Value::Point(point) = point else {
        panic!("{point:?} is no point");
    };
    let coordinate = |number: Option<f64>| number.map_or(Value::Null, Value::Float64);
    let wgs84 = point.crs().is_geographic();
    let (x, y, z) = (point.x(), point.y(), point.z());
    vec![
        ("x", coordinate(Some(x))),
        ("y", coordinate(Some(y))),
        ("z", coordinate(z)),
        ("longitude", coordinate(wgs84.then_some(x))),
        ("latitude", coordinate(wgs84.then_some(y))),
        ("height", coordinate(z.filter(|_| wgs84))),
        ("crs", Value::from(point.crs().name())),
        ("srid", Value::Int64(point.srid().into())),
    ]
}

/// Any other name reads as null, as on every other value, and a check
/// written before the read of one keeps its rows.
#[test]
fn a_name_no_point_has_is_null() {
    for language in ["gql", "cypher"] {
        let db = GrafeoDB::new_in_memory();
        rows(
            &db,
            language,
            "MERGE (s:Stop {name: 'Dam'}) SET s.loc = point({longitude: 4.9, latitude: 52.4})",
        );
        for expression in [
            "s.loc.latitudes",
            "s.loc['latitudes']",
            "point({x: 1, y: 2}).latitudes",
            "head([s.loc]).latitudes",
        ] {
            assert_eq!(
                rows(
                    &db,
                    language,
                    &format!("MATCH (s:Stop) RETURN {expression} AS v")
                ),
                [[Value::Null]],
                "{language}: {expression}"
            );
        }
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (s:Stop) WITH s.loc AS p WHERE p.latitudes IS NULL RETURN p.latitudes AS v"
            ),
            [[Value::Null]],
            "{language}"
        );
        rows(&db, language, "MATCH (s:Stop) SET s.copy = s.loc.latitudes");
        assert_eq!(
            rows(&db, language, "MATCH (s:Stop) RETURN s.copy AS v"),
            [[Value::Null]],
            "{language}"
        );
    }
    let db = GrafeoDB::new_in_memory();
    assert_eq!(
        rows(
            &db,
            "gql",
            "UNWIND [point({x: 1, y: 2}), {name: 'Alix'}] AS v FILTER v IS NOT TYPED POINT \
             FILTER v.name = 'Alix' RETURN v.name AS name"
        ),
        [[Value::from("Alix")]]
    );
}

/// Read off a property, a variable, a list item, a call, and by a string key;
/// in a projection, a filter and the properties a write stores.
#[test]
fn components_read_alike_everywhere() {
    for point in [
        wgs(4.9041, 52.3676),
        wgs3(4.9041, 52.3676, 12.0),
        flat(1.0, 2.0),
        flat3(1.0, 2.0, 3.0),
    ] {
        for (component, expected) in components(&point) {
            for (language, create) in [("gql", "INSERT"), ("cypher", "CREATE")] {
                let db = GrafeoDB::new_in_memory();
                let given = || params([("p", point.clone())]);
                let run = |query: &str| {
                    db.execute_language(query, language, Some(given()))
                        .unwrap_or_else(|error| panic!("{language}: {query}: {error}"))
                        .rows()
                        .to_vec()
                };
                run(&format!("{create} (:Stop {{loc: $p}})"));
                for read in [
                    format!("MATCH (s:Stop) RETURN s.loc.{component} AS v"),
                    format!("MATCH (s:Stop) RETURN s.loc['{component}'] AS v"),
                    format!("MATCH (s:Stop) WITH s.loc AS p RETURN p.{component} AS v"),
                    format!("UNWIND [$p] AS p RETURN p.{component} AS v"),
                    format!("UNWIND [$p] AS p RETURN [p][0].{component} AS v"),
                    format!("UNWIND [$p] AS p RETURN head([p]).{component} AS v"),
                ] {
                    assert_eq!(
                        run(&read),
                        [[expected.clone()]],
                        "{language}: {point}: {read}"
                    );
                }
                let kept = usize::from(!expected.is_null());
                for filter in [
                    format!("MATCH (s:Stop) WHERE s.loc.{component} IS NOT NULL RETURN s.loc AS v"),
                    format!(
                        "UNWIND [$p] AS p WITH p WHERE p.{component} IS NOT NULL RETURN p AS v"
                    ),
                ] {
                    assert_eq!(run(&filter).len(), kept, "{language}: {point}: {filter}");
                }
                run(&format!(
                    "UNWIND [$p] AS p {create} (:Copy {{c: p.{component}}})"
                ));
                assert_eq!(
                    run("MATCH (c:Copy) RETURN c.c AS v"),
                    [[expected.clone()]],
                    "{language}: {point}: stored {component}"
                );
            }
        }
    }
}

/// `point(...)` is read like any other value.
#[test]
fn a_component_reads_off_the_call_that_makes_the_point() {
    for language in ["gql", "cypher"] {
        assert_eq!(
            value(
                language,
                "point({longitude: 4.9041, latitude: 52.3676}).latitude",
                params([])
            ),
            Value::Float64(52.3676),
            "{language}"
        );
    }
}

// ── names ──────────────────────────────────────────────────────────────

/// A variable may be called `point`, as a namespace of functions is no
/// variable; a dotted name no function has is an unknown function.
#[test]
fn cypher_reads_a_dotted_name_before_parentheses_as_a_function() {
    let db = GrafeoDB::new_in_memory();
    assert_eq!(
        rows(
            &db,
            "cypher",
            "WITH point({x: 3, y: 4}) AS point \
             RETURN point.x AS x, point.distance(point, point({x: 0, y: 0})) AS d"
        ),
        [[Value::Float64(3.0), Value::Float64(5.0)]]
    );
    for (query, message) in [
        (
            "RETURN point.length(null, null) AS d",
            "Unknown function 'point.length'",
        ),
        ("RETURN place.of(1) AS d", "Unknown function 'place.of'"),
        (
            "RETURN point.distance(null) AS d",
            "Function 'point.distance' takes 2 arguments, got 1",
        ),
        (
            "RETURN point.withinBBox(null, null) AS d",
            "Function 'point.withinBBox' takes 3 arguments, got 2",
        ),
    ] {
        let error = db
            .execute_language(query, "cypher", None)
            .expect_err(query)
            .to_string();
        assert!(error.contains(message), "{query}: {error}");
    }
    // Only one namespace: a name after a property is no function.
    assert!(
        db.execute_language(
            "MATCH (n) RETURN n.loc.distance(n.loc) AS d",
            "cypher",
            None
        )
        .is_err()
    );
}

/// GQL has the undotted names only.
#[test]
fn gql_has_no_dotted_function_names() {
    let db = GrafeoDB::new_in_memory();
    assert!(
        db.execute("RETURN point.distance(null, null) AS d")
            .is_err()
    );
}
