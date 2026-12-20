//! A point is built, stored and read through the `grafeo` crate alone: `Point`, `Crs` and
//! `PointError` come from the facade, so a user names the type a `Value::Point` holds without
//! depending on `grafeo-common`. Without the re-export this file does not compile.
//!
//! ```bash
//! cargo test -p grafeo --all-features --test main points_from_the_facade::
//! ```

#![cfg(feature = "gql")]

use grafeo::{Crs, GrafeoDB, Point, PointError, Value};

/// A WGS84 point set through the direct API comes back from a query as the same point.
#[test]
fn a_point_round_trips_through_the_facade() {
    let amsterdam = Point::new(Crs::Wgs84, 4.9041, 52.3676, None).unwrap();
    let db = GrafeoDB::new_in_memory();
    let id = db.create_node(&["Place"]).unwrap();
    db.set_node_property(id, "name", Value::String("Amsterdam".into()))
        .unwrap();
    db.set_node_property(id, "loc", Value::Point(amsterdam))
        .unwrap();

    let result = db
        .execute("MATCH (p:Place {name: 'Amsterdam'}) RETURN p.loc")
        .unwrap();
    assert_eq!(result.rows().len(), 1);
    match &result.rows()[0][0] {
        Value::Point(found) => assert_eq!(*found, amsterdam),
        other => panic!("expected a point, got {other:?}"),
    }
}

/// A latitude past 90 is refused with the facade's `PointError`.
#[test]
fn a_latitude_past_ninety_is_refused() {
    assert_eq!(
        Point::new(Crs::Wgs84, 4.9041, 91.0, None),
        Err(PointError::LatitudeOutOfRange(91.0))
    );
}
