//! The Grafeo point type: `grafeo.Point`, which a point value comes back as.
//! Passed as a parameter it is the same engine value again.
//!
//! # Stability: Experimental
//!
//! New in 0.6.4: the class and its attributes may change in any release, with
//! a CHANGELOG entry.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

use grafeo_common::types::{Point, PropertyKey, Value};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::types::PyValue;

/// A point, given by keywords: `grafeo.Point(longitude=4.9041,
/// latitude=52.3676)` (and `height`) on WGS84, or `grafeo.Point(x=1.0, y=2.0)`
/// (and `z`) on a Cartesian plane. An optional `crs` name or `srid` number
/// names the system: with a WGS84 one, `x`, `y` and `z` are the longitude, the
/// latitude and the height.
///
/// Experimental, new in 0.6.4.
#[pyclass(name = "Point", module = "grafeo", frozen)]
pub struct PyGrafeoPoint(pub(crate) Point);

#[pymethods]
impl PyGrafeoPoint {
    /// Reads the keywords as the query function `point({...})` reads its map.
    ///
    /// # Errors
    ///
    /// `ValueError` naming the keyword: a coordinate missing, not in the
    /// system, not a finite number or out of range, keywords of both systems,
    /// or a `crs` or `srid` that is unknown or disagrees.
    #[new]
    #[pyo3(signature = (*, longitude=None, latitude=None, height=None, x=None, y=None, z=None, crs=None, srid=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "one keyword per key of point({...})"
    )]
    fn new(
        longitude: Option<&Bound<'_, PyAny>>,
        latitude: Option<&Bound<'_, PyAny>>,
        height: Option<&Bound<'_, PyAny>>,
        x: Option<&Bound<'_, PyAny>>,
        y: Option<&Bound<'_, PyAny>>,
        z: Option<&Bound<'_, PyAny>>,
        crs: Option<&Bound<'_, PyAny>>,
        srid: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut map = BTreeMap::new();
        for (key, given) in [
            ("longitude", longitude),
            ("latitude", latitude),
            ("height", height),
            ("x", x),
            ("y", y),
            ("z", z),
            ("crs", crs),
            ("srid", srid),
        ] {
            if let Some(given) = given {
                map.insert(PropertyKey::new(key), PyValue::from_py(given)?);
            }
        }
        // `None` is a keyword not given, so no value here is null.
        Point::from_map(&map)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .map(Self)
            .ok_or_else(|| PyValueError::new_err("a point has no null coordinate"))
    }

    /// The coordinate reference system: `wgs-84`, `wgs-84-3d`, `cartesian` or
    /// `cartesian-3d`.
    #[getter]
    fn crs(&self) -> &'static str {
        self.0.crs().name()
    }

    /// The system's number: 4326, 4979, 7203 or 9157.
    #[getter]
    fn srid(&self) -> u32 {
        self.0.srid()
    }

    /// The first coordinate: the longitude on WGS84.
    #[getter]
    fn x(&self) -> f64 {
        self.0.x()
    }

    /// The second coordinate: the latitude on WGS84.
    #[getter]
    fn y(&self) -> f64 {
        self.0.y()
    }

    /// The third coordinate, `None` in two dimensions: the height on WGS84.
    #[getter]
    fn z(&self) -> Option<f64> {
        self.0.z()
    }

    /// Degrees east, `None` for a Cartesian point.
    #[getter]
    fn longitude(&self) -> Option<f64> {
        self.0.longitude()
    }

    /// Degrees north, `None` for a Cartesian point.
    #[getter]
    fn latitude(&self) -> Option<f64> {
        self.0.latitude()
    }

    /// Metres above the ellipsoid, `None` for a Cartesian point or one
    /// without a height.
    #[getter]
    fn height(&self) -> Option<f64> {
        self.0.height()
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    fn __repr__(&self) -> String {
        let names = if self.0.crs().is_geographic() {
            ["longitude", "latitude", "height"]
        } else {
            ["x", "y", "z"]
        };
        let coordinates: Vec<String> = names
            .into_iter()
            .zip([Some(self.0.x()), Some(self.0.y()), self.0.z()])
            .filter_map(|(name, value)| value.map(|value| format!("{name}={value:?}")))
            .collect();
        format!("grafeo.Point({})", coordinates.join(", "))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<PyGrafeoPoint>()
            .is_ok_and(|other| other.get().0 == self.0)
    }

    // The engine value's hash, which agrees with its `==`: `-0.0` and `0.0`
    // are one coordinate.
    fn __hash__(&self) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.0.hash(&mut hasher);
        hasher.finish()
    }
}

/// The engine value of a `grafeo.Point`, `None` for any other object.
pub(crate) fn value_of(obj: &Bound<'_, PyAny>) -> Option<Value> {
    obj.cast::<PyGrafeoPoint>()
        .ok()
        .map(|point| Value::Point(point.get().0))
}
