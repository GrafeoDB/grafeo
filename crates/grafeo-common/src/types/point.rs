//! Spatial points: a coordinate reference system and two or three finite
//! coordinates.
//!
//! Four systems: WGS84 (longitude and latitude in degrees, optionally a
//! height in metres) and Cartesian (x and y, optionally z, in any unit).
//! A geographic point stores its longitude as `x` and its latitude as `y`.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;
use std::hash::{Hash, Hasher};

use super::{PropertyKey, Value};

/// The mean Earth radius in metres (IUGG), which [`Point::distance`] uses for
/// WGS84 points.
pub const EARTH_RADIUS_METRES: f64 = 6_371_008.8;

/// The coordinate reference system of a [`Point`].
///
/// # Stability: Experimental
///
/// New in 0.6.4; the types and their methods may change in a 0.6.x release.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub enum Crs {
    /// WGS84 longitude and latitude, in degrees (SRID 4326).
    Wgs84,
    /// WGS84 longitude, latitude and height in metres (SRID 4979).
    Wgs84_3d,
    /// Cartesian x and y (SRID 7203).
    Cartesian,
    /// Cartesian x, y and z (SRID 9157).
    Cartesian3d,
}

impl Crs {
    /// Every system, in SRID order.
    pub const ALL: [Crs; 4] = [Crs::Wgs84, Crs::Wgs84_3d, Crs::Cartesian, Crs::Cartesian3d];

    /// The system's name: `wgs-84`, `wgs-84-3d`, `cartesian` or `cartesian-3d`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Crs::Wgs84 => "wgs-84",
            Crs::Wgs84_3d => "wgs-84-3d",
            Crs::Cartesian => "cartesian",
            Crs::Cartesian3d => "cartesian-3d",
        }
    }

    /// The system's SRID: 4326, 4979, 7203 or 9157.
    #[must_use]
    pub const fn srid(self) -> u32 {
        match self {
            Crs::Wgs84 => 4326,
            Crs::Wgs84_3d => 4979,
            Crs::Cartesian => 7203,
            Crs::Cartesian3d => 9157,
        }
    }

    /// The system with this name, ignoring case.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Crs> {
        Crs::ALL
            .into_iter()
            .find(|crs| crs.name().eq_ignore_ascii_case(name))
    }

    /// The system with this SRID.
    #[must_use]
    pub fn from_srid(srid: i64) -> Option<Crs> {
        Crs::ALL
            .into_iter()
            .find(|crs| i64::from(crs.srid()) == srid)
    }

    /// Whether the system has a third coordinate.
    #[must_use]
    pub const fn is_3d(self) -> bool {
        matches!(self, Crs::Wgs84_3d | Crs::Cartesian3d)
    }

    /// Whether the system is WGS84 (degrees on the Earth).
    #[must_use]
    pub const fn is_geographic(self) -> bool {
        matches!(self, Crs::Wgs84 | Crs::Wgs84_3d)
    }

    /// The system's byte in the value codecs' point layout.
    const fn code(self) -> u8 {
        match self {
            Crs::Wgs84 => 0,
            Crs::Wgs84_3d => 1,
            Crs::Cartesian => 2,
            Crs::Cartesian3d => 3,
        }
    }

    const fn from_code(code: u8) -> Option<Crs> {
        match code {
            0 => Some(Crs::Wgs84),
            1 => Some(Crs::Wgs84_3d),
            2 => Some(Crs::Cartesian),
            3 => Some(Crs::Cartesian3d),
            _ => None,
        }
    }
}

impl fmt::Display for Crs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Why a point cannot be built.
///
/// # Stability: Experimental
///
/// New in 0.6.4; the types and their methods may change in a 0.6.x release.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PointError {
    /// A coordinate the system needs is missing.
    #[error("point is missing its `{0}` coordinate")]
    MissingCoordinate(&'static str),
    /// The map has no coordinate keys.
    #[error("point needs either `longitude` and `latitude` (WGS84) or `x` and `y` (Cartesian)")]
    NoCoordinates,
    /// The map mixes Cartesian and geographic keys.
    #[error(
        "point mixes `{cartesian}` (Cartesian) with `{geographic}` (WGS84): use x, y and z, \
         or longitude, latitude and height"
    )]
    MixedCoordinates {
        /// The Cartesian key given.
        cartesian: &'static str,
        /// The geographic key given.
        geographic: &'static str,
    },
    /// A key that is no part of a point.
    #[error(
        "point has unknown key `{0}`: it takes x, y, z, longitude, latitude, height, crs and srid"
    )]
    UnknownKey(String),
    /// A `crs` that names no system.
    #[error(
        "point has unknown crs '{0}': the systems are wgs-84, wgs-84-3d, cartesian and cartesian-3d"
    )]
    UnknownCrs(String),
    /// An `srid` that names no system.
    #[error("point has unknown srid {0}: the SRIDs are 4326, 4979, 7203 and 9157")]
    UnknownSrid(String),
    /// A third coordinate that the system does not have.
    #[error("point has a `{key}` coordinate, which {crs} does not")]
    ExtraCoordinate {
        /// The coordinate's key.
        key: &'static str,
        /// The point's system.
        crs: Crs,
    },
    /// A `crs` and an `srid` that name two systems.
    #[error("point's crs gives {crs}, but its srid gives {srid}")]
    TwoSystems {
        /// The system `crs` names.
        crs: Crs,
        /// The system `srid` names.
        srid: Crs,
    },
    /// A Cartesian `crs` or `srid` next to a longitude and a latitude.
    #[error("point's {key} gives {given}, but its coordinates give {keys}")]
    CrsMismatch {
        /// `crs` or `srid`.
        key: &'static str,
        /// The system the key names.
        given: Crs,
        /// The system the coordinates give.
        keys: Crs,
    },
    /// A latitude outside -90 to 90.
    #[error("point's latitude {0} is outside -90 to 90")]
    LatitudeOutOfRange(f64),
    /// A longitude outside -180 to 180.
    #[error("point's longitude {0} is outside -180 to 180")]
    LongitudeOutOfRange(f64),
    /// A coordinate that is infinite or NaN.
    #[error("point's `{key}` is {value}, not a finite number")]
    NotFinite {
        /// The coordinate's key.
        key: &'static str,
        /// The value given.
        value: f64,
    },
    /// A coordinate, `crs` or `srid` of the wrong type.
    #[error("point's `{key}` must be {expected}, not {found}")]
    WrongType {
        /// The key.
        key: &'static str,
        /// What the key takes.
        expected: &'static str,
        /// The type given.
        found: &'static str,
    },
}

/// A point: a coordinate reference system and its coordinates.
///
/// The coordinates are finite; a WGS84 latitude is within -90 to 90 and a
/// longitude within -180 to 180. Equality compares the system and the
/// coordinates (`-0.0` equals `0.0`). Points have no natural `<`; [`Ord`]
/// is the total order `ORDER BY` and grouping use: SRID, then x, y and z.
///
/// # Stability: Experimental
///
/// New in 0.6.4; the types and their methods may change in a 0.6.x release.
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "PointRepr", into = "PointRepr")]
pub struct Point {
    crs: Crs,
    x: f64,
    y: f64,
    /// 0.0 in a 2D system.
    z: f64,
}

/// The serde form of a point, its last number 0 in a 2D system; decoding
/// checks it as [`Point::new`] does.
#[derive(serde::Serialize, serde::Deserialize)]
struct PointRepr(Crs, f64, f64, f64);

impl From<Point> for PointRepr {
    fn from(point: Point) -> Self {
        PointRepr(point.crs, point.x, point.y, point.z)
    }
}

impl TryFrom<PointRepr> for Point {
    type Error = PointError;
    fn try_from(PointRepr(crs, x, y, z): PointRepr) -> Result<Self, PointError> {
        // A third coordinate on a 2D system is refused, not dropped.
        Point::new(crs, x, y, (crs.is_3d() || z != 0.0).then_some(z))
    }
}

/// `-0.0` as `0.0`, so equal coordinates hash and order alike.
fn normalized(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

fn finite(key: &'static str, value: f64) -> Result<f64, PointError> {
    if value.is_finite() {
        Ok(normalized(value))
    } else {
        Err(PointError::NotFinite { key, value })
    }
}

impl Point {
    /// A point in `crs`. `z` is the third coordinate (the height for WGS84)
    /// and must be given exactly for the 3D systems.
    ///
    /// # Errors
    ///
    /// [`PointError::NotFinite`] for a coordinate that is infinite or NaN,
    /// [`PointError::LongitudeOutOfRange`] and
    /// [`PointError::LatitudeOutOfRange`] for WGS84 degrees out of range,
    /// [`PointError::MissingCoordinate`] for a 3D system without `z`, and
    /// [`PointError::ExtraCoordinate`] for a 2D system with one.
    pub fn new(crs: Crs, x: f64, y: f64, z: Option<f64>) -> Result<Self, PointError> {
        let (x_key, y_key, z_key) = if crs.is_geographic() {
            ("longitude", "latitude", "height")
        } else {
            ("x", "y", "z")
        };
        let x = finite(x_key, x)?;
        let y = finite(y_key, y)?;
        let z = match (crs.is_3d(), z) {
            (true, Some(z)) => finite(z_key, z)?,
            (true, None) => return Err(PointError::MissingCoordinate(z_key)),
            (false, Some(_)) => return Err(PointError::ExtraCoordinate { key: z_key, crs }),
            (false, None) => 0.0,
        };
        if crs.is_geographic() {
            if !(-180.0..=180.0).contains(&x) {
                return Err(PointError::LongitudeOutOfRange(x));
            }
            if !(-90.0..=90.0).contains(&y) {
                return Err(PointError::LatitudeOutOfRange(y));
            }
        }
        Ok(Self { crs, x, y, z })
    }

    /// A WGS84 point from degrees.
    ///
    /// # Errors
    ///
    /// As [`Point::new`].
    pub fn wgs84(longitude: f64, latitude: f64) -> Result<Self, PointError> {
        Self::new(Crs::Wgs84, longitude, latitude, None)
    }

    /// A Cartesian point.
    ///
    /// # Errors
    ///
    /// As [`Point::new`].
    pub fn cartesian(x: f64, y: f64) -> Result<Self, PointError> {
        Self::new(Crs::Cartesian, x, y, None)
    }

    /// The point a map describes, as `point({...})` takes it: `longitude`
    /// and `latitude` (and `height`) give WGS84, `x` and `y` (and `z`)
    /// Cartesian. An optional `crs` (a name) or `srid` (an integer) names the
    /// system: `x`, `y` and `z` are then its coordinates, the longitude, the
    /// latitude and the height for WGS84. Integers and exact decimals (GQL
    /// reads `4.9041` as one) are taken as floats.
    ///
    /// Returns `Ok(None)` when a value is null, once the keys are valid.
    ///
    /// # Errors
    ///
    /// A [`PointError`] naming the key or value: an unknown key, a missing
    /// coordinate or one the system does not have, keys of both families, a
    /// `crs` or `srid` that is unknown, names another system than the other
    /// or a Cartesian one for a longitude and a latitude, a coordinate that
    /// is no finite number, or WGS84 degrees out of range.
    pub fn from_map(map: &BTreeMap<PropertyKey, Value>) -> Result<Option<Self>, PointError> {
        let mut x = None;
        let mut y = None;
        let mut z = None;
        let mut longitude = None;
        let mut latitude = None;
        let mut height = None;
        let mut crs = None;
        let mut srid = None;
        for (key, value) in map {
            let slot = match key.as_str() {
                "x" => &mut x,
                "y" => &mut y,
                "z" => &mut z,
                "longitude" => &mut longitude,
                "latitude" => &mut latitude,
                "height" => &mut height,
                "crs" => &mut crs,
                "srid" => &mut srid,
                other => return Err(PointError::UnknownKey(other.to_string())),
            };
            *slot = Some(value);
        }
        let cartesian_key = [("x", x), ("y", y), ("z", z)]
            .into_iter()
            .find_map(|(name, value)| value.map(|_| name));
        let geographic_key = [
            ("longitude", longitude),
            ("latitude", latitude),
            ("height", height),
        ]
        .into_iter()
        .find_map(|(name, value)| value.map(|_| name));
        let (keys_crs, coordinates) = match (cartesian_key, geographic_key) {
            (Some(cartesian), Some(geographic)) => {
                return Err(PointError::MixedCoordinates {
                    cartesian,
                    geographic,
                });
            }
            (None, None) => return Err(PointError::NoCoordinates),
            (Some(_), None) => {
                let crs = if z.is_some() {
                    Crs::Cartesian3d
                } else {
                    Crs::Cartesian
                };
                (crs, [("x", x), ("y", y), ("z", z)])
            }
            (None, Some(_)) => {
                let crs = if height.is_some() {
                    Crs::Wgs84_3d
                } else {
                    Crs::Wgs84
                };
                (
                    crs,
                    [
                        ("longitude", longitude),
                        ("latitude", latitude),
                        ("height", height),
                    ],
                )
            }
        };
        let [(x_key, x), (y_key, y), (z_key, z)] = coordinates;
        let x = x.ok_or(PointError::MissingCoordinate(x_key))?;
        let y = y.ok_or(PointError::MissingCoordinate(y_key))?;

        let mut any_null = false;
        let named = match crs {
            Some(Value::String(name)) => {
                Some(Crs::from_name(name).ok_or_else(|| PointError::UnknownCrs(name.to_string()))?)
            }
            Some(Value::Null) => {
                any_null = true;
                None
            }
            Some(other) => {
                return Err(PointError::WrongType {
                    key: "crs",
                    expected: "a string",
                    found: other.type_name(),
                });
            }
            None => None,
        };
        let numbered = match srid {
            Some(Value::Int64(number)) => Some(
                Crs::from_srid(*number)
                    .ok_or_else(|| PointError::UnknownSrid(number.to_string()))?,
            ),
            Some(Value::Null) => {
                any_null = true;
                None
            }
            Some(other) => {
                return Err(PointError::WrongType {
                    key: "srid",
                    expected: "an integer",
                    found: other.type_name(),
                });
            }
            None => None,
        };
        if let (Some(crs), Some(srid)) = (named, numbered)
            && crs != srid
        {
            return Err(PointError::TwoSystems { crs, srid });
        }
        let crs = named.or(numbered).unwrap_or(keys_crs);
        if keys_crs.is_geographic() && !crs.is_geographic() {
            return Err(PointError::CrsMismatch {
                key: if named.is_some() { "crs" } else { "srid" },
                given: crs,
                keys: keys_crs,
            });
        }
        match (crs.is_3d(), z) {
            (true, None) => return Err(PointError::MissingCoordinate(z_key)),
            (false, Some(_)) => return Err(PointError::ExtraCoordinate { key: z_key, crs }),
            _ => {}
        }

        let mut number = |key: &'static str, value: &Value| match value {
            Value::Float64(number) => Ok(Some(*number)),
            #[allow(
                clippy::cast_precision_loss,
                reason = "a coordinate beyond 2^53 loses its low bits as a float, as any float does"
            )]
            Value::Int64(number) => Ok(Some(*number as f64)),
            Value::Decimal(number) => Ok(Some(number.to_f64())),
            Value::Null => {
                any_null = true;
                Ok(None)
            }
            other => Err(PointError::WrongType {
                key,
                expected: "a number",
                found: other.type_name(),
            }),
        };
        let x = number(x_key, x)?;
        let y = number(y_key, y)?;
        let z = z.map(|z| number(z_key, z)).transpose()?.flatten();
        if any_null {
            return Ok(None);
        }
        let (Some(x), Some(y)) = (x, y) else {
            return Ok(None);
        };
        // Under the names given: `new` has only those of the system.
        let z = z.map(|z| finite(z_key, z)).transpose()?;
        Self::new(crs, finite(x_key, x)?, finite(y_key, y)?, z).map(Some)
    }

    /// The coordinate reference system.
    #[must_use]
    pub const fn crs(&self) -> Crs {
        self.crs
    }

    /// The SRID of the coordinate reference system.
    #[must_use]
    pub const fn srid(&self) -> u32 {
        self.crs.srid()
    }

    /// The first coordinate (the longitude for WGS84).
    #[must_use]
    pub const fn x(&self) -> f64 {
        self.x
    }

    /// The second coordinate (the latitude for WGS84).
    #[must_use]
    pub const fn y(&self) -> f64 {
        self.y
    }

    /// The third coordinate (the height for WGS84), in the 3D systems.
    #[must_use]
    pub const fn z(&self) -> Option<f64> {
        if self.crs.is_3d() { Some(self.z) } else { None }
    }

    /// The longitude, for WGS84.
    #[must_use]
    pub const fn longitude(&self) -> Option<f64> {
        if self.crs.is_geographic() {
            Some(self.x)
        } else {
            None
        }
    }

    /// The latitude, for WGS84.
    #[must_use]
    pub const fn latitude(&self) -> Option<f64> {
        if self.crs.is_geographic() {
            Some(self.y)
        } else {
            None
        }
    }

    /// The height in metres, for WGS84 3D.
    #[must_use]
    pub const fn height(&self) -> Option<f64> {
        if matches!(self.crs, Crs::Wgs84_3d) {
            Some(self.z)
        } else {
            None
        }
    }

    /// The component `name`, read like a property: `x`, `y`, `z`,
    /// `longitude`, `latitude`, `height`, `crs` (the system's name) or
    /// `srid`. `None` for a component the point lacks (`z` in a 2D system,
    /// `latitude` in a Cartesian one) and for any other name. Names are
    /// compared without case.
    fn component(&self, name: &str) -> Option<Value> {
        let coordinate = match name.to_ascii_lowercase().as_str() {
            "x" => Some(self.x),
            "y" => Some(self.y),
            "z" => self.z(),
            "longitude" => self.longitude(),
            "latitude" => self.latitude(),
            "height" => self.height(),
            "crs" => return Some(Value::from(self.crs.name())),
            "srid" => return Some(Value::Int64(self.srid().into())),
            _ => None,
        };
        coordinate.map(Value::Float64)
    }

    /// The distance to `other`, or `None` when the systems differ.
    ///
    /// WGS84: the great-circle distance on a sphere of
    /// [`EARTH_RADIUS_METRES`], in metres (the haversine distance, computed
    /// in its `atan2` form, which keeps its precision near antipodes, where
    /// the `asin` form loses decimetres). WGS84 3D adds the height
    /// difference by Pythagoras, an approximation that holds for heights
    /// small against the distance. Cartesian: the Euclidean distance, in the
    /// points' unit.
    #[must_use]
    pub fn distance(&self, other: &Point) -> Option<f64> {
        if self.crs != other.crs {
            return None;
        }
        // The same operand order both ways, so a.distance(b) == b.distance(a) exactly.
        let (from, to) = if self <= other {
            (self, other)
        } else {
            (other, self)
        };
        let dz = from.z - to.z;
        if self.crs.is_geographic() {
            let (lat1, lat2) = (from.y.to_radians(), to.y.to_radians());
            let dlon = (to.x - from.x).to_radians();
            let (sin1, cos1) = lat1.sin_cos();
            let (sin2, cos2) = lat2.sin_cos();
            let (sin_dlon, cos_dlon) = dlon.sin_cos();
            let across = (cos2 * sin_dlon).hypot(cos1 * sin2 - sin1 * cos2 * cos_dlon);
            let along = sin1 * sin2 + cos1 * cos2 * cos_dlon;
            let surface = EARTH_RADIUS_METRES * across.atan2(along);
            Some(surface.hypot(dz))
        } else {
            // `hypot`, as squares overflow from about 1e154 and vanish below about 1e-162.
            Some((from.x - to.x).hypot(from.y - to.y).hypot(dz))
        }
    }

    /// Whether the point lies in the box from `lower_left` to `upper_right`,
    /// bounds included, or `None` when the three systems are not the same.
    ///
    /// For WGS84, a box whose lower-left longitude is greater than its
    /// upper-right longitude crosses the antimeridian. Any other lower bound
    /// above its upper bound gives an empty box. In 3D the third coordinate
    /// is bounded too.
    #[must_use]
    pub fn within_bbox(&self, lower_left: &Point, upper_right: &Point) -> Option<bool> {
        if self.crs != lower_left.crs || self.crs != upper_right.crs {
            return None;
        }
        let between = |value: f64, low: f64, high: f64| low <= value && value <= high;
        let x_inside = if self.crs.is_geographic() && lower_left.x > upper_right.x {
            self.x >= lower_left.x || self.x <= upper_right.x
        } else {
            between(self.x, lower_left.x, upper_right.x)
        };
        Some(
            x_inside
                && between(self.y, lower_left.y, upper_right.y)
                && (!self.crs.is_3d() || between(self.z, lower_left.z, upper_right.z)),
        )
    }

    /// The bytes of the point in the value codecs: the system's code, then
    /// x and y, then z for the 3D systems, as little-endian `f64`.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.push(self.crs.code());
        out.extend_from_slice(&self.x.to_le_bytes());
        out.extend_from_slice(&self.y.to_le_bytes());
        if self.crs.is_3d() {
            out.extend_from_slice(&self.z.to_le_bytes());
        }
    }

    /// The number of bytes [`Point::encode_into`] writes: 17, or 25 in 3D.
    #[must_use]
    pub const fn encoded_len(&self) -> usize {
        if self.crs.is_3d() { 25 } else { 17 }
    }

    /// The number of bytes [`Point::encode_into`] writes for a point whose
    /// first byte is `code`, or `None` for a code that names no system.
    #[must_use]
    pub fn encoded_len_of(code: u8) -> Option<usize> {
        Crs::from_code(code).map(|crs| if crs.is_3d() { 25 } else { 17 })
    }

    /// Reads a point [`Point::encode_into`] wrote at the start of `bytes`,
    /// returning it and the bytes it took.
    ///
    /// # Errors
    ///
    /// A message for an unknown system code, too few bytes, or coordinates
    /// that make no valid point.
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize), String> {
        let (&code, rest) = bytes
            .split_first()
            .ok_or_else(|| "point: no system byte".to_string())?;
        let crs = Crs::from_code(code).ok_or_else(|| format!("point: unknown system {code}"))?;
        let count = if crs.is_3d() { 3 } else { 2 };
        let mut coordinates = [0.0; 3];
        for (index, coordinate) in coordinates.iter_mut().take(count).enumerate() {
            let start = index * 8;
            let word: [u8; 8] = rest
                .get(start..start + 8)
                .and_then(|slice| slice.try_into().ok())
                .ok_or_else(|| format!("point: {} bytes, expected {}", rest.len(), count * 8))?;
            *coordinate = f64::from_le_bytes(word);
        }
        let [x, y, z] = coordinates;
        let point =
            Self::new(crs, x, y, crs.is_3d().then_some(z)).map_err(|e| format!("point: {e}"))?;
        Ok((point, 1 + count * 8))
    }
}

impl Value {
    /// The component `name` of a point (`p.latitude`) or of a temporal value
    /// (`d.month`, see [`Value::temporal_component`]), read like a property.
    /// `None` for any other value and for a name the value has no component
    /// of.
    ///
    /// A point has `x`, `y`, `z`, `longitude`, `latitude`, `height`, `crs`
    /// and `srid`; on WGS84, `x` is the longitude and `y` the latitude. Names
    /// are compared without case.
    ///
    /// # Examples
    ///
    /// ```
    /// use grafeo_common::types::{Point, Value};
    ///
    /// let point = Value::Point(Point::wgs84(4.9041, 52.3676).unwrap());
    /// assert_eq!(point.component("latitude"), Some(Value::Float64(52.3676)));
    /// assert_eq!(point.component("srid"), Some(Value::Int64(4326)));
    /// assert_eq!(point.component("height"), None);
    /// ```
    #[must_use]
    pub fn component(&self, name: &str) -> Option<Value> {
        match self {
            Value::Point(point) => point.component(name),
            other => other.temporal_component(name),
        }
    }
}

impl PartialEq for Point {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Point {}

impl Hash for Point {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.crs.hash(state);
        // Coordinates are finite and their zeros normalized, so equal
        // coordinates have equal bits.
        self.x.to_bits().hash(state);
        self.y.to_bits().hash(state);
        self.z.to_bits().hash(state);
    }
}

impl PartialOrd for Point {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Point {
    fn cmp(&self, other: &Self) -> Ordering {
        self.srid()
            .cmp(&other.srid())
            .then_with(|| self.x.total_cmp(&other.x))
            .then_with(|| self.y.total_cmp(&other.y))
            .then_with(|| self.z.total_cmp(&other.z))
    }
}

impl fmt::Debug for Point {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for Point {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "point({{srid: {}, x: {:?}, y: {:?}",
            self.srid(),
            self.x,
            self.y
        )?;
        if let Some(z) = self.z() {
            write!(f, ", z: {z:?}")?;
        }
        f.write_str("})")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::hash_map::DefaultHasher;
    use std::f64::consts::PI;

    use proptest::prelude::*;

    /// The oracle: the great-circle distance from the chord between the two
    /// points on the unit sphere, `2R asin(|chord| / 2)`, independent of the
    /// haversine form [`Point::distance`] uses.
    fn chord_distance(lon1: f64, lat1: f64, lon2: f64, lat2: f64) -> f64 {
        let unit = |lon: f64, lat: f64| {
            let (lon, lat) = (lon.to_radians(), lat.to_radians());
            [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()]
        };
        let (a, b) = (unit(lon1, lat1), unit(lon2, lat2));
        let chord = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
        2.0 * EARTH_RADIUS_METRES * (chord / 2.0).min(1.0).asin()
    }

    fn wgs(lon: f64, lat: f64) -> Point {
        Point::wgs84(lon, lat).unwrap()
    }

    fn wgs3(lon: f64, lat: f64, height: f64) -> Point {
        Point::new(Crs::Wgs84_3d, lon, lat, Some(height)).unwrap()
    }

    fn cart(x: f64, y: f64) -> Point {
        Point::cartesian(x, y).unwrap()
    }

    fn cart3(x: f64, y: f64, z: f64) -> Point {
        Point::new(Crs::Cartesian3d, x, y, Some(z)).unwrap()
    }

    fn close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} is not within {tolerance} of {expected}"
        );
    }

    fn map(entries: &[(&str, Value)]) -> BTreeMap<PropertyKey, Value> {
        entries
            .iter()
            .map(|(key, value)| (PropertyKey::new(*key), value.clone()))
            .collect()
    }

    fn hash_of(point: &Point) -> u64 {
        let mut hasher = DefaultHasher::new();
        point.hash(&mut hasher);
        hasher.finish()
    }

    // ── distance: anchors ──────────────────────────────────────────

    #[test]
    fn one_degree_of_longitude_on_the_equator_is_111_195_metres() {
        close(
            wgs(0.0, 0.0).distance(&wgs(1.0, 0.0)).unwrap(),
            111_195.08,
            0.01,
        );
    }

    #[test]
    fn pole_to_pole_and_antipodes_are_half_the_circumference() {
        let half = PI * EARTH_RADIUS_METRES;
        close(
            wgs(0.0, 90.0).distance(&wgs(0.0, -90.0)).unwrap(),
            half,
            1e-6,
        );
        close(
            wgs(4.9041, 52.3676)
                .distance(&wgs(-175.0959, -52.3676))
                .unwrap(),
            half,
            1e-3,
        );
        close(
            wgs(0.0, 0.0).distance(&wgs(180.0, 0.0)).unwrap(),
            half,
            1e-6,
        );
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "Miri changes the last digit of sin, cos and hypot at random"
    )]
    fn a_point_is_at_distance_zero_from_itself() {
        for point in [
            wgs(4.9041, 52.3676),
            wgs3(4.9, 52.4, 12.0),
            cart(3.0, -4.0),
            cart3(1.0, 2.0, 3.0),
        ] {
            assert_eq!(point.distance(&point), Some(0.0), "{point}");
        }
    }

    #[test]
    fn the_distance_across_the_antimeridian_is_the_short_way() {
        close(
            wgs(179.5, 0.0).distance(&wgs(-179.5, 0.0)).unwrap(),
            111_195.08,
            0.01,
        );
    }

    #[test]
    fn amsterdam_to_paris_matches_the_chord_oracle() {
        let (amsterdam, paris) = (wgs(4.9041, 52.3676), wgs(2.3522, 48.8566));
        let expected = chord_distance(4.9041, 52.3676, 2.3522, 48.8566);
        close(amsterdam.distance(&paris).unwrap(), expected, 1e-6);
        // About 430 km: a sanity check on the oracle itself.
        close(expected, 430_000.0, 5_000.0);
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "Miri changes the last digit of sin, cos and hypot at random"
    )]
    fn wgs84_3d_distance_adds_the_height_by_pythagoras() {
        let surface = wgs(4.9, 52.4).distance(&wgs(5.0, 52.4)).unwrap();
        let spatial = wgs3(4.9, 52.4, 0.0)
            .distance(&wgs3(5.0, 52.4, 3_000.0))
            .unwrap();
        close(spatial, surface.hypot(3_000.0), 1e-6);
        assert_eq!(
            wgs3(4.9, 52.4, 0.0).distance(&wgs3(4.9, 52.4, 250.0)),
            Some(250.0)
        );
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "Miri changes the last digit of sin, cos and hypot at random"
    )]
    fn cartesian_distance_is_pythagoras() {
        assert_eq!(cart(0.0, 0.0).distance(&cart(3.0, 4.0)), Some(5.0));
        assert_eq!(
            cart3(1.0, 2.0, 3.0).distance(&cart3(3.0, 5.0, 9.0)),
            Some(7.0)
        );
    }

    /// The squares of these coordinates are past the largest float, and those
    /// of the last pair below the smallest.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "Miri changes the last digit of sin, cos and hypot at random"
    )]
    fn cartesian_distance_holds_for_very_large_and_very_small_coordinates() {
        let long = cart(3e200, 0.0).distance(&cart(0.0, 4e200)).unwrap();
        assert!((long / 5e200 - 1.0).abs() < 1e-15, "{long}");
        let far = Point::new(Crs::Cartesian3d, 0.0, 0.0, Some(1e300)).unwrap();
        let origin = Point::new(Crs::Cartesian3d, 0.0, 0.0, Some(0.0)).unwrap();
        assert_eq!(far.distance(&origin), Some(1e300));
        assert_eq!(
            cart(1e-200, 0.0).distance(&cart(0.0, 0.0)),
            Some(1e-200),
            "two points apart are not at distance 0"
        );
    }

    #[test]
    fn distance_between_systems_is_none() {
        let points = [
            wgs(1.0, 2.0),
            wgs3(1.0, 2.0, 0.0),
            cart(1.0, 2.0),
            cart3(1.0, 2.0, 0.0),
        ];
        for (i, a) in points.iter().enumerate() {
            for (j, b) in points.iter().enumerate() {
                assert_eq!(a.distance(b).is_some(), i == j, "{a} to {b}");
            }
        }
    }

    // ── distance: properties ───────────────────────────────────────

    fn longitude() -> impl Strategy<Value = f64> {
        -180.0..=180.0f64
    }

    fn latitude() -> impl Strategy<Value = f64> {
        -90.0..=90.0f64
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            // Miri checks memory safety; these cases test arithmetic, so a few do there.
            cases: if cfg!(miri) { 8 } else { 512 },
            failure_persistence: None,
            rng_seed: proptest::test_runner::RngSeed::Fixed(534),
            ..ProptestConfig::default()
        })]

        #[test]
        fn wgs84_distance_matches_the_oracle(
            lon1 in longitude(), lat1 in latitude(), lon2 in longitude(), lat2 in latitude()
        ) {
            let actual = wgs(lon1, lat1).distance(&wgs(lon2, lat2)).unwrap();
            let expected = chord_distance(lon1, lat1, lon2, lat2);
            // Both forms lose precision near antipodes; a millimetre is far below any use.
            prop_assert!((actual - expected).abs() <= 1e-3, "{} vs {}", actual, expected);
        }

        #[test]
        #[cfg_attr(miri, ignore = "Miri changes the last digit of sin, cos and hypot at random")]
        fn wgs84_distance_is_symmetric(
            lon1 in longitude(), lat1 in latitude(), lon2 in longitude(), lat2 in latitude()
        ) {
            let (a, b) = (wgs(lon1, lat1), wgs(lon2, lat2));
            prop_assert_eq!(a.distance(&b), b.distance(&a));
        }

        #[test]
        fn wgs84_distance_keeps_the_triangle_inequality(
            lon1 in longitude(), lat1 in latitude(),
            lon2 in longitude(), lat2 in latitude(),
            lon3 in longitude(), lat3 in latitude(),
        ) {
            let (a, b, c) = (wgs(lon1, lat1), wgs(lon2, lat2), wgs(lon3, lat3));
            let direct = a.distance(&c).unwrap();
            let around = a.distance(&b).unwrap() + b.distance(&c).unwrap();
            prop_assert!(direct <= around + 1e-6, "{} > {}", direct, around);
        }

        #[test]
        #[cfg_attr(miri, ignore = "Miri changes the last digit of sin, cos and hypot at random")]
        fn cartesian_distance_is_symmetric_and_keeps_the_triangle_inequality(
            a in proptest::array::uniform3(-1e6..1e6f64),
            b in proptest::array::uniform3(-1e6..1e6f64),
            c in proptest::array::uniform3(-1e6..1e6f64),
        ) {
            let (a, b, c) = (cart3(a[0], a[1], a[2]), cart3(b[0], b[1], b[2]), cart3(c[0], c[1], c[2]));
            prop_assert_eq!(a.distance(&b), b.distance(&a));
            prop_assert!(a.distance(&c).unwrap() <= a.distance(&b).unwrap() + b.distance(&c).unwrap() + 1e-6);
        }
    }

    // ── withinBBox ─────────────────────────────────────────────────

    #[test]
    fn within_bbox_includes_its_inside_edges_and_corners() {
        let (low, high) = (cart(0.0, 0.0), cart(10.0, 5.0));
        let inside = [
            (5.0, 2.0),
            (0.0, 2.0),
            (10.0, 2.0),
            (5.0, 0.0),
            (5.0, 5.0),
            (0.0, 0.0),
            (10.0, 5.0),
            (0.0, 5.0),
            (10.0, 0.0),
        ];
        for (x, y) in inside {
            assert_eq!(
                cart(x, y).within_bbox(&low, &high),
                Some(true),
                "({x}, {y})"
            );
        }
    }

    #[test]
    fn within_bbox_excludes_each_side() {
        let (low, high) = (cart(0.0, 0.0), cart(10.0, 5.0));
        for (x, y) in [(-0.1, 2.0), (10.1, 2.0), (5.0, -0.1), (5.0, 5.1)] {
            assert_eq!(
                cart(x, y).within_bbox(&low, &high),
                Some(false),
                "({x}, {y})"
            );
        }
    }

    #[test]
    fn within_bbox_on_wgs84_uses_degrees() {
        // A box around Amsterdam.
        let (low, high) = (wgs(4.7, 52.2), wgs(5.1, 52.5));
        assert_eq!(wgs(4.9041, 52.3676).within_bbox(&low, &high), Some(true));
        assert_eq!(wgs(2.3522, 48.8566).within_bbox(&low, &high), Some(false));
    }

    #[test]
    fn a_wgs84_box_with_lower_left_east_of_upper_right_crosses_the_antimeridian() {
        let (low, high) = (wgs(170.0, -10.0), wgs(-170.0, 10.0));
        for lon in [170.0, 175.0, 180.0, -180.0, -175.0, -170.0] {
            assert_eq!(wgs(lon, 0.0).within_bbox(&low, &high), Some(true), "{lon}");
        }
        for lon in [169.9, 0.0, -169.9] {
            assert_eq!(wgs(lon, 0.0).within_bbox(&low, &high), Some(false), "{lon}");
        }
        assert_eq!(wgs(175.0, 10.1).within_bbox(&low, &high), Some(false));
    }

    #[test]
    fn an_inverted_latitude_or_cartesian_box_is_empty() {
        assert_eq!(
            wgs(0.0, 0.0).within_bbox(&wgs(-1.0, 1.0), &wgs(1.0, -1.0)),
            Some(false)
        );
        assert_eq!(
            cart(0.0, 0.0).within_bbox(&cart(1.0, -1.0), &cart(-1.0, 1.0)),
            Some(false)
        );
        assert_eq!(
            cart(0.0, 0.0).within_bbox(&cart(-1.0, 1.0), &cart(1.0, -1.0)),
            Some(false)
        );
    }

    #[test]
    fn within_bbox_in_3d_bounds_the_third_coordinate() {
        let (low, high) = (cart3(0.0, 0.0, 0.0), cart3(1.0, 1.0, 1.0));
        assert_eq!(cart3(0.5, 0.5, 1.0).within_bbox(&low, &high), Some(true));
        assert_eq!(cart3(0.5, 0.5, 1.1).within_bbox(&low, &high), Some(false));
        assert_eq!(cart3(0.5, 0.5, -0.1).within_bbox(&low, &high), Some(false));
        let (low, high) = (wgs3(4.0, 52.0, 0.0), wgs3(5.0, 53.0, 100.0));
        assert_eq!(wgs3(4.5, 52.5, 100.0).within_bbox(&low, &high), Some(true));
        assert_eq!(wgs3(4.5, 52.5, 101.0).within_bbox(&low, &high), Some(false));
    }

    #[test]
    fn within_bbox_across_systems_is_none() {
        let (low, high) = (cart(0.0, 0.0), cart(10.0, 10.0));
        assert_eq!(wgs(1.0, 1.0).within_bbox(&low, &high), None);
        assert_eq!(cart(1.0, 1.0).within_bbox(&wgs(0.0, 0.0), &high), None);
        assert_eq!(
            cart(1.0, 1.0).within_bbox(&low, &cart3(10.0, 10.0, 10.0)),
            None
        );
    }

    // ── point(map) ─────────────────────────────────────────────────

    fn from(entries: &[(&str, Value)]) -> Result<Option<Point>, PointError> {
        Point::from_map(&map(entries))
    }

    #[test]
    fn each_system_comes_from_its_keys() {
        let f = Value::Float64;
        assert_eq!(
            from(&[("longitude", f(4.9)), ("latitude", f(52.4))]),
            Ok(Some(wgs(4.9, 52.4)))
        );
        assert_eq!(
            from(&[
                ("longitude", f(4.9)),
                ("latitude", f(52.4)),
                ("height", f(2.0))
            ]),
            Ok(Some(wgs3(4.9, 52.4, 2.0)))
        );
        assert_eq!(
            from(&[("x", f(1.0)), ("y", f(2.0))]),
            Ok(Some(cart(1.0, 2.0)))
        );
        assert_eq!(
            from(&[("x", f(1.0)), ("y", f(2.0)), ("z", f(3.0))]),
            Ok(Some(cart3(1.0, 2.0, 3.0)))
        );
    }

    #[test]
    fn integers_are_taken_as_floats() {
        assert_eq!(
            from(&[("x", Value::Int64(1)), ("y", Value::Int64(-2))]),
            Ok(Some(cart(1.0, -2.0)))
        );
        assert_eq!(
            from(&[
                ("longitude", Value::Int64(5)),
                ("latitude", Value::Float64(52.0))
            ]),
            Ok(Some(wgs(5.0, 52.0)))
        );
    }

    /// GQL reads `4.9041` as an exact decimal, so `point({...})` of plain
    /// literals gives decimals: each is the float the same text reads as.
    #[test]
    fn exact_decimals_are_taken_as_floats() {
        let d = |text: &str| Value::Decimal(crate::types::Decimal::parse(text).unwrap());
        assert_eq!(
            from(&[("longitude", d("4.9041")), ("latitude", d("52.3676"))]),
            Ok(Some(wgs(4.9041, 52.3676)))
        );
        assert_eq!(
            from(&[("x", d("-0.1")), ("y", Value::Int64(2)), ("z", d("3.0"))]),
            Ok(Some(cart3(-0.1, 2.0, 3.0)))
        );
        assert_eq!(
            from(&[("longitude", d("0")), ("latitude", d("90.5"))]),
            Err(PointError::LatitudeOutOfRange(90.5))
        );
        assert!(matches!(
            from(&[("x", d("1")), ("y", d("2")), ("srid", d("7203"))]),
            Err(PointError::WrongType { key: "srid", .. })
        ));
    }

    #[test]
    fn crs_and_srid_that_agree_are_accepted() {
        let f = Value::Float64;
        for crs in Crs::ALL {
            let mut entries = if crs.is_geographic() {
                vec![("longitude", f(1.0)), ("latitude", f(2.0))]
            } else {
                vec![("x", f(1.0)), ("y", f(2.0))]
            };
            if crs.is_3d() {
                entries.push((if crs.is_geographic() { "height" } else { "z" }, f(3.0)));
            }
            let expected = Point::new(crs, 1.0, 2.0, crs.is_3d().then_some(3.0)).unwrap();
            let named = [
                entries.clone(),
                vec![("crs", Value::from(crs.name().to_uppercase()))],
            ]
            .concat();
            assert_eq!(from(&named), Ok(Some(expected)), "{crs} by name");
            let numbered = [
                entries.clone(),
                vec![("srid", Value::Int64(crs.srid().into()))],
            ]
            .concat();
            assert_eq!(from(&numbered), Ok(Some(expected)), "{crs} by srid");
            let both = [named, vec![("srid", Value::Int64(crs.srid().into()))]].concat();
            assert_eq!(from(&both), Ok(Some(expected)), "{crs} by both");
        }
    }

    /// `x`, `y` and `z` are the longitude, the latitude and the height of the
    /// WGS84 system that `crs` or `srid` names, and Cartesian without one.
    #[test]
    fn x_y_z_are_the_coordinates_of_the_system_named() {
        let f = Value::Float64;
        for crs in Crs::ALL {
            let mut entries = vec![("x", f(4.9041)), ("y", f(52.3676))];
            if crs.is_3d() {
                entries.push(("z", f(-2.0)));
            }
            let expected = Point::new(crs, 4.9041, 52.3676, crs.is_3d().then_some(-2.0)).unwrap();
            let name = ("crs", Value::from(crs.name()));
            let number = ("srid", Value::Int64(crs.srid().into()));
            for system in [
                vec![name.clone()],
                vec![number.clone()],
                vec![name.clone(), number.clone()],
            ] {
                let given = [entries.clone(), system.clone()].concat();
                assert_eq!(from(&given), Ok(Some(expected)), "{system:?}");
            }
        }
        // The range and the number checks are those of the system.
        let wgs84 = |x, y| from(&[("x", x), ("y", y), ("srid", Value::Int64(4326))]);
        assert_eq!(
            wgs84(f(180.5), f(0.0)),
            Err(PointError::LongitudeOutOfRange(180.5))
        );
        assert_eq!(
            wgs84(f(52.3676), f(-90.5)),
            Err(PointError::LatitudeOutOfRange(-90.5))
        );
        assert!(matches!(
            wgs84(f(0.0), f(f64::INFINITY)),
            Err(PointError::NotFinite { key: "y", .. })
        ));
        assert_eq!(wgs84(f(0.0), Value::Null), Ok(None));
    }

    /// `longitude`, `latitude` and `height` are WGS84 only.
    #[test]
    fn degrees_in_a_cartesian_system_are_refused() {
        let f = Value::Float64;
        for (given, height, keys) in [
            (Crs::Cartesian, None, Crs::Wgs84),
            (Crs::Cartesian3d, None, Crs::Wgs84),
            (Crs::Cartesian, Some(3.0), Crs::Wgs84_3d),
            (Crs::Cartesian3d, Some(3.0), Crs::Wgs84_3d),
        ] {
            let mut entries = vec![("longitude", f(1.0)), ("latitude", f(2.0))];
            entries.extend(height.map(|height| ("height", f(height))));
            for (key, system) in [
                ("crs", Value::from(given.name())),
                ("srid", Value::Int64(given.srid().into())),
            ] {
                assert_eq!(
                    from(&[entries.clone(), vec![(key, system)]].concat()),
                    Err(PointError::CrsMismatch { key, given, keys })
                );
            }
        }
    }

    /// The number of coordinates fits the system named, and the error names
    /// the third one as it is, or would be, written.
    #[test]
    fn a_third_coordinate_that_does_not_fit_the_system_is_refused() {
        let f = Value::Float64;
        for crs in Crs::ALL {
            let families: &[[&'static str; 3]] = if crs.is_geographic() {
                &[["x", "y", "z"], ["longitude", "latitude", "height"]]
            } else {
                &[["x", "y", "z"]]
            };
            for &[x, y, z] in families {
                let mut entries = vec![
                    (x, f(1.0)),
                    (y, f(2.0)),
                    ("srid", Value::Int64(crs.srid().into())),
                ];
                let expected = if crs.is_3d() {
                    PointError::MissingCoordinate(z)
                } else {
                    entries.push((z, f(3.0)));
                    PointError::ExtraCoordinate { key: z, crs }
                };
                let error = from(&entries).unwrap_err();
                assert_eq!(error, expected, "{crs}");
                assert!(error.to_string().contains(&format!("`{z}`")), "{error}");
                // A null does not hide it.
                entries[0].1 = Value::Null;
                assert_eq!(from(&entries), Err(expected), "{crs}");
            }
        }
    }

    #[test]
    fn a_crs_and_an_srid_of_two_systems_are_refused() {
        let f = Value::Float64;
        for crs in Crs::ALL {
            for srid in Crs::ALL.into_iter().filter(|srid| *srid != crs) {
                for [x, y] in [["x", "y"], ["longitude", "latitude"]] {
                    assert_eq!(
                        from(&[
                            (x, f(1.0)),
                            (y, f(2.0)),
                            ("crs", Value::from(crs.name())),
                            ("srid", Value::Int64(srid.srid().into())),
                        ]),
                        Err(PointError::TwoSystems { crs, srid })
                    );
                }
            }
        }
    }

    #[test]
    fn unknown_crs_or_srid_are_refused() {
        let f = Value::Float64;
        assert_eq!(
            from(&[
                ("x", f(1.0)),
                ("y", f(2.0)),
                ("crs", Value::from("mercator"))
            ]),
            Err(PointError::UnknownCrs("mercator".to_string()))
        );
        assert_eq!(
            from(&[("x", f(1.0)), ("y", f(2.0)), ("srid", Value::Int64(3857))]),
            Err(PointError::UnknownSrid("3857".to_string()))
        );
        assert!(matches!(
            from(&[("x", f(1.0)), ("y", f(2.0)), ("srid", f(7203.0))]),
            Err(PointError::WrongType { key: "srid", .. })
        ));
        assert!(matches!(
            from(&[("x", f(1.0)), ("y", f(2.0)), ("crs", Value::Int64(7203))]),
            Err(PointError::WrongType { key: "crs", .. })
        ));
    }

    #[test]
    fn a_missing_coordinate_is_refused() {
        let f = Value::Float64;
        assert_eq!(
            from(&[("x", f(1.0))]),
            Err(PointError::MissingCoordinate("y"))
        );
        assert_eq!(
            from(&[("y", f(1.0)), ("z", f(1.0))]),
            Err(PointError::MissingCoordinate("x"))
        );
        assert_eq!(
            from(&[("latitude", f(1.0))]),
            Err(PointError::MissingCoordinate("longitude"))
        );
        assert_eq!(
            from(&[("longitude", f(1.0)), ("height", f(1.0))]),
            Err(PointError::MissingCoordinate("latitude"))
        );
        assert_eq!(from(&[]), Err(PointError::NoCoordinates));
        assert_eq!(
            from(&[("crs", Value::from("cartesian"))]),
            Err(PointError::NoCoordinates)
        );
    }

    #[test]
    fn keys_of_both_families_are_refused() {
        let f = Value::Float64;
        assert_eq!(
            from(&[("x", f(1.0)), ("latitude", f(2.0))]),
            Err(PointError::MixedCoordinates {
                cartesian: "x",
                geographic: "latitude"
            })
        );
        assert!(matches!(
            from(&[("longitude", f(1.0)), ("latitude", f(2.0)), ("z", f(3.0))]),
            Err(PointError::MixedCoordinates { cartesian: "z", .. })
        ));
    }

    #[test]
    fn an_unknown_key_is_refused_so_a_typo_makes_no_point() {
        let f = Value::Float64;
        assert_eq!(
            from(&[("longitude", f(1.0)), ("lat", f(2.0))]),
            Err(PointError::UnknownKey("lat".to_string()))
        );
        assert_eq!(
            from(&[("x", f(1.0)), ("y", f(2.0)), ("X", f(3.0))]),
            Err(PointError::UnknownKey("X".to_string()))
        );
    }

    #[test]
    fn degrees_out_of_range_are_refused() {
        let f = Value::Float64;
        assert_eq!(
            from(&[("longitude", f(0.0)), ("latitude", f(90.5))]),
            Err(PointError::LatitudeOutOfRange(90.5))
        );
        assert_eq!(
            from(&[("longitude", f(-180.5)), ("latitude", f(0.0))]),
            Err(PointError::LongitudeOutOfRange(-180.5))
        );
        // The bounds themselves are valid.
        assert!(from(&[("longitude", f(-180.0)), ("latitude", f(90.0))]).is_ok());
        assert!(from(&[("longitude", f(180.0)), ("latitude", f(-90.0))]).is_ok());
        // Cartesian takes any finite number.
        assert!(from(&[("x", f(1e300)), ("y", f(-1e300))]).is_ok());
    }

    #[test]
    fn a_coordinate_that_is_not_finite_or_not_a_number_is_refused() {
        let f = Value::Float64;
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    from(&[("x", f(bad)), ("y", f(0.0))]),
                    Err(PointError::NotFinite { key: "x", .. })
                ),
                "{bad}"
            );
            assert!(
                matches!(
                    from(&[
                        ("longitude", f(0.0)),
                        ("latitude", f(0.0)),
                        ("height", f(bad))
                    ]),
                    Err(PointError::NotFinite { key: "height", .. })
                ),
                "{bad}"
            );
        }
        assert_eq!(
            from(&[("x", Value::from("1")), ("y", f(0.0))]),
            Err(PointError::WrongType {
                key: "x",
                expected: "a number",
                found: "STRING"
            })
        );
        assert!(matches!(
            from(&[("x", f(0.0)), ("y", Value::Bool(true))]),
            Err(PointError::WrongType { key: "y", .. })
        ));
    }

    #[test]
    fn a_null_value_gives_no_point() {
        let f = Value::Float64;
        assert_eq!(from(&[("x", Value::Null), ("y", f(0.0))]), Ok(None));
        assert_eq!(
            from(&[
                ("longitude", f(0.0)),
                ("latitude", f(0.0)),
                ("height", Value::Null)
            ]),
            Ok(None)
        );
        assert_eq!(
            from(&[("x", f(0.0)), ("y", f(0.0)), ("crs", Value::Null)]),
            Ok(None)
        );
        assert_eq!(
            from(&[("x", f(0.0)), ("y", f(0.0)), ("srid", Value::Null)]),
            Ok(None)
        );
        // A bad key is an error even next to a null.
        assert!(from(&[("x", Value::Null), ("y", f(0.0)), ("w", f(0.0))]).is_err());
    }

    #[test]
    fn errors_name_the_key_or_value() {
        let f = Value::Float64;
        let message = |entries: &[(&str, Value)]| from(entries).unwrap_err().to_string();
        assert!(message(&[("longitude", f(1.0)), ("lat", f(2.0))]).contains("lat"));
        assert!(message(&[("x", f(1.0))]).contains("`y`"));
        assert!(message(&[("longitude", f(0.0)), ("latitude", f(91.0))]).contains("91"));
        let degrees = [("longitude", f(1.0)), ("latitude", f(2.0))];
        let flat = message(&[&degrees[..], &[("crs", Value::from("cartesian"))]].concat());
        assert!(flat.contains("crs") && flat.contains("cartesian"), "{flat}");
    }

    // ── the value ──────────────────────────────────────────────────

    #[test]
    fn negative_zero_equals_zero_and_hashes_alike() {
        let (a, b) = (cart(-0.0, 1.0), cart(0.0, 1.0));
        assert_eq!(a, b);
        assert_eq!(hash_of(&a), hash_of(&b));
        assert_eq!(a.cmp(&b), Ordering::Equal);
        let (a, b) = (wgs3(0.0, -0.0, -0.0), wgs3(-0.0, 0.0, 0.0));
        assert_eq!(a, b);
        assert_eq!(hash_of(&a), hash_of(&b));
    }

    #[test]
    fn points_equal_only_in_the_same_system() {
        assert_ne!(wgs(1.0, 2.0), cart(1.0, 2.0));
        assert_ne!(cart(1.0, 2.0), cart3(1.0, 2.0, 0.0));
        assert_ne!(wgs(1.0, 2.0), wgs3(1.0, 2.0, 0.0));
        assert_eq!(cart3(1.0, 2.0, 3.0), cart3(1.0, 2.0, 3.0));
        assert_ne!(cart3(1.0, 2.0, 3.0), cart3(1.0, 2.0, 4.0));
    }

    #[test]
    fn the_total_order_is_srid_then_x_y_z() {
        let mut points = vec![
            cart3(0.0, 0.0, 1.0),
            cart(2.0, 0.0),
            wgs3(0.0, 0.0, 5.0),
            cart(1.0, 9.0),
            wgs(10.0, -5.0),
            cart(1.0, -9.0),
            wgs(-10.0, 5.0),
            cart3(0.0, 0.0, -1.0),
        ];
        points.sort();
        assert_eq!(
            points,
            vec![
                wgs(-10.0, 5.0),
                wgs(10.0, -5.0),
                wgs3(0.0, 0.0, 5.0),
                cart(1.0, -9.0),
                cart(1.0, 9.0),
                cart(2.0, 0.0),
                cart3(0.0, 0.0, -1.0),
                cart3(0.0, 0.0, 1.0),
            ]
        );
    }

    #[test]
    fn display_gives_the_srid_and_coordinates() {
        assert_eq!(
            wgs(4.9041, 52.3676).to_string(),
            "point({srid: 4326, x: 4.9041, y: 52.3676})"
        );
        assert_eq!(
            cart3(1.0, 2.0, 3.5).to_string(),
            "point({srid: 9157, x: 1.0, y: 2.0, z: 3.5})"
        );
    }

    #[test]
    fn components_follow_the_system() {
        let p = wgs3(4.9, 52.4, 12.0);
        assert_eq!((p.x(), p.y(), p.z()), (4.9, 52.4, Some(12.0)));
        assert_eq!(
            (p.longitude(), p.latitude(), p.height()),
            (Some(4.9), Some(52.4), Some(12.0))
        );
        let p = wgs(4.9, 52.4);
        assert_eq!((p.z(), p.height()), (None, None));
        let p = cart3(1.0, 2.0, 3.0);
        assert_eq!(
            (p.longitude(), p.latitude(), p.height(), p.z()),
            (None, None, None, Some(3.0))
        );
        assert_eq!(cart(1.0, 2.0).z(), None);
    }

    /// Every name on every system; a component the point lacks and a name no
    /// point has give none.
    #[test]
    fn components_read_by_name() {
        let f = |number: f64| Some(Value::Float64(number));
        let system = |crs: Crs| {
            (
                Some(Value::from(crs.name())),
                Some(Value::Int64(crs.srid().into())),
            )
        };
        for (point, [x, y, z, longitude, latitude, height]) in [
            (
                wgs(4.9, 52.4),
                [f(4.9), f(52.4), None, f(4.9), f(52.4), None],
            ),
            (
                wgs3(4.9, 52.4, 12.0),
                [f(4.9), f(52.4), f(12.0), f(4.9), f(52.4), f(12.0)],
            ),
            (cart(1.0, 2.0), [f(1.0), f(2.0), None, None, None, None]),
            (
                cart3(1.0, 2.0, 3.0),
                [f(1.0), f(2.0), f(3.0), None, None, None],
            ),
        ] {
            let (crs, srid) = system(point.crs());
            for (name, expected) in [
                ("x", x),
                ("y", y),
                ("z", z),
                ("longitude", longitude),
                ("latitude", latitude),
                ("height", height),
                ("crs", crs),
                ("srid", srid),
                ("latitudes", None),
                ("year", None),
                ("", None),
            ] {
                let value = Value::Point(point);
                assert_eq!(value.component(name), expected, "{point}.{name}");
                assert_eq!(
                    value.component(&name.to_uppercase()),
                    expected,
                    "{point}.{name} in capitals"
                );
            }
        }
        // A temporal value keeps its own, and any other value has none.
        let date = Value::Date(crate::types::Date::from_ymd(2020, 5, 25).unwrap());
        assert_eq!(date.component("month"), Some(Value::Int64(5)));
        assert_eq!(date.component("x"), None);
        assert_eq!(Value::Int64(3).component("x"), None);
    }

    #[test]
    fn new_refuses_a_third_coordinate_that_does_not_fit_the_system() {
        assert_eq!(
            Point::new(Crs::Cartesian3d, 1.0, 2.0, None),
            Err(PointError::MissingCoordinate("z"))
        );
        assert_eq!(
            Point::new(Crs::Wgs84_3d, 1.0, 2.0, None),
            Err(PointError::MissingCoordinate("height"))
        );
        assert_eq!(
            Point::new(Crs::Cartesian, 1.0, 2.0, Some(3.0)),
            Err(PointError::ExtraCoordinate {
                key: "z",
                crs: Crs::Cartesian
            })
        );
    }

    #[test]
    fn crs_names_and_srids_round_trip() {
        for crs in Crs::ALL {
            assert_eq!(Crs::from_name(crs.name()), Some(crs));
            assert_eq!(Crs::from_srid(crs.srid().into()), Some(crs));
        }
        assert_eq!(Crs::ALL.map(Crs::srid), [4326, 4979, 7203, 9157]);
    }

    // ── codecs ─────────────────────────────────────────────────────

    #[test]
    fn the_codec_layout_round_trips_every_system() {
        for point in [
            wgs(4.9041, 52.3676),
            wgs3(-0.0, 90.0, -12.5),
            cart(f64::MAX, f64::MIN),
            cart3(1.0, 2.0, 3.0),
        ] {
            let mut bytes = Vec::new();
            point.encode_into(&mut bytes);
            assert_eq!(bytes.len(), point.encoded_len());
            assert_eq!(
                point.encoded_len(),
                if point.crs().is_3d() { 25 } else { 17 }
            );
            bytes.push(0xAA);
            let (decoded, used) = Point::decode(&bytes).unwrap();
            assert_eq!(decoded, point);
            assert_eq!(used, bytes.len() - 1);
        }
    }

    #[test]
    fn the_codec_refuses_what_is_no_point() {
        assert!(Point::decode(&[]).is_err());
        assert!(Point::decode(&[4]).is_err());
        assert!(Point::decode(&[0, 1, 2]).is_err());
        let mut bytes = vec![1];
        bytes.extend_from_slice(&0.0f64.to_le_bytes());
        bytes.extend_from_slice(&0.0f64.to_le_bytes());
        assert!(
            Point::decode(&bytes).is_err(),
            "a 3D point without its third coordinate"
        );
        let mut bytes = vec![0];
        bytes.extend_from_slice(&0.0f64.to_le_bytes());
        bytes.extend_from_slice(&91.0f64.to_le_bytes());
        assert!(Point::decode(&bytes).is_err(), "a latitude out of range");
        let mut bytes = vec![2];
        bytes.extend_from_slice(&f64::NAN.to_le_bytes());
        bytes.extend_from_slice(&0.0f64.to_le_bytes());
        assert!(Point::decode(&bytes).is_err(), "a NaN");
    }

    #[test]
    fn serde_round_trips_and_refuses_an_invalid_point() {
        let config = bincode::config::standard();
        for point in [
            wgs(4.9041, 52.3676),
            wgs3(1.0, 2.0, 3.0),
            cart(1.0, 2.0),
            cart3(1.0, 2.0, 3.0),
        ] {
            let bytes = bincode::serde::encode_to_vec(point, config).unwrap();
            let (decoded, _): (Point, _) =
                bincode::serde::decode_from_slice(&bytes, config).unwrap();
            assert_eq!(decoded, point);
        }
        for bad in [
            PointRepr(Crs::Wgs84, 0.0, 95.0, 0.0),
            PointRepr(Crs::Wgs84, 4.9041, 52.3676, 7.0),
            PointRepr(Crs::Cartesian, 1.0, 2.0, f64::NAN),
            PointRepr(Crs::Cartesian3d, 1.0, 2.0, f64::INFINITY),
        ] {
            let bytes = bincode::serde::encode_to_vec(&bad, config).unwrap();
            assert!(
                bincode::serde::decode_from_slice::<Point, _>(&bytes, config).is_err(),
                "{:?}",
                (bad.0, bad.1, bad.2, bad.3)
            );
        }
    }
}
