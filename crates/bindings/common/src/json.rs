//! Bidirectional conversion between `serde_json::Value` and `grafeo Value`.
//!
//! Used by the Node.js and C bindings for parameter parsing and result
//! serialization. The C binding adds a thin wrapper for its `$timestamp_us`
//! convention on top of [`value_to_json`].

use std::collections::BTreeMap;
use std::sync::Arc;

use base64::Engine as _;

use grafeo_common::types::rdf::{Literal, Term, UnsupportedTermKind};
use grafeo_common::types::{Point, PropertyKey, Value, map_of_entries};
use grafeo_engine::memory_usage::MemoryUsage;

/// The memory report as a JSON object, with the `rdf` and `cdc` parts also when they hold
/// nothing, which the report's own serialization leaves out.
///
/// # Errors
///
/// An error of the serialization, which the report's plain fields do not raise.
pub fn memory_usage_to_json(usage: &MemoryUsage) -> serde_json::Result<serde_json::Value> {
    let mut json = serde_json::to_value(usage)?;
    json["rdf"] = serde_json::to_value(&usage.rdf)?;
    json["cdc"] = serde_json::to_value(&usage.cdc)?;
    Ok(json)
}

/// Convert a `serde_json::Value` to a Grafeo [`Value`].
///
/// A number follows [`Value::from_number_text`] on its source text (the
/// workspace reads JSON with `arbitrary_precision`): an integer is an `Int64`
/// when it fits 64 bits, else an exact `Decimal` up to 38 digits; any other
/// number is a `Float64`. A tagged object (see [`tagged_value`]) is the value
/// it stands for.
///
/// # Errors
///
/// An integer with more than 38 digits or a float past the `Float64` range.
pub fn json_to_value(v: &serde_json::Value) -> Result<Value, String> {
    Ok(match v {
        serde_json::Value::Null => Value::Null,
        serde_json::Value::Bool(b) => Value::Bool(*b),
        serde_json::Value::Number(n) => {
            Value::from_number_text(n.as_str()).map_err(|error| error.to_string())?
        }
        // A string is a string, "NaN" too: a float that JSON cannot write
        // comes as the `$float` tag (see `tagged_value`).
        serde_json::Value::String(s) => Value::String(s.as_str().into()),
        serde_json::Value::Array(arr) => {
            let items = arr
                .iter()
                .map(json_to_value)
                .collect::<Result<Vec<_>, _>>()?;
            Value::List(items.into())
        }
        serde_json::Value::Object(obj) => {
            let mut map = BTreeMap::new();
            for (k, v) in obj {
                map.insert(PropertyKey::new(k.clone()), json_to_value(v)?);
            }
            tagged_value(&map).unwrap_or_else(|| Value::Map(Arc::new(map)))
        }
    })
}

/// The value a tagged map stands for, the encoding JSON and JavaScript use
/// for the types they have no literal for: `{ "$timestamp_us": 1700000000000000 }`
/// (used by the C binding), `{ "$date": "2024-01-15" }`, `{ "$time": ... }`,
/// `{ "$duration": ... }`, `{ "$zoned_datetime": ... }`,
/// `{ "$decimal": "1.50" }`, a point (see [`point_tag`]) and an RDF term `{ "$term": { "type": "uri",
/// "value": ... } }` (see [`term_to_json`]), each as the map's only key
/// (with other keys it is a map). `None` when the map is none of these, or
/// its content does not read.
#[must_use]
pub fn tagged_value(map: &BTreeMap<PropertyKey, Value>) -> Option<Value> {
    let text = |key: &str| map.get(&PropertyKey::new(key)).and_then(Value::as_str);
    if map.len() == 1
        && let Some(Value::Map(term)) = map.get(&PropertyKey::new(TERM_TAG))
        && let Some(term) = json_term(term)
    {
        return Some(Value::RdfTerm(Arc::new(term)));
    }
    // A tag is the value only as the map's one key, as `$decimal` and
    // `$term` are: with other keys the map is a map.
    if map.len() != 1 {
        return None;
    }
    if let Some(float) = map.get(&PropertyKey::new(FLOAT_TAG)).and_then(tagged_float) {
        return Some(Value::Float64(float));
    }
    if let Some(Value::String(text)) = map.get(&PropertyKey::new(BYTES_TAG))
        && let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(text.as_str())
    {
        return Some(Value::Bytes(bytes.into()));
    }
    if let Some(Value::Int64(micros)) = map.get(&PropertyKey::new("$timestamp_us")) {
        return Some(Value::Timestamp(
            grafeo_common::types::Timestamp::from_micros(*micros),
        ));
    }
    if let Some(d) = text("$date").and_then(grafeo_common::types::Date::parse) {
        return Some(Value::Date(d));
    }
    if let Some(t) = text("$time").and_then(grafeo_common::types::Time::parse_display) {
        return Some(Value::Time(t));
    }
    if let Some(d) = text("$duration").and_then(grafeo_common::types::Duration::parse) {
        return Some(Value::Duration(d));
    }
    if let Some(Ok(d)) = text("$decimal").map(grafeo_common::types::Decimal::parse) {
        return Some(Value::Decimal(d));
    }
    if let Some(zdt) =
        text("$zoned_datetime").and_then(grafeo_common::types::ZonedDatetime::parse_display)
    {
        return Some(Value::ZonedDatetime(zdt));
    }
    if let Some(Value::Map(content)) = map.get(&PropertyKey::new(POINT_TAG))
        && let Ok(Some(point)) = Point::from_map(content)
    {
        return Some(Value::Point(point));
    }
    None
}

/// The key of the tag a point travels in as JSON (see [`point_tag`]).
pub const POINT_TAG: &str = "$point";

/// A point as the tagged map every JSON and JavaScript result gives it as:
/// `{"$point": {"crs": "wgs-84", "longitude": 4.9041, "latitude": 52.3676}}`,
/// with `height` in 3D, and `x`, `y` (and `z`) for the Cartesian systems.
/// [`tagged_value`] reads it back; content that `point({...})` would refuse
/// leaves the map a map.
#[must_use]
pub fn point_tag(point: &Point) -> Value {
    let keys = if point.crs().is_geographic() {
        ["longitude", "latitude", "height"]
    } else {
        ["x", "y", "z"]
    };
    let coordinates = [Some(point.x()), Some(point.y()), point.z()];
    let content = keys
        .into_iter()
        .zip(coordinates)
        .filter_map(|(key, value)| Some((PropertyKey::new(key), Value::Float64(value?))))
        .chain([(PropertyKey::new("crs"), Value::from(point.crs().name()))])
        .collect();
    let content = Value::Map(Arc::new(map_of_entries(content)));
    Value::Map(Arc::new(BTreeMap::from([(
        PropertyKey::new(POINT_TAG),
        content,
    )])))
}

/// The key of the tag bytes travel in as JSON: `{"$bytes": "AQL/"}`, their
/// standard base64 with padding. Text that is no base64 leaves the map a map.
pub const BYTES_TAG: &str = "$bytes";

/// The key of the tag a float travels in as JSON when JSON cannot write it
/// (`NaN`, `Infinity`, `-Infinity`) or the sender's JSON would write it as an
/// integer: `{"$float": "NaN"}`, `{"$float": 3}`.
pub const FLOAT_TAG: &str = "$float";

/// The float a `$float` tag's value stands for: the text `NaN`, `Infinity`
/// or `-Infinity`, or a number, as a number or as its text; `None` for any
/// other value, so the map stays a map.
fn tagged_float(value: &Value) -> Option<f64> {
    match value {
        Value::Float64(float) => Some(*float),
        #[allow(
            clippy::cast_precision_loss,
            reason = "a tagged integer asks for that float (`3` for 3.0): past 2^53 the nearest f64 is the float asked for"
        )]
        Value::Int64(int) => Some(*int as f64),
        Value::Decimal(decimal) => decimal.to_string().parse().ok(),
        Value::String(text) => match text.as_str() {
            "NaN" => Some(f64::NAN),
            "Infinity" => Some(f64::INFINITY),
            "-Infinity" => Some(f64::NEG_INFINITY),
            other => other.parse::<f64>().ok().filter(|float| float.is_finite()),
        },
        _ => None,
    }
}

/// The key of the tag an RDF term travels in as JSON (see [`term_to_json`]).
pub const TERM_TAG: &str = "$term";

/// A language tag as a term holds it: in lowercase, as tags compare without
/// case (RDF 1.1 Concepts, section 3.3).
fn language_tag(tag: &str) -> String {
    tag.to_lowercase()
}

/// The RDF term the content of a `$term` tag stands for: `type` (`uri`,
/// `literal` or `bnode`) and `value`, and for a literal an optional
/// `xml:lang` or `datatype`, and no other key.
fn json_term(map: &BTreeMap<PropertyKey, Value>) -> Option<Term> {
    let text = |key: &str| map.get(&PropertyKey::new(key)).and_then(Value::as_str);
    let known = ["type", "value", "xml:lang", "datatype"];
    if !map.keys().all(|key| known.contains(&key.as_str())) {
        return None;
    }
    let value = text("value")?;
    Some(match text("type")? {
        "uri" if map.len() == 2 => Term::iri(value),
        "bnode" if map.len() == 2 => Term::blank(value),
        "literal" => match (text("xml:lang"), text("datatype")) {
            (Some(lang), None) => Term::lang_literal(value, language_tag(lang)),
            (None, Some(datatype)) => Term::typed_literal(value, datatype),
            (None, None) if map.len() == 2 => Term::literal(value),
            _ => return None,
        },
        _ => return None,
    })
}

/// An RDF term as JSON: the `$term` tag, as the object's only key, holding
/// the term form of the SPARQL 1.1 Query Results JSON format (section
/// 3.2.2): `{"$term": {"type": "uri", "value": ...}}`, `{"$term": {"type":
/// "bnode", "value": <label>}}`, `{"$term": {"type": "literal", "value":
/// ...}}` with `xml:lang` for a tagged literal and `datatype` for a typed one
/// other than `xsd:string`. The tag keeps a map that has the SPARQL form's
/// keys a map, as `$date` and `$decimal` do for their types.
///
/// # Errors
///
/// [`UnsupportedTermKind`] for a term of a kind this binding does not know.
pub fn term_to_json(term: &Term) -> Result<serde_json::Value, UnsupportedTermKind> {
    let term = match term {
        Term::Iri(iri) => serde_json::json!({ "type": "uri", "value": iri.as_str() }),
        Term::BlankNode(node) => serde_json::json!({ "type": "bnode", "value": node.id() }),
        Term::Literal(literal) => match literal.language() {
            Some(lang) => serde_json::json!({
                "type": "literal",
                "value": literal.value(),
                "xml:lang": lang,
            }),
            None if literal.datatype() == Literal::XSD_STRING => {
                serde_json::json!({ "type": "literal", "value": literal.value() })
            }
            None => serde_json::json!({
                "type": "literal",
                "value": literal.value(),
                "datatype": literal.datatype(),
            }),
        },
        other => return Err(UnsupportedTermKind::of(other)),
    };
    Ok(serde_json::json!({ TERM_TAG: term }))
}

/// The RDF term an object in the RDF/JS data model stands for (the form
/// the Node.js and WASM bindings return terms in, and other libraries make
/// them in), from its parts: `termType` `NamedNode` or `BlankNode` with a
/// `value`, or `Literal` with a `value`, a `language` (`""` or none for no
/// tag) and the `value` of its `datatype`. A literal with a language is a
/// tagged literal, whatever its datatype, and its tag is kept in lowercase;
/// one without a datatype is a simple literal. `None` for another
/// `termType` (`Variable`, `DefaultGraph`, `Quad`).
#[must_use]
pub fn rdfjs_term(
    term_type: &str,
    value: &str,
    language: Option<&str>,
    datatype: Option<&str>,
) -> Option<Term> {
    Some(match term_type {
        "NamedNode" => Term::iri(value),
        "BlankNode" => Term::blank(value),
        "Literal" => match (language, datatype) {
            (Some(lang), _) if !lang.is_empty() => Term::lang_literal(value, language_tag(lang)),
            (_, Some(datatype)) => Term::typed_literal(value, datatype),
            _ => Term::literal(value),
        },
        _ => return None,
    })
}

/// Convert a Grafeo [`Value`] to a `serde_json::Value`.
///
/// Timestamps are encoded as `{ "$timestamp_us": <micros> }`, decimals as
/// `{ "$decimal": "1.50" }` (the text with its scale), RDF terms as
/// `{ "$term": { "type": ..., "value": ... } }` (see [`term_to_json`]),
/// points as the `$point` tag (see [`point_tag`]).
/// Bytes are encoded as the `$bytes` tag, their standard base64 (see
/// [`BYTES_TAG`]), which [`json_to_value`] reads back as bytes.
/// Vectors are encoded as a JSON array of floats.
///
/// # Errors
///
/// [`UnsupportedTermKind`] for an RDF term of a kind this binding does not
/// know, also inside a list, a map or a path.
pub fn value_to_json(v: &Value) -> Result<serde_json::Value, UnsupportedTermKind> {
    Ok(match v {
        Value::Null => serde_json::Value::Null,
        Value::Bool(b) => serde_json::Value::Bool(*b),
        Value::Int64(i) => serde_json::json!(*i),
        Value::Float64(f) => {
            // JSON has no NaN or infinities: they go as the `$float` tag
            if f.is_nan() {
                serde_json::json!({ FLOAT_TAG: "NaN" })
            } else if f.is_infinite() {
                serde_json::json!({ FLOAT_TAG: if f.is_sign_positive() { "Infinity" } else { "-Infinity" } })
            } else {
                serde_json::json!(*f)
            }
        }
        Value::String(s) => serde_json::Value::String(s.to_string()),
        Value::Bytes(b) => {
            serde_json::json!({ BYTES_TAG: base64::engine::general_purpose::STANDARD.encode(b) })
        }
        Value::Timestamp(ts) => serde_json::json!({ "$timestamp_us": ts.as_micros() }),
        Value::Date(d) => serde_json::json!({ "$date": d.to_string() }),
        Value::Time(t) => serde_json::json!({ "$time": t.to_string() }),
        Value::Duration(d) => serde_json::json!({ "$duration": d.to_string() }),
        Value::ZonedDatetime(zdt) => serde_json::json!({ "$zoned_datetime": zdt.to_string() }),
        Value::Decimal(d) => serde_json::json!({ "$decimal": d.to_string() }),
        Value::List(items) => {
            serde_json::Value::Array(items.iter().map(value_to_json).collect::<Result<_, _>>()?)
        }
        Value::Map(map) => {
            let obj = map
                .iter()
                .map(|(k, v)| Ok((k.as_str().to_string(), value_to_json(v)?)))
                .collect::<Result<serde_json::Map<String, serde_json::Value>, _>>()?;
            serde_json::Value::Object(obj)
        }
        Value::Vector(vec) => {
            serde_json::Value::Array(vec.iter().map(|&f| serde_json::json!(f)).collect())
        }
        Value::Path { nodes, edges } => {
            serde_json::json!({
                "$path": {
                    "nodes": nodes.iter().map(value_to_json).collect::<Result<Vec<_>, _>>()?,
                    "edges": edges.iter().map(value_to_json).collect::<Result<Vec<_>, _>>()?,
                }
            })
        }
        Value::GCounter(counts) => {
            let obj: serde_json::Map<String, serde_json::Value> = counts
                .iter()
                .map(|(k, v)| (k.clone(), serde_json::json!(v)))
                .collect();
            serde_json::json!({ "$gcounter": serde_json::Value::Object(obj) })
        }
        Value::OnCounter { pos, neg } => {
            let pos_obj: serde_json::Map<String, serde_json::Value> = pos
                .iter()
                .map(|(k, v)| (k.clone(), serde_json::json!(v)))
                .collect();
            let neg_obj: serde_json::Map<String, serde_json::Value> = neg
                .iter()
                .map(|(k, v)| (k.clone(), serde_json::json!(v)))
                .collect();
            serde_json::json!({
                "$pncounter": {
                    "pos": serde_json::Value::Object(pos_obj),
                    "neg": serde_json::Value::Object(neg_obj),
                }
            })
        }
        Value::RdfTerm(term) => term_to_json(term)?,
        Value::Point(point) => value_to_json(&point_tag(point))?,
        _ => serde_json::Value::String(v.to_string()),
    })
}

/// Convert a JSON params object to a `HashMap<String, Value>`.
///
/// Returns `None` if the input is `None`. Returns an error string if the
/// input is not a JSON object.
///
/// # Errors
///
/// Returns `Err` if `params` is `Some` but the contained value is not a JSON
/// object, or a parameter has no value (see [`json_to_value`]); the error
/// names the parameter.
pub fn json_params_to_map(
    params: Option<&serde_json::Value>,
) -> Result<Option<std::collections::HashMap<String, Value>>, String> {
    let Some(params) = params else {
        return Ok(None);
    };
    let Some(obj) = params.as_object() else {
        return Err("params must be an object".into());
    };
    let mut map = std::collections::HashMap::with_capacity(obj.len());
    for (key, value) in obj {
        let value = json_to_value(value).map_err(|error| format!("parameter '{key}': {error}"))?;
        map.insert(key.clone(), value);
    }
    Ok(Some(map))
}

#[cfg(test)]
mod tests {
    use grafeo_common::types::{Decimal, Timestamp};

    use super::*;

    /// [`super::json_to_value`] for a value that has one.
    fn json_to_value(v: &serde_json::Value) -> Value {
        super::json_to_value(v).unwrap()
    }

    /// [`super::value_to_json`] for a value of a kind it knows.
    fn value_to_json(v: &Value) -> serde_json::Value {
        super::value_to_json(v).unwrap()
    }

    fn term(term: Term) -> Value {
        Value::RdfTerm(Arc::new(term))
    }

    /// Each kind of term as the `$term` tag, and back.
    #[test]
    fn rdf_terms_round_trip_as_term_tags() {
        let xsd_date = "http://www.w3.org/2001/XMLSchema#date";
        let tagged = |term: serde_json::Value| serde_json::json!({ "$term": term });
        for (value, json) in [
            (
                term(Term::iri("http://example.org/Kraków")),
                tagged(serde_json::json!({"type": "uri", "value": "http://example.org/Kraków"})),
            ),
            (
                term(Term::blank("b0")),
                tagged(serde_json::json!({"type": "bnode", "value": "b0"})),
            ),
            (
                term(Term::literal("Apple")),
                tagged(serde_json::json!({"type": "literal", "value": "Apple"})),
            ),
            (
                term(Term::lang_literal("Pomme", "fr")),
                tagged(serde_json::json!({"type": "literal", "value": "Pomme", "xml:lang": "fr"})),
            ),
            (
                term(Term::typed_literal("2026-01-15", xsd_date)),
                tagged(serde_json::json!({
                    "type": "literal", "value": "2026-01-15", "datatype": xsd_date
                })),
            ),
        ] {
            assert_eq!(value_to_json(&value), json, "{value}");
            assert_eq!(json_to_value(&json), value, "{json}");
        }
        // A tag is read without the case of its language tag.
        assert_eq!(
            json_to_value(&tagged(
                serde_json::json!({"type": "literal", "value": "Pomme", "xml:lang": "FR"})
            )),
            term(Term::lang_literal("Pomme", "fr"))
        );
        // A tag with a datatype of xsd:string is the simple literal.
        assert_eq!(
            json_to_value(&tagged(serde_json::json!({
                "type": "literal", "value": "Apple",
                "datatype": "http://www.w3.org/2001/XMLSchema#string"
            }))),
            term(Term::literal("Apple"))
        );
    }

    /// A point of each system as the `$point` tag, and back, also inside a
    /// list and a map.
    #[test]
    fn points_round_trip_as_point_tags() {
        use grafeo_common::types::Crs;
        let point = |crs, x, y, z| Value::Point(Point::new(crs, x, y, z).unwrap());
        for (value, json) in [
            (
                point(Crs::Wgs84, 4.9041, 52.3676, None),
                serde_json::json!({"$point": {
                    "crs": "wgs-84", "longitude": 4.9041, "latitude": 52.3676
                }}),
            ),
            (
                point(Crs::Wgs84_3d, 6.8652, 45.8326, Some(4805.59)),
                serde_json::json!({"$point": {
                    "crs": "wgs-84-3d", "longitude": 6.8652, "latitude": 45.8326, "height": 4805.59
                }}),
            ),
            (
                point(Crs::Cartesian, 3.0, -0.5, None),
                serde_json::json!({"$point": {"crs": "cartesian", "x": 3.0, "y": -0.5}}),
            ),
            (
                point(Crs::Cartesian3d, 0.1, 0.2, Some(0.3)),
                serde_json::json!({"$point": {
                    "crs": "cartesian-3d", "x": 0.1, "y": 0.2, "z": 0.3
                }}),
            ),
        ] {
            assert_eq!(value_to_json(&value), json, "{value}");
            assert_eq!(json_to_value(&json), value, "{json}");
            let inside = Value::List(vec![value, Value::Null].into());
            assert_eq!(json_to_value(&value_to_json(&inside)), inside);
        }
        // The coordinates alone name the system, and integers are coordinates.
        assert_eq!(
            json_to_value(&serde_json::json!({"$point": {"x": 1, "y": 2}})),
            point(Crs::Cartesian, 1.0, 2.0, None)
        );
        assert_eq!(
            json_to_value(&serde_json::json!({"$point": {"latitude": 52, "longitude": 5}})),
            point(Crs::Wgs84, 5.0, 52.0, None)
        );
        // With a WGS84 system, `x` and `y` are degrees; the tag a point comes
        // back as has the names of its system.
        for system in [
            serde_json::json!({"x": 5, "y": 52, "crs": "wgs-84"}),
            serde_json::json!({"x": 5, "y": 52, "srid": 4326}),
        ] {
            let read = json_to_value(&serde_json::json!({"$point": system}));
            assert_eq!(read, point(Crs::Wgs84, 5.0, 52.0, None), "{system}");
            assert_eq!(
                value_to_json(&read),
                serde_json::json!({"$point": {"crs": "wgs-84", "longitude": 5.0, "latitude": 52.0}})
            );
        }
    }

    /// Only the `$point` tag alone, with content that makes a point, is one:
    /// a map of coordinates and a tag with anything else stay maps, and come
    /// back as they went in.
    #[test]
    fn maps_shaped_like_points_stay_maps() {
        for json in [
            serde_json::json!({"crs": "cartesian", "x": 1.0, "y": 2.0}),
            serde_json::json!({"$point": {"x": 1.0, "y": 2.0}, "name": "Paris"}),
            serde_json::json!({"$point": {"x": 1.0}}),
            serde_json::json!({"$point": {"x": 1.0, "y": null}}),
            serde_json::json!({"$point": {"x": 1.0, "y": 2.0, "note": "a"}}),
            serde_json::json!({"$point": {"x": 1.0, "latitude": 2.0}}),
            serde_json::json!({"$point": {"crs": "cartesian", "longitude": 1.0, "latitude": 2.0}}),
            serde_json::json!({"$point": {"crs": "wgs-84", "x": 1.0, "y": 2.0, "z": 3.0}}),
            serde_json::json!({"$point": {"longitude": 4.9, "latitude": 95.0}}),
            serde_json::json!({"$point": [1.0, 2.0]}),
            serde_json::json!({"$point": "1 2"}),
        ] {
            let value = json_to_value(&json);
            assert!(matches!(value, Value::Map(_)), "{json}");
            assert_eq!(value_to_json(&value), json, "{json}");
        }
    }

    /// A map with the keys of a SPARQL JSON term is a map: only the `$term`
    /// tag makes a term, and a tag with other keys, another type or other
    /// content is a map too.
    #[test]
    fn maps_shaped_like_terms_stay_maps() {
        for json in [
            serde_json::json!({"type": "uri", "value": "http://example.org/Paris"}),
            serde_json::json!({"type": "literal", "value": "Pomme", "xml:lang": "fr"}),
            serde_json::json!({"type": "bnode", "value": "b0"}),
            serde_json::json!({"$term": {"type": "uri", "value": "x"}, "other": 1}),
            serde_json::json!({"$term": {"type": "page", "value": "x"}}),
            serde_json::json!({"$term": {"type": "uri", "value": "x", "xml:lang": "en"}}),
            serde_json::json!({"$term": {"type": "uri", "value": "x", "extra": 1}}),
            serde_json::json!({"$term": "http://example.org/Paris"}),
        ] {
            let value = json_to_value(&json);
            assert!(matches!(value, Value::Map(_)), "{json}");
            assert_eq!(value_to_json(&value), json, "{json}");
        }
    }

    /// An RDF/JS object (the Node.js and WASM result form) reads as its term.
    #[test]
    fn rdf_js_objects_read_as_terms() {
        let xsd = |name: &str| format!("http://www.w3.org/2001/XMLSchema#{name}");
        let lang_string = "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString";
        assert_eq!(
            rdfjs_term("NamedNode", "http://example.org/a", None, None),
            Some(Term::iri("http://example.org/a"))
        );
        assert_eq!(
            rdfjs_term("BlankNode", "b0", None, None),
            Some(Term::blank("b0"))
        );
        assert_eq!(
            rdfjs_term("Literal", "x", Some(""), Some(&xsd("string"))),
            Some(Term::literal("x"))
        );
        assert_eq!(
            rdfjs_term("Literal", "x", None, None),
            Some(Term::literal("x"))
        );
        assert_eq!(
            rdfjs_term("Literal", "x", Some("nl"), Some(lang_string)),
            Some(Term::lang_literal("x", "nl"))
        );
        // A tag is kept in lowercase, as tags compare without case.
        assert_eq!(
            rdfjs_term("Literal", "x", Some("en-GB"), Some(lang_string)),
            Some(Term::lang_literal("x", "en-gb"))
        );
        assert_eq!(
            rdfjs_term("Literal", "x", Some(""), Some(&xsd("integer"))),
            Some(Term::typed_literal("x", xsd("integer")))
        );
        for term_type in ["Quad", "Variable", "DefaultGraph"] {
            assert_eq!(rdfjs_term(term_type, "x", None, None), None, "{term_type}");
        }
    }

    /// JSON text read as the C binding and LOAD DATA read it.
    fn parsed(text: &str) -> serde_json::Value {
        serde_json::from_str(text).unwrap()
    }

    /// An integer past 64 bits is an exact decimal up to 38 digits, read from
    /// its source text; past 38 digits it is an error naming the parameter.
    #[test]
    fn integers_past_64_bits_are_exact_decimals() {
        let decimal = |text: &str| Value::Decimal(Decimal::parse(text).unwrap());
        let largest = "9".repeat(38);
        for text in [
            "9223372036854775808",
            "18446744073709551616",
            "-9223372036854775809",
            largest.as_str(),
        ] {
            assert_eq!(json_to_value(&parsed(text)), decimal(text), "{text}");
        }
        assert_eq!(
            json_to_value(&parsed("9223372036854775807")),
            Value::Int64(i64::MAX)
        );
        let nested = json_to_value(&parsed(
            r#"{"m": {"big": 18446744073709551616}, "l": [3, 9223372036854775808]}"#,
        ));
        let Value::Map(map) = nested else {
            panic!("{nested:?}")
        };
        assert_eq!(
            map.get(&PropertyKey::new("l")),
            Some(&Value::List(
                vec![Value::Int64(3), decimal("9223372036854775808")].into()
            ))
        );
        let too_wide = format!("1{}", "0".repeat(38));
        let error = json_params_to_map(Some(&parsed(&format!(
            r#"{{"x": 1, "big": [{too_wide}]}}"#
        ))))
        .unwrap_err();
        assert_eq!(
            error,
            format!("parameter 'big': the integer {too_wide} has more than 38 digits")
        );
        assert!(super::json_to_value(&parsed("1e400")).is_err());
    }

    /// A float keeps its value whatever its text: `1.50` is the float 1.5,
    /// and a value written back is the same JSON number.
    #[test]
    fn floats_keep_their_value_and_type() {
        for (text, float) in [
            ("1.50", 1.5),
            ("-0.25", -0.25),
            ("1e300", 1e300),
            ("2.0", 2.0),
        ] {
            assert_eq!(
                json_to_value(&parsed(text)),
                Value::Float64(float),
                "{text}"
            );
        }
        assert_eq!(value_to_json(&Value::Float64(1.5)), parsed("1.5"));
        assert_eq!(value_to_json(&Value::Int64(7)), parsed("7"));
    }

    /// A decimal travels as `{"$decimal": "1.50"}` both ways and keeps its
    /// scale; a tag that is not a decimal stays a map.
    #[test]
    fn decimals_round_trip_as_tagged_text() {
        let decimal = Value::Decimal(grafeo_common::types::Decimal::parse("-1.50").unwrap());
        let json = value_to_json(&decimal);
        assert_eq!(json, serde_json::json!({ "$decimal": "-1.50" }));
        match json_to_value(&json) {
            Value::Decimal(back) => assert_eq!(back.to_string(), "-1.50"),
            other => panic!("came back as {other:?}"),
        }
        let not_a_decimal = json_to_value(&serde_json::json!({ "$decimal": "1.2.3" }));
        assert!(matches!(not_a_decimal, Value::Map(_)), "{not_a_decimal:?}");
        // With other keys the object is a map, all of its keys kept.
        let map = json_to_value(&serde_json::json!({ "$decimal": "1", "other": 2 }));
        assert!(matches!(&map, Value::Map(m) if m.len() == 2), "{map:?}");
        // A plain JSON number stays a float.
        assert_eq!(json_to_value(&serde_json::json!(1.5)), Value::Float64(1.5));
    }

    #[test]
    fn roundtrip_primitives() {
        assert_eq!(json_to_value(&serde_json::json!(null)), Value::Null);
        assert_eq!(json_to_value(&serde_json::json!(true)), Value::Bool(true));
        assert_eq!(json_to_value(&serde_json::json!(42)), Value::Int64(42));
        assert_eq!(json_to_value(&serde_json::json!(1.5)), Value::Float64(1.5));
        assert_eq!(
            json_to_value(&serde_json::json!("hello")),
            Value::String("hello".into())
        );
    }

    #[test]
    fn roundtrip_timestamp() {
        let ts = Value::Timestamp(Timestamp::from_micros(1_000_000));
        let json = value_to_json(&ts);
        let back = json_to_value(&json);
        assert_eq!(ts, back);
    }

    #[test]
    fn roundtrip_nested() {
        let json = serde_json::json!({"a": [1, 2, 3], "b": {"c": true}});
        let val = json_to_value(&json);
        let back = value_to_json(&val);
        assert_eq!(json, back);
    }

    #[test]
    fn params_conversion() {
        let params = serde_json::json!({"name": "Alix", "age": 30});
        let map = json_params_to_map(Some(&params)).unwrap().unwrap();
        assert_eq!(map.get("name"), Some(&Value::String("Alix".into())));
        assert_eq!(map.get("age"), Some(&Value::Int64(30)));
    }

    /// A report that holds nothing still has its `rdf` and `cdc` parts, every field of them.
    #[test]
    fn memory_usage_has_every_part() {
        let json = memory_usage_to_json(&MemoryUsage::default()).unwrap();
        assert_eq!(json["rdf"]["snapshot_bytes"], 0);
        assert_eq!(json["cdc"]["event_count"], 0);
        assert_eq!(json["store"]["clean_bytes"], 0);
        assert_eq!(json["spill"]["limit_bytes"], serde_json::Value::Null);
    }

    #[test]
    fn params_none() {
        assert!(json_params_to_map(None).unwrap().is_none());
    }

    #[test]
    fn params_not_object() {
        let params = serde_json::json!([1, 2, 3]);
        assert!(json_params_to_map(Some(&params)).is_err());
    }

    #[test]
    fn roundtrip_bytes() {
        let v = Value::Bytes(Arc::new([1u8, 2, 3, 255]));
        let json = value_to_json(&v);
        // Bytes travel as the `$bytes` tag, standard base64, and back
        assert_eq!(json, serde_json::json!({ "$bytes": "AQID/w==" }));
        assert_eq!(json_to_value(&json), v);
        // Text that is no base64 leaves the map a map
        let not_bytes = json_to_value(&serde_json::json!({ "$bytes": "not base64!" }));
        assert!(matches!(not_bytes, Value::Map(_)), "{not_bytes:?}");
    }

    #[test]
    fn roundtrip_vector() {
        let v = Value::Vector(Arc::new([0.1f32, 0.2, 0.3]));
        let json = value_to_json(&v);
        assert!(json.is_array());
        assert_eq!(json.as_array().unwrap().len(), 3);
    }

    #[test]
    fn roundtrip_path() {
        let v = Value::Path {
            nodes: Arc::new([Value::Int64(1), Value::Int64(2)]),
            edges: Arc::new([Value::String("e".into())]),
        };
        let json = value_to_json(&v);
        assert!(json.get("$path").is_some());
    }

    #[test]
    fn roundtrip_date() {
        let d = grafeo_common::types::Date::parse("2024-01-15").unwrap();
        let v = Value::Date(d);
        let json = value_to_json(&v);
        let back = json_to_value(&json);
        assert_eq!(v, back);
    }

    #[test]
    fn roundtrip_time() {
        let t = grafeo_common::types::Time::parse("14:30:00").unwrap();
        let v = Value::Time(t);
        let json = value_to_json(&v);
        let back = json_to_value(&json);
        assert_eq!(v, back);
    }

    #[test]
    fn roundtrip_duration() {
        let d = grafeo_common::types::Duration::parse("PT1H30M").unwrap();
        let v = Value::Duration(d);
        let json = value_to_json(&v);
        let back = json_to_value(&json);
        assert_eq!(v, back);
    }

    #[test]
    fn roundtrip_duration_of_mixed_signs() {
        use grafeo_common::types::Duration;
        for (duration, text) in [
            (Duration::new(1, 0, -1_500_000_000), "P1MT-1.5S"),
            (Duration::new(1, 0, -500_000_000), "P1MT-0.5S"),
            (Duration::new(0, -1, 1_500_000_000), "P-1DT1.5S"),
            (Duration::new(0, -1, -500_000_000), "-P1DT0.5S"),
        ] {
            let json = value_to_json(&Value::Duration(duration));
            assert_eq!(json, serde_json::json!({ "$duration": text }));
            assert_eq!(json_to_value(&json), Value::Duration(duration), "{text}");
        }
    }

    #[test]
    fn roundtrip_zoned_datetime() {
        let zdt = grafeo_common::types::ZonedDatetime::parse("2024-01-15T14:30:00+01:00").unwrap();
        let v = Value::ZonedDatetime(zdt);
        let json = value_to_json(&v);
        let back = json_to_value(&json);
        assert_eq!(v, back);
    }

    #[test]
    fn value_to_json_gcounter() {
        let mut counts = std::collections::HashMap::new();
        counts.insert("node-a".to_string(), 10u64);
        counts.insert("node-b".to_string(), 5u64);
        let v = Value::GCounter(Arc::new(counts));
        let json = value_to_json(&v);
        let gcounter = json.get("$gcounter").expect("should have $gcounter key");
        assert!(gcounter.is_object());
        assert_eq!(gcounter["node-a"], serde_json::json!(10u64));
        assert_eq!(gcounter["node-b"], serde_json::json!(5u64));
    }

    #[test]
    fn value_to_json_oncounter() {
        let mut pos = std::collections::HashMap::new();
        pos.insert("r1".to_string(), 8u64);
        let mut neg = std::collections::HashMap::new();
        neg.insert("r1".to_string(), 3u64);
        let v = Value::OnCounter {
            pos: Arc::new(pos),
            neg: Arc::new(neg),
        };
        let json = value_to_json(&v);
        let on = json.get("$pncounter").expect("should have $pncounter key");
        assert_eq!(on["pos"]["r1"], serde_json::json!(8u64));
        assert_eq!(on["neg"]["r1"], serde_json::json!(3u64));
    }

    #[test]
    fn json_to_value_invalid_date_falls_through_to_map() {
        // $date with non-parseable string falls through to plain Map
        let json = serde_json::json!({ "$date": "not-a-date" });
        let v = json_to_value(&json);
        assert!(matches!(v, Value::Map(_)));
    }

    #[test]
    fn json_float_becomes_float64() {
        // f64 value that does not fit in i64
        let json = serde_json::json!(1.5e300f64);
        let v = json_to_value(&json);
        assert!(matches!(v, Value::Float64(_)));
    }
}
