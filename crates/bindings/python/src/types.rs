//! Converts between Python and Grafeo value types automatically.
//!
//! | Python type | Grafeo type | Notes |
//! | ----------- | ----------- | ----- |
//! | `None` | `Null` | |
//! | `bool` | `Bool` | |
//! | `int` | `Int64` | Past 64 bits an exact `Decimal` (scale 0), past 38 digits an error |
//! | `float` | `Float64` | |
//! | `str` | `String` | |
//! | `list` | `List` | Converted recursively; a list of floats keeps their 64 bits |
//! | `grafeo.vector([...])` | `Vector` | 32-bit floats; read back as a `list` |
//! | `dict` | `Map` | Keys must be strings |
//! | `bytes` | `Bytes` | |
//! | `datetime` | `Timestamp` | Naive values are UTC; returned as naive UTC |
//! | `grafeo.Point` | `Point` | |

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{
    PyByteArray, PyBytes, PyDate, PyDateTime, PyDelta, PyDict, PyFloat, PyInt, PyList, PyString,
    PyTime, PyTuple, PyTzInfo,
};

use grafeo_common::types::{
    Date, Decimal, Duration, PropertyKey, Time, Timestamp, Value, ZonedDatetime,
};

use crate::error::{PyGrafeoError, PyGrafeoResult};

/// Wraps a Grafeo value for explicit type handling.
///
/// Usually you don't need this - Python types convert automatically. Use this
/// when you need explicit control like `Value.null()` or type checking.
#[pyclass(name = "Value")]
#[derive(Clone, Debug)]
pub struct PyValue {
    pub(crate) inner: Value,
}

/// The classes of `grafeo.terms`, imported once.
static IRI_CLASS: pyo3::sync::PyOnceLock<Py<pyo3::types::PyType>> = pyo3::sync::PyOnceLock::new();
static BLANK_NODE_CLASS: pyo3::sync::PyOnceLock<Py<pyo3::types::PyType>> =
    pyo3::sync::PyOnceLock::new();
static LITERAL_CLASS: pyo3::sync::PyOnceLock<Py<pyo3::types::PyType>> =
    pyo3::sync::PyOnceLock::new();

/// An RDF term as Python reads it: a `grafeo.IRI`, a `grafeo.BlankNode`
/// (its label without `_:`) or a `grafeo.Literal` (with `language` and
/// `datatype`), each a `str` of its text.
///
/// # Errors
///
/// A `GrafeoError` naming the term for a term of a kind this binding does
/// not know ([`UnsupportedTermKind`](grafeo_common::types::rdf::UnsupportedTermKind)),
/// and the Python error when `grafeo.terms` cannot build the term.
fn term_to_py(term: &grafeo_common::types::rdf::Term, py: Python<'_>) -> PyResult<Py<PyAny>> {
    use grafeo_common::types::rdf::{Literal, Term};
    let made = match term {
        Term::Iri(iri) => IRI_CLASS
            .import(py, "grafeo.terms", "IRI")
            .and_then(|class| class.call1((iri.as_str(),))),
        Term::BlankNode(node) => BLANK_NODE_CLASS
            .import(py, "grafeo.terms", "BlankNode")
            .and_then(|class| class.call1((node.id(),))),
        Term::Literal(literal) => LITERAL_CLASS
            .import(py, "grafeo.terms", "Literal")
            .and_then(|class| match literal.language() {
                Some(language) => class.call1((literal.value(), language)),
                None if literal.datatype() == Literal::XSD_STRING => {
                    class.call1((literal.value(),))
                }
                None => class.call1((literal.value(), py.None(), literal.datatype())),
            }),
        other => return Err(unsupported_term_kind(other).into()),
    };
    made.map(Bound::unbind)
}

/// The error for a term of a kind this binding does not know, as the
/// database reports it (a `GrafeoError` with the code of an unsupported
/// query feature).
fn unsupported_term_kind(term: &grafeo_common::types::rdf::Term) -> PyGrafeoError {
    PyGrafeoError::from(grafeo_common::utils::error::Error::from(
        grafeo_common::types::rdf::UnsupportedTermKind::of(term),
    ))
}

/// The RDF term a Python object is, when it is a `grafeo.IRI`, a
/// `grafeo.BlankNode` or a `grafeo.Literal`.
fn py_term(obj: &Bound<'_, PyAny>) -> PyGrafeoResult<Option<grafeo_common::types::rdf::Term>> {
    use grafeo_common::types::rdf::{Literal, Term};
    if !obj.is_instance_of::<PyString>() {
        return Ok(None);
    }
    let py = obj.py();
    let class = |cell: &'static pyo3::sync::PyOnceLock<Py<pyo3::types::PyType>>, name: &str| {
        cell.import(py, "grafeo.terms", name)
            .map_err(|e| PyGrafeoError::Type(format!("grafeo.terms unavailable: {e}")))
    };
    let text = || -> PyGrafeoResult<String> {
        obj.extract::<String>()
            .map_err(|e| PyGrafeoError::Type(format!("cannot read term {obj}: {e}")))
    };
    if obj.is_instance(class(&IRI_CLASS, "IRI")?).unwrap_or(false) {
        return Ok(Some(Term::iri(text()?)));
    }
    if obj
        .is_instance(class(&BLANK_NODE_CLASS, "BlankNode")?)
        .unwrap_or(false)
    {
        return Ok(Some(Term::blank(text()?)));
    }
    if obj
        .is_instance(class(&LITERAL_CLASS, "Literal")?)
        .unwrap_or(false)
    {
        let attribute = |name: &str| -> PyGrafeoResult<Option<String>> {
            obj.getattr(name)
                .and_then(|value| value.extract::<Option<String>>())
                .map_err(|e| PyGrafeoError::Type(format!("cannot read the {name} of {obj}: {e}")))
        };
        let value = text()?;
        return Ok(Some(
            match (attribute("language")?, attribute("datatype")?) {
                (Some(language), _) => Term::lang_literal(value, language),
                (None, Some(datatype)) if datatype != Literal::XSD_STRING => {
                    Term::typed_literal(value, datatype)
                }
                _ => Term::literal(value),
            },
        ));
    }
    Ok(None)
}

/// The class of what [`vector`] returns, a `list` that is stored as a vector.
fn vector_class(py: Python<'_>) -> PyResult<&Bound<'_, pyo3::types::PyType>> {
    static VECTOR_CLASS: pyo3::sync::PyOnceLock<Py<pyo3::types::PyType>> =
        pyo3::sync::PyOnceLock::new();
    VECTOR_CLASS.import(py, "grafeo.vectors", "Vector")
}

/// Whether a sequence is what [`vector`] returned.
fn is_vector(obj: &Bound<'_, PyAny>) -> PyGrafeoResult<bool> {
    // Almost every list is a plain one: no class to look at.
    if obj.is_exact_instance_of::<PyList>() || !obj.is_instance_of::<PyList>() {
        return Ok(false);
    }
    vector_class(obj.py())
        .and_then(|class| obj.is_instance(class))
        .map_err(|e| PyGrafeoError::Type(format!("grafeo.vectors unavailable: {e}")))
}

#[pymethods]
impl PyValue {
    /// Create a null value.
    #[staticmethod]
    fn null() -> Self {
        Self { inner: Value::Null }
    }

    /// Create a boolean value.
    #[staticmethod]
    fn boolean(v: bool) -> Self {
        Self {
            inner: Value::Bool(v),
        }
    }

    /// Create an integer value.
    #[staticmethod]
    fn integer(v: i64) -> Self {
        Self {
            inner: Value::Int64(v),
        }
    }

    /// Create a float value.
    #[staticmethod]
    fn float(v: f64) -> Self {
        Self {
            inner: Value::Float64(v),
        }
    }

    /// Create a string value.
    #[staticmethod]
    fn string(v: String) -> Self {
        Self {
            inner: Value::String(v.into()),
        }
    }

    /// Check if value is null.
    fn is_null(&self) -> bool {
        matches!(self.inner, Value::Null)
    }

    /// Get boolean value.
    fn as_bool(&self) -> PyGrafeoResult<bool> {
        match &self.inner {
            Value::Bool(v) => Ok(*v),
            _ => Err(PyGrafeoError::Type("Value is not a boolean".into())),
        }
    }

    /// Get integer value.
    fn as_int(&self) -> PyGrafeoResult<i64> {
        match &self.inner {
            Value::Int64(v) => Ok(*v),
            _ => Err(PyGrafeoError::Type("Value is not an integer".into())),
        }
    }

    /// Get float value.
    fn as_float(&self) -> PyGrafeoResult<f64> {
        match &self.inner {
            Value::Float64(v) => Ok(*v),
            _ => Err(PyGrafeoError::Type("Value is not a float".into())),
        }
    }

    /// Get string value.
    fn as_str(&self) -> PyGrafeoResult<String> {
        match &self.inner {
            Value::String(v) => Ok(v.to_string()),
            _ => Err(PyGrafeoError::Type("Value is not a string".into())),
        }
    }

    fn __repr__(&self) -> String {
        format!("Value({:?})", self.inner)
    }

    fn __str__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

impl PyValue {
    /// [`Self::from_py`] for a named value: a conversion error names it, as
    /// `parameter 'x'` or `property 'v'`.
    pub fn from_py_named(obj: &Bound<'_, PyAny>, what: &str, name: &str) -> PyGrafeoResult<Value> {
        Self::from_py(obj).map_err(|error| match error {
            PyGrafeoError::Type(message) => {
                PyGrafeoError::Type(format!("{what} '{name}': {message}"))
            }
            other => other,
        })
    }

    /// Converts a Python object to a Grafeo Value.
    pub fn from_py(obj: &Bound<'_, PyAny>) -> PyGrafeoResult<Value> {
        Self::from_py_at(obj, 0)
    }

    /// [`from_py`](Self::from_py) for a value inside `depth` lists and
    /// dicts: one nested deeper than a stored value is refused before its
    /// conversion recurses further (a deep one would overflow the stack).
    fn from_py_at(obj: &Bound<'_, PyAny>, depth: usize) -> PyGrafeoResult<Value> {
        use grafeo_common::storage::MAX_PROPERTY_VALUE_DEPTH;

        let too_deep = || {
            PyGrafeoError::InvalidArgument(format!(
                "the value nests lists and dicts more than {MAX_PROPERTY_VALUE_DEPTH} levels deep"
            ))
        };
        if obj.is_none() {
            return Ok(Value::Null);
        }

        // The usual kinds by their exact type: a check below that fails makes a Python error and
        // drops it. A subclass can be an RDF term or a number, so it takes them all.
        if let Ok(text) = obj.cast_exact::<PyString>()
            && let Ok(text) = text.to_str()
        {
            return Ok(Value::String(text.into()));
        }
        if let Ok(float) = obj.cast_exact::<PyFloat>() {
            return Ok(Value::Float64(float.value()));
        }
        if obj.is_exact_instance_of::<PyInt>()
            && let Ok(int) = obj.extract::<i64>()
        {
            return Ok(Value::Int64(int));
        }
        let is_dict = obj.is_exact_instance_of::<PyDict>();
        if !is_dict
            && !obj.is_exact_instance_of::<PyList>()
            && !obj.is_exact_instance_of::<PyTuple>()
        {
            // An RDF term (a `str` subclass) before the strings: the exact term.
            if let Some(term) = py_term(obj)? {
                return Ok(Value::RdfTerm(std::sync::Arc::new(term)));
            }

            if let Ok(v) = obj.extract::<bool>() {
                return Ok(Value::Bool(v));
            }

            if let Ok(v) = obj.extract::<i64>() {
                return Ok(Value::Int64(v));
            }

            // An int past 64 bits is an exact DECIMAL up to 38 digits (an i128
            // holds every one of them), and an error past that.
            if obj.is_instance_of::<PyInt>() {
                let too_wide =
                    || PyGrafeoError::Type(format!("the integer {obj} has more than 38 digits"));
                let wide = obj.extract::<i128>().map_err(|_| too_wide())?;
                return Value::from_wide_integer(wide).map_err(|_| too_wide());
            }

            // decimal.Decimal before float: it converts to a float, which would
            // lose its exact value. `format(d, 'f')` writes `1E+3` as `1000`.
            let decimal_type = obj
                .py()
                .import("decimal")
                .and_then(|module| module.getattr("Decimal"))
                .map_err(|e| PyGrafeoError::Type(format!("decimal module unavailable: {e}")))?;
            if obj.is_instance(&decimal_type).unwrap_or(false) {
                let text: String = obj
                    .py()
                    .import("builtins")
                    .and_then(|builtins| builtins.getattr("format"))
                    .and_then(|format| format.call1((obj, "f")))
                    .and_then(|text| text.extract())
                    .map_err(|e| PyGrafeoError::Type(format!("cannot read decimal {obj}: {e}")))?;
                return Decimal::parse(&text).map(Value::Decimal).map_err(|e| {
                    PyGrafeoError::Type(format!("decimal {obj} has no exact value here: {e}"))
                });
            }

            if let Ok(v) = obj.extract::<f64>() {
                return Ok(Value::Float64(v));
            }

            if let Ok(v) = obj.extract::<String>() {
                return Ok(Value::String(v.into()));
            }

            // Bytes before sequences: `bytes` and `bytearray` are sequences of
            // ints, so the list case below would read them as a list.
            if obj.is_instance_of::<PyBytes>() || obj.is_instance_of::<PyByteArray>() {
                let bytes: Vec<u8> = obj
                    .extract()
                    .map_err(|e| PyGrafeoError::Type(format!("Cannot read bytes: {}", e)))?;
                return Ok(Value::Bytes(bytes.into()));
            }
        }

        if !is_dict && let Ok(v) = obj.extract::<Vec<Bound<'_, PyAny>>>() {
            if !v.is_empty() && is_vector(obj)? {
                let components: Vec<f32> = v
                    .iter()
                    .map(|item| item.extract::<f32>())
                    .collect::<Result<_, _>>()
                    .map_err(|e| PyGrafeoError::Type(format!("a vector holds numbers: {e}")))?;
                return Ok(Value::Vector(components.into()));
            }
            if depth >= MAX_PROPERTY_VALUE_DEPTH {
                return Err(too_deep());
            }
            // A list of only floats, such as an embedding, without the checks per item.
            if v.iter().all(|item| item.is_instance_of::<PyFloat>())
                && let Ok(floats) = v
                    .iter()
                    .map(|item| item.extract::<f64>().map(Value::Float64))
                    .collect::<Result<Vec<_>, _>>()
            {
                return Ok(Value::List(floats.into()));
            }
            let mut items = Vec::new();
            for item in v {
                items.push(Self::from_py_at(&item, depth + 1)?);
            }
            return Ok(Value::List(items.into()));
        }

        if obj.is_instance_of::<PyDict>() {
            // SAFETY: We just checked it's a PyDict instance
            let dict: &Bound<'_, PyDict> = obj
                .cast()
                .map_err(|e| PyGrafeoError::Type(format!("Cannot cast to dict: {}", e)))?;
            if depth >= MAX_PROPERTY_VALUE_DEPTH {
                return Err(too_deep());
            }
            let mut map = BTreeMap::new();
            for (key, value) in dict.iter() {
                let key_str: String = key
                    .extract()
                    .map_err(|e| PyGrafeoError::Type(format!("Dict key must be string: {}", e)))?;
                map.insert(
                    PropertyKey::new(key_str),
                    Self::from_py_at(&value, depth + 1)?,
                );
            }
            return Ok(Value::Map(Arc::new(map)));
        }

        // Handle bytes

        // A Grafeo temporal (`grafeo.Time` and the others) is its engine value.
        if let Some(value) = crate::temporal::value_of(obj) {
            return Ok(value);
        }

        if let Some(value) = crate::point::value_of(obj) {
            return Ok(value);
        }

        // Handle datetime. Naive datetimes are UTC, the same convention used
        // when timestamps are returned, so values round-trip on any machine.
        // An aware one keeps its UTC offset, as a zoned datetime.
        if obj.is_instance_of::<PyDateTime>() {
            let micros = datetime_to_utc_micros(obj)
                .map_err(|e| PyGrafeoError::Type(format!("Failed to convert datetime: {}", e)))?;
            if let Some(offset) = utc_offset_seconds(obj)? {
                return Ok(Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(
                    Timestamp::from_micros(micros),
                    offset,
                )));
            }
            if !(MIN_PYTHON_MICROS..=MAX_PYTHON_MICROS).contains(&micros) {
                return Err(PyGrafeoError::Type(format!(
                    "datetime {obj} is outside year 1 to 9999 in UTC, so it could not be read back"
                )));
            }
            return Ok(Value::Timestamp(Timestamp::from_micros(micros)));
        }

        // A date, and a time of day: aware, it keeps its UTC offset, as a
        // time read from a query comes back.
        if obj.is_instance_of::<PyDate>() {
            return date_value(obj)
                .map_err(|e| PyGrafeoError::Type(format!("Failed to convert date: {}", e)));
        }
        if obj.is_instance_of::<PyTime>() {
            return time_value(obj);
        }
        // A `timedelta` is a duration of days and a time part, both with its
        // sign: `timedelta(hours=-1)` is `PT-1H`, not one day back plus 23 hours.
        if obj.is_instance_of::<PyDelta>() {
            let micros = timedelta_micros(obj)
                .map_err(|e| PyGrafeoError::Type(format!("Failed to convert timedelta: {}", e)))?;
            // Days and a time part under a day, both with the sign of the
            // whole: each fits an i64 for every `timedelta`.
            let day = i128::from(MICROS_PER_DAY);
            let parts = i64::try_from(micros / day)
                .ok()
                .zip(i64::try_from((micros % day) * 1000).ok());
            let Some((days, nanos)) = parts else {
                return Err(PyGrafeoError::Type(format!("{obj} is out of range")));
            };
            return Ok(Value::Duration(Duration::new(0, days, nanos)));
        }

        let type_name = obj
            .get_type()
            .name()
            .map_or_else(|_| "<unknown>".to_string(), |s| s.to_string());
        Err(PyGrafeoError::Type(format!(
            "Unsupported Python type: {}",
            type_name
        )))
    }

    /// Converts a Grafeo Value to a Python object.
    ///
    /// # Errors
    ///
    /// A `GrafeoError` for an RDF term of a kind this binding does not know,
    /// at any depth (see [`term_to_py`]).
    ///
    /// # Panics
    ///
    /// Panics on memory exhaustion during Python object allocation.
    pub fn to_py(value: &Value, py: Python<'_>) -> PyResult<Py<PyAny>> {
        use pyo3::conversion::IntoPyObjectExt;

        Ok(match value {
            Value::RdfTerm(term) => term_to_py(term, py)?,
            Value::Null => py.None(),
            // PyO3 conversions for primitive types only fail on memory exhaustion
            Value::Bool(v) => (*v)
                .into_py_any(py)
                .expect("bool to Python conversion cannot fail"),
            Value::Int64(v) => (*v)
                .into_py_any(py)
                .expect("i64 to Python conversion cannot fail"),
            Value::Float64(v) => (*v)
                .into_py_any(py)
                .expect("f64 to Python conversion cannot fail"),
            Value::String(v) => {
                let s: &str = v.as_ref();
                s.into_py_any(py)
                    .expect("str to Python conversion cannot fail")
            }
            Value::List(items) => {
                let py_items = items
                    .iter()
                    .map(|v| Self::to_py(v, py))
                    .collect::<PyResult<Vec<_>>>()?;
                PyList::new(py, py_items)
                    .expect("PyList creation only fails on memory exhaustion")
                    .unbind()
                    .into_any()
            }
            Value::Map(map) => {
                let dict = PyDict::new(py);
                for (k, v) in map.as_ref() {
                    dict.set_item(k.as_str(), Self::to_py(v, py)?)
                        .expect("dict.set_item only fails on memory exhaustion");
                }
                dict.unbind().into_any()
            }
            Value::Bytes(bytes) => PyBytes::new(py, bytes.as_ref()).unbind().into_any(),
            // A temporal comes back as Python's own type where that holds it
            // exactly, and as a Grafeo type where it does not.
            Value::Time(t)
                if t.nanosecond() % 1000 != 0
                    || t.offset_seconds().is_some_and(|s| s % 60 != 0) =>
            {
                grafeo_temporal(py, value)?
            }
            // `utc_offset_seconds` refuses such an offset on the way back in.
            Value::ZonedDatetime(zdt) if zdt.offset_seconds() % 60 != 0 => {
                grafeo_temporal(py, value)?
            }
            Value::Timestamp(_) | Value::Date(_) | Value::Time(_) | Value::ZonedDatetime(_) => {
                match native_temporal(py, value) {
                    Ok(native) => native,
                    Err(_) => grafeo_temporal(py, value)?,
                }
            }
            Value::Decimal(d) => {
                let decimal_mod = py.import("decimal").expect("decimal module should exist");
                decimal_mod
                    .getattr("Decimal")
                    .and_then(|class| class.call1((d.to_string(),)))
                    .map_or_else(|_| py.None(), |value| value.unbind().into_any())
            }
            Value::Duration(d) if timedelta_holds(d) => match native_temporal(py, value) {
                Ok(native) => native,
                Err(_) => grafeo_temporal(py, value)?,
            },
            Value::Duration(_) => grafeo_temporal(py, value)?,
            Value::Point(point) => crate::point::PyGrafeoPoint(*point).into_py_any(py)?,
            Value::Vector(v) => {
                // Convert vector to Python list of floats
                let py_floats: Vec<f32> = v.iter().copied().collect();
                PyList::new(py, py_floats)
                    .expect("PyList creation only fails on memory exhaustion")
                    .unbind()
                    .into_any()
            }
            Value::Path { nodes, edges } => {
                let dict = PyDict::new(py);
                let py_nodes = nodes
                    .iter()
                    .map(|v| Self::to_py(v, py))
                    .collect::<PyResult<Vec<_>>>()?;
                let py_edges = edges
                    .iter()
                    .map(|v| Self::to_py(v, py))
                    .collect::<PyResult<Vec<_>>>()?;
                dict.set_item(
                    "nodes",
                    PyList::new(py, py_nodes)
                        .expect("PyList creation only fails on memory exhaustion"),
                )
                .expect("dict.set_item only fails on memory exhaustion");
                dict.set_item(
                    "edges",
                    PyList::new(py, py_edges)
                        .expect("PyList creation only fails on memory exhaustion"),
                )
                .expect("dict.set_item only fails on memory exhaustion");
                dict.unbind().into_any()
            }
            Value::GCounter(counts) => {
                // Expose as {"$gcounter": {"replica": count, ...}, "$value": total}
                use pyo3::conversion::IntoPyObjectExt;
                let dict = PyDict::new(py);
                let replicas = PyDict::new(py);
                let mut total: u64 = 0;
                for (replica, count) in counts.iter() {
                    total += count;
                    replicas
                        .set_item(replica.as_str(), *count)
                        .expect("dict.set_item only fails on memory exhaustion");
                }
                dict.set_item("$gcounter", replicas)
                    .expect("dict.set_item only fails on memory exhaustion");
                dict.set_item("$value", total)
                    .expect("dict.set_item only fails on memory exhaustion");
                dict.into_py_any(py)
                    .expect("dict to Python conversion cannot fail")
            }
            Value::OnCounter { pos, neg } => {
                use pyo3::conversion::IntoPyObjectExt;
                let pos_sum: u128 = pos.values().copied().map(u128::from).sum();
                let neg_sum: u128 = neg.values().copied().map(u128::from).sum();
                let net: i128 = pos_sum.cast_signed() - neg_sum.cast_signed();
                let dict = PyDict::new(py);
                dict.set_item("$pncounter", true)
                    .expect("dict.set_item only fails on memory exhaustion");
                dict.set_item("$value", net)
                    .expect("dict.set_item only fails on memory exhaustion");
                dict.into_py_any(py)
                    .expect("dict to Python conversion cannot fail")
            }
            _ => {
                let s = value.to_string();
                s.into_py_any(py)
                    .expect("str to Python conversion cannot fail")
            }
        })
    }
}

const MICROS_PER_SECOND: i64 = 1_000_000;
const MICROS_PER_DAY: i64 = 86_400 * MICROS_PER_SECOND;

/// `datetime(1970, 1, 1)`, naive, built once.
fn unix_epoch(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    static EPOCH: pyo3::sync::PyOnceLock<Py<PyAny>> = pyo3::sync::PyOnceLock::new();
    EPOCH
        .get_or_try_init(py, || {
            PyDateTime::new(py, 1970, 1, 1, 0, 0, 0, 0, None).map(|epoch| epoch.into_any().unbind())
        })
        .map(|epoch| epoch.bind(py).clone())
}

/// Microseconds since the Unix epoch for `0001-01-01T00:00:00` and
/// `9999-12-31T23:59:59.999999`, the range a Python datetime can hold.
const MIN_PYTHON_MICROS: i64 = -62_135_596_800 * MICROS_PER_SECOND;
const MAX_PYTHON_MICROS: i64 = 253_402_300_800 * MICROS_PER_SECOND - 1;

/// Microseconds since the Unix epoch for a Python datetime. A naive datetime
/// is read as UTC; an aware one has its UTC offset subtracted.
///
/// Uses exact integer arithmetic (`datetime.timestamp()` reads naive values
/// as local time and goes through a float), and never builds the UTC
/// datetime itself, which can fall outside years 1-9999 near the limits.
fn datetime_to_utc_micros(obj: &Bound<'_, PyAny>) -> PyResult<i64> {
    let py = obj.py();
    let offset = obj.call_method0("utcoffset")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("tzinfo", py.None())?;
    let wall_clock = obj.call_method("replace", (), Some(&kwargs))?;
    let since_epoch = wall_clock.call_method1("__sub__", (unix_epoch(py)?,))?;
    let offset_micros = if offset.is_none() {
        0
    } else {
        timedelta_micros(&offset)?
    };
    // A datetime's wall clock and offset are within years 1 to 9999 and a
    // day, so this fits.
    i64::try_from(timedelta_micros(&since_epoch)? - offset_micros)
        .map_err(|_| pyo3::exceptions::PyOverflowError::new_err(format!("{obj} is out of range")))
}

/// Total microseconds of a Python `timedelta`, as an `i128`: a `timedelta`
/// holds up to 999,999,999 days, past what an `i64` of microseconds holds.
fn timedelta_micros(delta: &Bound<'_, PyAny>) -> PyResult<i128> {
    let days: i128 = delta.getattr("days")?.extract::<i64>()?.into();
    let seconds: i128 = delta.getattr("seconds")?.extract::<i64>()?.into();
    let micros: i128 = delta.getattr("microseconds")?.extract::<i64>()?.into();
    Ok(days * i128::from(MICROS_PER_DAY) + seconds * i128::from(MICROS_PER_SECOND) + micros)
}

/// The `Date` of a Python `datetime.date` (not a `datetime`).
fn date_value(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    let year: i32 = obj.getattr("year")?.extract()?;
    let month: u32 = obj.getattr("month")?.extract()?;
    let day: u32 = obj.getattr("day")?.extract()?;
    Date::from_ymd(year, month, day)
        .map(Value::Date)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("{obj} is out of range")))
}

/// The `Time` of a Python `datetime.time`: an aware one keeps its UTC
/// offset, as `Value::Time` holds it.
fn time_value(obj: &Bound<'_, PyAny>) -> PyGrafeoResult<Value> {
    let failed = |e: PyErr| PyGrafeoError::Type(format!("Failed to convert time: {e}"));
    let field = |name: &str| -> PyGrafeoResult<u32> {
        obj.getattr(name).and_then(|v| v.extract()).map_err(failed)
    };
    let time = Time::from_hms_nano(
        field("hour")?,
        field("minute")?,
        field("second")?,
        field("microsecond")? * 1000,
    )
    .ok_or_else(|| PyGrafeoError::Type(format!("{obj} is out of range")))?;
    Ok(Value::Time(match utc_offset_seconds(obj)? {
        Some(seconds) => time.with_offset(seconds),
        None => time,
    }))
}

/// A value as a dataframe column built without pyarrow holds it: a duration
/// as `{"months", "days", "nanos"}` at any depth, as the Arrow export's
/// struct reads in pyarrow and polars, a point as its text, as that export
/// writes it, and every other value as a row gives it, so a dataframe has the
/// same values with or without pyarrow.
pub(crate) fn dataframe_value(value: &Value, py: Python<'_>) -> PyResult<Py<PyAny>> {
    use pyo3::conversion::IntoPyObjectExt;
    match value {
        Value::Duration(d) => {
            let dict = PyDict::new(py);
            dict.set_item("months", d.months())?;
            dict.set_item("days", d.days())?;
            dict.set_item("nanos", d.nanos())?;
            dict.into_py_any(py)
        }
        Value::Point(point) => point.to_string().into_py_any(py),
        Value::List(items) => {
            let items = items
                .iter()
                .map(|item| dataframe_value(item, py))
                .collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, items)?.into_py_any(py)
        }
        Value::Map(map) => {
            let dict = PyDict::new(py);
            for (key, item) in map.iter() {
                dict.set_item(key.as_str(), dataframe_value(item, py)?)?;
            }
            dict.into_py_any(py)
        }
        other => PyValue::to_py(other, py),
    }
}

/// The UTC offset of an aware `datetime` or `time` in seconds, `None` for a
/// naive one.
///
/// # Errors
///
/// An offset that is not whole minutes (`+00:19:32`, Amsterdam before 1937)
/// with GQLSTATUS 22009: GQL's time zone displacement is hours and minutes,
/// and rounding it would shift the value silently.
fn utc_offset_seconds(obj: &Bound<'_, PyAny>) -> PyGrafeoResult<Option<i32>> {
    let failed = |e: PyErr| PyGrafeoError::Type(format!("Failed to read the UTC offset: {e}"));
    let offset = obj.call_method0("utcoffset").map_err(failed)?;
    if offset.is_none() {
        return Ok(None);
    }
    let micros = timedelta_micros(&offset).map_err(failed)?;
    if micros % i128::from(60 * MICROS_PER_SECOND) != 0 {
        return Err(grafeo_common::utils::error::Error::from(
            grafeo_common::utils::error::QueryError::new(
                grafeo_common::utils::error::QueryErrorKind::InvalidTimeZoneDisplacement,
                format!(
                    "{obj} has a UTC offset of {offset}, which is not whole minutes: \
                     a time zone displacement is hours and minutes"
                ),
            ),
        )
        .into());
    }
    i32::try_from(micros / i128::from(MICROS_PER_SECOND))
        .map(Some)
        .map_err(|_| PyGrafeoError::Type(format!("{obj} has no valid offset")))
}

/// Python's own type for a temporal `value`: a `date`, a `time` (cut to
/// microseconds), a naive UTC `datetime` for a timestamp, an aware
/// `datetime` for a zoned datetime, or a `timedelta` (cut to microseconds)
/// for a duration without months.
///
/// # Errors
///
/// When Python's type cannot hold the value (a year outside 1 to 9999), or
/// `value` is no temporal.
pub(crate) fn native_temporal(py: Python<'_>, value: &Value) -> PyResult<Py<PyAny>> {
    // PyO3's constructors look the type up once; through `py.import` and a
    // keyword call, a day duration read twice as slowly as the dict before it.
    let utc_offset =
        |seconds: i32| PyTzInfo::fixed_offset(py, PyDelta::new(py, 0, seconds, 0, true)?);
    let native = match value {
        Value::Date(d) => PyDate::new(py, d.year(), field(d.month())?, field(d.day())?)?.into_any(),
        Value::Time(t) => {
            let tzinfo = t.offset_seconds().map(utc_offset).transpose()?;
            PyTime::new(
                py,
                field(t.hour())?,
                field(t.minute())?,
                field(t.second())?,
                t.nanosecond() / 1000,
                tzinfo.as_ref(),
            )?
            .into_any()
        }
        Value::Timestamp(ts) => utc_micros_to_datetime(py, ts.as_micros())?,
        Value::Duration(d) if d.months() == 0 => {
            timedelta(py, d.days(), d.nanos() / 1000)?.into_any()
        }
        Value::Duration(d) => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{d} has months, which a timedelta cannot hold"
            )));
        }
        Value::ZonedDatetime(zdt) => {
            let (date, time) = (zdt.to_local_date(), zdt.to_local_time());
            PyDateTime::new(
                py,
                date.year(),
                field(date.month())?,
                field(date.day())?,
                field(time.hour())?,
                field(time.minute())?,
                field(time.second())?,
                time.nanosecond() / 1000,
                Some(&utc_offset(zdt.offset_seconds())?),
            )?
            .into_any()
        }
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{other} is not a date or time"
            )));
        }
    };
    Ok(native.unbind())
}

/// A month, day, hour, minute or second as the `u8` Python's constructors
/// take; Grafeo's types keep each under 60.
fn field(value: u32) -> PyResult<u8> {
    u8::try_from(value)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err(format!("{value} is out of range")))
}

/// `timedelta(days=days, microseconds=micros)`, its parts split so each fits
/// the constructor's `i32`.
fn timedelta(py: Python<'_>, days: i64, micros: i64) -> PyResult<Bound<'_, PyDelta>> {
    let overflow = || {
        pyo3::exceptions::PyOverflowError::new_err(format!(
            "{days} days and {micros} microseconds are out of range"
        ))
    };
    let days = days
        .checked_add(micros.div_euclid(MICROS_PER_DAY))
        .and_then(|days| i32::try_from(days).ok())
        .ok_or_else(overflow)?;
    let rest = micros.rem_euclid(MICROS_PER_DAY);
    // `rest` is under a day: its seconds are under 86,400.
    let seconds = i32::try_from(rest / MICROS_PER_SECOND).map_err(|_| overflow())?;
    let micros = i32::try_from(rest % MICROS_PER_SECOND).map_err(|_| overflow())?;
    PyDelta::new(py, days, seconds, micros, true)
}

/// Whether a `timedelta` holds `duration` exactly, so that passed back it is
/// the same duration: no months, whole microseconds, and a time part under a
/// day with the sign of the days (a `timedelta` normalises `P1DT-1H` to 23
/// hours, which a parameter reads as `PT23H`).
fn timedelta_holds(duration: &Duration) -> bool {
    const NANOS_PER_DAY: i64 = MICROS_PER_DAY * 1000;
    let (days, nanos) = (duration.days(), duration.nanos());
    duration.months() == 0
        && nanos % 1000 == 0
        && nanos.abs() < NANOS_PER_DAY
        && (days == 0 || nanos == 0 || days.signum() == nanos.signum())
}

/// The Grafeo type for a temporal `value` Python's own type cannot hold.
fn grafeo_temporal(py: Python<'_>, value: &Value) -> PyResult<Py<PyAny>> {
    use crate::temporal::{
        PyGrafeoDate, PyGrafeoDuration, PyGrafeoTime, PyGrafeoTimestamp, PyGrafeoZonedDateTime,
    };
    use pyo3::conversion::IntoPyObjectExt;
    match value {
        Value::Date(d) => PyGrafeoDate(*d).into_py_any(py),
        Value::Time(t) => PyGrafeoTime(*t).into_py_any(py),
        Value::Timestamp(ts) => PyGrafeoTimestamp(*ts).into_py_any(py),
        Value::ZonedDatetime(zdt) => PyGrafeoZonedDateTime(*zdt).into_py_any(py),
        Value::Duration(d) => PyGrafeoDuration(*d).into_py_any(py),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{other} is not a date or time"
        ))),
    }
}

/// A naive UTC datetime for microseconds since the Unix epoch.
///
/// Built as `epoch + timedelta`, which is exact and, unlike
/// `datetime.fromtimestamp`, also works for dates before 1970 on Windows.
fn utc_micros_to_datetime(py: Python<'_>, micros: i64) -> PyResult<Bound<'_, PyAny>> {
    unix_epoch(py)?.call_method1("__add__", (timedelta(py, 0, micros)?,))
}

impl From<Value> for PyValue {
    fn from(inner: Value) -> Self {
        Self { inner }
    }
}

impl From<PyValue> for Value {
    fn from(py_val: PyValue) -> Self {
        py_val.inner
    }
}

/// Makes a vector of a list, a tuple or an array of numbers: a `list` of
/// 32-bit floats that is stored as a vector, the small and fast form for
/// embeddings.
///
/// ```python
/// import grafeo
/// vec = grafeo.vector([0.1, 0.2, 0.3])
/// db.create_node(['Doc'], {'embedding': vec})
/// ```
///
/// A plain list of floats is stored as a list of 64-bit floats. A property
/// with a vector index stores either as a vector, so it needs no `vector()`.
#[pyfunction]
pub fn vector(py: Python<'_>, values: Vec<f32>) -> PyResult<Bound<'_, PyAny>> {
    if values.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "vector() requires at least one element",
        ));
    }
    vector_class(py)?.call1((values,))
}
