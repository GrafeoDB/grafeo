//! Binary serialization for Values without serde overhead.
//!
//! This module provides efficient serialization for spilling operator state
//! to disk. The format is designed for:
//! - Minimal overhead (no schema, direct binary encoding)
//! - Fast serialization/deserialization
//! - Compact representation

use arcstr::ArcStr;
use grafeo_common::storage::MAX_VALUE_DEPTH;
use grafeo_common::types::rdf::Term;
use grafeo_common::types::{EdgeId, NodeId, Value};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::sync::Arc;

// Type tags for Value variants
const TAG_NULL: u8 = 0;
const TAG_BOOL: u8 = 1;
const TAG_INT64: u8 = 2;
const TAG_FLOAT64: u8 = 3;
const TAG_STRING: u8 = 4;
const TAG_BYTES: u8 = 5;
const TAG_TIMESTAMP: u8 = 6;
const TAG_LIST: u8 = 7;
const TAG_MAP: u8 = 8;
const TAG_VECTOR: u8 = 9;
const TAG_DATE: u8 = 10;
const TAG_TIME: u8 = 11;
const TAG_DURATION: u8 = 12;
const TAG_PATH: u8 = 13;
const TAG_ZONED_DATETIME: u8 = 14;
const TAG_GCOUNTER: u8 = 15;
const TAG_PNCOUNTER: u8 = 16;
const TAG_DECIMAL: u8 = 17;
const TAG_RDF_TERM: u8 = 18;
const TAG_NODE_REF: u8 = 19;
const TAG_EDGE_REF: u8 = 20;
const TAG_POINT: u8 = 21;

/// The kind byte after [`TAG_RDF_TERM`], as in the storage codec.
const RDF_IRI: u8 = 0;
const RDF_BLANK_NODE: u8 = 1;
const RDF_LITERAL: u8 = 2;

/// Serializes a Value to bytes.
///
/// Returns the number of bytes written.
///
/// # Errors
///
/// Returns an error if writing fails, or if the value nests lists, maps and
/// paths deeper than [`MAX_VALUE_DEPTH`] (as the storage codec refuses it),
/// so a decode never meets a deeper value.
pub fn serialize_value<W: Write + ?Sized>(value: &Value, w: &mut W) -> std::io::Result<usize> {
    serialize_value_at(value, w, 0)
}

/// [`serialize_value`] at `depth` lists, maps and paths down.
fn serialize_value_at<W: Write + ?Sized>(
    value: &Value,
    w: &mut W,
    depth: usize,
) -> std::io::Result<usize> {
    match value {
        Value::Null => {
            w.write_all(&[TAG_NULL])?;
            Ok(1)
        }
        Value::Bool(b) => {
            w.write_all(&[TAG_BOOL, u8::from(*b)])?;
            Ok(2)
        }
        Value::Int64(i) => {
            w.write_all(&[TAG_INT64])?;
            w.write_all(&i.to_le_bytes())?;
            Ok(9)
        }
        Value::Float64(f) => {
            w.write_all(&[TAG_FLOAT64])?;
            w.write_all(&f.to_le_bytes())?;
            Ok(9)
        }
        Value::String(s) => {
            w.write_all(&[TAG_STRING])?;
            let bytes = s.as_bytes();
            w.write_all(&(bytes.len() as u64).to_le_bytes())?;
            w.write_all(bytes)?;
            Ok(1 + 8 + bytes.len())
        }
        Value::Bytes(b) => {
            w.write_all(&[TAG_BYTES])?;
            w.write_all(&(b.len() as u64).to_le_bytes())?;
            w.write_all(b)?;
            Ok(1 + 8 + b.len())
        }
        Value::Timestamp(t) => {
            w.write_all(&[TAG_TIMESTAMP])?;
            // Timestamp is internally an i64 (microseconds since epoch)
            let micros = t.as_micros();
            w.write_all(&micros.to_le_bytes())?;
            Ok(9)
        }
        Value::List(items) => {
            let depth = one_deeper(depth, std::io::ErrorKind::InvalidInput)?;
            w.write_all(&[TAG_LIST])?;
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            let mut total = 1 + 8;
            for item in items.iter() {
                total += serialize_value_at(item, w, depth)?;
            }
            Ok(total)
        }
        Value::Map(map) => {
            let depth = one_deeper(depth, std::io::ErrorKind::InvalidInput)?;
            w.write_all(&[TAG_MAP])?;
            w.write_all(&(map.len() as u64).to_le_bytes())?;
            let mut total = 1 + 8;
            for (key, val) in map.iter() {
                // Serialize key as string
                let key_bytes = key.as_str().as_bytes();
                w.write_all(&(key_bytes.len() as u64).to_le_bytes())?;
                w.write_all(key_bytes)?;
                total += 8 + key_bytes.len();
                // Serialize value
                total += serialize_value_at(val, w, depth)?;
            }
            Ok(total)
        }
        Value::Vector(v) => {
            w.write_all(&[TAG_VECTOR])?;
            w.write_all(&(v.len() as u64).to_le_bytes())?;
            for &f in v.iter() {
                w.write_all(&f.to_le_bytes())?;
            }
            Ok(1 + 8 + v.len() * 4)
        }
        Value::Date(d) => {
            w.write_all(&[TAG_DATE])?;
            w.write_all(&d.as_days().to_le_bytes())?;
            Ok(5)
        }
        Value::Time(t) => {
            w.write_all(&[TAG_TIME])?;
            w.write_all(&t.as_nanos().to_le_bytes())?;
            let offset = t.offset_seconds().unwrap_or(i32::MIN);
            w.write_all(&offset.to_le_bytes())?;
            Ok(13)
        }
        Value::Duration(d) => {
            w.write_all(&[TAG_DURATION])?;
            w.write_all(&d.months().to_le_bytes())?;
            w.write_all(&d.days().to_le_bytes())?;
            w.write_all(&d.nanos().to_le_bytes())?;
            Ok(25)
        }
        Value::ZonedDatetime(zdt) => {
            w.write_all(&[TAG_ZONED_DATETIME])?;
            w.write_all(&zdt.as_timestamp().as_micros().to_le_bytes())?;
            w.write_all(&zdt.offset_seconds().to_le_bytes())?;
            Ok(13)
        }
        Value::Path { nodes, edges } => {
            let depth = one_deeper(depth, std::io::ErrorKind::InvalidInput)?;
            w.write_all(&[TAG_PATH])?;
            w.write_all(&(nodes.len() as u64).to_le_bytes())?;
            let mut total = 1 + 8;
            for node in nodes.iter() {
                total += serialize_value_at(node, w, depth)?;
            }
            w.write_all(&(edges.len() as u64).to_le_bytes())?;
            total += 8;
            for edge in edges.iter() {
                total += serialize_value_at(edge, w, depth)?;
            }
            Ok(total)
        }
        Value::GCounter(counts) => {
            w.write_all(&[TAG_GCOUNTER])?;
            w.write_all(&(counts.len() as u64).to_le_bytes())?;
            let mut total = 1 + 8;
            for (k, v) in counts.iter() {
                let key_bytes = k.as_bytes();
                w.write_all(&(key_bytes.len() as u64).to_le_bytes())?;
                w.write_all(key_bytes)?;
                w.write_all(&v.to_le_bytes())?;
                total += 8 + key_bytes.len() + 8;
            }
            Ok(total)
        }
        Value::OnCounter { pos, neg } => {
            w.write_all(&[TAG_PNCOUNTER])?;
            let mut total = 1;
            for map in [pos.as_ref(), neg.as_ref()] {
                w.write_all(&(map.len() as u64).to_le_bytes())?;
                total += 8;
                for (k, v) in map {
                    let key_bytes = k.as_bytes();
                    w.write_all(&(key_bytes.len() as u64).to_le_bytes())?;
                    w.write_all(key_bytes)?;
                    w.write_all(&v.to_le_bytes())?;
                    total += 8 + key_bytes.len() + 8;
                }
            }
            Ok(total)
        }
        // Tag, scale, then the mantissa as 16 little-endian bytes.
        Value::Decimal(d) => {
            w.write_all(&[TAG_DECIMAL, d.scale()])?;
            w.write_all(&d.mantissa().to_le_bytes())?;
            Ok(2 + 16)
        }
        // Tag, kind, the IRI, blank node label or lexical form, and for a
        // literal a language flag and the tag or datatype IRI.
        Value::RdfTerm(term) => {
            let written = match term.as_ref() {
                Term::Iri(iri) => {
                    w.write_all(&[TAG_RDF_TERM, RDF_IRI])?;
                    write_spill_str(w, iri.as_str())?
                }
                Term::BlankNode(node) => {
                    w.write_all(&[TAG_RDF_TERM, RDF_BLANK_NODE])?;
                    write_spill_str(w, node.id())?
                }
                Term::Literal(literal) => {
                    w.write_all(&[TAG_RDF_TERM, RDF_LITERAL])?;
                    let lexical = write_spill_str(w, literal.value())?;
                    let tail = match literal.language() {
                        Some(language) => {
                            w.write_all(&[1])?;
                            write_spill_str(w, language)?
                        }
                        None => {
                            w.write_all(&[0])?;
                            write_spill_str(w, literal.datatype())?
                        }
                    };
                    lexical + 1 + tail
                }
                other => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        grafeo_common::types::rdf::UnsupportedTermKind::of(other),
                    ));
                }
            };
            Ok(2 + written)
        }
        // A node or an edge reference: its kind's tag and its id.
        Value::NodeRef(id) => {
            w.write_all(&[TAG_NODE_REF])?;
            w.write_all(&id.as_u64().to_le_bytes())?;
            Ok(1 + 8)
        }
        Value::EdgeRef(id) => {
            w.write_all(&[TAG_EDGE_REF])?;
            w.write_all(&id.as_u64().to_le_bytes())?;
            Ok(1 + 8)
        }
        // Tag, then the point as in the storage codec.
        Value::Point(point) => {
            let mut bytes = Vec::with_capacity(1 + point.encoded_len());
            bytes.push(TAG_POINT);
            point.encode_into(&mut bytes);
            w.write_all(&bytes)?;
            Ok(bytes.len())
        }
        // `Value` is `#[non_exhaustive]`: a kind added without a tag here
        // fails the spill instead of coming back as null.
        other => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("the spill format has no tag for this kind of value: {other:?}"),
        )),
    }
}

/// Deserializes a Value from bytes.
///
/// # Errors
///
/// Returns an error if reading fails or the format is invalid, including a
/// value nested deeper than [`MAX_VALUE_DEPTH`] lists, maps and paths (which
/// [`serialize_value`] never writes), before its recursion goes deeper.
pub fn deserialize_value<R: Read + ?Sized>(r: &mut R) -> std::io::Result<Value> {
    deserialize_value_at(r, 0)
}

/// [`deserialize_value`] at `depth` lists, maps and paths down.
fn deserialize_value_at<R: Read + ?Sized>(r: &mut R, depth: usize) -> std::io::Result<Value> {
    let mut tag = [0u8; 1];
    r.read_exact(&mut tag)?;

    match tag[0] {
        TAG_NULL => Ok(Value::Null),
        TAG_BOOL => {
            let mut buf = [0u8; 1];
            r.read_exact(&mut buf)?;
            Ok(Value::Bool(buf[0] != 0))
        }
        TAG_INT64 => {
            let mut buf = [0u8; 8];
            r.read_exact(&mut buf)?;
            Ok(Value::Int64(i64::from_le_bytes(buf)))
        }
        TAG_FLOAT64 => {
            let mut buf = [0u8; 8];
            r.read_exact(&mut buf)?;
            Ok(Value::Float64(f64::from_le_bytes(buf)))
        }
        TAG_STRING => Ok(Value::String(ArcStr::from(read_spill_str(r)?))),
        TAG_BYTES => {
            let len = read_length(r)?;
            Ok(Value::Bytes(Arc::from(read_claimed_bytes(r, len)?)))
        }
        TAG_TIMESTAMP => {
            let mut buf = [0u8; 8];
            r.read_exact(&mut buf)?;
            let micros = i64::from_le_bytes(buf);
            Ok(Value::Timestamp(
                grafeo_common::types::Timestamp::from_micros(micros),
            ))
        }
        TAG_LIST => {
            let depth = one_deeper(depth, std::io::ErrorKind::InvalidData)?;
            let len = read_length(r)?;
            let mut items = Vec::with_capacity(room_for(len));
            for _ in 0..len {
                items.push(deserialize_value_at(r, depth)?);
            }
            Ok(Value::List(Arc::from(items)))
        }
        TAG_MAP => {
            let depth = one_deeper(depth, std::io::ErrorKind::InvalidData)?;
            let len = read_length(r)?;
            let mut map = BTreeMap::new();
            for _ in 0..len {
                let key_str = read_spill_str(r)?;
                let val = deserialize_value_at(r, depth)?;
                map.insert(grafeo_common::types::PropertyKey::new(key_str), val);
            }
            Ok(Value::Map(Arc::new(map)))
        }
        TAG_VECTOR => {
            let len = read_length(r)?;
            let mut floats = Vec::with_capacity(room_for(len));
            let mut buf = [0u8; 4];
            for _ in 0..len {
                r.read_exact(&mut buf)?;
                floats.push(f32::from_le_bytes(buf));
            }
            Ok(Value::Vector(Arc::from(floats)))
        }
        TAG_DATE => {
            let mut buf = [0u8; 4];
            r.read_exact(&mut buf)?;
            Ok(Value::Date(grafeo_common::types::Date::from_days(
                i32::from_le_bytes(buf),
            )))
        }
        TAG_TIME => {
            let mut nanos_buf = [0u8; 8];
            r.read_exact(&mut nanos_buf)?;
            let nanos = u64::from_le_bytes(nanos_buf);
            let mut offset_buf = [0u8; 4];
            r.read_exact(&mut offset_buf)?;
            let offset = i32::from_le_bytes(offset_buf);
            let time = grafeo_common::types::Time::from_nanos(nanos).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid time nanos")
            })?;
            if offset == i32::MIN {
                Ok(Value::Time(time))
            } else {
                Ok(Value::Time(time.with_offset(offset)))
            }
        }
        TAG_DURATION => {
            let mut buf = [0u8; 8];
            r.read_exact(&mut buf)?;
            let months = i64::from_le_bytes(buf);
            r.read_exact(&mut buf)?;
            let days = i64::from_le_bytes(buf);
            r.read_exact(&mut buf)?;
            let nanos = i64::from_le_bytes(buf);
            Ok(Value::Duration(grafeo_common::types::Duration::new(
                months, days, nanos,
            )))
        }
        TAG_ZONED_DATETIME => {
            let mut micros_buf = [0u8; 8];
            r.read_exact(&mut micros_buf)?;
            let micros = i64::from_le_bytes(micros_buf);
            let mut offset_buf = [0u8; 4];
            r.read_exact(&mut offset_buf)?;
            let offset = i32::from_le_bytes(offset_buf);
            Ok(Value::ZonedDatetime(
                grafeo_common::types::ZonedDatetime::from_timestamp_offset(
                    grafeo_common::types::Timestamp::from_micros(micros),
                    offset,
                ),
            ))
        }
        TAG_PATH => {
            let depth = one_deeper(depth, std::io::ErrorKind::InvalidData)?;
            let nodes_len = read_length(r)?;
            let mut nodes = Vec::with_capacity(room_for(nodes_len));
            for _ in 0..nodes_len {
                nodes.push(deserialize_value_at(r, depth)?);
            }
            let edges_len = read_length(r)?;
            let mut edges = Vec::with_capacity(room_for(edges_len));
            for _ in 0..edges_len {
                edges.push(deserialize_value_at(r, depth)?);
            }
            Ok(Value::Path {
                nodes: Arc::from(nodes),
                edges: Arc::from(edges),
            })
        }
        TAG_GCOUNTER => {
            let mut u64_buf = [0u8; 8];
            let count = read_length(r)?;
            let mut map = std::collections::HashMap::with_capacity(room_for(count));
            for _ in 0..count {
                let key = read_spill_str(r)?;
                r.read_exact(&mut u64_buf)?;
                let value = u64::from_le_bytes(u64_buf);
                map.insert(key, value);
            }
            Ok(Value::GCounter(Arc::new(map)))
        }
        TAG_PNCOUNTER => {
            let mut u64_buf = [0u8; 8];
            let mut maps = [
                std::collections::HashMap::new(),
                std::collections::HashMap::new(),
            ];
            for map in &mut maps {
                let count = read_length(r)?;
                map.reserve(room_for(count));
                for _ in 0..count {
                    let key = read_spill_str(r)?;
                    r.read_exact(&mut u64_buf)?;
                    let value = u64::from_le_bytes(u64_buf);
                    map.insert(key, value);
                }
            }
            let [pos, neg] = maps;
            Ok(Value::OnCounter {
                pos: Arc::new(pos),
                neg: Arc::new(neg),
            })
        }
        TAG_DECIMAL => {
            let mut scale = [0u8; 1];
            r.read_exact(&mut scale)?;
            let mut mantissa = [0u8; 16];
            r.read_exact(&mut mantissa)?;
            grafeo_common::types::Decimal::new(i128::from_le_bytes(mantissa), scale[0])
                .map(Value::Decimal)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
        }
        TAG_RDF_TERM => {
            let mut kind = [0u8; 1];
            r.read_exact(&mut kind)?;
            let term = match kind[0] {
                RDF_IRI => Term::iri(read_spill_str(r)?),
                RDF_BLANK_NODE => Term::blank(read_spill_str(r)?),
                RDF_LITERAL => {
                    let lexical = read_spill_str(r)?;
                    let mut flag = [0u8; 1];
                    r.read_exact(&mut flag)?;
                    match flag[0] {
                        0 => Term::typed_literal(lexical, read_spill_str(r)?),
                        1 => Term::lang_literal(lexical, read_spill_str(r)?),
                        other => {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                format!("RDF language flag is {other}, expected 0 or 1"),
                            ));
                        }
                    }
                }
                other => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("Unknown RDF term kind: {other}"),
                    ));
                }
            };
            Ok(Value::RdfTerm(Arc::new(term)))
        }
        TAG_NODE_REF | TAG_EDGE_REF => {
            let mut id = [0u8; 8];
            r.read_exact(&mut id)?;
            let id = u64::from_le_bytes(id);
            Ok(if tag[0] == TAG_NODE_REF {
                Value::NodeRef(NodeId::new(id))
            } else {
                Value::EdgeRef(EdgeId::new(id))
            })
        }
        TAG_POINT => {
            let mut bytes = [0u8; 25];
            r.read_exact(&mut bytes[..1])?;
            let length =
                grafeo_common::types::Point::encoded_len_of(bytes[0]).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("unknown point system {}", bytes[0]),
                    )
                })?;
            r.read_exact(&mut bytes[1..length])?;
            let (point, _) = grafeo_common::types::Point::decode(&bytes[..length])
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
            Ok(Value::Point(point))
        }
        _ => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Unknown value tag: {}", tag[0]),
        )),
    }
}

/// Writes a string as its byte length (u64, little endian) and its bytes;
/// returns the bytes written.
fn write_spill_str<W: Write + ?Sized>(w: &mut W, text: &str) -> std::io::Result<usize> {
    let bytes = text.as_bytes();
    w.write_all(&(bytes.len() as u64).to_le_bytes())?;
    w.write_all(bytes)?;
    Ok(8 + bytes.len())
}

/// Reads a string [`write_spill_str`] wrote.
fn read_spill_str<R: Read + ?Sized>(r: &mut R) -> std::io::Result<String> {
    let len = read_length(r)?;
    String::from_utf8(read_claimed_bytes(r, len)?)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))
}

/// How many items, or bytes, a decoder makes room for before it reads them. A length read
/// from a spill file is a claim until its items arrive: a damaged one sets aside at most this
/// much before the file runs out, and past it the room grows with what is read. Every item
/// takes at least one byte (a value its tag), so a claim past the file's end fails there.
const ROOM_AHEAD: usize = 4096;

/// The depth inside one more list, map or path, refused past
/// [`MAX_VALUE_DEPTH`] (as `kind`: `InvalidInput` on write, `InvalidData` on
/// read), so neither side recurses deeper than the storage codec does.
fn one_deeper(depth: usize, kind: std::io::ErrorKind) -> std::io::Result<usize> {
    let depth = depth + 1;
    if depth > MAX_VALUE_DEPTH {
        return Err(std::io::Error::new(
            kind,
            format!("spill values nest at most {MAX_VALUE_DEPTH} lists, maps and paths deep"),
        ));
    }
    Ok(depth)
}

/// Room for `claimed` items, at most [`ROOM_AHEAD`].
pub(crate) fn room_for(claimed: u64) -> usize {
    usize::try_from(claimed).map_or(ROOM_AHEAD, |claimed| claimed.min(ROOM_AHEAD))
}

/// Reads a length or count (u64, little endian).
pub(crate) fn read_length<R: Read + ?Sized>(r: &mut R) -> std::io::Result<u64> {
    let mut bytes = [0u8; 8];
    r.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

/// Reads the `len` bytes a length claims. A file that ends first fails with
/// [`std::io::ErrorKind::UnexpectedEof`], having allocated no more than it held.
pub(crate) fn read_claimed_bytes<R: Read + ?Sized>(
    r: &mut R,
    len: u64,
) -> std::io::Result<Vec<u8>> {
    let room = room_for(len);
    if room as u64 == len {
        // Within the room ahead: one exact read, without `read_to_end`'s probe past the end.
        let mut bytes = vec![0u8; room];
        r.read_exact(&mut bytes)?;
        return Ok(bytes);
    }
    let mut bytes = Vec::with_capacity(room);
    // The reader itself, since `R` may be unsized.
    Read::take(r, len).read_to_end(&mut bytes)?;
    if bytes.len() as u64 == len {
        Ok(bytes)
    } else {
        Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!(
                "spill data ends {} bytes into a value of {len}",
                bytes.len()
            ),
        ))
    }
}

/// Serializes a row (slice of Values) to bytes.
///
/// Format: `[num_columns: u64][value1][value2]...`
///
/// Returns the number of bytes written.
///
/// # Errors
///
/// Returns an error if writing fails.
pub fn serialize_row<W: Write + ?Sized>(row: &[Value], w: &mut W) -> std::io::Result<usize> {
    w.write_all(&(row.len() as u64).to_le_bytes())?;
    let mut total = 8;
    for value in row {
        total += serialize_value(value, w)?;
    }
    Ok(total)
}

/// Deserializes a row from bytes.
///
/// # Arguments
///
/// * `r` - Reader to read from
/// * `expected_columns` - Expected number of columns (for validation, 0 to skip)
///
/// # Errors
///
/// Returns an error if reading fails or column count mismatches.
pub fn deserialize_row<R: Read + ?Sized>(
    r: &mut R,
    expected_columns: usize,
) -> std::io::Result<Vec<Value>> {
    let num_columns = read_length(r)?;

    if expected_columns > 0 && num_columns != expected_columns as u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "Column count mismatch: expected {}, got {}",
                expected_columns, num_columns
            ),
        ));
    }

    let mut row = Vec::with_capacity(room_for(num_columns));
    for _ in 0..num_columns {
        row.push(deserialize_value(r)?);
    }
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arcstr::ArcStr;
    use std::io::Cursor;

    fn roundtrip_value(value: Value) -> Value {
        let mut buf = Vec::new();
        serialize_value(&value, &mut buf).unwrap();
        let mut cursor = Cursor::new(buf);
        deserialize_value(&mut cursor).unwrap()
    }

    /// Every kind of value comes back as it went in (compared by its Debug
    /// form, so a NaN equals itself): a kind without a tag must not spill as
    /// null.
    #[test]
    fn every_kind_of_value_round_trips() {
        use grafeo_common::types::{
            Date, Decimal, Duration, PropertyKey, Time, Timestamp, ZonedDatetime,
        };
        use std::collections::HashMap;
        let counter = |pairs: &[(&str, u64)]| -> Arc<HashMap<String, u64>> {
            Arc::new(pairs.iter().map(|&(k, v)| (k.to_string(), v)).collect())
        };
        let list = |items: Vec<Value>| Value::List(Arc::from(items));
        let map = Value::Map(Arc::new(
            [(PropertyKey::new("city"), Value::from("Prague"))]
                .into_iter()
                .collect(),
        ));
        for value in [
            Value::Null,
            Value::Bool(true),
            Value::Int64(i64::MIN),
            Value::Float64(f64::NAN),
            Value::Float64(-0.0),
            Value::from("Amsterdam"),
            Value::Bytes(Arc::from(vec![3u8, 19, 88])),
            Value::Timestamp(Timestamp::from_micros(1_696_500_000_123_457)),
            Value::Date(Date::from_days(-3)),
            Value::Time(Time::from_nanos(88).unwrap().with_offset(3600)),
            Value::Duration(Duration::new(3, 19, 88)),
            Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(
                Timestamp::from_micros(1_696_500_000_123_457),
                7200,
            )),
            list(vec![Value::Int64(3), list(vec![Value::from("Berlin")])]),
            map.clone(),
            Value::Vector(Arc::from(vec![3.0f32, -19.5])),
            Value::Path {
                nodes: Arc::from(vec![map.clone()]),
                edges: Arc::from(Vec::<Value>::new()),
            },
            Value::GCounter(counter(&[("Alix", 3)])),
            Value::OnCounter {
                pos: counter(&[("Mia", 88)]),
                neg: counter(&[("Jules", 3)]),
            },
            Value::Decimal(Decimal::parse("1.50").unwrap()),
            Value::RdfTerm(Arc::new(Term::lang_literal("Kraków", "pl"))),
            Value::NodeRef(NodeId::new(3)),
            Value::EdgeRef(EdgeId::new(3)),
            list(vec![
                Value::NodeRef(NodeId::new(0)),
                Value::EdgeRef(EdgeId::new(0)),
            ]),
        ] {
            assert_eq!(
                format!("{:?}", roundtrip_value(value.clone())),
                format!("{value:?}")
            );
        }
    }

    /// Every term of the fixtures spills and comes back as the same term,
    /// with the byte count `serialize_value` reports.
    #[test]
    fn test_serialize_rdf_term_roundtrip() {
        for term in grafeo_common::types::rdf::testing::unusual_terms() {
            let value = Value::RdfTerm(Arc::new(term));
            let mut bytes = Vec::new();
            let written = serialize_value(&value, &mut bytes).unwrap();
            assert_eq!(written, bytes.len(), "{value}");
            let mut cursor = Cursor::new(bytes);
            assert_eq!(deserialize_value(&mut cursor).unwrap(), value);
        }
        let bad_flag = [TAG_RDF_TERM, RDF_LITERAL, 0, 0, 0, 0, 0, 0, 0, 0, 7];
        assert!(deserialize_value(&mut Cursor::new(bad_flag)).is_err());
    }

    #[test]
    fn test_serialize_point_of_every_system_roundtrip() {
        use grafeo_common::types::{Crs, Point};
        for point in [
            Point::wgs84(4.9041, 52.3676).unwrap(),
            Point::new(Crs::Wgs84_3d, -0.0, -90.0, Some(12.5)).unwrap(),
            Point::cartesian(f64::MAX, f64::MIN).unwrap(),
            Point::new(Crs::Cartesian3d, 1.0, 2.0, Some(3.0)).unwrap(),
        ] {
            let value = Value::Point(point);
            let mut bytes = Vec::new();
            let written = serialize_value(&value, &mut bytes).unwrap();
            assert_eq!(written, bytes.len(), "{point}");
            assert_eq!(roundtrip_value(value.clone()), value);
        }
    }

    /// A spilled decimal comes back with its value and its scale.
    #[test]
    fn test_serialize_decimal() {
        for text in ["1.50", "-0.001", "99999999999999999999999999999999999999"] {
            let decimal = grafeo_common::types::Decimal::parse(text).unwrap();
            match roundtrip_value(Value::Decimal(decimal)) {
                Value::Decimal(back) => assert_eq!(back.to_string(), text),
                other => panic!("{text} came back as {other:?}"),
            }
        }
    }

    #[test]
    fn test_serialize_null() {
        let result = roundtrip_value(Value::Null);
        assert_eq!(result, Value::Null);
    }

    #[test]
    fn test_serialize_bool() {
        assert_eq!(roundtrip_value(Value::Bool(true)), Value::Bool(true));
        assert_eq!(roundtrip_value(Value::Bool(false)), Value::Bool(false));
    }

    #[test]
    fn test_serialize_int64() {
        assert_eq!(roundtrip_value(Value::Int64(0)), Value::Int64(0));
        assert_eq!(
            roundtrip_value(Value::Int64(i64::MAX)),
            Value::Int64(i64::MAX)
        );
        assert_eq!(
            roundtrip_value(Value::Int64(i64::MIN)),
            Value::Int64(i64::MIN)
        );
        assert_eq!(roundtrip_value(Value::Int64(-42)), Value::Int64(-42));
    }

    #[test]
    fn test_serialize_float64() {
        assert_eq!(roundtrip_value(Value::Float64(0.0)), Value::Float64(0.0));
        assert_eq!(
            roundtrip_value(Value::Float64(std::f64::consts::PI)),
            Value::Float64(std::f64::consts::PI)
        );
        // Note: NaN != NaN, so we test differently
        let nan_result = roundtrip_value(Value::Float64(f64::NAN));
        assert!(matches!(nan_result, Value::Float64(f) if f.is_nan()));
    }

    #[test]
    fn test_serialize_string() {
        let result = roundtrip_value(Value::String(ArcStr::from("hello world")));
        assert_eq!(result.as_str(), Some("hello world"));

        // Empty string
        let result = roundtrip_value(Value::String(ArcStr::from("")));
        assert_eq!(result.as_str(), Some(""));

        // Unicode
        let result = roundtrip_value(Value::String(ArcStr::from("héllo 世界 🌍")));
        assert_eq!(result.as_str(), Some("héllo 世界 🌍"));
    }

    #[test]
    fn test_serialize_bytes() {
        let data = vec![0u8, 1, 2, 255, 128];
        let result = roundtrip_value(Value::Bytes(Arc::from(data.clone())));
        assert_eq!(result.as_bytes(), Some(&data[..]));

        // Empty bytes
        let result = roundtrip_value(Value::Bytes(Arc::from(vec![])));
        assert_eq!(result.as_bytes(), Some(&[][..]));
    }

    #[test]
    fn test_serialize_timestamp() {
        let ts = grafeo_common::types::Timestamp::from_micros(1234567890);
        let result = roundtrip_value(Value::Timestamp(ts));
        assert_eq!(result.as_timestamp(), Some(ts));
    }

    #[test]
    fn test_serialize_list() {
        let list = Value::List(Arc::from(vec![
            Value::Int64(1),
            Value::String(ArcStr::from("two")),
            Value::Bool(true),
        ]));
        let result = roundtrip_value(list.clone());
        assert_eq!(result, list);

        // Nested list
        let nested = Value::List(Arc::from(vec![
            Value::List(Arc::from(vec![Value::Int64(1), Value::Int64(2)])),
            Value::List(Arc::from(vec![Value::Int64(3)])),
        ]));
        let result = roundtrip_value(nested.clone());
        assert_eq!(result, nested);

        // Empty list
        let empty = Value::List(Arc::from(vec![]));
        let result = roundtrip_value(empty.clone());
        assert_eq!(result, empty);
    }

    #[test]
    fn test_serialize_map() {
        let mut map = BTreeMap::new();
        map.insert(
            grafeo_common::types::PropertyKey::new("name"),
            Value::String(ArcStr::from("Alix")),
        );
        map.insert(
            grafeo_common::types::PropertyKey::new("age"),
            Value::Int64(30),
        );

        let value = Value::Map(Arc::new(map));
        let result = roundtrip_value(value.clone());
        assert_eq!(result, value);
    }

    #[test]
    fn test_serialize_row() {
        let row = vec![
            Value::Int64(1),
            Value::String(ArcStr::from("test")),
            Value::Bool(true),
            Value::Null,
        ];

        let mut buf = Vec::new();
        serialize_row(&row, &mut buf).unwrap();

        let mut cursor = Cursor::new(buf);
        let result = deserialize_row(&mut cursor, 4).unwrap();
        assert_eq!(result, row);
    }

    #[test]
    fn test_serialize_row_column_count_check() {
        let row = vec![Value::Int64(1), Value::Int64(2)];

        let mut buf = Vec::new();
        serialize_row(&row, &mut buf).unwrap();

        // Wrong expected column count
        let mut cursor = Cursor::new(buf.clone());
        let result = deserialize_row(&mut cursor, 3);
        assert!(result.is_err());

        // Skip check with 0
        let mut cursor = Cursor::new(buf);
        let result = deserialize_row(&mut cursor, 0).unwrap();
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_serialize_multiple_rows() {
        let rows = vec![
            vec![Value::Int64(1), Value::String(ArcStr::from("a"))],
            vec![Value::Int64(2), Value::String(ArcStr::from("b"))],
            vec![Value::Int64(3), Value::String(ArcStr::from("c"))],
        ];

        let mut buf = Vec::new();
        for row in &rows {
            serialize_row(row, &mut buf).unwrap();
        }

        let mut cursor = Cursor::new(buf);
        for expected in &rows {
            let result = deserialize_row(&mut cursor, 2).unwrap();
            assert_eq!(&result, expected);
        }
    }

    #[test]
    fn test_serialize_gcounter_roundtrip() {
        let mut counts = std::collections::HashMap::new();
        counts.insert("replica-1".to_string(), 42u64);
        counts.insert("replica-2".to_string(), 17u64);
        let v = Value::GCounter(Arc::new(counts));
        let result = roundtrip_value(v.clone());
        assert_eq!(result, v);
    }

    #[test]
    fn test_serialize_gcounter_empty() {
        let v = Value::GCounter(Arc::new(std::collections::HashMap::new()));
        let result = roundtrip_value(v.clone());
        assert_eq!(result, v);
    }

    #[test]
    fn test_serialize_pncounter_roundtrip() {
        let mut pos = std::collections::HashMap::new();
        pos.insert("node-a".to_string(), 10u64);
        pos.insert("node-b".to_string(), 5u64);
        let mut neg = std::collections::HashMap::new();
        neg.insert("node-a".to_string(), 3u64);
        let v = Value::OnCounter {
            pos: Arc::new(pos),
            neg: Arc::new(neg),
        };
        let result = roundtrip_value(v.clone());
        assert_eq!(result, v);
    }

    #[test]
    fn test_serialization_size() {
        // Verify expected sizes
        let mut buf = Vec::new();

        // Null: 1 byte (tag only)
        serialize_value(&Value::Null, &mut buf).unwrap();
        assert_eq!(buf.len(), 1);
        buf.clear();

        // Bool: 2 bytes (tag + value)
        serialize_value(&Value::Bool(true), &mut buf).unwrap();
        assert_eq!(buf.len(), 2);
        buf.clear();

        // Int64: 9 bytes (tag + 8)
        serialize_value(&Value::Int64(42), &mut buf).unwrap();
        assert_eq!(buf.len(), 9);
        buf.clear();

        // String "hi": 11 bytes (tag + 8 length + 2)
        serialize_value(&Value::String(ArcStr::from("hi")), &mut buf).unwrap();
        assert_eq!(buf.len(), 11);
    }

    /// Concatenates the parts of a spill encoding.
    fn encoded(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }

    /// A length a damaged spill file claims past what it holds fails the
    /// decoding at the file's end, for every encoding that has a length:
    /// nothing is allocated by the claim, so nothing panics or aborts. A list
    /// or map that claims more items than the few it holds stops there too.
    #[test]
    fn a_claimed_length_past_the_data_fails_the_decoding() {
        let one = 1u64.to_le_bytes();
        let zero = 0u64.to_le_bytes();
        let nulls = [TAG_NULL; 3];
        // Past the address space, past what any allocation can get, then within the room
        // ahead but past the data.
        for claim in [u64::MAX, 1 << 40, 9] {
            let len = claim.to_le_bytes();
            let cases = [
                ("string", encoded(&[&[TAG_STRING], &len, b"abc"])),
                ("bytes", encoded(&[&[TAG_BYTES], &len, b"abc"])),
                ("list", encoded(&[&[TAG_LIST], &len, &nulls])),
                // One entry (an empty key and a null), then the end.
                ("map", encoded(&[&[TAG_MAP], &len, &zero, &[TAG_NULL]])),
                ("map key", encoded(&[&[TAG_MAP], &one, &len, b"k"])),
                ("vector", encoded(&[&[TAG_VECTOR], &len, &[0; 8]])),
                ("path nodes", encoded(&[&[TAG_PATH], &len, &nulls])),
                ("path edges", encoded(&[&[TAG_PATH], &zero, &len, &nulls])),
                ("gcounter", encoded(&[&[TAG_GCOUNTER], &len])),
                (
                    "gcounter key",
                    encoded(&[&[TAG_GCOUNTER], &one, &len, b"k"]),
                ),
                ("pncounter", encoded(&[&[TAG_PNCOUNTER], &len])),
                (
                    "pncounter key",
                    encoded(&[&[TAG_PNCOUNTER], &one, &len, b"k"]),
                ),
                ("rdf iri", encoded(&[&[TAG_RDF_TERM, RDF_IRI], &len, b"x"])),
            ];
            for (name, data) in cases {
                assert!(
                    deserialize_value(&mut data.as_slice()).is_err(),
                    "{name} claiming {claim}"
                );
            }
            let row = encoded(&[&len, &nulls]);
            assert!(
                deserialize_row(&mut row.as_slice(), 0).is_err(),
                "a row claiming {claim} columns"
            );
            assert!(
                deserialize_row(&mut row.as_slice(), 3).is_err(),
                "a row claiming {claim} of 3 columns"
            );
        }
    }

    /// A value whose lengths are whole decodes as it did, also past the room
    /// a decoder makes ahead of the data.
    #[test]
    fn values_past_the_room_ahead_decode_whole() {
        let long = "x".repeat(ROOM_AHEAD * 3 + 1);
        let values = [
            Value::String(ArcStr::from(long.as_str())),
            Value::Bytes(Arc::from(long.as_bytes())),
            Value::List(Arc::from(vec![Value::Int64(7); ROOM_AHEAD + 1])),
            Value::Vector(Arc::from(vec![0.5f32; ROOM_AHEAD * 2])),
            Value::String(ArcStr::from("")),
        ];
        for value in values {
            let mut buf = Vec::new();
            serialize_value(&value, &mut buf).unwrap();
            let decoded = deserialize_value(&mut buf.as_slice()).unwrap();
            assert_eq!(decoded, value);
        }
    }

    /// Spill data nested past [`MAX_VALUE_DEPTH`] lists, maps or paths fails
    /// the decoding before its recursion goes deeper: far past it, such as
    /// in a damaged file, it would otherwise overflow the stack, which aborts
    /// the process.
    #[test]
    fn data_nested_past_the_depth_bound_fails_the_decoding() {
        let one = 1u64.to_le_bytes();
        let zero = 0u64.to_le_bytes();
        let all = u64::MAX.to_le_bytes();
        // One level of each, holding the next: a list or a path's nodes of one (or claiming
        // every item), a map of one entry with an empty key.
        let levels: [(&str, Vec<u8>); 6] = [
            ("list", encoded(&[&[TAG_LIST], &one])),
            ("list claiming u64::MAX", encoded(&[&[TAG_LIST], &all])),
            ("map", encoded(&[&[TAG_MAP], &one, &zero])),
            ("map claiming u64::MAX", encoded(&[&[TAG_MAP], &all, &zero])),
            ("path", encoded(&[&[TAG_PATH], &one])),
            ("path claiming u64::MAX", encoded(&[&[TAG_PATH], &all])),
        ];
        for (name, level) in &levels {
            for depth in [MAX_VALUE_DEPTH + 1, 100_000] {
                let mut data = level.repeat(depth);
                data.push(TAG_NULL);
                let error = deserialize_value(&mut data.as_slice()).unwrap_err();
                assert_eq!(
                    error.kind(),
                    std::io::ErrorKind::InvalidData,
                    "{name} {depth} deep: {error}"
                );
            }
        }
    }

    /// A value nested [`MAX_VALUE_DEPTH`] deep spills and reloads; one level
    /// deeper is refused on write, as the storage codec refuses it, so no
    /// spilled value is refused on reload.
    #[test]
    fn a_value_at_the_depth_bound_round_trips_and_a_deeper_one_is_refused() {
        let nest = |depth: usize, wrap: fn(Value) -> Value| {
            (0..depth).fold(Value::Int64(7), |inner, _| wrap(inner))
        };
        let wraps: [(&str, fn(Value) -> Value); 3] = [
            ("list", |inner| Value::List(Arc::from(vec![inner]))),
            ("map", |inner| {
                Value::Map(Arc::new(BTreeMap::from([(
                    grafeo_common::types::PropertyKey::new("k"),
                    inner,
                )])))
            }),
            ("path", |inner| Value::Path {
                nodes: Arc::from(vec![inner]),
                edges: Arc::from(Vec::new()),
            }),
        ];
        for (name, wrap) in wraps {
            let at_bound = nest(MAX_VALUE_DEPTH, wrap);
            let mut buf = Vec::new();
            serialize_value(&at_bound, &mut buf).unwrap();
            assert_eq!(
                deserialize_value(&mut buf.as_slice()).unwrap(),
                at_bound,
                "{name}"
            );
            let deeper = nest(MAX_VALUE_DEPTH + 1, wrap);
            let mut written = Vec::new();
            let error = serialize_value(&deeper, &mut written).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{name}");
        }
    }
}
