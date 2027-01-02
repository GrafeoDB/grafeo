//! The zone stream of a graph (version 5): what a read asks of a property
//! chunk before it loads it (#713): its bounds, the kinds of its values and
//! what it takes decoded.
//!
//! Layout, little-endian, in the pieces of stream [`ZONES_STREAM`]:
//!
//! | Field | Size | Meaning |
//! | --- | --- | --- |
//! | layout | u8 | [`ZONES_LAYOUT`] |
//! | columns | u32 | the node property columns, then the edge property ones, key ids ascending |
//!
//! Per column: its namespace (u8), its key id (u32), its number of chunks
//! (u32), then per chunk, rows ascending:
//!
//! | Field | Size | Meaning |
//! | --- | --- | --- |
//! | first row | u64 | the chunk's, as its directory entry says |
//! | decoded size | u64 | what its values took in the memory of the build that wrote it, an estimate; 0: not known |
//! | bounds | u8 | [`NO_BOUNDS`], [`KINDS`] (a u32 follows), or the length of the zone map that follows |
//!
//! A zone map is the bytes in the chunk's own header. A chunk of any values
//! has none there: here it has the zone map of its least and greatest value
//! when its values order against each other ([`order_in_file`]) and the two
//! fit, and its kinds otherwise.
//!
//! An entry beside the wrong chunk would leave out rows with no error, so
//! each names its chunk, and a reader compares them with the directory: each
//! property chunk of the graph has one entry, in order, and no entry is of
//! another. A stream that does not read, or names other chunks, makes the
//! open read the graph whole.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use bytes::Bytes;
use grafeo_common::storage::{ChunkKind, ChunkMeta, ChunkNamespace};
use grafeo_common::types::Value;
use grafeo_common::utils::error::{Error, Result};

use super::{MetaReader, put_count};
use crate::codec::column_chunk::{
    ChunkCodec, ZoneMap, decode_zone_map, values_zone_map, zone_map_bytes,
};
use crate::execution::operators::value_utils::ValueKinds;
use crate::graph::rowgroup::{Bound, ROWS_PER_GROUP, RangeWalk, column, locate};
use crate::graph::traits::compare_for_range;

/// The stream of a graph's zones.
pub(super) const ZONES_STREAM: u32 = 2;

/// The layout byte of the zone stream.
const ZONES_LAYOUT: u8 = 1;

/// The bounds byte of a chunk without any: vectors, floats that are all NaN,
/// values of a kind the format has no bit for.
const NO_BOUNDS: u8 = 0;
/// The bounds byte of a chunk with the kinds of its values; a zone map's
/// length is far below it.
const KINDS: u8 = 0xFF;

/// How `a` orders against `b` in the bounds of a file: as a range read orders them, but a whole
/// float against a decimal by its shortest text. That is the order of every release with this
/// layout, and a reader works the bounds out again and refuses others, so it changes with the
/// layout only.
fn order_in_file(a: &Value, b: &Value) -> Option<Ordering> {
    match (a, b) {
        (Value::Decimal(a), Value::Float64(b)) if !b.is_nan() => Some(a.cmp_f64_by_text(*b)),
        (Value::Float64(a), Value::Decimal(b)) if !a.is_nan() => {
            Some(b.cmp_f64_by_text(*a).reverse())
        }
        _ => compare_for_range(a, b),
    }
}

/// What is known of a chunk's values with the chunk on file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::graph::rowgroup) enum Bounds {
    /// Nothing.
    Unknown,
    /// The bytes of the zone map in the chunk's header.
    ZoneMap(Box<[u8]>),
    /// The kinds of a chunk of any values.
    Kinds(ValueKinds),
}

impl Bounds {
    /// The bounds of a chunk of any `values`: the zone map of their range,
    /// when they order and the two fit, else their kinds.
    pub(in crate::graph::rowgroup) fn of_any_values(values: &[(u32, Value)]) -> Self {
        let mut walk = RangeWalk::default();
        for (index, (_, value)) in values.iter().enumerate() {
            walk.take(index, value.clone(), order_in_file);
            if walk.bound() == Bound::Any {
                break;
            }
        }
        match walk
            .into_range()
            .and_then(|(min, max)| values_zone_map(min, max))
        {
            Some(bytes) => Self::ZoneMap(bytes.into()),
            None => Self::Kinds(
                values
                    .iter()
                    .map(|(_, value)| ValueKinds::of(value))
                    .fold(ValueKinds::default(), ValueKinds::union),
            ),
        }
    }

    /// The zone map, of a chunk of `codec`: `None` without one.
    pub(in crate::graph::rowgroup) fn zone_map(&self, codec: u8) -> Option<ZoneMap> {
        match self {
            // The stream's reader checked that it decodes, as the writer made
            // it.
            Self::ZoneMap(bytes) => decode_zone_map(bytes, codec).ok(),
            Self::Unknown | Self::Kinds(_) => None,
        }
    }
}

/// What the stream holds of one chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::graph::rowgroup) struct Zone {
    /// What the values take decoded, an estimate; 0: not known.
    pub(in crate::graph::rowgroup) decoded: u64,
    pub(in crate::graph::rowgroup) bounds: Bounds,
}

impl Zone {
    /// The zone of chunk `meta`, a property chunk of `values` encoded as
    /// `bytes`.
    ///
    /// # Errors
    ///
    /// Returns corruption when the header or the zone map of `bytes` cannot
    /// be read.
    pub(super) fn of(meta: &ChunkMeta, values: &[(u32, Value)], bytes: &[u8]) -> Result<Self> {
        let (_, first_row) = locate(meta.row_start);
        let zone_map = zone_map_bytes(bytes, meta.codec, meta.row_count)?;
        let bounds = if !zone_map.is_empty() {
            Bounds::ZoneMap(zone_map.into())
        } else if meta.codec == ChunkCodec::Values.to_byte() {
            Bounds::of_any_values(values)
        } else {
            Bounds::Unknown
        };
        // With caps that do not divide a row group, a chunk can lie across two:
        // no one column holds its values.
        let last = values
            .last()
            .map_or(0, |(offset, _)| first_row + *offset as usize);
        let decoded = if (last as u64) < ROWS_PER_GROUP {
            column::decoded_size(first_row, values) as u64
        } else {
            0
        };
        Ok(Self { decoded, bounds })
    }

    fn encode(&self, out: &mut Vec<u8>) -> Result<()> {
        out.extend_from_slice(&self.decoded.to_le_bytes());
        match &self.bounds {
            Bounds::Unknown => out.push(NO_BOUNDS),
            Bounds::ZoneMap(bytes) => {
                let length = u8::try_from(bytes.len())
                    .ok()
                    .filter(|length| *length != NO_BOUNDS && *length != KINDS)
                    .ok_or_else(|| {
                        Error::Internal(format!("a zone map of {} bytes", bytes.len()))
                    })?;
                out.push(length);
                out.extend_from_slice(bytes);
            }
            Bounds::Kinds(kinds) => match kinds.to_file() {
                Some(word) => {
                    out.push(KINDS);
                    out.extend_from_slice(&word.to_le_bytes());
                }
                None => out.push(NO_BOUNDS),
            },
        }
        Ok(())
    }

    /// Reads the zone of chunk `meta`: bounds such a chunk has.
    fn decode(reader: &mut MetaReader<'_>, stream: &[u8], meta: &ChunkMeta) -> Result<Self> {
        let decoded = reader.u64("a decoded size")?;
        let any_values = meta.codec == ChunkCodec::Values.to_byte();
        let bounds = match reader.take::<1>("the bounds")?[0] {
            NO_BOUNDS
                if any_values
                    || meta.codec == ChunkCodec::Float64.to_byte()
                    || meta.codec == ChunkCodec::Float32Vector.to_byte() =>
            {
                Bounds::Unknown
            }
            KINDS if any_values => {
                let word = reader.u32("the kinds")?;
                let kinds = ValueKinds::from_file(word)
                    .ok_or_else(|| reader.refuse(format!("unknown kinds {word:#x}")))?;
                Bounds::Kinds(kinds)
            }
            length if length != NO_BOUNDS && length != KINDS => {
                let end = reader.pos + usize::from(length);
                if end > stream.len() {
                    return Err(reader.refuse("the stream ends inside a zone map"));
                }
                let bytes = &stream[reader.pos..end];
                decode_zone_map(bytes, meta.codec).map_err(|error| reader.refuse(error))?;
                reader.pos = end;
                Bounds::ZoneMap(bytes.into())
            }
            other => {
                return Err(reader.refuse(format!(
                    "bounds {other} for a chunk of codec {}",
                    meta.codec
                )));
            }
        };
        Ok(Self { decoded, bounds })
    }
}

/// Which chunk an entry is of: its namespace's byte, key id and first row.
type Name = (u8, u32, u64);

/// The name of a property chunk of current values, the only ones with an
/// entry.
fn name(chunk: &ChunkMeta) -> Option<Name> {
    let property = matches!(
        chunk.namespace,
        ChunkNamespace::NodeProperties | ChunkNamespace::EdgeProperties
    );
    (chunk.kind == ChunkKind::Column && property)
        .then(|| (chunk.namespace.to_byte(), chunk.column_id, chunk.row_start))
}

/// The zones of a graph's property chunks, by chunk.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct Zones(BTreeMap<Name, Zone>);

impl Zones {
    /// Whether the stream has an entry for `chunk`.
    pub(super) fn has_entry(chunk: &ChunkMeta) -> bool {
        name(chunk).is_some()
    }

    /// Enters `zone` for `chunk`, a chunk with an entry
    /// ([`has_entry`](Self::has_entry)) written or reused by the section
    /// being written.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Internal`] for a chunk without one.
    pub(super) fn insert(&mut self, chunk: &ChunkMeta, zone: Zone) -> Result<()> {
        let name = name(chunk).ok_or_else(|| {
            Error::Internal(format!("a zone of the chunk {:?}", chunk.identity()))
        })?;
        self.0.insert(name, zone);
        Ok(())
    }

    /// The zone of `chunk`.
    pub(super) fn get(&self, chunk: &ChunkMeta) -> Option<&Zone> {
        self.0.get(&name(chunk)?)
    }

    /// Takes the zone of `chunk` out, for its one reader.
    pub(super) fn take(&mut self, chunk: &ChunkMeta) -> Option<Zone> {
        self.0.remove(&name(chunk)?)
    }

    /// The stream's bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Internal`] for more columns or chunks than a u32
    /// counts.
    pub(super) fn encode(&self) -> Result<Vec<u8>> {
        let entries: Vec<(&Name, &Zone)> = self.0.iter().collect();
        let columns: Vec<_> = entries
            .chunk_by(|(a, _), (b, _)| (a.0, a.1) == (b.0, b.1))
            .collect();
        let mut out = vec![ZONES_LAYOUT];
        put_count(&mut out, columns.len(), "columns")?;
        for chunks in columns {
            let (namespace, key, _) = *chunks[0].0;
            out.push(namespace);
            out.extend_from_slice(&key.to_le_bytes());
            put_count(&mut out, chunks.len(), "chunks of a column")?;
            for ((_, _, first_row), zone) in chunks {
                out.extend_from_slice(&first_row.to_le_bytes());
                zone.encode(&mut out)?;
            }
        }
        Ok(out)
    }

    /// Reads the stream of graph `graph_id`, whose chunks are among those of
    /// the directory, `chunks`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Corruption`] for anything a writer does not write,
    /// and for entries that do not name the graph's property chunks one for
    /// one.
    pub(super) fn decode(stream: &Bytes, graph_id: u32, chunks: &[ChunkMeta]) -> Result<Self> {
        let mut expected: Vec<(Name, &ChunkMeta)> = chunks
            .iter()
            .filter(|chunk| chunk.graph_id == graph_id)
            .filter_map(|chunk| Some((name(chunk)?, chunk)))
            .collect();
        expected.sort_unstable_by_key(|(name, _)| *name);
        let mut expected = expected.into_iter();

        let mut reader = MetaReader::new("LPG zone stream", stream);
        let layout = reader.take::<1>("the layout")?[0];
        if layout != ZONES_LAYOUT {
            return Err(reader.refuse(format!(
                "layout {layout}, where this version reads {ZONES_LAYOUT}"
            )));
        }
        let mut zones = BTreeMap::new();
        // A column takes at least its 9 bytes and an entry of 17.
        for _ in 0..reader.count(26, "columns")? {
            let namespace = reader.take::<1>("a namespace")?[0];
            let key = reader.u32("a key id")?;
            for _ in 0..reader.count(17, "chunks of a column")? {
                let named = (namespace, key, reader.u64("a first row")?);
                let Some((_, chunk)) = expected.next().filter(|(name, _)| *name == named) else {
                    return Err(reader.refuse(format!(
                        "the chunk of key {key} from row {} (namespace {namespace}) is not the \
                         next of the directory",
                        named.2
                    )));
                };
                zones.insert(named, Zone::decode(&mut reader, stream, chunk)?);
            }
        }
        if let Some(((_, key, first_row), _)) = expected.next() {
            return Err(reader.refuse(format!(
                "no entry for the chunk of key {key} from row {first_row}"
            )));
        }
        reader.finish("the last chunk")?;
        Ok(Self(zones))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::column_chunk::encode_column_chunk;

    /// A property chunk of graph 3 as a writer makes it, and its zone.
    fn chunk(
        namespace: ChunkNamespace,
        key: u32,
        row_start: u64,
        values: Vec<Value>,
    ) -> (ChunkMeta, Zone) {
        let rows: Vec<(u32, Value)> = (0..).zip(values).collect();
        let count = u32::try_from(rows.len()).unwrap();
        let (codec, bytes) = encode_column_chunk(count, &rows, None).unwrap();
        let meta =
            ChunkMeta::column(3, key, row_start, count, codec.to_byte()).in_namespace(namespace);
        let zone = Zone::of(&meta, &rows, &bytes).unwrap();
        (meta, zone)
    }

    /// Chunks of every codec, of nodes and edges, one column's in three row
    /// groups, in the order a writer hands them over: by row group, then key.
    fn every_codec() -> Vec<(ChunkMeta, Zone)> {
        use ChunkNamespace::{EdgeProperties, NodeProperties};
        let decimal =
            |mantissa| Value::Decimal(grafeo_common::types::Decimal::new(mantissa, 2).unwrap());
        vec![
            chunk(
                NodeProperties,
                1,
                0,
                vec![Value::Int64(19), Value::Int64(88)],
            ),
            chunk(
                NodeProperties,
                2,
                0,
                vec![Value::from("Alix"), Value::from("Gus")],
            ),
            chunk(NodeProperties, 4, 0, vec![Value::Bool(true)]),
            chunk(
                NodeProperties,
                1,
                65_536,
                vec![Value::Int64(-3), Value::Int64(3)],
            ),
            chunk(NodeProperties, 7, 65_536, vec![Value::Float64(1.88)]),
            chunk(NodeProperties, 8, 65_536, vec![Value::Float64(f64::NAN)]),
            chunk(
                NodeProperties,
                9,
                65_536,
                vec![Value::Vector([3.0, 19.0].into())],
            ),
            chunk(
                NodeProperties,
                10,
                65_536,
                vec![Value::Int64(9_007_199_254_740_993), Value::Float64(0.5)],
            ),
            chunk(
                NodeProperties,
                1,
                196_608,
                vec![Value::from("Mia"), Value::Int64(3)],
            ),
            chunk(EdgeProperties, 1, 0, vec![decimal(388)]),
            chunk(EdgeProperties, 2, 0, vec![Value::from("x".repeat(65))]),
        ]
    }

    fn zones_of(chunks: &[(ChunkMeta, Zone)]) -> Zones {
        let mut zones = Zones::default();
        for (meta, zone) in chunks {
            zones.insert(meta, zone.clone()).unwrap();
        }
        zones
    }

    fn metas(chunks: &[(ChunkMeta, Zone)]) -> Vec<ChunkMeta> {
        chunks.iter().map(|(meta, _)| *meta).collect()
    }

    /// Reads the stream of `zones` beside a directory of `chunks`.
    fn read(zones: &Zones, chunks: &[ChunkMeta]) -> Result<Zones> {
        Zones::decode(&Bytes::from(zones.encode().unwrap()), 3, chunks)
    }

    /// The text of the refusal of `zones` beside `chunks`.
    fn refusal(zones: &Zones, chunks: &[ChunkMeta]) -> String {
        let error = read(zones, chunks).unwrap_err();
        assert!(matches!(error, Error::Corruption(_)), "{error}");
        error.to_string()
    }

    /// Every property chunk's zone reads back, whatever its codec, with
    /// chunks in the directory that have none: other graphs', other
    /// namespaces', the history's. A graph without properties has an empty
    /// stream's one.
    #[test]
    fn the_zones_of_every_codec_round_trip() {
        let chunks = every_codec();
        let zones = zones_of(&chunks);
        let mut directory = metas(&chunks);
        let first = directory[0];
        directory.insert(0, first.in_namespace(ChunkNamespace::NodeLabels));
        directory.insert(
            3,
            ChunkMeta {
                kind: ChunkKind::History,
                ..first
            },
        );
        directory.push(ChunkMeta {
            graph_id: 4,
            ..first
        });
        directory.push(ChunkMeta::stream_piece(3, ZONES_STREAM, 0));
        let found = read(&zones, &directory).unwrap();
        assert_eq!(found, zones);
        for (meta, zone) in &chunks {
            assert_eq!(found.get(meta), Some(zone), "{meta:?}");
        }
        assert_eq!(found.get(&directory[0]), None, "a label chunk has none");

        let none = Zones::default();
        assert_eq!(read(&none, &[]).unwrap(), none);
    }

    /// The bounds of large numbers of several kinds are the bytes that 0.6.5 wrote for the same
    /// rows, taken from its files: a reader works them out again and refuses any others. Each case
    /// is an order of the rows, and which of the values are then the least and the greatest.
    #[test]
    fn the_bounds_of_large_numbers_are_those_of_0_6_5() {
        fn check(values: &[(Value, &[u8])], cases: &[(&[usize], [usize; 2])]) {
            for (order, [min, max]) in cases {
                let rows: Vec<(u32, Value)> = (0..)
                    .zip(order.iter().map(|&at| values[at].0.clone()))
                    .collect();
                let expected = [values[*min].1, values[*max].1].concat();
                assert_eq!(
                    Bounds::of_any_values(&rows),
                    Bounds::ZoneMap(expected.into()),
                    "{rows:?}"
                );
            }
        }
        let decimal =
            |mantissa| Value::Decimal(grafeo_common::types::Decimal::new(mantissa, 0).unwrap());
        check(
            &[
                (
                    Value::Float64(1_152_921_504_606_846_976.0),
                    b"\x03\x00\x00\x00\x00\x00\x00\xb0\x43",
                ),
                (
                    Value::Int64(1_152_921_504_606_846_977),
                    b"\x02\x01\x00\x00\x00\x00\x00\x00\x10",
                ),
                (
                    decimal(1_152_921_504_606_847_000),
                    b"\x11\x00\x18\x00\x00\x00\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00\x00",
                ),
            ],
            &[
                (&[0, 1, 2], [0, 2]),
                (&[0, 2, 1], [0, 1]),
                (&[1, 0, 2], [0, 2]),
                (&[1, 2, 0], [0, 2]),
                (&[2, 0, 1], [1, 2]),
                (&[2, 1, 0], [0, 2]),
            ],
        );
        check(
            &[
                (
                    Value::Float64(1e23),
                    b"\x03\xf6\x4a\xe1\xc7\x02\x2d\xb5\x44",
                ),
                (
                    decimal(99_999_999_999_999_991_611_392),
                    b"\x11\x00\x00\x00\x00\xf6\x4a\xe1\xc7\x02\x2d\x15\x00\x00\x00\x00\x00\x00",
                ),
                (
                    decimal(99_999_999_999_999_995_000_000),
                    b"\x11\x00\xc0\xb4\x33\xf6\x4a\xe1\xc7\x02\x2d\x15\x00\x00\x00\x00\x00\x00",
                ),
                (
                    decimal(100_000_000_000_000_000_000_000),
                    b"\x11\x00\x00\x00\x80\xf6\x4a\xe1\xc7\x02\x2d\x15\x00\x00\x00\x00\x00\x00",
                ),
            ],
            &[
                (&[0, 1], [1, 0]),
                (&[0, 2], [2, 0]),
                (&[0, 3], [0, 0]),
                (&[1, 0], [1, 0]),
                (&[2, 0], [2, 0]),
                (&[3, 0], [3, 3]),
            ],
        );
        check(
            &[
                (
                    Value::Float64(1e38),
                    b"\x03\xb1\xa1\x16\x2a\xd3\xce\xd2\x47",
                ),
                (
                    decimal(99_999_999_999_999_997_748_809_823_456_034_029_568),
                    b"\x11\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xc4\x86\x5a\xa8\x4c\x3b\x4b",
                ),
                (
                    decimal(99_999_999_999_999_999_999_999_999_999_999_999_999),
                    b"\x11\x00\xff\xff\xff\xff\x3f\x22\x8a\x09\x7a\xc4\x86\x5a\xa8\x4c\x3b\x4b",
                ),
            ],
            &[
                (&[0, 1, 2], [1, 0]),
                (&[0, 2, 1], [1, 0]),
                (&[1, 0, 2], [1, 0]),
                (&[1, 2, 0], [1, 0]),
                (&[2, 0, 1], [1, 0]),
                (&[2, 1, 0], [1, 0]),
            ],
        );
        check(
            &[
                (
                    Value::Float64(-1_152_921_504_606_846_976.0),
                    b"\x03\x00\x00\x00\x00\x00\x00\xb0\xc3",
                ),
                (
                    Value::Int64(-1_152_921_504_606_846_977),
                    b"\x02\xff\xff\xff\xff\xff\xff\xff\xef",
                ),
                (
                    decimal(-1_152_921_504_606_847_000),
                    b"\x11\x00\xe8\xff\xff\xff\xff\xff\xff\xef\xff\xff\xff\xff\xff\xff\xff\xff",
                ),
            ],
            &[
                (&[0, 1, 2], [2, 0]),
                (&[0, 2, 1], [1, 0]),
                (&[1, 0, 2], [2, 0]),
                (&[1, 2, 0], [2, 0]),
                (&[2, 0, 1], [2, 1]),
                (&[2, 1, 0], [2, 0]),
            ],
        );
        check(
            &[
                (
                    Value::Float64(-1e23),
                    b"\x03\xf6\x4a\xe1\xc7\x02\x2d\xb5\xc4",
                ),
                (
                    decimal(-99_999_999_999_999_991_611_392),
                    b"\x11\x00\x00\x00\x00\x0a\xb5\x1e\x38\xfd\xd2\xea\xff\xff\xff\xff\xff\xff",
                ),
                (
                    decimal(-99_999_999_999_999_995_000_000),
                    b"\x11\x00\x40\x4b\xcc\x09\xb5\x1e\x38\xfd\xd2\xea\xff\xff\xff\xff\xff\xff",
                ),
                (
                    decimal(-100_000_000_000_000_000_000_000),
                    b"\x11\x00\x00\x00\x80\x09\xb5\x1e\x38\xfd\xd2\xea\xff\xff\xff\xff\xff\xff",
                ),
            ],
            &[
                (&[0, 1], [0, 1]),
                (&[0, 2], [0, 2]),
                (&[0, 3], [0, 0]),
                (&[1, 0], [0, 1]),
                (&[2, 0], [0, 2]),
                (&[3, 0], [3, 3]),
            ],
        );
        check(
            &[
                (
                    Value::Float64(-1e38),
                    b"\x03\xb1\xa1\x16\x2a\xd3\xce\xd2\xc7",
                ),
                (
                    decimal(-99_999_999_999_999_997_748_809_823_456_034_029_568),
                    b"\x11\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x3c\x79\xa5\x57\xb3\xc4\xb4",
                ),
                (
                    decimal(-99_999_999_999_999_999_999_999_999_999_999_999_999),
                    b"\x11\x00\x01\x00\x00\x00\xc0\xdd\x75\xf6\x85\x3b\x79\xa5\x57\xb3\xc4\xb4",
                ),
            ],
            &[
                (&[0, 1, 2], [0, 1]),
                (&[0, 2, 1], [0, 1]),
                (&[1, 0, 2], [0, 1]),
                (&[1, 2, 0], [0, 1]),
                (&[2, 0, 1], [0, 1]),
                (&[2, 1, 0], [0, 1]),
            ],
        );
    }

    /// What a zone says is what its chunk holds: its zone map, the least and
    /// the greatest of values of several kinds that order, or their kinds when
    /// they do not, or that nothing is known; and what a thaw of it takes.
    #[test]
    fn a_zone_says_what_its_chunk_holds() {
        let chunks = every_codec();
        let bounds = |at: usize| {
            let (meta, zone) = &chunks[at];
            match &zone.bounds {
                Bounds::ZoneMap(bytes) => Ok(decode_zone_map(bytes, meta.codec).unwrap()),
                other => Err(other.clone()),
            }
        };
        assert_eq!(
            bounds(0),
            Ok(ZoneMap::Values(Value::Int64(19), Value::Int64(88)))
        );
        assert_eq!(
            bounds(3),
            Ok(ZoneMap::Values(Value::Int64(-3), Value::Int64(3)))
        );
        assert!(matches!(bounds(1), Ok(ZoneMap::Strings(_))));
        assert_eq!(bounds(5), Err(Bounds::Unknown), "every value is NaN");
        assert_eq!(bounds(6), Err(Bounds::Unknown), "a vector");
        assert_eq!(
            bounds(7),
            Ok(ZoneMap::Values(
                Value::Float64(0.5),
                Value::Int64(9_007_199_254_740_993)
            )),
            "numbers of two kinds, each kept as it is"
        );
        assert_eq!(
            bounds(8),
            Err(Bounds::Kinds(
                ValueKinds::STRINGS.union(ValueKinds::NUMBERS)
            ))
        );
        let rows: Vec<(u32, Value)> = vec![(0, Value::Int64(19)), (1, Value::Int64(88))];
        assert_eq!(
            chunks[0].1.decoded,
            column::decoded_size(0, &rows) as u64,
            "the size a thaw asks for"
        );
        assert!(chunks.iter().all(|(_, zone)| zone.decoded > 0));
    }

    /// The stream's bytes are part of the file format.
    #[test]
    fn the_stream_keeps_its_bytes() {
        let name = |key, codec: ChunkCodec| {
            ChunkMeta::column(3, key, 65_536, 1, codec.to_byte())
                .in_namespace(ChunkNamespace::NodeProperties)
        };
        let mut zones = Zones::default();
        let zone = |decoded, bounds| Zone { decoded, bounds };
        zones
            .insert(
                &name(5, ChunkCodec::Bitmap),
                zone(9, Bounds::ZoneMap([1, 0, 1, 1].into())),
            )
            .unwrap();
        zones
            .insert(
                &name(6, ChunkCodec::Values),
                zone(0, Bounds::Kinds(ValueKinds::NUMBERS)),
            )
            .unwrap();
        let edges = name(5, ChunkCodec::Float32Vector).in_namespace(ChunkNamespace::EdgeProperties);
        zones.insert(&edges, zone(8, Bounds::Unknown)).unwrap();
        let row = [0, 0, 1, 0, 0, 0, 0, 0];
        let expected: Vec<u8> = [
            &[1, 3, 0, 0, 0][..],
            &[17, 5, 0, 0, 0, 1, 0, 0, 0],
            &row,
            &[9, 0, 0, 0, 0, 0, 0, 0],
            &[4, 1, 0, 1, 1],
            &[17, 6, 0, 0, 0, 1, 0, 0, 0],
            &row,
            &[0, 0, 0, 0, 0, 0, 0, 0],
            &[0xFF, 1, 0, 0, 0],
            &[33, 5, 0, 0, 0, 1, 0, 0, 0],
            &row,
            &[8, 0, 0, 0, 0, 0, 0, 0],
            &[0],
        ]
        .concat();
        assert_eq!(zones.encode().unwrap(), expected);
    }

    /// Entries that do not name the directory's chunks one for one are
    /// refused, each behind a checksum that agrees: an entry beside another
    /// chunk would leave out rows with no error.
    #[test]
    fn entries_of_other_chunks_are_refused() {
        let chunks = every_codec();
        let zones = zones_of(&chunks);
        let directory = metas(&chunks);

        for (at, (gone, _)) in chunks.iter().enumerate() {
            let mut fewer = chunks.clone();
            fewer.remove(at);
            let what = format!("{:?}", gone.identity());
            // One missing, and one too many: a chunk or a column that is gone.
            refusal(&zones_of(&fewer), &directory);
            let error = refusal(&zones, &metas(&fewer));
            assert!(error.contains("LPG zone stream"), "{what}: {error}");
        }
        // Another row, and another column, with the same number of entries.
        let mut moved = directory.clone();
        moved[3].row_start += 65_536;
        refusal(&zones, &moved);
        let mut renamed = directory.clone();
        renamed[2].column_id = 5;
        refusal(&zones, &renamed);
        // The same chunks in another graph.
        let mut other_graph = directory.clone();
        for chunk in &mut other_graph {
            chunk.graph_id = 4;
        }
        refusal(&zones, &other_graph);
    }

    /// Two entries of one column swapped, names and all, do not ascend.
    #[test]
    fn swapped_entries_are_refused() {
        let chunks = vec![
            chunk(ChunkNamespace::NodeProperties, 1, 0, vec![Value::Int64(19)]),
            chunk(
                ChunkNamespace::NodeProperties,
                1,
                65_536,
                vec![Value::Int64(88)],
            ),
        ];
        let bytes = zones_of(&chunks).encode().unwrap();
        // The layout, the column count and the column, then two entries of
        // one length.
        let (head, entries) = bytes.split_at(1 + 4 + 9);
        let (first, second) = entries.split_at(entries.len() / 2);
        let swapped = Bytes::from([head, second, first].concat());
        assert!(Zones::decode(&Bytes::from(bytes.clone()), 3, &metas(&chunks)).is_ok());
        let error = Zones::decode(&swapped, 3, &metas(&chunks)).unwrap_err();
        assert!(
            error.to_string().contains("not the next of the directory"),
            "{error}"
        );
    }

    /// Bounds a chunk of that codec does not have are refused: a zone map of
    /// another kind, none where every chunk has one, kinds for one kind.
    #[test]
    fn bounds_of_another_codec_are_refused() {
        let chunks = every_codec();
        for at in 0..chunks.len() {
            for other in 0..chunks.len() {
                let mut mixed = chunks.clone();
                mixed[at].1.bounds = chunks[other].1.bounds.clone();
                let (codec, bounds) = (chunks[at].0.codec, &chunks[other].1.bounds);
                let floats = codec == ChunkCodec::Float64.to_byte();
                let values = codec == ChunkCodec::Values.to_byte();
                let vectors = codec == ChunkCodec::Float32Vector.to_byte();
                let fits = match bounds {
                    Bounds::Unknown => floats || values || vectors,
                    Bounds::Kinds(_) => values,
                    Bounds::ZoneMap(bytes) => decode_zone_map(bytes, codec).is_ok(),
                };
                assert_eq!(
                    read(&zones_of(&mixed), &metas(&chunks)).is_ok(),
                    fits,
                    "the bounds of chunk {other} for chunk {at}"
                );
            }
        }
    }

    /// A stream cut short anywhere (a missing one is empty), one with bytes
    /// after its end, one of another layout and one with kinds of a later
    /// version are refused; a count past its bytes allocates nothing.
    #[test]
    fn a_stream_that_does_not_read_is_refused() {
        let chunks = every_codec();
        let directory = metas(&chunks);
        let bytes = zones_of(&chunks).encode().unwrap();
        let read = |bytes: &[u8]| Zones::decode(&Bytes::copy_from_slice(bytes), 3, &directory);
        assert!(read(&bytes).is_ok());
        for length in 0..bytes.len() {
            let error = read(&bytes[..length]).unwrap_err();
            assert!(matches!(error, Error::Corruption(_)), "{length}: {error}");
        }
        let error = read(&[&bytes[..], &[0]].concat()).unwrap_err();
        assert!(error.to_string().contains("1 bytes after"), "{error}");
        let mut layout = bytes.clone();
        layout[0] = ZONES_LAYOUT + 1;
        assert!(read(&layout).is_err());
        let mut columns = bytes.clone();
        columns[1..5].copy_from_slice(&u32::MAX.to_le_bytes());
        let error = read(&columns).unwrap_err();
        assert!(
            error.to_string().contains("more than the chunk has bytes"),
            "{error}"
        );

        let any = [chunk(
            ChunkNamespace::NodeProperties,
            1,
            0,
            vec![Value::from("Mia"), Value::Int64(3)],
        )];
        let mut later = zones_of(&any).encode().unwrap();
        let last = later.len() - 1;
        later[last] = 0x80;
        let error = Zones::decode(&Bytes::from(later), 3, &metas(&any)).unwrap_err();
        assert!(error.to_string().contains("unknown kinds"), "{error}");
    }

    /// Only property chunks of current values have an entry.
    #[test]
    fn other_chunks_take_no_entry() {
        let (property, zone) = chunk(ChunkNamespace::NodeProperties, 1, 0, vec![Value::Int64(3)]);
        assert!(Zones::has_entry(&property));
        for other in [
            property.in_namespace(ChunkNamespace::NodeLabels),
            property.in_namespace(ChunkNamespace::EdgeStructure),
            ChunkMeta {
                kind: ChunkKind::History,
                ..property
            },
        ] {
            assert!(!Zones::has_entry(&other), "{other:?}");
            assert!(Zones::default().insert(&other, zone.clone()).is_err());
        }
    }
}
