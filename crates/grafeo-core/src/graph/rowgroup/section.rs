//! The row-group store's `LPG_STORE` section, version 5 (FD4, FD5, FD6).
//!
//! Per graph in id order, the node table and then the edge table, each cut
//! into row groups of the caps' `max_rows` rows (the file's row groups; the
//! store's own groups hold 65,536), the chunks of a group together, then each
//! graph's counts (`counts`), zones (`zones`) and list lengths (`lists`) as
//! three streams, and the metadata chunk last. In a node row group:
//!
//! - which rows are nodes: column 0 of the node structure, `true` per node;
//! - one column per label a node of the group has, in the node label
//!   namespace, column id = the label's id, `true` per node that has it;
//! - the property columns, column id = the key's id;
//! - the adjacency chunks, outgoing then incoming (`adjacency_chunk`); a
//!   store that keeps no incoming edges (`backward_edges` off) writes the
//!   outgoing ones only.
//!
//! In an edge row group: the source, target and type columns as three chunks
//! of one range in a row, then the property columns. A delete chunk (node or
//! edge delete namespace, column 0) names rows deleted since their group was
//! written; no writer writes one (a checkpoint writes a row group with
//! deleted rows anew), every reader applies them.
//!
//! A checkpoint writes the committed state at an epoch E: the rows, values
//! and labels a reader at E sees, read in place through the update chains,
//! so nothing a transaction still open wrote and nothing committed after E
//! is in it. A null value is not written. The metadata chunk (layout 2)
//! holds the caps, the epoch E, and per graph its name, next ids,
//! dictionaries, which adjacency was written (none, both directions, or the
//! outgoing one only) and each row group's node and edge counts, which the
//! reader checks. A reader builds the adjacency its store keeps: what the
//! file lacks from the edge table, and the incoming lists of a file written
//! with them are dropped by a store that keeps none (after the reader
//! checked them).
//!
//! A database that keeps history (a retention window, H2c) checkpoints its
//! history from an epoch H before E too: every row a reader at H or later
//! sees (a row a commit in the window deleted included, with the state a
//! reader saw last, and its edges in the adjacency), and per row group the
//! `History` chunks of the versions a reader in the window tells apart,
//! after the group's other chunks:
//!
//! - node structure, column 0, and edge structure, column 0: per row whose
//!   create or delete a reader in the window sees differently, `[created,
//!   deleted]` (`created` 0 for a row every reader there sees created,
//!   `deleted` null for one not deleted by E);
//! - node structure, column 1: per row whose labels a commit in the window
//!   changed, the `[epoch, label ids]` of each such commit, oldest first:
//!   the labels the row had before it;
//! - a property column (node or edge): per row, the `[epoch, value]` of
//!   each commit in the window that wrote the key, oldest first: the value
//!   the row held before it, null for none.
//!
//! A reader rebuilds the versions and the update chains from them, so a
//! reader at any epoch from H to E reads what it read before the
//! checkpoint. Without history (H = E) nothing of this is written.
//!
//! A checkpoint writes only what changed since the image it follows (H3,
//! #430; see `checkpoint`): a file row group without changes is the chunks
//! of that image, reused as they are. Of a changed one the rows around those
//! that came or went are cut anew, and elsewhere only the chunks of the
//! changed columns whose rows changed are written, within the chunk
//! boundaries of that image (every column of a range still holds the same
//! rows, though a fresh cut might have put the boundaries elsewhere). The
//! values of each file row
//! group are gathered under the store's read lock, then encoded and written
//! once the lock is released.
//!
//! Version 4 (0.6.0 to 0.6.3) is the same without the three streams. It is read
//! too, and the next checkpoint writes every chunk as version 5.
//!
//! A reader refuses everything a writer does not write with
//! `Error::Corruption`, and a section of another version as such. A graph whose
//! streams are damaged is read all the same, with a warning: they say nothing
//! its chunks do not.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytes::Bytes;
use grafeo_common::memory::buffer::MemoryRegion;
use grafeo_common::storage::value_codec::{MAX_PROPERTY_VALUE_DEPTH, nests_too_deep};
use grafeo_common::storage::{
    ChunkCaps, ChunkKind, ChunkMeta, ChunkNamespace, ChunkStreamWriter, ImageId, Section,
    SectionSink, SectionSource, SectionType, legacy_bytes, read_stream,
};
use grafeo_common::types::{EpochId, Value};
use grafeo_common::utils::error::{Error, Result};
use grafeo_common::utils::hash::{FxHashMap, FxHashSet};

use super::adjacency::{Adjacency, Adjacent};
use super::adjacency_chunk;
use super::bitset::Bitset;
use super::checkpoint::{CheckpointSnapshot, GraphMarks, Marks};
use super::column::KeptValues;
use super::residency::{ChunkRef, ChunkRefs, Missing, PartKind, ReadError};
use super::versions::{VECTOR_ROWS, Versions};
use super::{
    ABSENT, Counts, IncomingEdges, Inner, LabelIds, PENDING, ROWS_PER_GROUP, Read, RowGroupStore,
    RowVersion, locate,
};
use crate::codec::column_chunk::{
    ChunkCodec, chunk_overhead, decode_column_chunk_bytes, encode_column_chunk, value_bound,
};
use crate::codec::{ChunkColumn, ChunkRoom, RowsChunker, RowsSink};
use crate::graph::lpg::dictionary::NameDictionary;

#[cfg(test)]
pub(super) mod batches;
mod counts;
mod directory;
mod lazy;
mod lists;
mod zones;

use counts::COUNTS_STREAM;
pub(super) use counts::SavedCounts;
use directory::{Directory, Placed};
pub(super) use lazy::read_lpg_section_lazily;
pub(super) use lists::SavedLists;
use lists::{LISTS_STREAM, Lists};
pub(super) use zones::Bounds;
use zones::{ZONES_STREAM, Zone, Zones};

/// The section version this module writes.
pub const LPG_SECTION_VERSION: u8 = 5;

/// The version of 0.6.0 to 0.6.3, which this module reads too.
const LPG_SECTION_VERSION_4: u8 = 4;

/// The layout byte of the metadata chunk.
const META_LAYOUT: u8 = 2;

/// Column 0 of the node structure namespace: which rows are nodes.
const COLUMN_EXISTS: u32 = 0;
/// The edge structure's columns.
pub(super) const COLUMN_SOURCE: u32 = 1;
pub(super) const COLUMN_TARGET: u32 = 2;
pub(super) const COLUMN_EDGE_TYPE: u32 = 3;
/// The `History` columns of the node and edge structure: the rows'
/// versions, and (nodes only) the label sets label writes replaced.
const HISTORY_VERSIONS: u32 = 0;
const HISTORY_LABELS: u32 = 1;

/// The nonce and the tag an encrypted chunk is stored with.
const ENCRYPTION_BYTES: usize = 12 + 16;

/// An upper bound of an adjacency chunk's bytes: its header and bases, at
/// most three bytes per row of degree and twenty per entry.
fn adjacency_bound(rows: usize, entries: usize) -> usize {
    96 + 3 * rows + 20 * entries
}

/// A graph to write: its stable id, its name (empty for the default graph)
/// and its store.
#[derive(Debug, Clone, Copy)]
pub struct GraphToWrite<'s> {
    /// The graph's id.
    pub id: u32,
    /// Its name, empty for the default graph.
    pub name: &'s str,
    /// Its store.
    pub store: &'s RowGroupStore,
}

/// A graph a section held.
#[derive(Debug)]
pub struct LoadedGraph {
    /// The graph's id.
    pub id: u32,
    /// Its name, empty for the default graph.
    pub name: String,
    /// Its store, as the section held it.
    pub store: RowGroupStore,
    /// What the section held of deleted edges in part, left out of `store`.
    pub left_out: LeftOut,
    /// Why its counts or the bounds of its values do not read, when they are
    /// damaged: its rows are whole, and the next checkpoint writes both again.
    pub damaged_streams: Option<Error>,
}

/// What a load repaired of deleted edges that the section holds in some of
/// their three places only (their own row group and the adjacency of both
/// ends), as releases up to 0.6.3 could write them: one deleted before the
/// history of the section is left out, one deleted inside it is put back, or
/// left out when the row of an end is lost.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LeftOut {
    /// Edge rows deleted before the history that an adjacency or the node
    /// table lacks, or deleted inside it with an end whose row is lost, left
    /// out.
    pub edges: u64,
    /// Adjacency entries the edge table lacks, left out.
    pub entries: u64,
    /// Adjacency entries put back, of edges deleted inside the history whose
    /// ends are nodes.
    pub restored: u64,
}

impl LeftOut {
    /// Whether the load left nothing out.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self == Self::default()
    }
}

impl std::ops::AddAssign for LeftOut {
    fn add_assign(&mut self, other: Self) {
        self.edges += other.edges;
        self.entries += other.entries;
        self.restored += other.restored;
    }
}

/// A graph whose counts or bounds of its values are damaged in the section a
/// store was loaded from (see [`LoadedGraph::damaged_streams`]).
#[derive(Debug)]
pub struct DamagedStreams {
    /// The graph's name, empty for the default graph.
    pub graph: String,
    /// What is wrong with them.
    pub error: Error,
}

// ── Metadata ────────────────────────────────────────────────────────

/// A dictionary as the metadata holds it.
#[derive(Debug, Default, PartialEq, Eq)]
struct DictionaryMeta {
    next_id: u32,
    names: Vec<(u32, String)>,
}

impl DictionaryMeta {
    /// The names of `dictionary` below id `next_id`, which a checkpoint took
    /// as the dictionary's next id at its epoch: what the dictionary held
    /// then (it only grows).
    fn below(dictionary: &NameDictionary, next_id: u32) -> Self {
        Self {
            next_id,
            names: dictionary
                .iter()
                .filter(|(id, _)| *id < next_id)
                .map(|(id, name)| (id, name.to_string()))
                .collect(),
        }
    }
}

/// Which adjacency a graph's chunks hold: the metadata's adjacency byte.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum WrittenAdjacency {
    /// None (byte 0): a reader builds it from the edge table.
    None,
    /// Both directions (byte 1).
    #[default]
    Both,
    /// The outgoing direction only (byte 2): the store kept no incoming
    /// edges (`backward_edges` off).
    Outgoing,
}

impl WrittenAdjacency {
    fn to_byte(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Both => 1,
            Self::Outgoing => 2,
        }
    }

    fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            0 => Some(Self::None),
            1 => Some(Self::Both),
            2 => Some(Self::Outgoing),
            _ => None,
        }
    }

    /// Whether the chunks hold the direction (`outgoing`, or incoming).
    fn holds(self, outgoing: bool) -> bool {
        match self {
            Self::None => false,
            Self::Both => true,
            Self::Outgoing => outgoing,
        }
    }
}

/// A graph as the metadata holds it.
#[derive(Debug, Default, PartialEq, Eq)]
struct GraphMeta {
    id: u32,
    name: String,
    next_node_id: u64,
    next_edge_id: u64,
    labels: DictionaryMeta,
    edge_types: DictionaryMeta,
    keys: DictionaryMeta,
    adjacency_written: WrittenAdjacency,
    /// The nodes of each file row group that has some, groups ascending.
    node_groups: Vec<(u64, u32)>,
    /// The edges of each file row group that has some.
    edge_groups: Vec<(u64, u32)>,
}

/// The metadata chunk.
#[derive(Debug, PartialEq, Eq)]
struct Meta {
    caps: ChunkCaps,
    epoch: u64,
    next_graph_id: u32,
    graphs: Vec<GraphMeta>,
}

fn put_count(out: &mut Vec<u8>, count: usize, what: &str) -> Result<()> {
    let count = u32::try_from(count)
        .map_err(|_| Error::Internal(format!("cannot write the LPG metadata: {count} {what}")))?;
    out.extend_from_slice(&count.to_le_bytes());
    Ok(())
}

fn put_name(out: &mut Vec<u8>, name: &str) -> Result<()> {
    put_count(out, name.len(), "bytes in a name")?;
    out.extend_from_slice(name.as_bytes());
    Ok(())
}

fn put_dictionary(out: &mut Vec<u8>, dictionary: &DictionaryMeta) -> Result<()> {
    out.extend_from_slice(&dictionary.next_id.to_le_bytes());
    put_count(out, dictionary.names.len(), "names in a dictionary")?;
    for (id, name) in &dictionary.names {
        out.extend_from_slice(&id.to_le_bytes());
        put_name(out, name)?;
    }
    Ok(())
}

fn put_groups(out: &mut Vec<u8>, groups: &[(u64, u32)]) -> Result<()> {
    put_count(out, groups.len(), "row groups")?;
    for (group, rows) in groups {
        out.extend_from_slice(&group.to_le_bytes());
        out.extend_from_slice(&rows.to_le_bytes());
    }
    Ok(())
}

fn encode_meta(meta: &Meta) -> Result<Vec<u8>> {
    let mut out = vec![META_LAYOUT];
    out.extend_from_slice(&meta.caps.max_rows.to_le_bytes());
    out.extend_from_slice(&meta.caps.max_bytes.to_le_bytes());
    out.extend_from_slice(&meta.epoch.to_le_bytes());
    out.extend_from_slice(&meta.next_graph_id.to_le_bytes());
    put_count(&mut out, meta.graphs.len(), "graphs")?;
    for graph in &meta.graphs {
        out.extend_from_slice(&graph.id.to_le_bytes());
        put_name(&mut out, &graph.name)?;
        out.extend_from_slice(&graph.next_node_id.to_le_bytes());
        out.extend_from_slice(&graph.next_edge_id.to_le_bytes());
        put_dictionary(&mut out, &graph.labels)?;
        put_dictionary(&mut out, &graph.edge_types)?;
        put_dictionary(&mut out, &graph.keys)?;
        out.push(graph.adjacency_written.to_byte());
        put_groups(&mut out, &graph.node_groups)?;
        put_groups(&mut out, &graph.edge_groups)?;
    }
    Ok(out)
}

/// A reader over the bytes of the metadata chunk or of one of a graph's
/// streams, which its refusals name.
struct MetaReader<'b> {
    name: &'static str,
    bytes: &'b [u8],
    pos: usize,
}

impl<'b> MetaReader<'b> {
    fn new(name: &'static str, bytes: &'b [u8]) -> Self {
        Self {
            name,
            bytes,
            pos: 0,
        }
    }

    fn refuse(&self, what: impl std::fmt::Display) -> Error {
        Error::corruption(format!("{}, byte {}: {what}", self.name, self.pos))
    }

    /// Refuses bytes left after `last`.
    fn finish(&self, last: &str) -> Result<()> {
        match self.bytes.len() - self.pos {
            0 => Ok(()),
            left => Err(self.refuse(format!("{left} bytes after {last}"))),
        }
    }

    fn take<const N: usize>(&mut self, what: &str) -> Result<[u8; N]> {
        let taken = self
            .bytes
            .get(self.pos..self.pos + N)
            .and_then(|bytes| <[u8; N]>::try_from(bytes).ok())
            .ok_or_else(|| self.refuse(format!("the chunk ends inside {what}")))?;
        self.pos += N;
        Ok(taken)
    }

    fn u32(&mut self, what: &str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(what)?))
    }

    fn u64(&mut self, what: &str) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(what)?))
    }

    /// A count of items of at least `item` bytes each, checked against the
    /// bytes left, so a crafted count allocates nothing.
    fn count(&mut self, item: usize, what: &str) -> Result<usize> {
        let count = self.u32(what)? as usize;
        if count > (self.bytes.len() - self.pos) / item.max(1) {
            return Err(self.refuse(format!("{count} {what}, more than the chunk has bytes for")));
        }
        Ok(count)
    }

    fn name(&mut self, what: &str) -> Result<String> {
        let length = self.count(1, "bytes of a name")?;
        let bytes = &self.bytes[self.pos..self.pos + length];
        let name = std::str::from_utf8(bytes)
            .map_err(|_| self.refuse(format!("{what} is not UTF-8")))?
            .to_string();
        self.pos += length;
        Ok(name)
    }

    fn dictionary(&mut self, what: &str) -> Result<DictionaryMeta> {
        let next_id = self.u32(what)?;
        let count = self.count(8, what)?;
        let mut names: Vec<(u32, String)> = Vec::with_capacity(count);
        for _ in 0..count {
            let id = self.u32(what)?;
            let name = self.name(what)?;
            if id >= next_id || names.last().is_some_and(|(last, _)| *last >= id) {
                return Err(self.refuse(format!(
                    "id {id} of {what} is not ascending below the next id {next_id}"
                )));
            }
            names.push((id, name));
        }
        Ok(DictionaryMeta { next_id, names })
    }

    fn groups(&mut self, what: &str, max_rows: u32) -> Result<Vec<(u64, u32)>> {
        let count = self.count(12, what)?;
        let mut groups: Vec<(u64, u32)> = Vec::with_capacity(count);
        for _ in 0..count {
            let group = self.u64(what)?;
            let rows = self.u32(what)?;
            if rows == 0 || rows > max_rows || groups.last().is_some_and(|(last, _)| *last >= group)
            {
                return Err(self.refuse(format!("{what}: group {group} with {rows} rows")));
            }
            groups.push((group, rows));
        }
        Ok(groups)
    }
}

fn decode_meta(bytes: &[u8]) -> Result<Meta> {
    let mut reader = MetaReader::new("LPG metadata chunk", bytes);
    let layout = reader.take::<1>("the layout")?[0];
    if layout != META_LAYOUT {
        return Err(Error::Serialization(format!(
            "LPG metadata chunk: layout {layout}, where this version reads {META_LAYOUT}: written by another version"
        )));
    }
    let caps = ChunkCaps {
        max_rows: reader.u32("the row cap")?,
        max_bytes: reader.u32("the byte cap")?,
    };
    caps.validate()
        .map_err(|error| reader.refuse(format!("the caps: {error}")))?;
    let epoch = reader.u64("the epoch")?;
    let next_graph_id = reader.u32("the next graph id")?;
    // A graph takes at least 57 bytes: its id, an empty name, the next
    // node and edge ids, three empty dictionaries, the adjacency flag and
    // two empty row group lists (an empty root graph is that small).
    let count = reader.count(57, "graphs")?;
    let mut graphs: Vec<GraphMeta> = Vec::with_capacity(count);
    for _ in 0..count {
        let id = reader.u32("a graph id")?;
        if id >= next_graph_id || graphs.last().is_some_and(|last| last.id >= id) {
            return Err(reader.refuse(format!(
                "graph id {id} is not ascending below the next id {next_graph_id}"
            )));
        }
        let name = reader.name("a graph name")?;
        let next_node_id = reader.u64("the next node id")?;
        let next_edge_id = reader.u64("the next edge id")?;
        let labels = reader.dictionary("labels")?;
        let edge_types = reader.dictionary("edge types")?;
        let keys = reader.dictionary("property keys")?;
        let flag = reader.take::<1>("the adjacency flag")?[0];
        let Some(adjacency_written) = WrittenAdjacency::from_byte(flag) else {
            return Err(reader.refuse(format!("adjacency flag {flag}")));
        };
        graphs.push(GraphMeta {
            id,
            name,
            next_node_id,
            next_edge_id,
            labels,
            edge_types,
            keys,
            adjacency_written,
            node_groups: reader.groups("node row groups", caps.max_rows)?,
            edge_groups: reader.groups("edge row groups", caps.max_rows)?,
        });
    }
    reader.finish("the last graph")?;
    Ok(Meta {
        caps,
        epoch,
        next_graph_id,
        graphs,
    })
}

// ── Writing ─────────────────────────────────────────────────────────

/// Whether `stamp` is a commit epoch (not absent, not a transaction's).
fn committed(stamp: u64) -> bool {
    stamp != ABSENT && stamp & PENDING == 0
}

/// An epoch as the `Int64` a history cell holds; every commit epoch is
/// below [`PENDING`], so it fits.
fn epoch_cell(epoch: u64) -> Value {
    Value::Int64(i64::try_from(epoch).expect("a commit epoch is below 2^63"))
}

/// A history cell: its entries, each a list.
fn list(items: Vec<Value>) -> Value {
    Value::List(Arc::from(items))
}

/// What a checkpoint writes of a graph's rows: the committed state at `at`,
/// and the versions a reader at `from` (at most `at`) or later tells apart.
#[derive(Debug, Clone, Copy)]
struct Window {
    at: u64,
    from: u64,
}

impl Window {
    /// Whether the window holds history: the versions between `from` and
    /// `at`.
    fn has_history(self) -> bool {
        self.from < self.at
    }

    /// Whether the write of `stamp` is a commit in the window.
    fn holds(self, stamp: u64) -> bool {
        committed(stamp) && stamp > self.from && stamp <= self.at
    }

    /// The epoch whose state the row of `version` is written in: `at`, or
    /// the last epoch before a delete in the window; `None` for a row no
    /// reader in the window sees.
    fn last(self, version: RowVersion) -> Option<u64> {
        let created = version.created;
        if !committed(created) || created > self.at {
            return None;
        }
        let deleted = version.deleted;
        if committed(deleted) && deleted <= self.at {
            if deleted <= self.from.max(created) {
                return None;
            }
            return Some(deleted - 1);
        }
        Some(self.at)
    }

    /// The `[created, deleted]` history cell of a written row, `None` when
    /// every reader in the window sees the row alike.
    fn versions_cell(self, version: RowVersion) -> Option<Value> {
        let created = if version.created > self.from {
            version.created
        } else {
            0
        };
        let deleted =
            (committed(version.deleted) && version.deleted <= self.at).then_some(version.deleted);
        if created == 0 && deleted.is_none() {
            return None;
        }
        Some(list(vec![
            epoch_cell(created),
            deleted.map_or(Value::Null, epoch_cell),
        ]))
    }

    /// The history cell of what a chain kept of a row whose state is
    /// written at `last`: the `[epoch, kept]` of each commit up to `last` of
    /// those in the window, oldest first; `None` when there is none.
    fn chain_cell<'k, T: 'k>(
        self,
        last: u64,
        kept: impl Iterator<Item = (u64, &'k T)>,
        cell: impl Fn(&T) -> Value,
    ) -> Option<Value> {
        let entries: Vec<Value> = kept
            .filter(|(stamp, _)| self.holds(*stamp) && *stamp <= last)
            .map(|(stamp, kept)| list(vec![epoch_cell(stamp), cell(kept)]))
            .collect();
        (!entries.is_empty()).then(|| list(entries))
    }

    /// The history cells of the values of row `row`, whose state is written at
    /// `last`, by key, from what the chains of its vector kept.
    fn value_chains(
        self,
        last: u64,
        kept: &KeptValues<'_>,
        row: usize,
    ) -> impl Iterator<Item = (u32, Value)> {
        kept.iter().filter_map(move |(key, kept)| {
            Some((*key, self.chain_cell(last, kept.of(row), value_cell)?))
        })
    }
}

/// The first of the rows `written`, in one vector: those a batch of history
/// takes at most.
fn rows_of_a_vector(written: &[(u64, u64)]) -> &[(u64, u64)] {
    let vector = |id: u64| id / VECTOR_ROWS as u64;
    let end = written.partition_point(|(id, _)| vector(*id) == vector(written[0].0));
    &written[..end]
}

/// How much one hold of the store's read lock gathers: rows, and bytes of their
/// values (by [`value_bound`]). A batch takes its first row whatever it comes to.
#[derive(Debug, Clone, Copy)]
struct Batch {
    rows: usize,
    bytes: usize,
}

impl Batch {
    /// Everything at once.
    const ALL: Self = Self {
        rows: usize::MAX,
        bytes: usize::MAX,
    };

    /// What a write gathers at a time.
    fn of_a_write() -> Self {
        #[cfg(test)]
        if let Some((rows, bytes)) = batches::set() {
            return Self { rows, bytes };
        }
        Self {
            rows: VECTOR_ROWS,
            bytes: 4 << 20,
        }
    }

    /// Takes a row with `values`; whether another one has room.
    fn take<'v>(&mut self, values: impl Iterator<Item = &'v Value>) -> bool {
        self.rows = self.rows.saturating_sub(1);
        self.bytes = values
            .map(value_bound)
            .fold(self.bytes, usize::saturating_sub);
        self.rows > 0 && self.bytes > 0
    }
}

/// A kept value as a history cell holds it: none as null (the store holds
/// no null, #412 decision Q8).
fn value_cell(kept: &Option<Value>) -> Value {
    kept.clone().unwrap_or(Value::Null)
}

/// A kept label set as a history cell holds it: its label ids.
fn labels_cell(kept: &[u32]) -> Value {
    list(kept.iter().map(|id| Value::Int64(i64::from(*id))).collect())
}

/// An id as the `Int64` an edge column holds.
fn int(id: u64, what: &str) -> Result<Value> {
    i64::try_from(id).map(Value::Int64).map_err(|_| {
        Error::Internal(format!(
            "cannot write the LPG section: {what} {id} is past the ids a file holds"
        ))
    })
}

/// Writes the adjacency chunks of one file row group and direction:
/// `lists` holds each node row of the group with edges, ascending, with its
/// sorted list.
fn write_adjacency(
    sink: &mut dyn SectionSink,
    graph_id: u32,
    namespace: ChunkNamespace,
    group_start: u64,
    lists: &[(u32, Vec<Adjacent>)],
    caps: ChunkCaps,
) -> Result<()> {
    let max_bytes = caps.max_bytes as usize;
    let cap = caps.max_rows as usize;
    let meta = |row: u32, rows: usize, piece: u32| -> Result<ChunkMeta> {
        Ok(ChunkMeta {
            kind: ChunkKind::Adjacency,
            ..ChunkMeta::column(
                graph_id,
                piece,
                group_start + u64::from(row),
                u32::try_from(rows).map_err(|_| {
                    Error::Internal("an adjacency chunk past the row cap".to_string())
                })?,
                0,
            )
            .in_namespace(namespace)
        })
    };
    let mut open: Vec<&(u32, Vec<Adjacent>)> = Vec::new();
    let mut entries = 0;
    let flush = |open: &mut Vec<&(u32, Vec<Adjacent>)>, sink: &mut dyn SectionSink| -> Result<()> {
        let (Some(first), Some(last)) = (open.first(), open.last()) else {
            return Ok(());
        };
        let rows = (last.0 - first.0) as usize + 1;
        let mut dense: Vec<&[Adjacent]> = vec![&[]; rows];
        for (row, list) in open.iter() {
            dense[(row - first.0) as usize] = list;
        }
        let bytes = adjacency_chunk::encode(&dense, 0, caps.max_rows)?;
        sink.write_chunk(meta(first.0, rows, 0)?, &bytes)?;
        open.clear();
        Ok(())
    };
    for item in lists {
        let (row, list) = item;
        // A list that fills a chunk alone goes in pieces of its own.
        let piece = cap.min((max_bytes.saturating_sub(adjacency_bound(1, 0)) / 20).max(1));
        if list.len() > piece {
            flush(&mut open, sink)?;
            entries = 0;
            for (number, part) in list.chunks(piece).enumerate() {
                let first_entry = u32::try_from(number * piece).map_err(|_| {
                    Error::Internal(
                        "a node's adjacency list past 4,294,967,295 entries".to_string(),
                    )
                })?;
                let bytes = adjacency_chunk::encode(&[part], first_entry, caps.max_rows)?;
                let number = u32::try_from(number)
                    .map_err(|_| Error::Internal("too many adjacency pieces".to_string()))?;
                sink.write_chunk(meta(*row, 1, number)?, &bytes)?;
            }
            continue;
        }
        if let Some(first) = open.first() {
            let rows = (row - first.0) as usize + 1;
            if entries + list.len() > cap || adjacency_bound(rows, entries + list.len()) > max_bytes
            {
                flush(&mut open, sink)?;
                entries = 0;
            }
        }
        entries += list.len();
        open.push(item);
    }
    flush(&mut open, sink)
}

impl Inner {
    /// A node's edges in one direction that the window writes, sorted, each
    /// checked against the edge table: no open does so (#713), and a file is
    /// not to take over what another chunk says otherwise.
    fn written_adjacency(
        &self,
        id: u64,
        outgoing: bool,
        window: Window,
    ) -> std::result::Result<Vec<Adjacent>, ReadError> {
        let Some((group, row)) = self.node(id)? else {
            return Ok(Vec::new());
        };
        let adjacency = group.adjacency(outgoing)?.of(row);
        // Most lists are short: the room a Vec takes by itself is more.
        let mut list = Vec::with_capacity(adjacency.size_hint().1.unwrap_or(0));
        for adjacent in adjacency {
            let Some((group, row)) = self.edge(adjacent.edge)? else {
                continue;
            };
            if window.last(group.version(row)?).is_none() {
                continue;
            }
            let ends = group.ends(row)?;
            let listed = if outgoing {
                (id, adjacent.other, adjacent.edge_type)
            } else {
                (adjacent.other, id, adjacent.edge_type)
            };
            if ends != listed {
                return Err(ReadError::Failed(Error::corruption(format!(
                    "node {id}'s adjacency names edge {} as {listed:?}, where the edge table has \
                     {ends:?}",
                    adjacent.edge
                ))));
            }
            list.push(adjacent);
        }
        list.sort_unstable();
        Ok(list)
    }

    /// The adjacency lists of the rows `written` of one file row group from
    /// `group_start`, in one direction: each row with edges, ascending.
    fn written_lists(
        &self,
        written: &[(u64, u64)],
        group_start: u64,
        outgoing: bool,
        window: Window,
    ) -> std::result::Result<Vec<(u32, Vec<Adjacent>)>, ReadError> {
        let mut lists = Vec::new();
        for (id, _) in written {
            let list = self.written_adjacency(*id, outgoing, window)?;
            if !list.is_empty() {
                lists.push((
                    u32::try_from(id - group_start).expect("a row below the row cap"),
                    list,
                ));
            }
        }
        Ok(lists)
    }

    /// The history cells of the first of the node rows `written`, a `batch`:
    /// each row's versions, label and value chains in the window, for the rows
    /// with any; and how many rows the batch is of.
    fn node_history(
        &self,
        written: &[(u64, u64)],
        window: Window,
        mut batch: Batch,
    ) -> std::result::Result<(usize, RowCells<[Option<Value>; 2]>), Missing> {
        let (mut rows, mut history) = (0, RowCells::default());
        let (group, row) = self.node(written[0].0)?.expect("a row it listed");
        let kept_labels = group.label_updates.by_row(row, |stamp| window.holds(stamp));
        let kept_values = group.columns.kept_by_row(row, |stamp| window.holds(stamp));
        for &(id, last) in rows_of_a_vector(written) {
            let (group, row) = self.node(id)?.expect("a row it listed");
            let versions = window.versions_cell(group.version(row)?);
            let labels = window.chain_cell(last, kept_labels.of(row), |kept| labels_cell(kept));
            let values = window.value_chains(last, &kept_values, row);
            rows += 1;
            if !history.add_history(id, [versions, labels], values, &mut batch)? {
                break;
            }
        }
        Ok((rows, history))
    }

    /// The history cells of the first of the edge rows `written`, a `batch`:
    /// each row's versions and value chains in the window, for the rows with
    /// any; and how many rows the batch is of.
    fn edge_history(
        &self,
        written: &[(u64, u64)],
        window: Window,
        mut batch: Batch,
    ) -> std::result::Result<(usize, RowCells<[Option<Value>; 1]>), Missing> {
        let (mut rows, mut history) = (0, RowCells::default());
        let (group, row) = self.edge(written[0].0)?.expect("a row it listed");
        let kept_values = group.columns.kept_by_row(row, |stamp| window.holds(stamp));
        for &(id, last) in rows_of_a_vector(written) {
            let (group, row) = self.edge(id)?.expect("a row it listed");
            let versions = window.versions_cell(group.version(row)?);
            let values = window.value_chains(last, &kept_values, row);
            rows += 1;
            if !history.add_history(id, [versions], values, &mut batch)? {
                break;
            }
        }
        Ok((rows, history))
    }

    /// Refuses a value a file cannot hold: one that nests lists, maps and
    /// paths deeper than [`MAX_PROPERTY_VALUE_DEPTH`], which no write takes
    /// but a 0.5.x database can hold (the migration then fails, naming it).
    fn refuse_too_deep<'v>(
        &self,
        graph: &str,
        entity: &str,
        id: u64,
        values: impl IntoIterator<Item = (u32, &'v Value)>,
    ) -> Result<()> {
        let Some(key) = values
            .into_iter()
            .find(|(_, value)| nests_too_deep(value))
            .map(|(key, _)| key)
        else {
            return Ok(());
        };
        let graph = if graph.is_empty() {
            "the default graph".to_string()
        } else {
            format!("graph {graph}")
        };
        let key = self.keys.get_name(key).map_or("?", |name| name.as_str());
        Err(Error::Serialization(format!(
            "{graph}, {entity} {id}, property {key:?}: the value nests lists, maps and paths \
             more than {MAX_PROPERTY_VALUE_DEPTH} levels deep, deeper than a database file can \
             hold"
        )))
    }

    /// Gathers the first rows of the node table of `written` (each with the
    /// epoch its state is written at), a `batch`, in `rows` in place of what
    /// those held: their labels and values.
    fn gather_node_rows(
        &self,
        graph: &GraphPlan<'_>,
        written: &[(u64, u64)],
        mut batch: Batch,
        rows: &mut RowCells<()>,
    ) -> std::result::Result<(), ReadError> {
        rows.clear();
        for &(id, last) in written {
            let (group, row) = self.node(id)?.expect("a row it listed");
            let read = Read::At(last);
            let labels = group.labels_at(row, read)?;
            rows.labels.extend(&labels);
            rows.row_labels.extend(labels);
            let values = rows.add_values(group.columns.row_at(row, read))?;
            self.refuse_too_deep(
                graph.name,
                "node",
                id,
                values.iter().map(|(key, value)| (*key, value)),
            )?;
            let room = batch.take(values.iter().map(|(_, value)| value));
            rows.add_row(id, ());
            if !room {
                break;
            }
        }
        Ok(())
    }

    /// Gathers the first rows of the edge table of `written`, a `batch`, in
    /// `rows` in place of what those held: their ends, type and values.
    fn gather_edge_rows(
        &self,
        graph: &GraphPlan<'_>,
        written: &[(u64, u64)],
        mut batch: Batch,
        rows: &mut RowCells<(u64, u64, u32)>,
    ) -> std::result::Result<(), ReadError> {
        rows.clear();
        for &(id, last) in written {
            let (group, row) = self.edge(id)?.expect("a row it listed");
            let values = rows.add_values(group.columns.row_at(row, Read::At(last)))?;
            self.refuse_too_deep(
                graph.name,
                "edge",
                id,
                values.iter().map(|(key, value)| (*key, value)),
            )?;
            let room = batch.take(values.iter().map(|(_, value)| value));
            rows.add_row(id, group.ends(row)?);
            if !room {
                break;
            }
        }
        Ok(())
    }

    /// Gathers the first rows of `written`, a `batch`, in `rows` in place of
    /// what those held.
    fn gather_rows(
        &self,
        graph: &GraphPlan<'_>,
        written: &[(u64, u64)],
        batch: Batch,
        rows: &mut TableRows,
    ) -> std::result::Result<(), ReadError> {
        match rows {
            TableRows::Nodes(rows) => self.gather_node_rows(graph, written, batch, rows),
            TableRows::Edges(rows) => self.gather_edge_rows(graph, written, batch, rows),
        }
    }

    /// Gathers what one file row group of a table (`node_table`, or the edge
    /// table) is written from, reusing what it can of the image the
    /// checkpoint follows (see the `checkpoint` module), with the rows the
    /// new image holds of it. The rows of a group written whole are gathered
    /// as they are written (see [`FileGroup::write_rows`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "the row group, its marks and what the followed image holds of it"
    )]
    fn gather_file_group(
        &self,
        graph: &GraphPlan<'_>,
        node_table: bool,
        reusable: Option<Reusable<'_>>,
        marks: Option<&Marks>,
        written: &[(u64, u64)],
        file_group: u64,
        window: Window,
        caps: ChunkCaps,
        adjacency: WrittenAdjacency,
    ) -> std::result::Result<(Gathered, u32), ReadError> {
        let max_rows = u64::from(caps.max_rows);
        let group_start = file_group * max_rows;
        let rows = u32::try_from(written.len()).expect("rows of one group");
        if let Some((reusable, indices, count)) =
            reusable.and_then(|reusable| reusable.group(node_table, file_group))
        {
            let chunks = &reusable.previous.chunks;
            let anew = reusable.history_anew;
            let marked = marks.is_some_and(|marks| {
                let (first, last) = (locate(group_start), locate(group_start + max_rows - 1));
                first.0 == last.0 && marks.rows.touches(first.1..last.1 + 1)
            });
            let same_count = count == written.len() || marked;
            match decide(marks, anew, window, chunks, indices, same_count) {
                Decision::Reuse => {
                    let count = u32::try_from(count).expect("rows of one group");
                    return Ok((Gathered::Reuse(indices.to_vec()), count));
                }
                Decision::Cuts(marks) => {
                    if let Some(held) = Held::of(node_table, reusable.previous, indices, marks) {
                        let mut parts =
                            self.gather_cuts(graph, &held, marks, written, file_group, caps)?;
                        self.gather_adjacency(
                            &held,
                            marks,
                            written,
                            group_start,
                            window,
                            adjacency,
                            &mut parts,
                        )?;
                        return Ok((Gathered::Parts(parts), rows));
                    }
                }
                Decision::Write => {}
            }
        }
        Ok((Gathered::Whole, rows))
    }

    /// What a changed file row group is written from, a cut of the followed
    /// image at a time (see the `checkpoint` module): of a cut in whose
    /// territory no row came or went the chunks of the marked columns over the
    /// same rows, and its others reused; every run of other cuts anew, from
    /// the rows of their territories.
    fn gather_cuts(
        &self,
        graph: &GraphPlan<'_>,
        held: &Held<'_>,
        marks: &Marks,
        written: &[(u64, u64)],
        file_group: u64,
        caps: ChunkCaps,
    ) -> std::result::Result<Vec<Part>, ReadError> {
        let group_start = file_group * u64::from(caps.max_rows);
        let group_end = group_start + u64::from(caps.max_rows);
        let count = held.cuts.len();
        // The rows of each cut's territory, and its chunks unless it is cut anew.
        let mut territories: Vec<&[(u64, u64)]> = Vec::with_capacity(count);
        let mut kept: Vec<Option<Vec<Part>>> = Vec::with_capacity(count);
        let mut rest = written;
        for (at, &(start, length)) in held.cuts.iter().enumerate() {
            let from = if at == 0 { group_start } else { start };
            let to = held.cuts.get(at + 1).map_or(group_end, |next| next.0);
            let (rows, after) = rest.split_at(rest.partition_point(|(id, _)| *id < to));
            rest = after;
            let end = start + u64::from(length);
            // Marked rows aside, a row outside the cut has no chunk to stay in.
            let inside = rows.first().is_some_and(|first| first.0 >= start)
                && rows.last().is_some_and(|last| last.0 < end);
            let first = locate(from).1;
            let last = locate(to - 1).1;
            let own = if inside && !marks.rows.touches(first..last + 1) {
                self.gather_kept(graph, held, marks, rows, (start, length), caps)?
            } else {
                None
            };
            #[cfg(debug_assertions)]
            let own = own.map(|mut parts| {
                if !marks.rows.is_empty()
                    && let Some(Part::Reuse(index)) = parts.first()
                {
                    let offsets = rows.iter().map(|(id, _)| offset_in(*id, start));
                    parts.insert(0, Part::Holds(*index, offsets.collect()));
                }
                parts
            });
            kept.push(own);
            territories.push(rows);
        }
        if kept.iter().all(Option::is_none) {
            // No neighbour to see whether the rows fit in one with.
            return Ok(vec![Part::Whole]);
        }
        // The rows of the cuts written anew, and of the kept ones beside them
        // that were read to see whether they fit in one with them.
        let mut gathered: Vec<Option<TableRows>> = (0..count).map(|_| None).collect();
        let gather = |gathered: &mut Vec<Option<TableRows>>, at: usize| {
            if gathered[at].is_none() {
                let mut rows = TableRows::new(held.node_table);
                self.gather_rows(graph, territories[at], Batch::ALL, &mut rows)?;
                gathered[at] = Some(rows);
            }
            Ok::<_, ReadError>(())
        };
        let mut at = 0;
        while at < count {
            if kept[at].is_some() {
                at += 1;
                continue;
            }
            // The run of cuts written anew around `at`, one longer each time.
            loop {
                let from = kept[..at]
                    .iter()
                    .rposition(Option::is_some)
                    .map_or(0, |before| before + 1);
                let to = kept[at..]
                    .iter()
                    .position(Option::is_some)
                    .map_or(count, |after| at + after);
                for cut in from..to {
                    gather(&mut gathered, cut)?;
                }
                let before = from.checked_sub(1);
                let after = (to < count).then_some(to);
                let mut takes = None;
                let edges =
                    if let Some(edges) = edge_cuts(gathered[from..to].iter().flatten(), caps) {
                        Some(edges)
                    } else if let (Some(before), Some(after)) = (before, after)
                        && !held.pass_together(before, after, caps)
                    {
                        // No row is left between two kept cuts: they are neighbours.
                        gather(&mut gathered, before)?;
                        takes = Some(before);
                        edge_cuts(gathered[before].iter(), caps)
                    } else {
                        None
                    };
                let Some((mut first, mut last)) = edges else {
                    at = to;
                    break;
                };
                // As many neighbours of one side as fit, before the run is
                // measured again: a measure for each took cuts times rows.
                let mut joined = false;
                for (mut next, size, step) in [
                    (before.filter(|_| takes.is_none()), &mut first, -1),
                    (after, &mut last, 1),
                ] {
                    while let Some(cut) = next.filter(|cut| !held.passes_with(*cut, size, caps)) {
                        gather(&mut gathered, cut)?;
                        let own = edge_cuts(gathered[cut].iter(), caps);
                        if !own.is_some_and(|(own, _)| size.join(&own, caps)) {
                            break;
                        }
                        kept[cut] = None;
                        joined = true;
                        next = cut
                            .checked_add_signed(step)
                            .filter(|cut| kept.get(*cut).is_some_and(Option::is_some));
                    }
                    if joined {
                        break;
                    }
                }
                if !joined {
                    at = to;
                    break;
                }
                if let Some(before) = takes {
                    kept[before] = None;
                }
            }
        }
        let mut parts: Vec<Part> = Vec::new();
        let mut run: Option<TableRows> = None;
        for (kept, rows) in kept.into_iter().zip(gathered) {
            let Some(kept) = kept else {
                match (&mut run, rows) {
                    (Some(run), Some(rows)) => run.append(rows),
                    (run, rows) => *run = rows,
                }
                continue;
            };
            parts.extend(run.take().map(Part::Rows));
            parts.extend(kept);
        }
        parts.extend(run.map(Part::Rows));
        Ok(parts)
    }

    /// The chunks of the cut of `length` rows from `start`, whose rows `rows`
    /// did not change: a marked column's anew when the marks name a vector of
    /// its rows, the others reused. `None` when a column's new values pass the
    /// byte cap: the cut is then cut anew.
    fn gather_kept(
        &self,
        graph: &GraphPlan<'_>,
        held: &Held<'_>,
        marks: &Marks,
        rows: &[(u64, u64)],
        (start, length): (u64, u32),
        caps: ChunkCaps,
    ) -> std::result::Result<Option<Vec<Part>>, ReadError> {
        let mut parts: Vec<Part> = held
            .structure()
            .iter()
            .map(|column| Part::Reuse(held.chunks[&(held.namespaces.0.to_byte(), *column, start)]))
            .collect();
        let in_group = rows_in_group(start, length);
        for (namespace, columns, changed) in [
            (ChunkNamespace::NodeLabels, &held.labels, &marks.labels),
            (held.namespaces.1, &held.keys, &marks.keys),
        ] {
            for &column_id in columns {
                if !changed.touches(column_id, in_group.clone()) {
                    parts.extend(
                        held.chunks
                            .get(&(namespace.to_byte(), column_id, start))
                            .map(|index| Part::Reuse(*index)),
                    );
                    continue;
                }
                let mut values: Vec<(u32, Value)> = Vec::new();
                for &(id, last) in rows {
                    let value = if namespace == ChunkNamespace::NodeLabels {
                        let (group, row) = self.node(id)?.expect("a row it listed");
                        group
                            .has_label_at(row, column_id, Read::At(last))
                            .ok_or_else(|| group.label_missing(column_id))?
                            .then_some(Value::Bool(true))
                    } else if held.node_table {
                        let (group, row) = self.node(id)?.expect("a row it listed");
                        group.columns.get_at(column_id, row, Read::At(last))?
                    } else {
                        let (group, row) = self.edge(id)?.expect("a row it listed");
                        group.columns.get_at(column_id, row, Read::At(last))?
                    };
                    if let Some(value) = value.filter(|value| !value.is_null()) {
                        let entity = if held.node_table { "node" } else { "edge" };
                        self.refuse_too_deep(graph.name, entity, id, [(column_id, &value)])?;
                        values.push((offset_in(id, start), value));
                    }
                }
                let cut = Cut {
                    graph_id: graph.id,
                    namespace,
                    column_id,
                    start,
                    count: length,
                    values,
                };
                if !cut.fits(caps) {
                    return Ok(None);
                }
                parts.push(Part::Cut(cut));
            }
        }
        Ok(Some(parts))
    }

    /// Adds the adjacency of a changed file row group to `parts`: a direction
    /// that changed anew, the other reused.
    #[expect(
        clippy::too_many_arguments,
        reason = "the row group, its marks and what the followed image holds of it"
    )]
    fn gather_adjacency(
        &self,
        held: &Held<'_>,
        marks: &Marks,
        written: &[(u64, u64)],
        group_start: u64,
        window: Window,
        adjacency: WrittenAdjacency,
        parts: &mut Vec<Part>,
    ) -> std::result::Result<(), ReadError> {
        for (namespace, outgoing, reused) in [
            (ChunkNamespace::OutgoingAdjacency, true, &held.adjacency.0),
            (ChunkNamespace::IncomingAdjacency, false, &held.adjacency.1),
        ] {
            if !held.node_table || !adjacency.holds(outgoing) {
                continue;
            }
            if marks.adjacency_changed(outgoing) {
                parts.push(Part::Adjacency(
                    namespace,
                    self.written_lists(written, group_start, outgoing, window)?,
                ));
            } else {
                parts.extend(reused.iter().map(|index| Part::Reuse(*index)));
            }
        }
        Ok(())
    }
}

/// What the followed image holds of one file row group whose chunks this
/// writer wrote.
struct Held<'p> {
    node_table: bool,
    /// The namespaces of the table's structure and values.
    namespaces: (ChunkNamespace, ChunkNamespace),
    /// The first row and the rows of each cut, ascending.
    cuts: Vec<(u64, u32)>,
    /// The index of each chunk of a cut by namespace, column and first row.
    chunks: FxHashMap<(u8, u32, u64), usize>,
    /// The labels and keys with a chunk, or marked.
    labels: BTreeSet<u32>,
    keys: BTreeSet<u32>,
    /// The outgoing and the incoming adjacency's chunks.
    adjacency: (Vec<usize>, Vec<usize>),
    previous: &'p Previous,
}

impl<'p> Held<'p> {
    /// The chunks `indices` of `previous`, a file row group of the node table
    /// (`node_table`) or the edge table with `marks`; `None` when they are not
    /// what this writer writes, so the group is written whole.
    fn of(
        node_table: bool,
        previous: &'p Previous,
        indices: &[usize],
        marks: &Marks,
    ) -> Option<Self> {
        let mut held = Self {
            node_table,
            namespaces: if node_table {
                (
                    ChunkNamespace::NodeStructure,
                    ChunkNamespace::NodeProperties,
                )
            } else {
                (
                    ChunkNamespace::EdgeStructure,
                    ChunkNamespace::EdgeProperties,
                )
            },
            cuts: Vec::new(),
            chunks: FxHashMap::default(),
            labels: marks.labels.ids().collect(),
            keys: marks.keys.ids().collect(),
            adjacency: (Vec::new(), Vec::new()),
            previous,
        };
        for &index in indices {
            let chunk = &previous.chunks[index];
            match (chunk.kind, chunk.namespace) {
                (ChunkKind::Column, namespace) if namespace == held.namespaces.0 => {
                    if chunk.column_id == held.structure()[0] {
                        held.cuts.push((chunk.row_start, chunk.row_count));
                    } else if !held.structure().contains(&chunk.column_id) {
                        return None;
                    }
                }
                (ChunkKind::Column, namespace) if namespace == held.namespaces.1 => {
                    held.keys.insert(chunk.column_id);
                }
                (ChunkKind::Column, ChunkNamespace::NodeLabels) => {
                    held.labels.insert(chunk.column_id);
                }
                (ChunkKind::Adjacency, ChunkNamespace::OutgoingAdjacency) => {
                    held.adjacency.0.push(index);
                    continue;
                }
                (ChunkKind::Adjacency, ChunkNamespace::IncomingAdjacency) => {
                    held.adjacency.1.push(index);
                    continue;
                }
                _ => return None,
            }
            held.chunks.insert(
                (chunk.namespace.to_byte(), chunk.column_id, chunk.row_start),
                index,
            );
        }
        let structure = held.namespaces.0.to_byte();
        let whole = held.cuts.iter().all(|(start, _)| {
            held.structure()
                .iter()
                .all(|column| held.chunks.contains_key(&(structure, *column, *start)))
        });
        (whole && !held.cuts.is_empty()).then_some(held)
    }

    /// The columns every row has, the one that names the rows first.
    fn structure(&self) -> &'static [u32] {
        if self.node_table {
            &[COLUMN_EXISTS]
        } else {
            &[COLUMN_SOURCE, COLUMN_TARGET, COLUMN_EDGE_TYPE]
        }
    }

    /// The bytes the chunk of `column` (its namespace and id) of cut `cut` is
    /// stored in, at least: never more than its bound, so what it comes to
    /// without a read of it.
    fn stored(&self, cut: usize, column: (u8, u32)) -> usize {
        self.chunks
            .get(&(column.0, column.1, self.cuts[cut].0))
            .map_or(0, |index| self.previous.lengths[*index])
    }

    /// Whether cut `cut` surely passes the byte cap in one with `size`.
    fn passes_with(&self, cut: usize, size: &CutSize, caps: ChunkCaps) -> bool {
        size.columns.iter().any(|(column, (_, bound))| {
            self.stored(cut, *column).saturating_add(*bound) > caps.max_bytes as usize
        })
    }

    /// Whether the cuts `a` and `b` surely pass the byte cap in one.
    fn pass_together(&self, a: usize, b: usize, caps: ChunkCaps) -> bool {
        let start = self.cuts[a].0;
        // In one, the overhead of both chunks counts once.
        let twice = chunk_overhead(self.cuts[b].1, 0, false);
        self.chunks
            .iter()
            .filter(|((_, _, first), _)| *first == start)
            .any(|((namespace, id, _), index)| {
                let other = self.stored(b, (*namespace, *id));
                let own = self.previous.lengths[*index];
                own.saturating_add(other).saturating_sub(twice) > caps.max_bytes as usize
            })
    }
}

/// What one cut comes to by its columns, bounded as [`RowsChunker`] bounds
/// the chunks it cuts.
#[derive(Default, Clone)]
struct CutSize {
    /// Its first and its last row.
    rows: Option<(u64, u64)>,
    /// The values of each column (its namespace and id) and their bound.
    columns: FxHashMap<(u8, u32), (usize, usize)>,
}

impl CutSize {
    /// Adds the rows `first` to `last` with `columns`, unless a chunk would
    /// then pass the byte cap; whether it did. A cut takes its first rows
    /// whatever they come to.
    fn add(
        &mut self,
        (first, last): (u64, u64),
        columns: &[((u8, u32), (usize, usize))],
        caps: ChunkCaps,
    ) -> bool {
        let rows = self
            .rows
            .map_or((first, last), |(from, to)| (from.min(first), to.max(last)));
        let span = offset_in(rows.1, rows.0) + 1;
        let fits = |(values, bound): (usize, usize)| {
            chunk_overhead(span, values, false).saturating_add(bound) <= caps.max_bytes as usize
        };
        let with = |column: &(u8, u32), (values, bound): (usize, usize)| {
            let own = self.columns.get(column).copied().unwrap_or_default();
            (own.0 + values, own.1.saturating_add(bound))
        };
        if self.rows.is_some()
            && !(self.columns.values().all(|own| fits(*own))
                && columns
                    .iter()
                    .all(|(column, added)| fits(with(column, *added))))
        {
            return false;
        }
        for (column, added) in columns {
            let own = self.columns.entry(*column).or_default();
            own.0 += added.0;
            own.1 = own.1.saturating_add(added.1);
        }
        self.rows = Some(rows);
        true
    }

    /// Adds `other`'s rows if both fit in one cut; whether they did.
    fn join(&mut self, other: &Self, caps: ChunkCaps) -> bool {
        let columns: Vec<_> = other
            .columns
            .iter()
            .map(|(column, size)| (*column, *size))
            .collect();
        other
            .rows
            .is_some_and(|rows| self.add(rows, &columns, caps))
    }
}

#[cfg(test)]
thread_local! {
    /// The rows [`edge_cuts`] measured, for a test.
    pub(super) static MEASURED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The first and the last cut [`RowsChunker`] makes of the rows of `runs`,
/// ascending; `None` of no row.
fn edge_cuts<'r>(
    runs: impl Iterator<Item = &'r TableRows>,
    caps: ChunkCaps,
) -> Option<(CutSize, CutSize)> {
    let mut first = None;
    let mut open = CutSize::default();
    let mut columns = Vec::new();
    for rows in runs {
        #[cfg(test)]
        MEASURED.set(MEASURED.get() + rows.len());
        for at in 0..rows.len() {
            columns.clear();
            let id = rows.bounds(at, &mut columns);
            if !open.add((id, id), &columns, caps) {
                let done = std::mem::take(&mut open);
                first.get_or_insert(done);
                open.add((id, id), &columns, caps);
            }
        }
    }
    open.rows?;
    Some((first.unwrap_or_else(|| open.clone()), open))
}

/// The rows of the store's row group that the chunk of `count` rows from
/// row `start` holds (a chunk lies in one of them, see `decide`).
fn rows_in_group(start: u64, count: u32) -> std::ops::Range<usize> {
    let (_, first) = locate(start);
    first..first + count as usize
}

/// The offset of row `id` in a chunk from row `start`.
fn offset_in(id: u64, start: u64) -> u32 {
    u32::try_from(id - start).expect("a row of the chunk")
}

/// How a checkpoint writes a file row group the followed image holds.
enum Decision<'m> {
    /// Every chunk as the image holds it.
    Reuse,
    /// A cut of the image at a time: anew around the rows these marks name, the
    /// marked columns alone elsewhere.
    Cuts(&'m Marks),
    /// Every chunk anew.
    Write,
}

/// How to write a file row group with `marks` that the followed image
/// holds as the chunks `indices`: as it is when nothing changed (also when the
/// history's start moved: a group holding an edge that left it is marked, see
/// `Inner::mark_left_history`; without history only when the image holds no
/// history chunks of it, which a database that keeps none would load); a cut
/// at a time when it changed and nothing is history; else anew. So it is when
/// its row count is not the image's and no mark says why (not `same_count`),
/// with no marks (a file row group across two of the store's row groups, with
/// caps whose row count does not divide theirs), and with `history_anew` for a
/// group the image holds history chunks of: they can hold what the history has
/// left since.
fn decide<'m>(
    marks: Option<&'m Marks>,
    history_anew: bool,
    window: Window,
    chunks: &[ChunkMeta],
    indices: &[usize],
    same_count: bool,
) -> Decision<'m> {
    let Some(marks) = marks else {
        return Decision::Write;
    };
    let history_held = indices
        .iter()
        .any(|index| chunks[*index].kind == ChunkKind::History);
    if history_held && history_anew {
        return Decision::Write;
    }
    if window.has_history() {
        return if marks.lpg_unchanged() {
            Decision::Reuse
        } else {
            Decision::Write
        };
    }
    if history_held || !same_count {
        return Decision::Write;
    }
    if marks.lpg_unchanged() {
        Decision::Reuse
    } else {
        Decision::Cuts(marks)
    }
}

// ── Gathered, then written ──────────────────────────────────────────

/// Rows of one table, gathered together: the labels of all rows in one list and
/// their values in another, so no row holds memory of its own and the next
/// batch takes the room of the last.
#[derive(Default)]
struct RowCells<F> {
    /// The labels and the property keys the rows have.
    labels: BTreeSet<u32>,
    keys: BTreeSet<u32>,
    /// Row after row, each row's values by ascending key.
    row_labels: Vec<u32>,
    values: Vec<(u32, Value)>,
    /// Each row's id, what it has of the columns before the labels' and keys',
    /// and where its labels and its values end in the lists.
    rows: Vec<(u64, F, usize, usize)>,
}

impl<F> RowCells<F> {
    /// Takes the rows out and keeps their room.
    fn clear(&mut self) {
        self.labels.clear();
        self.keys.clear();
        self.row_labels.clear();
        self.values.clear();
        self.rows.clear();
    }

    /// Where the labels and the values of the rows before `at` end.
    fn ends_before(&self, at: usize) -> (usize, usize) {
        at.checked_sub(1)
            .map_or((0, 0), |at| (self.rows[at].2, self.rows[at].3))
    }

    /// Adds the values of the next row but the nulls, and returns them.
    fn add_values(
        &mut self,
        values: impl Iterator<Item = std::result::Result<(u32, Value), Missing>>,
    ) -> std::result::Result<&[(u32, Value)], Missing> {
        let (_, start) = self.ends_before(self.rows.len());
        for value in values {
            let (key, value) = value?;
            if !value.is_null() {
                self.values.push((key, value));
            }
        }
        let own = &mut self.values[start..];
        own.sort_unstable_by_key(|(key, _)| *key);
        self.keys.extend(own.iter().map(|(key, _)| *key));
        Ok(own)
    }

    /// Ends row `id`: the labels and values added since the row before are its.
    fn add_row(&mut self, id: u64, fixed: F) {
        self.rows
            .push((id, fixed, self.row_labels.len(), self.values.len()));
    }

    /// Adds `rows`, which come after its own.
    fn append(&mut self, rows: Self) {
        let (labels, values) = (self.row_labels.len(), self.values.len());
        self.labels.extend(rows.labels);
        self.keys.extend(rows.keys);
        self.row_labels.extend(rows.row_labels);
        self.values.extend(rows.values);
        self.rows.extend(
            rows.rows
                .into_iter()
                .map(|(id, fixed, own, last)| (id, fixed, labels + own, values + last)),
        );
    }
}

impl<const FIXED: usize> RowCells<[Option<Value>; FIXED]> {
    /// Adds the history of a row of `batch`, if it has any: the cells of the
    /// columns before the keys' (its versions, a node's labels) and its value
    /// chains by key. Returns whether the batch has room for another row.
    fn add_history(
        &mut self,
        id: u64,
        fixed: [Option<Value>; FIXED],
        values: impl Iterator<Item = (u32, Value)>,
        batch: &mut Batch,
    ) -> std::result::Result<bool, Missing> {
        let values = self.add_values(values.map(Ok))?;
        let own = values.iter().map(|(_, value)| value);
        let room = batch.take(fixed.iter().flatten().chain(own));
        if fixed.iter().any(Option::is_some) || !values.is_empty() {
            self.add_row(id, fixed);
        }
        Ok(room)
    }
}

/// Rows of one table to write, an edge's with its ends and type: a batch of a
/// file row group, or a run of its cuts.
enum TableRows {
    Nodes(RowCells<()>),
    Edges(RowCells<(u64, u64, u32)>),
}

impl TableRows {
    fn new(node_table: bool) -> Self {
        if node_table {
            Self::Nodes(RowCells::default())
        } else {
            Self::Edges(RowCells::default())
        }
    }

    /// Adds `rows`, which come after its own, of the same table.
    fn append(&mut self, rows: Self) {
        match (self, rows) {
            (Self::Nodes(own), Self::Nodes(rows)) => own.append(rows),
            (Self::Edges(own), Self::Edges(rows)) => own.append(rows),
            _ => unreachable!("rows of two tables"),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Nodes(rows) => rows.rows.len(),
            Self::Edges(rows) => rows.rows.len(),
        }
    }

    /// Adds each column (its namespace and id) row `at` has a value of to
    /// `columns`, with the one value's bound; returns the row's id.
    fn bounds(&self, at: usize, columns: &mut Vec<((u8, u32), (usize, usize))>) -> u64 {
        let mut add = |namespace: ChunkNamespace, id: u32, value: &Value| {
            columns.push(((namespace.to_byte(), id), (1, value_bound(value))));
        };
        match self {
            Self::Nodes(rows) => {
                let (labels, values) = rows.ends_before(at);
                let (id, (), labels_end, values_end) = &rows.rows[at];
                add(
                    ChunkNamespace::NodeStructure,
                    COLUMN_EXISTS,
                    &Value::Bool(true),
                );
                for label in &rows.row_labels[labels..*labels_end] {
                    add(ChunkNamespace::NodeLabels, *label, &Value::Bool(true));
                }
                for (key, value) in &rows.values[values..*values_end] {
                    add(ChunkNamespace::NodeProperties, *key, value);
                }
                *id
            }
            Self::Edges(rows) => {
                let (_, values) = rows.ends_before(at);
                let (id, _, _, values_end) = &rows.rows[at];
                for column in [COLUMN_SOURCE, COLUMN_TARGET, COLUMN_EDGE_TYPE] {
                    add(ChunkNamespace::EdgeStructure, column, &Value::Int64(0));
                }
                for (key, value) in &rows.values[values..*values_end] {
                    add(ChunkNamespace::EdgeProperties, *key, value);
                }
                *id
            }
        }
    }
}

/// The values of one column over one chunk of the followed image's
/// boundaries, to encode.
struct Cut {
    graph_id: u32,
    namespace: ChunkNamespace,
    column_id: u32,
    start: u64,
    count: u32,
    values: Vec<(u32, Value)>,
}

impl Cut {
    /// Whether the values stay within the byte cap, or the chunk holds one
    /// row (a writer cutting the group afresh would split a larger one).
    fn fits(&self, caps: ChunkCaps) -> bool {
        let bound = self
            .values
            .iter()
            .map(|(_, value)| value_bound(value))
            .fold(
                chunk_overhead(self.count, self.values.len(), false),
                usize::saturating_add,
            );
        self.count == 1 || bound <= caps.max_bytes as usize
    }

    /// Encodes and writes the chunk, unless it holds no value.
    fn write(self, sink: &mut GraphSink<'_>) -> Result<()> {
        if self.values.is_empty() {
            return Ok(());
        }
        let (codec, bytes) = encode_column_chunk(self.count, &self.values, None)?;
        sink.write_rows(
            ChunkMeta::column(
                self.graph_id,
                self.column_id,
                self.start,
                self.count,
                codec.to_byte(),
            )
            .in_namespace(self.namespace),
            &self.values,
            &bytes,
        )
    }
}

/// Where a graph's chunks are written: the section's sink, with the zones of
/// the property chunks it got and the list lengths of the adjacency ones.
struct GraphSink<'s> {
    sink: &'s mut dyn SectionSink,
    /// The graph in the followed image, when its chunks may be reused.
    reusable: Option<Reusable<'s>>,
    zones: Zones,
    lists: Lists,
    /// What the last row group was written in, for the next.
    room: ChunkRoom,
}

impl RowsSink for GraphSink<'_> {
    fn write_rows(&mut self, meta: ChunkMeta, values: &[(u32, Value)], bytes: &[u8]) -> Result<()> {
        self.sink.write_chunk(meta, bytes)?;
        if Zones::has_entry(&meta) {
            self.zones.insert(&meta, Zone::of(&meta, values, bytes)?)?;
        }
        Ok(())
    }
}

impl GraphSink<'_> {
    /// Reuses chunk `index` of the followed image, and what the streams hold of
    /// it, which needs no read of the chunk.
    fn reuse(&mut self, index: usize) -> Result<()> {
        self.sink.reuse_chunk(index)?;
        let Some(Reusable {
            previous,
            zones,
            lists,
            ..
        }) = self.reusable
        else {
            return Ok(());
        };
        let chunk = &previous.chunks[index];
        self.lists.reuse(lists, chunk, previous.meta.caps)?;
        if Zones::has_entry(chunk) {
            // Its stream was read, so it names every such chunk.
            let zone = zones.get(chunk).cloned().ok_or_else(|| {
                Error::Internal(format!(
                    "no zone of the reused chunk {:?}",
                    chunk.identity()
                ))
            })?;
            self.zones.insert(chunk, zone)?;
        }
        Ok(())
    }

    /// Asserts that chunk `index` of the followed image, whose values name a
    /// cut's rows, holds the rows `rows`, offsets from its first: no write that
    /// created or deleted one of them left it unmarked.
    #[cfg(debug_assertions)]
    fn assert_holds(&self, index: usize, rows: &[u32]) -> Result<()> {
        let Some((_, previous)) = self.sink.previous() else {
            return Ok(());
        };
        let meta = previous.chunks()[index];
        let held = decode_column_chunk_bytes(&previous.fetch(index)?, meta.codec, meta.row_count)?;
        assert!(
            held.values.iter().map(|(row, _)| row).eq(rows),
            "the cut {:?} is reused with rows that came or went",
            meta.identity()
        );
        Ok(())
    }

    /// Writes the lists of one file row group and direction (see
    /// [`write_adjacency`]), and enters their lengths.
    fn write_adjacency(
        &mut self,
        graph_id: u32,
        namespace: ChunkNamespace,
        group_start: u64,
        lists: &[(u32, Vec<Adjacent>)],
        caps: ChunkCaps,
    ) -> Result<()> {
        write_adjacency(self.sink, graph_id, namespace, group_start, lists, caps)?;
        self.lists
            .insert(group_start / u64::from(caps.max_rows), namespace, lists);
        Ok(())
    }
}

/// One step of a changed file row group.
enum Part {
    /// A chunk of the followed image, reused.
    Reuse(usize),
    /// A column's chunk over one of the image's boundaries.
    Cut(Cut),
    /// The rows of a run of cuts, cut anew.
    Rows(TableRows),
    /// Every row, cut anew: no cut is kept.
    Whole,
    /// The adjacency lists of one direction, written anew.
    Adjacency(ChunkNamespace, Vec<(u32, Vec<Adjacent>)>),
    /// The rows (offsets) the store has of the cut whose first chunk is
    /// reused next: checked against it.
    #[cfg(debug_assertions)]
    Holds(usize, Vec<u32>),
}

/// What one file row group is written from, gathered under the store's
/// read lock: the cells it reads, cloned, so the chunks are encoded and
/// handed to the file with the lock released.
enum Gathered {
    /// The chunks of the followed image, as they are.
    Reuse(Vec<usize>),
    /// Every chunk anew, from what [`FileGroup`] gathers.
    Whole,
    /// Cut by cut, column by column.
    Parts(Vec<Part>),
}

/// One file row group of a table (`node_table`, or the edge table) and the rows
/// `written` of it, each with the epoch its state is written at.
#[derive(Clone, Copy)]
struct FileGroup<'g> {
    graph: &'g GraphPlan<'g>,
    node_table: bool,
    /// Its first row.
    start: u64,
    written: &'g [(u64, u64)],
    window: Window,
    caps: ChunkCaps,
    adjacency: WrittenAdjacency,
}

impl FileGroup<'_> {
    /// Encodes the chunks of what was `gathered` and hands them to `sink`, in
    /// the order a reader reads them.
    fn write(self, gathered: Gathered, sink: &mut GraphSink<'_>) -> Result<()> {
        match gathered {
            Gathered::Reuse(indices) => {
                for index in indices {
                    sink.reuse(index)?;
                }
                Ok(())
            }
            Gathered::Whole => {
                self.write_rows(sink)?;
                self.write_history(sink)?;
                self.write_adjacency(sink)
            }
            Gathered::Parts(parts) => {
                for part in parts {
                    match part {
                        Part::Reuse(index) => sink.reuse(index)?,
                        Part::Cut(cut) => cut.write(sink)?,
                        Part::Rows(mut rows) => {
                            let mut writer = self.writer(ChunkKind::Column, sink);
                            writer.push_rows(&mut rows, sink)?;
                            sink.room = writer.chunker.finish(sink)?;
                        }
                        Part::Whole => self.write_rows(sink)?,
                        Part::Adjacency(namespace, lists) => {
                            sink.write_adjacency(
                                self.graph.id,
                                namespace,
                                self.start,
                                &lists,
                                self.caps,
                            )?;
                        }
                        #[cfg(debug_assertions)]
                        Part::Holds(index, rows) => sink.assert_holds(index, &rows)?,
                    }
                }
                Ok(())
            }
        }
    }

    /// A writer in the room of the last one.
    fn writer(self, kind: ChunkKind, sink: &mut GraphSink<'_>) -> RowsWriter {
        let mut writer =
            RowsWriter::new(self.node_table, kind, self.graph.id, self.start, self.caps);
        writer.chunker = writer.chunker.with_room(std::mem::take(&mut sink.room));
        writer
    }

    /// Writes the chunks of the rows' structure, labels and values, gathering a
    /// batch at a time, so a write holds the values of one batch and of the
    /// open chunks. The cuts, and every byte, are those of all rows gathered at
    /// once.
    fn write_rows(self, sink: &mut GraphSink<'_>) -> Result<()> {
        let mut writer = self.writer(ChunkKind::Column, sink);
        let mut rest = self.written;
        let mut rows = TableRows::new(self.node_table);
        while !rest.is_empty() {
            self.graph.store.read_or_fail(|inner| {
                inner.gather_rows(self.graph, rest, Batch::of_a_write(), &mut rows)
            })?;
            rest = &rest[rows.len()..];
            writer.push_rows(&mut rows, sink)?;
            #[cfg(test)]
            batches::written();
        }
        sink.room = writer.chunker.finish(sink)?;
        Ok(())
    }

    /// Writes the chunks of the rows' history, as [`write_rows`](Self::write_rows)
    /// their state.
    fn write_history(self, sink: &mut GraphSink<'_>) -> Result<()> {
        if !self.window.has_history() {
            return Ok(());
        }
        let (store, batch) = (self.graph.store, Batch::of_a_write());
        let mut writer = self.writer(ChunkKind::History, sink);
        let mut rest = self.written;
        while !rest.is_empty() {
            let rows = if self.node_table {
                let (rows, mut history) =
                    store.read_with(|inner| inner.node_history(rest, self.window, batch))?;
                writer.push(&mut history, Ok, sink)?;
                rows
            } else {
                let (rows, mut history) =
                    store.read_with(|inner| inner.edge_history(rest, self.window, batch))?;
                writer.push(&mut history, Ok, sink)?;
                rows
            };
            rest = &rest[rows..];
            #[cfg(test)]
            batches::written();
        }
        sink.room = writer.chunker.finish(sink)?;
        Ok(())
    }

    /// Writes the adjacency lists of the nodes, gathered a direction at a time.
    fn write_adjacency(self, sink: &mut GraphSink<'_>) -> Result<()> {
        if !self.node_table {
            return Ok(());
        }
        for (namespace, outgoing) in [
            (ChunkNamespace::OutgoingAdjacency, true),
            (ChunkNamespace::IncomingAdjacency, false),
        ] {
            if self.adjacency.holds(outgoing) {
                let lists = self.graph.store.read_or_fail(|inner| {
                    inner.written_lists(self.written, self.start, outgoing, self.window)
                })?;
                sink.write_adjacency(self.graph.id, namespace, self.start, &lists, self.caps)?;
            }
        }
        Ok(())
    }
}

/// Writes the chunks of rows of one file row group, or of their history, as
/// they come: the open chunk goes on across batches, and a batch can be the
/// first to have a label or a key.
struct RowsWriter {
    node_table: bool,
    kind: ChunkKind,
    labels: BTreeSet<u32>,
    keys: BTreeSet<u32>,
    chunker: RowsChunker,
}

impl RowsWriter {
    fn new(
        node_table: bool,
        kind: ChunkKind,
        graph_id: u32,
        group_start: u64,
        caps: ChunkCaps,
    ) -> Self {
        let (labels, keys) = (BTreeSet::new(), BTreeSet::new());
        let columns = Self::columns(node_table, kind, &labels, &keys);
        Self {
            node_table,
            kind,
            labels,
            keys,
            chunker: RowsChunker::new(graph_id, columns, group_start, caps),
        }
    }

    /// The columns in the order their chunks are written: those every row can
    /// have, the labels, the keys.
    fn columns(
        node_table: bool,
        kind: ChunkKind,
        labels: &BTreeSet<u32>,
        keys: &BTreeSet<u32>,
    ) -> Vec<ChunkColumn> {
        let (structure, values) = if node_table {
            (
                ChunkNamespace::NodeStructure,
                ChunkNamespace::NodeProperties,
            )
        } else {
            (
                ChunkNamespace::EdgeStructure,
                ChunkNamespace::EdgeProperties,
            )
        };
        let fixed: &[u32] = match (kind, node_table) {
            (ChunkKind::History, true) => &[HISTORY_VERSIONS, HISTORY_LABELS],
            (ChunkKind::History, false) => &[HISTORY_VERSIONS],
            (_, true) => &[COLUMN_EXISTS],
            (_, false) => &[COLUMN_SOURCE, COLUMN_TARGET, COLUMN_EDGE_TYPE],
        };
        fixed
            .iter()
            .map(|id| (structure, *id))
            .chain(labels.iter().map(|id| (ChunkNamespace::NodeLabels, *id)))
            .chain(keys.iter().map(|id| (values, *id)))
            .map(|(namespace, column_id)| ChunkColumn {
                kind,
                namespace,
                column_id,
            })
            .collect()
    }

    /// Takes the labels and keys the next rows have.
    fn meet(&mut self, labels: &BTreeSet<u32>, keys: &BTreeSet<u32>) -> Result<()> {
        let before = self.labels.len() + self.keys.len();
        self.labels.extend(labels);
        self.keys.extend(keys);
        if self.labels.len() + self.keys.len() > before {
            let columns = Self::columns(self.node_table, self.kind, &self.labels, &self.keys);
            self.chunker.widen(columns)?;
        }
        Ok(())
    }

    /// Adds `rows`, whose cells of the columns every row can have `fixed` gives.
    fn push<F, const FIXED: usize>(
        &mut self,
        rows: &mut RowCells<F>,
        fixed: impl Fn(F) -> Result<[Option<Value>; FIXED]>,
        sink: &mut GraphSink<'_>,
    ) -> Result<()> {
        self.meet(&rows.labels, &rows.keys)?;
        let (mut labels_start, mut values_start) = (0, 0);
        for (id, own, labels_end, values_end) in rows.rows.drain(..) {
            let labels = &rows.row_labels[labels_start..labels_end];
            // Both the columns' keys and the row's ascend.
            let mut values = rows.values[values_start..values_end].iter_mut().peekable();
            let cells = fixed(own)?
                .into_iter()
                .chain(
                    self.labels
                        .iter()
                        .map(|label| labels.contains(label).then_some(Value::Bool(true))),
                )
                .chain(self.keys.iter().map(|key| {
                    values
                        .next_if(|(own, _)| own == key)
                        .map(|(_, value)| std::mem::replace(value, Value::Null))
                }))
                .map(|cell| cell.map(|value| (value, 0)))
                .collect();
            self.chunker.push(sink, id, cells)?;
            (labels_start, values_start) = (labels_end, values_end);
        }
        Ok(())
    }

    fn push_rows(&mut self, rows: &mut TableRows, sink: &mut GraphSink<'_>) -> Result<()> {
        match rows {
            TableRows::Nodes(rows) => self.push(rows, |()| Ok([Some(Value::Bool(true))]), sink),
            TableRows::Edges(rows) => self.push(
                rows,
                |(src, dst, edge_type)| {
                    Ok([
                        Some(int(src, "source node")?),
                        Some(int(dst, "target node")?),
                        Some(Value::Int64(i64::from(edge_type))),
                    ])
                },
                sink,
            ),
        }
    }
}

// ── Writing a section, a file row group at a time ───────────────────

/// What the section needs of the image a checkpoint follows: its metadata,
/// and where each file row group's chunks are in it.
struct Previous {
    image: ImageId,
    meta: Meta,
    chunks: Vec<ChunkMeta>,
    /// The bytes each chunk is stored in, without what encryption can add.
    lengths: Vec<usize>,
    /// The indices of each file row group's chunks, in their order, by
    /// graph, table (`true`: the node table) and row group.
    groups: FxHashMap<(u32, bool, u64), Vec<usize>>,
    /// The zones and the list lengths of each graph whose streams of them
    /// read.
    streams: FxHashMap<u32, (Zones, Lists)>,
}

impl Previous {
    /// What `sink` offers of the image it follows; `None` when it follows
    /// none, or that image's section is not one of this version whose
    /// metadata this writer reads (nothing is reused then, and nothing of a
    /// graph whose streams do not read).
    fn of(sink: &dyn SectionSink) -> Option<Self> {
        let (image, source) = sink.previous()?;
        if source.section_version() != LPG_SECTION_VERSION {
            return None;
        }
        let chunks = source.chunks().to_vec();
        let last = chunks.len().checked_sub(1)?;
        if chunks[last].kind != ChunkKind::Meta {
            return None;
        }
        let meta = decode_meta(&source.fetch(last).ok()?).ok()?;
        let lengths = (0..chunks.len())
            .map(|index| {
                let stored = usize::try_from(source.stored_length(index).ok()?).ok()?;
                Some(stored.saturating_sub(ENCRYPTION_BYTES))
            })
            .collect::<Option<_>>()?;
        let max_rows = u64::from(meta.caps.max_rows);
        let mut groups: FxHashMap<(u32, bool, u64), Vec<usize>> = FxHashMap::default();
        for (index, chunk) in chunks[..last].iter().enumerate() {
            if is_stream(chunk) {
                continue;
            }
            let node_table = match chunk.namespace {
                ChunkNamespace::NodeStructure
                | ChunkNamespace::NodeProperties
                | ChunkNamespace::NodeDeletes
                | ChunkNamespace::NodeLabels
                | ChunkNamespace::OutgoingAdjacency
                | ChunkNamespace::IncomingAdjacency => true,
                ChunkNamespace::EdgeStructure
                | ChunkNamespace::EdgeProperties
                | ChunkNamespace::EdgeDeletes => false,
                _ => return None,
            };
            groups
                .entry((chunk.graph_id, node_table, chunk.row_start / max_rows))
                .or_default()
                .push(index);
        }
        let streams = meta
            .graphs
            .iter()
            .filter_map(|graph| {
                let stream = read_stream(&*source, graph.id, ZONES_STREAM).ok()?;
                let zones = Zones::decode(&stream, graph.id, &chunks).ok()?;
                let stream = read_stream(&*source, graph.id, LISTS_STREAM).ok()?;
                let lists = Lists::decode(&stream, graph, meta.caps, &chunks).ok()?;
                Some((graph.id, (zones, lists)))
            })
            .collect();
        Some(Self {
            image,
            meta,
            chunks,
            lengths,
            groups,
            streams,
        })
    }
}

/// A graph of the followed image whose chunks a checkpoint may reuse.
#[derive(Clone, Copy)]
struct Reusable<'p> {
    previous: &'p Previous,
    graph: &'p GraphMeta,
    /// See [`GraphMarks::history_anew`].
    history_anew: bool,
    zones: &'p Zones,
    lists: &'p Lists,
}

impl<'p> Reusable<'p> {
    /// The followed image's chunks and rows of file row group `group` of the
    /// node table (`node_table`) or the edge table, `None` when it holds no
    /// row of it.
    fn group(self, node_table: bool, group: u64) -> Option<(Self, &'p [usize], usize)> {
        let indices = self
            .previous
            .groups
            .get(&(self.graph.id, node_table, group))?;
        let counts = if node_table {
            &self.graph.node_groups
        } else {
            &self.graph.edge_groups
        };
        let at = counts.binary_search_by_key(&group, |(g, _)| *g).ok()?;
        Some((self, indices, counts[at].1 as usize))
    }
}

/// A graph a section writes: its id, name and store, and the marks a
/// checkpoint took of it at its snapshot; without them every chunk is
/// written and the next ids and dictionaries are read as they are.
struct GraphPlan<'s> {
    id: u32,
    name: &'s str,
    store: &'s RowGroupStore,
    marks: Option<&'s GraphMarks>,
}

/// The marks file row group `file_group` is written with: those of the
/// store's row group it lies in (`groups`, by row group; none listed for a
/// group without marks), `None` for one across two of them.
fn marks_of<'m>(
    file_group: u64,
    max_rows: u64,
    groups: Option<&'m BTreeMap<u64, Marks>>,
    unmarked: &'m Marks,
) -> Option<&'m Marks> {
    let first = file_group * max_rows / ROWS_PER_GROUP;
    let last = ((file_group + 1) * max_rows - 1) / ROWS_PER_GROUP;
    (first == last).then(|| {
        groups
            .and_then(|groups| groups.get(&first))
            .unwrap_or(unmarked)
    })
}

/// The file row groups the store's row group `index` holds rows of, from
/// `next` on (the first not written yet), which moves past them; `None`
/// when they were all written with an earlier group's (a file row group
/// across two of the store's, with caps whose row count does not divide
/// theirs, is written with the first).
fn file_groups_of(
    index: u64,
    max_rows: u64,
    next: &mut u64,
) -> Option<std::ops::RangeInclusive<u64>> {
    let first = (index * ROWS_PER_GROUP / max_rows).max(*next);
    let last = ((index + 1) * ROWS_PER_GROUP - 1) / max_rows;
    if first > last {
        return None;
    }
    *next = last + 1;
    Some(first..=last)
}

/// A table's row groups whose rows a reader of the window sees.
trait VersionedGroup {
    fn versions(&self) -> std::result::Result<&super::versions::Versions, Missing>;
}

impl VersionedGroup for super::NodeGroup {
    fn versions(&self) -> std::result::Result<&super::versions::Versions, Missing> {
        super::NodeGroup::versions(self)
    }
}

impl VersionedGroup for super::EdgeGroup {
    fn versions(&self) -> std::result::Result<&super::versions::Versions, Missing> {
        super::EdgeGroup::versions(self)
    }
}

impl Inner {
    /// The rows of the file row groups `file_groups` of a table (`groups`)
    /// that the window writes, ids ascending, each with the epoch its state
    /// is written at; they may lie in two of the store's row groups.
    fn written_rows<G: VersionedGroup>(
        groups: &BTreeMap<u64, G>,
        file_groups: &std::ops::RangeInclusive<u64>,
        max_rows: u64,
        window: Window,
    ) -> std::result::Result<Vec<(u64, u64)>, Missing> {
        let start = file_groups.start() * max_rows;
        let end = (file_groups.end() + 1) * max_rows;
        let mut written = Vec::new();
        for (index, group) in groups.range(start / ROWS_PER_GROUP..=(end - 1) / ROWS_PER_GROUP) {
            let base = index * ROWS_PER_GROUP;
            written.extend(
                VersionedGroup::versions(group)?
                    .rows()
                    .filter_map(|(row, version)| {
                        let id = base + row as u64;
                        (start..end)
                            .contains(&id)
                            .then(|| window.last(version).map(|last| (id, last)))
                            .flatten()
                    }),
            );
        }
        Ok(written)
    }
}

/// Writes one table of a graph (`node_table`, or the edge table) as the
/// window holds it, a file row group at a time, and one written whole a batch
/// of rows at a time: each is gathered under the store's read lock, then
/// encoded and handed to `sink` with the lock released, so no writer waits for
/// the file, nor for the encoding. A read pinned at the window's start keeps
/// every version the next batch reads; or commits held off until the write
/// ends, since no collect goes past the published epoch (a copy without the
/// container format and without history pins none).
/// Returns each written file row group with the rows the image holds of it.
fn write_table(
    graph: &GraphPlan<'_>,
    node_table: bool,
    window: Window,
    caps: ChunkCaps,
    adjacency: WrittenAdjacency,
    groups: Vec<u64>,
    sink: &mut GraphSink<'_>,
) -> Result<Vec<(u64, u32)>> {
    let store = graph.store;
    let reusable = sink.reusable;
    let max_rows = u64::from(caps.max_rows);
    let unmarked = Marks::default();
    let marked = graph.marks.map(|marks| {
        if node_table {
            &marks.nodes
        } else {
            &marks.edges
        }
    });
    let mut written_groups = Vec::new();
    let mut next = 0;
    for index in groups {
        let Some(file_groups) = file_groups_of(index, max_rows, &mut next) else {
            continue;
        };
        let written = store.read_with(|inner| {
            if node_table {
                Inner::written_rows(&inner.nodes, &file_groups, max_rows, window)
            } else {
                Inner::written_rows(&inner.edges, &file_groups, max_rows, window)
            }
        })?;
        for rows in written.chunk_by(|a, b| a.0 / max_rows == b.0 / max_rows) {
            let file_group = rows[0].0 / max_rows;
            let marks = marks_of(file_group, max_rows, marked, &unmarked);
            let (gathered, count) = store.read_or_fail(|inner| {
                inner.gather_file_group(
                    graph, node_table, reusable, marks, rows, file_group, window, caps, adjacency,
                )
            })?;
            let group = FileGroup {
                graph,
                node_table,
                start: file_group * max_rows,
                written: rows,
                window,
                caps,
                adjacency,
            };
            group.write(gathered, sink)?;
            written_groups.push((file_group, count));
            grafeo_common::testing::commit_hook::run_during_checkpoint_write();
        }
    }
    Ok(written_groups)
}

/// Writes one graph's tables as the window holds them (see
/// [`write_table`]), and returns its metadata and its streams' bytes: the
/// counts, the zones and the list lengths.
fn write_graph(
    graph: &GraphPlan<'_>,
    previous: Option<&Previous>,
    window: Window,
    caps: ChunkCaps,
    sink: &mut dyn SectionSink,
) -> Result<(GraphMeta, [(u32, Vec<u8>); 3])> {
    let store = graph.store;
    let (mut meta, node_groups, edge_groups) = {
        let inner = store.inner.read();
        let (next_node_id, next_edge_id, [labels, edge_types, keys]) = match graph.marks {
            Some(marks) => (marks.next_node_id, marks.next_edge_id, marks.next_names),
            None => (
                store.next_node_id.load(Ordering::Acquire),
                store.next_edge_id.load(Ordering::Acquire),
                [
                    inner.labels.next_id(),
                    inner.edge_types.next_id(),
                    inner.keys.next_id(),
                ],
            ),
        };
        let meta = GraphMeta {
            id: graph.id,
            name: graph.name.to_string(),
            next_node_id,
            next_edge_id,
            labels: DictionaryMeta::below(&inner.labels, labels),
            edge_types: DictionaryMeta::below(&inner.edge_types, edge_types),
            keys: DictionaryMeta::below(&inner.keys, keys),
            adjacency_written: if inner.keeps_incoming() {
                WrittenAdjacency::Both
            } else {
                WrittenAdjacency::Outgoing
            },
            ..GraphMeta::default()
        };
        (
            meta,
            inner.nodes.keys().copied().collect::<Vec<u64>>(),
            inner.edges.keys().copied().collect::<Vec<u64>>(),
        )
    };
    // Chunks are reused only from the image the graph's chunks were last
    // written to or read from, cut with the same caps and adjacency.
    let reusable = match (previous, graph.marks) {
        (Some(previous), Some(marks))
            if marks.baseline == Some(previous.image) && previous.meta.caps == caps =>
        {
            previous
                .meta
                .graphs
                .iter()
                .find(|old| {
                    old.id == meta.id
                        && old.name == meta.name
                        && old.adjacency_written == meta.adjacency_written
                })
                .and_then(|old| {
                    let (zones, lists) = previous.streams.get(&old.id)?;
                    Some(Reusable {
                        previous,
                        graph: old,
                        history_anew: marks.history_anew,
                        zones,
                        lists,
                    })
                })
        }
        _ => None,
    };
    let counts = match graph.marks {
        Some(marks) => marks.counts.clone(),
        None => {
            let counts = counts_at(store, &node_groups, &edge_groups, window.at)?;
            store.inner.read().saved_counts(&counts)
        }
    };
    let mut sink = GraphSink {
        sink,
        reusable,
        zones: Zones::default(),
        lists: Lists::default(),
        room: ChunkRoom::default(),
    };
    let adjacency = meta.adjacency_written;
    meta.node_groups = write_table(graph, true, window, caps, adjacency, node_groups, &mut sink)?;
    meta.edge_groups = write_table(
        graph,
        false,
        window,
        caps,
        adjacency,
        edge_groups,
        &mut sink,
    )?;
    let GraphSink { zones, lists, .. } = sink;
    // The image of a checkpoint, the newest one. Should it fail yet, the sums
    // are of a state the store had: an estimate all the same.
    if graph.marks.is_some() {
        store.inner.write().set_saved_lists(lists.sums());
    }
    let streams = [
        (COUNTS_STREAM, counts.encode()?),
        (ZONES_STREAM, zones.encode()?),
        (LISTS_STREAM, lists.encode()?),
    ];
    Ok((meta, streams))
}

/// What a reader at `epoch` counts in `store`, whose row groups are `nodes`
/// and `edges`, a row group at a time: for a writer without a snapshot, which
/// took the counts.
fn counts_at(store: &RowGroupStore, nodes: &[u64], edges: &[u64], epoch: u64) -> Result<Counts> {
    let at = Read::At(epoch);
    let mut counts = Counts::default();
    for group in nodes {
        counts = store.read_with(|inner| {
            let mut counts = counts.clone();
            inner.count_nodes(*group, at, &mut counts)?;
            Ok(counts)
        })?;
    }
    for group in edges {
        counts = store.read_with(|inner| {
            let mut counts = counts.clone();
            inner.count_edges(*group, at, &mut counts)?;
            Ok(counts)
        })?;
    }
    Ok(counts)
}

/// Writes `bytes` as stream `stream` of graph `graph_id`.
pub(super) fn write_stream(
    sink: &mut dyn SectionSink,
    graph_id: u32,
    stream: u32,
    bytes: &[u8],
    caps: ChunkCaps,
) -> Result<()> {
    use std::io::Write as _;
    let mut writer = ChunkStreamWriter::new(sink, graph_id, stream, caps);
    // The writer keeps its first error for `finish`.
    let _ = writer.write_all(bytes);
    writer.finish().map(|_| ())
}

/// Writes the `LPG_STORE` section of `graphs` (ids ascending below
/// `next_graph_id`) at `epoch`, with the history from `history_from`, then
/// each graph's streams and the metadata chunk: what an open reads lies
/// together.
fn write_graphs(
    graphs: &[GraphPlan<'_>],
    next_graph_id: u32,
    epoch: EpochId,
    history_from: Option<EpochId>,
    caps: ChunkCaps,
    sink: &mut dyn SectionSink,
) -> Result<()> {
    caps.validate()?;
    if !graphs.windows(2).all(|pair| pair[0].id < pair[1].id)
        || graphs.iter().any(|graph| graph.id >= next_graph_id)
    {
        return Err(Error::Internal(
            "cannot write the LPG section: graph ids must ascend below the next graph id"
                .to_string(),
        ));
    }
    let mut meta = Meta {
        caps,
        epoch: epoch.as_u64(),
        next_graph_id,
        graphs: Vec::with_capacity(graphs.len()),
    };
    let window = Window {
        at: epoch.as_u64(),
        from: history_from.map_or(epoch, |from| from.min(epoch)).as_u64(),
    };
    let previous = Previous::of(&*sink);
    let mut streams = Vec::with_capacity(graphs.len());
    for graph in graphs {
        let (graph, of_graph) = write_graph(graph, previous.as_ref(), window, caps, sink)?;
        streams.push((graph.id, of_graph));
        meta.graphs.push(graph);
    }
    for (id, of_graph) in streams {
        for (stream, bytes) in of_graph {
            write_stream(sink, id, stream, &bytes, caps)?;
        }
    }
    sink.write_chunk(ChunkMeta::meta(), &encode_meta(&meta)?)
}

/// Writes the `LPG_STORE` section, version 5, of `graphs` (ids ascending):
/// each graph's committed state at `epoch`, as a reader at it sees the
/// rows, their values and their labels. What a transaction still open wrote
/// is not in it, nor what a commit after `epoch` wrote; the section's epoch
/// is `epoch`. Every chunk is written.
///
/// `epoch` is at or after the epoch the graphs were last collected at (see
/// [`RowGroupStore::collect`]): a collect drops the versions a reader before
/// its horizon would read.
///
/// # Errors
///
/// Returns [`Error::InvalidValue`] for caps the format refuses,
/// [`Error::Internal`] for graphs out of id order or an id at or above
/// `next_graph_id`, and the encoder's or the sink's errors.
pub fn write_lpg_section(
    graphs: &[GraphToWrite<'_>],
    next_graph_id: u32,
    epoch: EpochId,
    caps: ChunkCaps,
    sink: &mut dyn SectionSink,
) -> Result<()> {
    write_lpg_section_with_history(graphs, next_graph_id, epoch, None, caps, sink)
}

/// Writes the `LPG_STORE` section as [`write_lpg_section`] does, and with
/// `history_from` (an epoch H before `epoch`) the history a reader at H or
/// later reads too: the rows such a reader sees, deleted ones included, and
/// the `History` chunks of the versions it tells apart (see the module
/// docs). `None`, or an epoch at or after `epoch`, writes no history.
///
/// H is at or after the horizon the graphs were last collected at: the
/// versions before it are gone.
///
/// # Errors
///
/// As [`write_lpg_section`].
pub fn write_lpg_section_with_history(
    graphs: &[GraphToWrite<'_>],
    next_graph_id: u32,
    epoch: EpochId,
    history_from: Option<EpochId>,
    caps: ChunkCaps,
    sink: &mut dyn SectionSink,
) -> Result<()> {
    let plans: Vec<GraphPlan<'_>> = graphs
        .iter()
        .map(|graph| GraphPlan {
            id: graph.id,
            name: graph.name,
            store: graph.store,
            marks: None,
        })
        .collect();
    write_graphs(&plans, next_graph_id, epoch, history_from, caps, sink)
}

/// Writes the `LPG_STORE` section of a checkpoint's snapshot (see
/// [`CheckpointSnapshot`]): each graph it took at the snapshot's epoch, a
/// file row group at a time without holding writers off, and with the
/// history from its start for a database that keeps history. A sink that
/// follows an image ([`SectionSink::previous`]) gets only the chunks that
/// changed since the image each graph's chunks are in; the others are
/// reused.
///
/// The caller keeps a read pinned at the snapshot's history start, or its
/// epoch, until this returns.
///
/// # Errors
///
/// As [`write_lpg_section`].
pub fn write_lpg_snapshot(
    snapshot: &CheckpointSnapshot,
    caps: ChunkCaps,
    sink: &mut dyn SectionSink,
) -> Result<()> {
    let plans: Vec<GraphPlan<'_>> = snapshot
        .graphs
        .iter()
        .map(|graph| GraphPlan {
            id: graph.id,
            name: &graph.name,
            store: &graph.store,
            marks: Some(&graph.marks),
        })
        .collect();
    write_graphs(
        &plans,
        snapshot.next_graph_id,
        snapshot.epoch,
        snapshot.history_from,
        caps,
        sink,
    )
}

// ── Reading ─────────────────────────────────────────────────────────

/// A graph being loaded.
struct Loading {
    meta_index: usize,
    inner: Inner,
    /// Each direction's adjacency per node row group, built as the chunks
    /// give the lists (rows ascending), checked against the edge table once
    /// every chunk is read and then installed: what the load holds of it is
    /// what the store will, not every node's list of the whole graph.
    adjacency: [BTreeMap<u64, Adjacency>; 2],
    /// Per direction, the row group of the last list set: a piece extends
    /// that list, and a group is complete once a list of a later one comes.
    last_list: [Option<u64>; 2],
    /// The edges with an end that is no node, and the chunk of each: refused
    /// unless the history's start is past their delete.
    endless: Vec<(u64, usize)>,
    /// Rows the delete chunks name.
    deleted_nodes: Vec<u64>,
    deleted_edges: Vec<u64>,
    /// The nodes and edges read per file row group.
    node_groups: BTreeMap<u64, u32>,
    edge_groups: BTreeMap<u64, u32>,
    /// What the `History` chunks hold, applied once every chunk is read.
    history: LoadedHistory,
    /// The file chunks each part is read from (#713), as the loop meets
    /// them: by table (nodes `true`), store group and part.
    refs: BTreeMap<(bool, u64, PartKind), ChunkRefs>,
    /// Every chunk of each store group, in file order: a group with
    /// `History` chunks is read as one part (`PartKind::Whole`).
    group_refs: BTreeMap<(bool, u64), ChunkRefs>,
    /// The store groups the file holds `History` chunks of.
    history_groups: BTreeSet<(bool, u64)>,
    /// The parts a delete chunk changed: no longer their chunks, so pinned
    /// until the next checkpoint writes them.
    deleted_parts: BTreeSet<(bool, u64, PartKind)>,
}

/// What a section's `History` chunks hold of one graph.
#[derive(Debug, Default)]
pub(super) struct LoadedHistory {
    /// Per node row and per edge row: who created it (0: every reader in
    /// the window) and who deleted it ([`ABSENT`]: no one by the epoch).
    node_versions: Vec<(u64, u64, u64)>,
    edge_versions: Vec<(u64, u64, u64)>,
    /// Per node row and label write: its epoch and the label ids before.
    labels: Vec<(u64, u64, LabelIds)>,
    /// Per row, key and value write: the key, the row, the write's epoch and
    /// the value before.
    node_values: Vec<(u32, u64, u64, Option<Value>)>,
    edge_values: Vec<(u32, u64, u64, Option<Value>)>,
}

impl LoadedHistory {
    /// How many entries of each kind it holds.
    fn lengths(&self) -> [usize; 5] {
        [
            self.node_versions.len(),
            self.edge_versions.len(),
            self.labels.len(),
            self.node_values.len(),
            self.edge_values.len(),
        ]
    }

    /// The bytes of the entries past the first `lengths` of each kind.
    fn bytes_since(&self, lengths: [usize; 5]) -> usize {
        let [nodes, edges, labels, node_values, edge_values] = lengths;
        let values = [
            &self.node_values[node_values..],
            &self.edge_values[edge_values..],
        ];
        size_of_val(&self.node_versions[nodes..])
            + size_of_val(&self.edge_versions[edges..])
            + size_of_val(&self.labels[labels..])
            + values
                .iter()
                .flat_map(|entries| entries.iter())
                .map(|entry| {
                    size_of_val(entry) + entry.3.as_ref().map_or(0, Value::estimated_size_bytes)
                })
                .sum::<usize>()
    }

    fn is_empty(&self) -> bool {
        self.node_versions.is_empty()
            && self.edge_versions.is_empty()
            && self.labels.is_empty()
            && self.node_values.is_empty()
            && self.edge_values.is_empty()
    }

    /// A label its chains name that is not in `labels`, the graph's: for a
    /// group read back, which is built without the graph's dictionaries.
    pub(super) fn unknown_label(&self, labels: &NameDictionary) -> Option<u32> {
        self.labels
            .iter()
            .flat_map(|(_, _, ids)| ids.iter().copied())
            .find(|id| labels.get_name(*id).is_none())
    }
}

/// An epoch a history cell holds, at most `epoch` (the section's).
fn cell_epoch(value: &Value, epoch: u64) -> std::result::Result<u64, String> {
    match value {
        Value::Int64(at) => u64::try_from(*at)
            .ok()
            .filter(|at| *at <= epoch)
            .ok_or_else(|| format!("epoch {at}, past the section's epoch {epoch}")),
        other => Err(format!("{other:?} where an epoch is")),
    }
}

/// The `[created, deleted]` of a versions cell, `deleted` [`ABSENT`] for
/// null: created at most the section's epoch `epoch`, deleted after it and
/// at most `epoch`, not both "every reader".
fn versions_of(cell: &Value, epoch: u64) -> std::result::Result<(u64, u64), String> {
    let Value::List(pair) = cell else {
        return Err(format!("{cell:?} where a [created, deleted] pair is"));
    };
    let [created, deleted] = &pair[..] else {
        return Err(format!("{cell:?} where a [created, deleted] pair is"));
    };
    let created = cell_epoch(created, epoch)?;
    let deleted = match deleted {
        Value::Null => ABSENT,
        deleted => cell_epoch(deleted, epoch)?,
    };
    if deleted != ABSENT && deleted <= created {
        return Err(format!(
            "deleted at {deleted}, not after its create at {created}"
        ));
    }
    if created == 0 && deleted == ABSENT {
        return Err("a version every reader sees alike, which is not written".to_string());
    }
    Ok((created, deleted))
}

/// The `[epoch, kept]` entries of a chain cell: at least one, epochs from 1
/// to the section's epoch `epoch`, ascending.
fn chain_of(cell: &Value, epoch: u64) -> std::result::Result<Vec<(u64, Value)>, String> {
    let shape = || format!("{cell:?} where a list of [epoch, kept] pairs is");
    let Value::List(entries) = cell else {
        return Err(shape());
    };
    if entries.is_empty() {
        return Err(shape());
    }
    let mut chain: Vec<(u64, Value)> = Vec::with_capacity(entries.len());
    for entry in entries.iter() {
        let Value::List(pair) = entry else {
            return Err(shape());
        };
        let [at, kept] = &pair[..] else {
            return Err(shape());
        };
        let at = cell_epoch(at, epoch)?;
        if at == 0 || chain.last().is_some_and(|(last, _)| *last >= at) {
            return Err(format!(
                "history epochs that are not ascending from 1: {cell:?}"
            ));
        }
        chain.push((at, kept.clone()));
    }
    Ok(chain)
}

/// The store groups chunk `chunk`'s rows lie in: one, or two for a chunk of
/// a file row group that runs into the next store group (caps whose row
/// count does not divide the store's group).
fn store_groups(chunk: &ChunkMeta) -> std::ops::RangeInclusive<u64> {
    let end = chunk.row_start + u64::from(chunk.row_count.max(1)) - 1;
    locate(chunk.row_start).0..=locate(end).0
}

impl Loading {
    /// Gives each part the chunks the loop noted for it: a group with
    /// `History` chunks all of its chunks as one, a part a delete chunk
    /// changed none (it is pinned, and marked so the next checkpoint writes
    /// it).
    fn give_refs(&mut self) {
        let mut refs = std::mem::take(&mut self.refs);
        // A store that keeps no incoming edges dropped the file's incoming
        // lists: nothing reads them back.
        if !self.inner.keeps_incoming() {
            refs.retain(|(_, _, kind), _| *kind != PartKind::Adjacency { outgoing: false });
        }
        let mut group_refs = std::mem::take(&mut self.group_refs);
        let deleted = std::mem::take(&mut self.deleted_parts);
        for &(node_table, index) in &self.history_groups {
            let touched = deleted
                .iter()
                .any(|&(table, group, _)| table == node_table && group == index);
            let whole = group_refs.remove(&(node_table, index)).filter(|_| !touched);
            if node_table {
                if let Some(group) = self.inner.nodes.get_mut(&index) {
                    group.columns.forget_files();
                    group.whole = whole;
                }
            } else if let Some(group) = self.inner.edges.get_mut(&index) {
                group.columns.forget_files();
                group.whole = whole;
            }
        }
        for ((node_table, index, kind), chunks) in refs {
            if self.history_groups.contains(&(node_table, index)) {
                continue;
            }
            if deleted.contains(&(node_table, index, kind)) {
                continue;
            }
            if node_table {
                let Some(group) = self.inner.nodes.get_mut(&index) else {
                    continue;
                };
                match kind {
                    PartKind::Versions => group.versions.set_refs(chunks),
                    PartKind::Label(label) => {
                        if let Some(part) = group.labels.get_mut(&label) {
                            part.set_refs(chunks);
                        }
                    }
                    PartKind::Adjacency { outgoing: true } => group.outgoing.set_refs(chunks),
                    PartKind::Adjacency { outgoing: false } => group.incoming.set_refs(chunks),
                    PartKind::ColumnChunk { .. } | PartKind::Ends | PartKind::Whole => {}
                }
            } else {
                let Some(group) = self.inner.edges.get_mut(&index) else {
                    continue;
                };
                match kind {
                    PartKind::Versions => group.versions.set_refs(chunks),
                    PartKind::Ends => group.ends.set_refs(chunks),
                    PartKind::ColumnChunk { .. }
                    | PartKind::Label(_)
                    | PartKind::Adjacency { .. }
                    | PartKind::Whole => {}
                }
            }
        }
        for (node_table, index, kind) in deleted {
            if node_table {
                if let Some(group) = self.inner.nodes.get_mut(&index) {
                    match kind {
                        PartKind::Adjacency { outgoing } => group.marks.mark_adjacency(outgoing),
                        _ => group.marks.rows.mark_all(),
                    }
                }
            } else if let Some(group) = self.inner.edges.get_mut(&index) {
                group.marks.rows.mark_all();
            }
        }
    }
}

impl Loading {
    /// Notes that part `kind` of each store group `chunk` lies in is read
    /// from `file` (`None`: a source that is not a file's image).
    fn note(
        &mut self,
        node_table: bool,
        chunk: &ChunkMeta,
        kind: PartKind,
        file: Option<ChunkRef>,
    ) {
        let Some(file) = file else {
            return;
        };
        for group in store_groups(chunk) {
            self.refs
                .entry((node_table, group, kind))
                .or_default()
                .push(file);
        }
        self.note_group(node_table, chunk, Some(file));
    }

    /// Notes `file` as a chunk of each store group `chunk` lies in, for a
    /// group read as one.
    fn note_group(&mut self, node_table: bool, chunk: &ChunkMeta, file: Option<ChunkRef>) {
        let Some(file) = file else {
            return;
        };
        for group in store_groups(chunk) {
            self.group_refs
                .entry((node_table, group))
                .or_default()
                .push(file);
        }
    }
}

impl Loading {
    /// Takes in the cells of a `History` chunk, after the rows they name
    /// are read; the section's epoch is `epoch`.
    fn read_history(
        &mut self,
        chunk: &ChunkMeta,
        bytes: &Bytes,
        epoch: u64,
    ) -> std::result::Result<(), String> {
        read_history_into(
            &self.inner,
            &mut self.history,
            chunk,
            bytes,
            epoch,
            true,
            None,
        )
    }
}

impl Loading {
    /// The bytes of the parts a chunk of `chunk`'s place changes: not those of
    /// a property column, nor of the history.
    fn held_by(&self, chunk: &ChunkMeta) -> usize {
        let nodes = |group: u64| self.inner.nodes.get(&group);
        let edges = |group: u64| self.inner.edges.get(&group);
        let lists = |direction: usize, group: u64| {
            let lists = self.adjacency[direction].get(&group);
            lists.map_or(0, Adjacency::heap_bytes)
        };
        store_groups(chunk)
            .map(|group| match chunk.namespace {
                ChunkNamespace::NodeStructure => nodes(group)
                    .and_then(|group| group.versions.get())
                    .map_or(0, Versions::heap_bytes),
                ChunkNamespace::NodeLabels => nodes(group)
                    .and_then(|group| group.labels.get(&chunk.column_id)?.get())
                    .map_or(0, Bitset::heap_bytes),
                ChunkNamespace::EdgeStructure => edges(group).map_or(0, |group| {
                    let versions = group.versions.get().map_or(0, Versions::heap_bytes);
                    versions + group.ends_bytes()
                }),
                ChunkNamespace::OutgoingAdjacency => lists(0, group),
                ChunkNamespace::IncomingAdjacency => lists(1, group),
                _ => 0,
            })
            .sum()
    }

    /// Checks the adjacency against the edge table: every entry names an edge
    /// with these ends and type, and every edge is in both directions. Takes
    /// out what the file holds in part of the edges deleted by `history_from`,
    /// the start of its history: an edge row that says so itself, and an
    /// entry of an edge the table lacks, which the writer left out because it
    /// was deleted. Puts an edge deleted after it, whose ends are nodes, back
    /// into an adjacency that lacks it: the writer reused that list from an
    /// image without the history. Takes out one deleted after it whose end
    /// is no node but an id below the next node id, as before the start: the
    /// writer lost that end's row the same way, and nothing brings it back.
    /// Marks the row groups it changed (see [`LeftOut`]). `data` are the
    /// section's chunks, for an error.
    fn check_adjacency(
        &mut self,
        meta: &GraphMeta,
        data: &[ChunkMeta],
        history_from: u64,
    ) -> Result<LeftOut> {
        let refuse =
            |what: String| Error::corruption(format!("LPG section, graph {}: {what}", meta.id));
        let edge_count: usize = meta
            .edge_groups
            .iter()
            .map(|(_, rows)| *rows as usize)
            .sum();
        let written = [true, false].map(|outgoing| meta.adjacency_written.holds(outgoing));
        // What to take out, per direction and node row group.
        let mut dropped: BTreeMap<(usize, u64), Vec<u64>> = BTreeMap::new();
        let mut left_out = LeftOut::default();
        // Per direction, the edges of the table its lists hold.
        let mut listed = [edge_count; 2];
        for (direction, groups) in self.adjacency.iter().enumerate() {
            if !written[direction] {
                continue;
            }
            listed[direction] = 0;
            for (group, adjacency) in groups {
                let base = group * ROWS_PER_GROUP;
                let mut orphans = Vec::new();
                for (row, list) in adjacency.sorted_rows() {
                    let node = base + row as u64;
                    for adjacent in list {
                        let ends = self.ends_of(adjacent.edge)?;
                        if ends.is_none() && adjacent.edge < meta.next_edge_id {
                            orphans.push(adjacent.edge);
                            continue;
                        }
                        let expected = if direction == 0 {
                            (node, adjacent.other, adjacent.edge_type)
                        } else {
                            (adjacent.other, node, adjacent.edge_type)
                        };
                        if ends != Some(expected) {
                            return Err(refuse(format!(
                                "node {node}'s adjacency names edge {} as {expected:?}, where the edge table has {ends:?}",
                                adjacent.edge
                            )));
                        }
                    }
                }
                listed[direction] += adjacency.sorted_len() - orphans.len();
                if !orphans.is_empty() {
                    left_out.entries += orphans.len() as u64;
                    dropped.insert((direction, *group), orphans);
                }
            }
        }
        if listed != [edge_count; 2] || !self.endless.is_empty() {
            let mut unlisted = [0; 2];
            let mut edges: FxHashSet<u64> = FxHashSet::default();
            // Entries of edges deleted inside the history to put back, per
            // direction and node row group.
            let mut put_back: BTreeMap<(usize, u64), Vec<(usize, Adjacent)>> = BTreeMap::new();
            for &(edge, _, deleted) in &self.history.edge_versions {
                // A live edge a list lacks, or with an end that is no node,
                // is refused below.
                if deleted == ABSENT {
                    continue;
                }
                let Some((src, dst, edge_type)) = self.ends_of(edge)? else {
                    continue;
                };
                let nodes = self.inner.node(src).map_err(Missing::unexpected)?.is_some()
                    && self.inner.node(dst).map_err(Missing::unexpected)?.is_some();
                // An end whose row a release up to 0.6.3 lost with the image
                // it reused: an id the graph gave out, which is no node now.
                let lost_end = !nodes && src.max(dst) < meta.next_node_id;
                if deleted > history_from && !lost_end {
                    // An end that is no node and no lost row is refused below
                    // (`endless`).
                    for (direction, node, other) in [(0, src, dst), (1, dst, src)] {
                        let (group, row) = locate(node);
                        let entry = Adjacent {
                            edge_type,
                            other,
                            edge,
                        };
                        if written[direction]
                            && !self.adjacency[direction]
                                .get(&group)
                                .is_some_and(|adjacency| adjacency.lists(row, &entry))
                        {
                            put_back
                                .entry((direction, group))
                                .or_default()
                                .push((row, entry));
                            unlisted[direction] += 1;
                            left_out.restored += 1;
                        }
                    }
                    continue;
                }
                let mut whole = nodes;
                let mut places = Vec::with_capacity(2);
                for (direction, node, other) in [(0, src, dst), (1, dst, src)] {
                    if !written[direction] {
                        continue;
                    }
                    let (group, row) = locate(node);
                    let entry = Adjacent {
                        edge_type,
                        other,
                        edge,
                    };
                    if self.adjacency[direction]
                        .get(&group)
                        .is_some_and(|adjacency| adjacency.lists(row, &entry))
                    {
                        places.push((direction, group));
                    } else {
                        unlisted[direction] += 1;
                        whole = false;
                    }
                }
                if whole {
                    continue;
                }
                for place in places {
                    dropped.entry(place).or_default().push(edge);
                }
                edges.insert(edge);
            }
            for direction in 0..2 {
                if listed[direction] + unlisted[direction] != edge_count {
                    return Err(refuse(format!(
                        "its adjacency lists {} edges in direction {direction}, where the edge table has {edge_count}",
                        listed[direction]
                    )));
                }
            }
            for &(edge, chunk) in &self.endless {
                if edges.contains(&edge) {
                    continue;
                }
                let ends = self
                    .ends_of(edge)?
                    .map(|(src, dst, _)| format!("{src} to {dst}"));
                return Err(Error::corruption(format!(
                    "{}: edge {edge} runs {}, which are not both nodes",
                    place(chunk, &data[chunk]),
                    ends.unwrap_or_default()
                )));
            }
            left_out.edges = edges.len() as u64;
            for &edge in &edges {
                if let Some((group, row)) =
                    self.inner.edge_mut(edge).map_err(Missing::unexpected)?
                {
                    group.remove(row).map_err(Missing::unexpected)?;
                }
                self.deleted_parts
                    .insert((false, locate(edge).0, PartKind::Versions));
            }
            self.history
                .edge_versions
                .retain(|(edge, _, _)| !edges.contains(edge));
            self.history
                .edge_values
                .retain(|(_, edge, _, _)| !edges.contains(edge));
            for ((direction, group), entries) in put_back {
                let adjacency = self.adjacency[direction].entry(group).or_default();
                for (row, entry) in entries {
                    adjacency.push(row, entry);
                }
                adjacency.merge();
                self.deleted_parts.insert((
                    true,
                    group,
                    PartKind::Adjacency {
                        outgoing: direction == 0,
                    },
                ));
            }
        }
        for ((direction, group), edges) in dropped {
            if let Some(adjacency) = self.adjacency[direction].get_mut(&group) {
                adjacency.drop_listed(edges);
            }
            let outgoing = direction == 0;
            self.deleted_parts
                .insert((true, group, PartKind::Adjacency { outgoing }));
        }
        Ok(left_out)
    }

    /// The ends and type of edge `edge`, `None` where the table lacks it.
    fn ends_of(&self, edge: u64) -> Result<Option<(u64, u64, u32)>> {
        match self.inner.edge(edge).map_err(Missing::unexpected)? {
            Some((group, row)) => Ok(Some(group.ends(row).map_err(Missing::unexpected)?)),
            None => Ok(None),
        }
    }
}

/// Takes the cells of a `History` chunk into `history`, the rows they name
/// in `inner`: the reader's (`checked`: the keys and labels named against
/// the dictionaries) and a whole group's load, whose `inner` has none (see
/// [`LoadedHistory::unknown_label`]) and which takes the rows of its store
/// group `group` alone (a chunk can run into the next group, see
/// `store_groups`).
pub(super) fn read_history_into(
    inner: &Inner,
    history: &mut LoadedHistory,
    chunk: &ChunkMeta,
    bytes: &Bytes,
    epoch: u64,
    checked: bool,
    group: Option<u64>,
) -> std::result::Result<(), String> {
    enum Kind {
        Versions(bool),
        Labels,
        Values(bool),
    }
    let kind = match (chunk.namespace, chunk.column_id) {
        (ChunkNamespace::NodeStructure, HISTORY_VERSIONS) => Kind::Versions(true),
        (ChunkNamespace::EdgeStructure, HISTORY_VERSIONS) => Kind::Versions(false),
        (ChunkNamespace::NodeStructure, HISTORY_LABELS) => Kind::Labels,
        (ChunkNamespace::NodeProperties, key) | (ChunkNamespace::EdgeProperties, key) => {
            if checked && inner.keys.get_name(key).is_none() {
                return Err(format!("column {key} is no property key of the graph"));
            }
            Kind::Values(chunk.namespace == ChunkNamespace::NodeProperties)
        }
        _ => {
            return Err("a history chunk of a column that has no history".to_string());
        }
    };
    let decoded = decode_column_chunk_bytes(bytes, chunk.codec, chunk.row_count)
        .map_err(|error| error.to_string())?;
    if decoded.epochs.is_some() {
        return Err("epochs, which a history chunk never carries".to_string());
    }
    for (offset, cell) in decoded.values {
        let id = chunk.row_start + u64::from(offset);
        if group.is_some_and(|group| locate(id).0 != group) {
            continue;
        }
        let node = match kind {
            Kind::Versions(node) | Kind::Values(node) => node,
            Kind::Labels => true,
        };
        let exists = if node {
            inner
                .node(id)
                .map_err(|missing| missing.to_string())?
                .is_some()
        } else {
            inner
                .edge(id)
                .map_err(|missing| missing.to_string())?
                .is_some()
        };
        if !exists {
            return Err(format!("row {id} is no node or edge of its group"));
        }
        match kind {
            Kind::Versions(node) => {
                let (created, deleted) = versions_of(&cell, epoch)?;
                let versions = if node {
                    &mut history.node_versions
                } else {
                    &mut history.edge_versions
                };
                versions.push((id, created, deleted));
            }
            Kind::Labels => {
                for (at, kept) in chain_of(&cell, epoch)? {
                    let ids = label_ids_of(&kept, checked.then_some(&inner.labels))?;
                    history.labels.push((id, at, ids));
                }
            }
            Kind::Values(node) => {
                let values = if node {
                    &mut history.node_values
                } else {
                    &mut history.edge_values
                };
                for (at, kept) in chain_of(&cell, epoch)? {
                    let kept = (!kept.is_null()).then_some(kept);
                    values.push((chunk.column_id, id, at, kept));
                }
            }
        }
    }
    Ok(())
}

impl LoadedHistory {
    /// Rebuilds in `inner` the versions and update chains the `History`
    /// chunks held, once every row is in; the caller lists the vectors they
    /// are in for `collect` (`relist`).
    pub(super) fn apply(self, inner: &mut Inner) -> std::result::Result<(), String> {
        let history = self;
        if history.is_empty() {
            return Ok(());
        }
        for (id, created, deleted) in history.node_versions {
            let (group, row) = inner
                .node_mut(id)
                .map_err(|missing| missing.to_string())?
                .ok_or_else(|| format!("row {id} is no node of its group"))?;
            let versions = group
                .versions_mut()
                .map_err(|missing| missing.to_string())?;
            restore_version(versions, row, created, deleted);
        }
        for (id, created, deleted) in history.edge_versions {
            let (group, row) = inner
                .edge_mut(id)
                .map_err(|missing| missing.to_string())?
                .ok_or_else(|| format!("row {id} is no edge of its group"))?;
            let versions = group
                .versions_mut()
                .map_err(|missing| missing.to_string())?;
            restore_version(versions, row, created, deleted);
        }
        let mut labels: BTreeMap<u64, Vec<(usize, u64, LabelIds)>> = BTreeMap::new();
        for (id, at, kept) in history.labels {
            let (group, row) = locate(id);
            labels.entry(group).or_default().push((row, at, kept));
        }
        for (index, kept) in labels {
            inner
                .nodes
                .get_mut(&index)
                .ok_or_else(|| format!("node row group {index} holds no rows"))?
                .label_updates
                .load(kept);
        }
        for (node, values) in [(true, history.node_values), (false, history.edge_values)] {
            let mut by_column: BTreeMap<(u64, u32), Vec<(usize, u64, Option<Value>)>> =
                BTreeMap::new();
            for (key, id, at, kept) in values {
                let (group, row) = locate(id);
                by_column
                    .entry((group, key))
                    .or_default()
                    .push((row, at, kept));
            }
            for ((index, key), kept) in by_column {
                let columns = if node {
                    inner.nodes.get_mut(&index).map(|group| &mut group.columns)
                } else {
                    inner.edges.get_mut(&index).map(|group| &mut group.columns)
                };
                columns
                    .ok_or_else(|| format!("row group {index} holds no rows"))?
                    .load_kept(key, kept)
                    .map_err(|missing| missing.to_string())?;
            }
        }
        Ok(())
    }
}

/// Gives a loaded row the versions its history cell holds.
fn restore_version(
    versions: &mut super::versions::Versions,
    row: usize,
    created: u64,
    deleted: u64,
) {
    if created != 0 {
        versions.set_created(row, created);
    }
    if deleted != ABSENT {
        versions.set_deleted(row, deleted);
    }
}

/// The label ids a label history entry holds: ascending ids of the graph's
/// dictionary.
fn label_ids_of(
    kept: &Value,
    dictionary: Option<&NameDictionary>,
) -> std::result::Result<LabelIds, String> {
    let Value::List(items) = kept else {
        return Err(format!("{kept:?} where label ids are"));
    };
    let mut ids = LabelIds::with_capacity(items.len());
    for item in items.iter() {
        let id = match item {
            Value::Int64(id) => u32::try_from(*id).ok(),
            _ => None,
        }
        .filter(|id| dictionary.is_none_or(|dictionary| dictionary.get_name(*id).is_some()))
        .ok_or_else(|| format!("{item:?} is no label of the graph"))?;
        if ids.last().is_some_and(|last| *last >= id) {
            return Err(format!("label ids {kept:?} are not ascending"));
        }
        ids.push(id);
    }
    Ok(ids)
}

/// Where a chunk is, for an error.
fn place(index: usize, chunk: &ChunkMeta) -> String {
    format!(
        "LPG section, chunk {index} ({:?} in {:?}, graph {}, column {}, rows {} to {})",
        chunk.kind,
        chunk.namespace,
        chunk.graph_id,
        chunk.column_id,
        chunk.row_start,
        chunk.row_start + u64::from(chunk.row_count).saturating_sub(1)
    )
}

/// The rows of a `Bitmap` chunk of `true` values, as ids.
pub(super) fn true_rows(bytes: &Bytes, chunk: &ChunkMeta) -> std::result::Result<Vec<u64>, String> {
    if chunk.codec != ChunkCodec::Bitmap.to_byte() {
        return Err(format!(
            "codec {}, where these chunks are bitmaps",
            chunk.codec
        ));
    }
    let decoded = decode_column_chunk_bytes(bytes, chunk.codec, chunk.row_count)
        .map_err(|error| error.to_string())?;
    if decoded.epochs.is_some() {
        return Err("epochs, which these chunks never carry".to_string());
    }
    decoded
        .values
        .into_iter()
        .map(|(row, value)| match value {
            Value::Bool(true) => Ok(chunk.row_start + u64::from(row)),
            other => Err(format!(
                "row {} holds {other:?}, where every row holds true",
                chunk.row_start + u64::from(row)
            )),
        })
        .collect()
}

/// The rows and `Int64` values of an edge structure chunk.
pub(super) fn id_rows(
    bytes: &Bytes,
    chunk: &ChunkMeta,
) -> std::result::Result<Vec<(u64, u64)>, String> {
    let decoded = decode_column_chunk_bytes(bytes, chunk.codec, chunk.row_count)
        .map_err(|error| error.to_string())?;
    if decoded.epochs.is_some() {
        return Err("epochs, which the edge columns never carry".to_string());
    }
    decoded
        .values
        .into_iter()
        .map(|(row, value)| match value {
            Value::Int64(id) if id >= 0 => {
                Ok((chunk.row_start + u64::from(row), id.cast_unsigned()))
            }
            other => Err(format!(
                "row {} holds {other:?}, where it holds an id",
                chunk.row_start + u64::from(row)
            )),
        })
        .collect()
}

/// Whether `chunk` is a piece of one of a graph's three streams.
fn is_stream(chunk: &ChunkMeta) -> bool {
    chunk.kind == ChunkKind::Stream
        && chunk.namespace == ChunkNamespace::Section
        && matches!(chunk.column_id, COUNTS_STREAM | ZONES_STREAM | LISTS_STREAM)
}

/// What a graph's streams hold.
struct Streams {
    counts: SavedCounts,
    zones: Zones,
    lists: Lists,
}

/// The streams of the graph `meta` describes, in a section of `caps`, checked
/// against the metadata and the directory; the inner error when one of them is
/// damaged.
///
/// # Errors
///
/// A fetch that fails for another reason than damage.
fn read_streams(
    source: &dyn SectionSource,
    meta: &GraphMeta,
    caps: ChunkCaps,
) -> Result<std::result::Result<Streams, Error>> {
    let read = || {
        let counts = read_stream(source, meta.id, COUNTS_STREAM)?;
        let zones = read_stream(source, meta.id, ZONES_STREAM)?;
        let lists = read_stream(source, meta.id, LISTS_STREAM)?;
        Ok(Streams {
            counts: SavedCounts::decode(&counts, meta)?,
            zones: Zones::decode(&zones, meta.id, source.chunks())?,
            lists: Lists::decode(&lists, meta, caps, source.chunks())?,
        })
    };
    match read() {
        // Pieces that do not join are a `Serialization` error.
        Err(error @ (Error::Corruption(_) | Error::Serialization(_))) => Ok(Err(error)),
        Err(error) => Err(error),
        Ok(streams) => Ok(Ok(streams)),
    }
}

/// The metadata of `source`, an `LPG_STORE` section of version 4 or 5.
///
/// # Errors
///
/// [`Error::Serialization`] for a section of another version, and
/// [`Error::Corruption`] for one whose last chunk, or not only that one, is
/// the metadata chunk, or does not read.
fn read_meta(source: &dyn SectionSource) -> Result<Meta> {
    let version = source.section_version();
    if !matches!(version, LPG_SECTION_VERSION_4 | LPG_SECTION_VERSION) {
        return Err(Error::Serialization(format!(
            "LPG section version {version}, where this reader reads versions \
             {LPG_SECTION_VERSION_4} and {LPG_SECTION_VERSION}: written by another version"
        )));
    }
    let chunks = source.chunks();
    let Some((last, data)) = chunks.split_last() else {
        return Err(Error::corruption("LPG section: no metadata chunk"));
    };
    if last.kind != ChunkKind::Meta || data.iter().any(|chunk| chunk.kind == ChunkKind::Meta) {
        return Err(Error::corruption(
            "LPG section: its last chunk, and only that one, is the metadata chunk",
        ));
    }
    decode_meta(&source.fetch(chunks.len() - 1)?)
}

impl GraphMeta {
    /// The graph without its rows: its dictionaries, in a store that keeps
    /// each node's incoming edges or not.
    fn empty(&self, backward_edges: bool) -> Result<Inner> {
        let mut inner = Inner {
            incoming_edges: if backward_edges {
                IncomingEdges::Kept
            } else {
                IncomingEdges::NotKept
            },
            ..Inner::default()
        };
        restore_dictionary(&mut inner.labels, &self.labels, "labels")?;
        restore_dictionary(&mut inner.edge_types, &self.edge_types, "edge types")?;
        restore_dictionary(&mut inner.keys, &self.keys, "property keys")?;
        Ok(inner)
    }
}

fn restore_dictionary(
    target: &mut NameDictionary,
    meta: &DictionaryMeta,
    what: &str,
) -> Result<()> {
    for (id, name) in &meta.names {
        target
            .insert_at(*id, name)
            .map_err(|error| Error::corruption(format!("LPG metadata chunk: {what}: {error}")))?;
    }
    target.reserve_below(meta.next_id);
    Ok(())
}

/// Reads an `LPG_STORE` section of version 4 or 5: the next graph id and each
/// graph's store, as the checkpoint that wrote it saw them.
///
/// # Errors
///
/// Returns [`Error::Serialization`] for a section of another version (written
/// by another release), and [`Error::Corruption`] for everything else a
/// writer does not write, naming the chunk.
pub fn read_lpg_section(source: &dyn SectionSource) -> Result<(u32, Vec<LoadedGraph>)> {
    read_lpg_section_with_backward_edges(source, true)
}

/// Reads an `LPG_STORE` section of version 4 or 5 as [`read_lpg_section`] does,
/// into stores that keep each node's incoming edges or, with
/// `backward_edges` false, keep none (see
/// [`RowGroupStore::with_backward_edges`]): the reader builds the adjacency
/// the stores keep, from the edge table where the section holds none of a
/// direction, and checks the incoming lists a section holds before such a
/// store drops them.
///
/// # Errors
///
/// As [`read_lpg_section`].
pub fn read_lpg_section_with_backward_edges(
    source: &dyn SectionSource,
    backward_edges: bool,
) -> Result<(u32, Vec<LoadedGraph>)> {
    read_lpg_section_into(source, backward_edges, Values::Kept(None), None)
}

/// What a read of a whole section does with the property values it checked.
#[derive(Clone, Copy)]
pub(super) enum Values<'m> {
    /// The graphs hold them, the bytes of each chunk they keep cold holding a
    /// grant from the manager for as long as they live.
    Kept(Option<&'m std::sync::Arc<grafeo_common::memory::buffer::BufferManager>>),
    /// Dropped, chunk by chunk, so the read takes no memory for a second copy
    /// of them; and what an open takes from the streams unread is checked
    /// against the rows: the counts, and the bounds of each chunk's values.
    /// What the read holds meanwhile, the graph's structure and the values its
    /// history kept, takes a grant from the manager, past the limit if it must.
    Checked(Option<&'m std::sync::Arc<grafeo_common::memory::buffer::BufferManager>>),
}

/// Reads all of an `LPG_STORE` section of version 4 or 5, whose history starts
/// at `history_from`, and keeps nothing: every check an open that loads the
/// whole section makes, and that the counts and the bounds in its streams are
/// those of its rows. Returns the graphs whose streams are damaged themselves:
/// their data is whole, and a checkpoint writes the streams again. A section of
/// another version is read whole by its open, so it has nothing to check here.
/// What the check holds while it runs is counted in `memory`, and never refused.
///
/// # Errors
///
/// [`Error::Corruption`] for the first thing wrong, as [`read_lpg_section`].
pub fn check_lpg_section(
    source: &dyn SectionSource,
    history_from: Option<EpochId>,
    memory: Option<&std::sync::Arc<grafeo_common::memory::buffer::BufferManager>>,
) -> Result<Vec<DamagedStreams>> {
    if !matches!(
        source.section_version(),
        LPG_SECTION_VERSION | LPG_SECTION_VERSION_4
    ) {
        return Ok(Vec::new());
    }
    let (_, graphs) = read_lpg_section_into(source, false, Values::Checked(memory), history_from)?;
    let damaged = graphs.into_iter().filter_map(|graph| {
        let error = graph.damaged_streams?;
        Some(DamagedStreams {
            graph: graph.name,
            error,
        })
    });
    Ok(damaged.collect())
}

/// Reads an `LPG_STORE` section of version 4 or 5 as
/// [`read_lpg_section_with_backward_edges`] does, its property values as
/// `values` says. The history the section holds starts at `history_from`,
/// `None` for one that holds none: what was deleted by then and is there in
/// part is left out of a section of version 4 (see [`LeftOut`]), and is damage
/// in one of version 5.
///
/// # Errors
///
/// As [`read_lpg_section`].
#[expect(
    clippy::too_many_lines,
    reason = "one pass over the chunks, a check per kind"
)]
pub(super) fn read_lpg_section_into(
    source: &dyn SectionSource,
    backward_edges: bool,
    values: Values<'_>,
    history_from: Option<EpochId>,
) -> Result<(u32, Vec<LoadedGraph>)> {
    let version = source.section_version();
    let meta = read_meta(source)?;
    let data = &source.chunks()[..source.chunks().len() - 1];

    let mut loading: Vec<Loading> = Vec::with_capacity(meta.graphs.len());
    for (meta_index, graph) in meta.graphs.iter().enumerate() {
        let inner = graph.empty(backward_edges)?;
        loading.push(Loading {
            meta_index,
            inner,
            adjacency: [BTreeMap::new(), BTreeMap::new()],
            last_list: [None, None],
            endless: Vec::new(),
            deleted_nodes: Vec::new(),
            deleted_edges: Vec::new(),
            node_groups: BTreeMap::new(),
            edge_groups: BTreeMap::new(),
            history: LoadedHistory::default(),
            refs: BTreeMap::new(),
            group_refs: BTreeMap::new(),
            history_groups: BTreeSet::new(),
            deleted_parts: BTreeSet::new(),
        });
    }
    // Of each graph, where the version has them.
    let mut streams = Vec::with_capacity(meta.graphs.len());
    for graph in &meta.graphs {
        streams.push(if version == LPG_SECTION_VERSION {
            Some(read_streams(source, graph, meta.caps)?)
        } else {
            None
        });
    }
    // What a check holds meanwhile.
    let mut held = match values {
        Values::Checked(Some(memory)) => Some(memory.empty_grant(MemoryRegion::GraphStorage)),
        _ => None,
    };
    // Per graph and direction: the entries of the last list so far.
    let mut entries_so_far: FxHashMap<(u32, u8), usize> = FxHashMap::default();
    let mut directory = Directory::new(version, &meta, data);
    let mut index = 0;
    while index < data.len() {
        let chunk = &data[index];
        let refuse = |what: String| Error::corruption(format!("{}: {what}", place(index, chunk)));
        let Some(Placed {
            graph: graph_at,
            node_table,
            file_group,
            piece,
            next,
        }) = directory.check(index, |graph| &loading[graph].inner)?
        else {
            index += 1;
            continue;
        };
        let graph = &mut loading[graph_at];
        let end = chunk.row_start + u64::from(chunk.row_count);
        let bytes = source.fetch(index)?;
        // Where the chunk is, for a part read back from it later; `None`
        // for a source that is not a file's image.
        let file = source.place(index).map(|place| ChunkRef {
            meta: *chunk,
            place,
        });
        if chunk.kind == ChunkKind::History {
            graph.note(node_table, chunk, PartKind::Whole, file);
            for group in store_groups(chunk) {
                graph.history_groups.insert((node_table, group));
            }
            let before = graph.history.lengths();
            graph
                .read_history(chunk, &bytes, meta.epoch)
                .map_err(refuse)?;
            if let Some(held) = &mut held {
                held.grow_forced(graph.history.bytes_since(before));
            }
            index = next;
            continue;
        }
        let held_before = held.as_ref().map_or(0, |_| graph.held_by(chunk));

        match chunk.namespace {
            ChunkNamespace::NodeStructure => {
                graph.note(true, chunk, PartKind::Versions, file);
                let rows = true_rows(&bytes, chunk).map_err(refuse)?;
                *graph.node_groups.entry(file_group).or_default() +=
                    u32::try_from(rows.len()).unwrap_or(u32::MAX);
                for id in rows {
                    let (group, row) = locate(id);
                    graph
                        .inner
                        .nodes
                        .entry(group)
                        .or_insert_with(|| super::NodeGroup::new(group))
                        .versions_mut()
                        .map_err(Missing::unexpected)?
                        .set_always(row);
                }
            }
            ChunkNamespace::NodeLabels => {
                graph.note(true, chunk, PartKind::Label(chunk.column_id), file);
                for id in true_rows(&bytes, chunk).map_err(refuse)? {
                    let Some((group, row)) =
                        graph.inner.node_mut(id).map_err(Missing::unexpected)?
                    else {
                        return Err(refuse(format!("row {id} is no node of its group")));
                    };
                    group
                        .label_mut(chunk.column_id)
                        .map_err(Missing::unexpected)?
                        .set(row);
                }
            }
            ChunkNamespace::NodeProperties | ChunkNamespace::EdgeProperties => {
                let decoded = decode_column_chunk_bytes(&bytes, chunk.codec, chunk.row_count)
                    .map_err(|error| refuse(error.to_string()))?;
                if decoded.epochs.is_some() {
                    return Err(refuse("epochs, which no version writes yet".to_string()));
                }
                // A chunk inside one of the store's row groups stays as
                // its bytes until the column's first use; one across two
                // (caps below the store's group) is decoded here.
                let (group, first_row) = locate(chunk.row_start);
                let kept = matches!(values, Values::Kept(_));
                let cold = kept && locate(end - 1).0 == group;
                if !kept
                    && let Some(Ok(Streams { zones, .. })) = &streams[graph_at]
                    && let Some(zone) = zones.get(chunk)
                {
                    super::column::check_bounds(chunk, &bytes, &decoded.values, &zone.bounds)
                        .map_err(refuse)?;
                }
                // What a thaw of the chunk takes, from this decode.
                // The chunk itself is its part (`ColdChunk::file`); a group
                // read as one reads it too.
                graph.note_group(node_table, chunk, file);
                let decoded_bytes = if cold {
                    super::column::decoded_size(first_row, &decoded.values)
                } else {
                    0
                };
                for (offset, value) in decoded.values {
                    let id = chunk.row_start + u64::from(offset);
                    if value.is_null() {
                        return Err(refuse(format!(
                            "row {id} holds a null, which is not written"
                        )));
                    }
                    let columns = if node_table {
                        graph
                            .inner
                            .node_mut(id)
                            .map_err(Missing::unexpected)?
                            .map(|(group, row)| (&mut group.columns, row))
                    } else {
                        graph
                            .inner
                            .edge_mut(id)
                            .map_err(Missing::unexpected)?
                            .map(|(group, row)| (&mut group.columns, row))
                    };
                    let Some((columns, row)) = columns else {
                        return Err(refuse(format!("row {id} is no node or edge of its group")));
                    };
                    if kept && !cold {
                        columns
                            .set(chunk.column_id, row, &value)
                            .map_err(|missing| refuse(missing.to_string()))?;
                    }
                }
                if let Values::Kept(memory) = values
                    && cold
                {
                    let table = if node_table {
                        grafeo_common::change::Table::Nodes
                    } else {
                        grafeo_common::change::Table::Edges
                    };
                    let thaws = graph.inner.account.sink(table);
                    let columns = if node_table {
                        graph
                            .inner
                            .nodes
                            .get_mut(&group)
                            .map(|group| &mut group.columns)
                    } else {
                        graph
                            .inner
                            .edges
                            .get_mut(&group)
                            .map(|group| &mut group.columns)
                    };
                    // The rows were checked above: their group is there.
                    let Some(columns) = columns else {
                        return Err(refuse(format!("group {group} holds no rows")));
                    };
                    columns.add_cold_reporting(
                        chunk.column_id,
                        first_row,
                        chunk.row_count,
                        chunk.codec,
                        super::account::granted_chunk(bytes, memory),
                        Some(thaws),
                        decoded_bytes,
                        file,
                    );
                }
            }
            ChunkNamespace::NodeDeletes | ChunkNamespace::EdgeDeletes => {
                let rows = true_rows(&bytes, chunk).map_err(refuse)?;
                if rows.first() != Some(&chunk.row_start) || rows.last() != Some(&(end - 1)) {
                    return Err(refuse(
                        "a delete chunk runs from its first to its last deleted row".to_string(),
                    ));
                }
                for id in &rows {
                    let exists = if node_table {
                        graph
                            .inner
                            .node(*id)
                            .map_err(Missing::unexpected)?
                            .is_some()
                    } else {
                        graph
                            .inner
                            .edge(*id)
                            .map_err(Missing::unexpected)?
                            .is_some()
                    };
                    if !exists {
                        return Err(refuse(format!("row {id} is no node or edge of its group")));
                    }
                }
                if node_table {
                    graph.deleted_nodes.extend(rows);
                } else {
                    graph.deleted_edges.extend(rows);
                }
            }
            ChunkNamespace::EdgeStructure => {
                graph.note(false, chunk, PartKind::Versions, file);
                let sources = id_rows(&bytes, chunk).map_err(refuse)?;
                let mut partners = Vec::with_capacity(2);
                for (step, column_id) in [(1, COLUMN_TARGET), (2, COLUMN_EDGE_TYPE)] {
                    let partner = &data[index + step];
                    let partner_file = source.place(index + step).map(|place| ChunkRef {
                        meta: *partner,
                        place,
                    });
                    graph.note(false, partner, PartKind::Ends, partner_file);
                    let rows = id_rows(&source.fetch(index + step)?, partner).map_err(|what| {
                        Error::corruption(format!("{}: {what}", place(index + step, partner)))
                    })?;
                    if rows
                        .iter()
                        .map(|(id, _)| id)
                        .ne(sources.iter().map(|(id, _)| id))
                    {
                        return Err(refuse(format!(
                            "column {column_id} holds other rows than the sources"
                        )));
                    }
                    partners.push(rows);
                }
                *graph.edge_groups.entry(file_group).or_default() +=
                    u32::try_from(sources.len()).unwrap_or(u32::MAX);
                for (at, (id, src)) in sources.iter().enumerate() {
                    let (dst, edge_type) = (partners[0][at].1, partners[1][at].1);
                    let Some(edge_type) = u32::try_from(edge_type)
                        .ok()
                        .filter(|edge_type| graph.inner.edge_types.get_name(*edge_type).is_some())
                    else {
                        return Err(refuse(format!(
                            "edge {id} has type {edge_type}, which is not in the dictionary"
                        )));
                    };
                    if graph
                        .inner
                        .node(*src)
                        .map_err(Missing::unexpected)?
                        .is_none()
                        || graph
                            .inner
                            .node(dst)
                            .map_err(Missing::unexpected)?
                            .is_none()
                    {
                        graph.endless.push((*id, index));
                    }
                    let (group, row) = locate(*id);
                    let group = graph
                        .inner
                        .edges
                        .entry(group)
                        .or_insert_with(|| super::EdgeGroup::new(group));
                    group
                        .versions_mut()
                        .map_err(Missing::unexpected)?
                        .set_always(row);
                    group
                        .set_ends(row, *src, dst, edge_type)
                        .map_err(Missing::unexpected)?;
                }
            }
            ChunkNamespace::OutgoingAdjacency | ChunkNamespace::IncomingAdjacency => {
                let direction = usize::from(chunk.namespace == ChunkNamespace::IncomingAdjacency);
                graph.note(
                    true,
                    chunk,
                    PartKind::Adjacency {
                        outgoing: direction == 0,
                    },
                    file,
                );
                let decoded = adjacency_chunk::decode(&bytes, chunk.row_count, meta.caps.max_rows)
                    .map_err(|error| error.wrapped(place(index, chunk)))?;
                let key = (chunk.graph_id, chunk.namespace.to_byte());
                if piece {
                    let entries = entries_so_far.entry(key).or_default();
                    if decoded.first_entry as usize != *entries {
                        return Err(refuse(format!(
                            "piece {} from entry {} does not continue its list of {entries}",
                            chunk.column_id, decoded.first_entry
                        )));
                    }
                    let list = &decoded.lists[0];
                    // A piece follows its list's first chunk (checked above).
                    let Some(whole) = graph.last_list[direction]
                        .and_then(|group| graph.adjacency[direction].get_mut(&group))
                    else {
                        return Err(refuse("a piece without its list's first chunk".to_string()));
                    };
                    if whole
                        .last_sorted()
                        .is_some_and(|last| list.first().is_some_and(|first| last >= first))
                    {
                        return Err(refuse(
                            "a piece that does not sort after the piece before it".to_string(),
                        ));
                    }
                    *entries += list.len();
                    whole.extend_last_sorted(list.iter().copied());
                } else {
                    if decoded.first_entry != 0 {
                        return Err(refuse(format!(
                            "a first chunk from entry {}",
                            decoded.first_entry
                        )));
                    }
                    entries_so_far.insert(key, decoded.lists.first().map_or(0, Vec::len));
                    for (offset, list) in decoded.lists.into_iter().enumerate() {
                        if list.is_empty() {
                            continue;
                        }
                        let id = chunk.row_start + offset as u64;
                        if graph.inner.node(id).map_err(Missing::unexpected)?.is_none() {
                            return Err(refuse(format!("row {id} is no node of its group")));
                        }
                        let (group, row) = locate(id);
                        // The lists of a direction come in row order, so the
                        // group before is complete: it gives back the room
                        // its lists grew past.
                        if let Some(before) =
                            graph.last_list[direction].filter(|before| *before != group)
                            && let Some(complete) = graph.adjacency[direction].get_mut(&before)
                        {
                            let before = complete.heap_bytes();
                            complete.shrink_to_fit();
                            if let Some(held) = &mut held {
                                held.shrink(before - complete.heap_bytes());
                            }
                        }
                        graph.last_list[direction] = Some(group);
                        graph.adjacency[direction]
                            .entry(group)
                            .or_default()
                            .push_sorted(row, list.iter().copied());
                    }
                }
            }
            _ => unreachable!("refused above"),
        }
        if let Some(held) = &mut held {
            held.grow_forced(graph.held_by(chunk).saturating_sub(held_before));
        }
        index = next;
    }

    let mut graphs = Vec::with_capacity(loading.len());
    for mut graph in loading {
        let graph_meta = &meta.graphs[graph.meta_index];
        let refuse = |what: String| {
            Error::corruption(format!("LPG section, graph {}: {what}", graph_meta.id))
        };
        let read: Vec<(u64, u32)> = graph
            .node_groups
            .iter()
            .map(|(group, rows)| (*group, *rows))
            .collect();
        if read != graph_meta.node_groups {
            return Err(refuse(format!(
                "its node row groups hold {read:?}, where the metadata counts {:?}",
                graph_meta.node_groups
            )));
        }
        let read: Vec<(u64, u32)> = graph
            .edge_groups
            .iter()
            .map(|(group, rows)| (*group, *rows))
            .collect();
        if read != graph_meta.edge_groups {
            return Err(refuse(format!(
                "its edge row groups hold {read:?}, where the metadata counts {:?}",
                graph_meta.edge_groups
            )));
        }

        let written = graph_meta.adjacency_written;
        let left_out = graph.check_adjacency(
            graph_meta,
            data,
            history_from.map_or(meta.epoch, |from| from.as_u64()),
        )?;
        // No writer of version 5 leaves a deleted edge there in part.
        if version == LPG_SECTION_VERSION && !left_out.is_empty() {
            let LeftOut {
                edges,
                entries,
                restored,
            } = left_out;
            return Err(refuse(format!(
                "it holds deleted edges in part: {edges} edges without one of their entries, \
                 {entries} entries without their edge, {restored} entries to put back"
            )));
        }
        let keeps_incoming = graph.inner.keeps_incoming();
        // Before a direction goes that the store does not keep.
        let listed = matches!(values, Values::Checked(_))
            .then(|| SavedLists::of(graph.adjacency.each_ref().map(BTreeMap::values)));
        for (direction, groups) in std::mem::take(&mut graph.adjacency).into_iter().enumerate() {
            // The incoming lists of a store that keeps none are dropped,
            // once checked.
            if direction == 1 && !keeps_incoming {
                continue;
            }
            for (group, mut adjacency) in groups {
                // Every list's node was checked to be a node of the graph.
                let Some(group) = graph.inner.nodes.get_mut(&group) else {
                    return Err(Error::corruption(format!(
                        "LPG section: adjacency of group {group}, which holds no nodes"
                    )));
                };
                adjacency.shrink_to_fit();
                *group
                    .adjacency_mut(direction == 0)
                    .map_err(Missing::unexpected)? = adjacency;
            }
        }
        // What the file lacks of the adjacency the store keeps (a file
        // written without adjacency, or without the incoming one): built
        // from the edge table, outgoing then incoming.
        let build = [
            !written.holds(true),
            keeps_incoming && !written.holds(false),
        ];
        if build.contains(&true) {
            let mut edges: Vec<(u64, (u64, u64, u32))> = Vec::new();
            for (index, group) in graph.inner.edge_groups() {
                for (row, _) in group.versions().map_err(Missing::unexpected)?.rows() {
                    edges.push((
                        index * ROWS_PER_GROUP + row as u64,
                        group.ends(row).map_err(Missing::unexpected)?,
                    ));
                }
            }
            for (edge, (src, dst, edge_type)) in edges {
                for (node, other, outgoing) in [(src, dst, true), (dst, src, false)] {
                    if !build[usize::from(!outgoing)] {
                        continue;
                    }
                    let (group, row) = locate(node);
                    // Every edge's ends were checked to be nodes of the graph.
                    let Some(group) = graph.inner.nodes.get_mut(&group) else {
                        return Err(Error::corruption(format!(
                            "LPG section: edge {edge} ends at node {node}, which is no node"
                        )));
                    };
                    group
                        .adjacency_mut(outgoing)
                        .map_err(Missing::unexpected)?
                        .push(
                            row,
                            Adjacent {
                                edge_type,
                                other,
                                edge,
                            },
                        );
                }
            }
            for group in graph.inner.nodes.values_mut() {
                for (direction, built) in build.iter().enumerate() {
                    if *built {
                        group
                            .adjacency_mut(direction == 0)
                            .map_err(Missing::unexpected)?
                            .merge();
                    }
                }
            }
        }

        // The rows deleted since their group was written: edges first.
        for edge in std::mem::take(&mut graph.deleted_edges) {
            // What the delete changes, before it: the edge group's versions
            // and its ends' adjacency.
            if let Some((group, row)) = graph.inner.edge(edge).map_err(Missing::unexpected)? {
                let (src, dst, _) = group.ends(row).map_err(Missing::unexpected)?;
                graph
                    .deleted_parts
                    .insert((false, locate(edge).0, PartKind::Versions));
                for (node, _, outgoing) in graph.inner.kept_ends(src, dst) {
                    graph.deleted_parts.insert((
                        true,
                        locate(node).0,
                        PartKind::Adjacency { outgoing },
                    ));
                }
            }
            graph
                .inner
                .remove_edge_row(edge)
                .map_err(|error| refuse(error.to_string()))?;
        }
        for node in std::mem::take(&mut graph.deleted_nodes) {
            if graph
                .inner
                .sees_an_edge_of(node, Read::At(0))
                .map_err(Missing::unexpected)?
            {
                return Err(refuse(format!(
                    "node {node} is deleted, an edge of it is not"
                )));
            }
            if let Some((group, row)) = graph.inner.node_mut(node).map_err(Missing::unexpected)? {
                // What the delete changes: the versions and the labels the
                // row had (it has no edges, so its adjacency stays).
                let index = locate(node).0;
                graph
                    .deleted_parts
                    .insert((true, index, PartKind::Versions));
                for label in super::kept_label_ids(&group.labels, row) {
                    graph
                        .deleted_parts
                        .insert((true, index, PartKind::Label(label)));
                }
                group.remove(row).map_err(Missing::unexpected)?;
            }
        }

        // The versions and chains of the history, once every row is in.
        let history = std::mem::take(&mut graph.history);
        let kept_history = !history.is_empty();
        history.apply(&mut graph.inner).map_err(refuse)?;
        if kept_history {
            graph.inner.relist();
            // Every edge the history has deleted: a file of an earlier release
            // can hold one from before its history's start.
            graph.inner.image_history = Some(0);
        }

        // Each part's chunks, for a read back from the file (#713).
        graph.give_refs();

        // The counts of what a reader at the section's epoch sees.
        let at = Read::At(meta.epoch);
        let mut counts = Counts::default();
        for group in graph.inner.nodes.keys() {
            let counted = graph.inner.count_nodes(*group, at, &mut counts);
            counted.map_err(Missing::unexpected)?;
        }
        for group in graph.inner.edges.keys() {
            let counted = graph.inner.count_edges(*group, at, &mut counts);
            counted.map_err(Missing::unexpected)?;
        }
        graph.inner.counts = counts;
        let mut damaged_streams = None;
        match streams[graph.meta_index].take() {
            Some(Ok(Streams {
                counts: saved,
                lists,
                ..
            })) => {
                let lists = lists.sums();
                if let Some(listed) = listed.filter(|listed| *listed != lists) {
                    return Err(refuse(format!(
                        "its list lengths stream says {lists:?}, where its adjacency is {listed:?}"
                    )));
                }
                // Counted with the rest of the graph below (`store_of`).
                graph.inner.saved_lists = lists;
                let counted = graph.inner.saved_counts(&graph.inner.counts);
                if matches!(values, Values::Checked(_)) && !saved.same_rows(&counted) {
                    return Err(refuse(format!(
                        "its counts stream says {saved:?}, where its rows are {counted:?}"
                    )));
                }
                graph.inner.indexes.set_saved_distinct(&saved);
            }
            Some(Err(error)) => damaged_streams = Some(error),
            None => {}
        }

        let store = store_of(graph.inner, graph_meta, meta.epoch);
        graphs.push(LoadedGraph {
            id: graph_meta.id,
            name: graph_meta.name.clone(),
            store,
            left_out,
            damaged_streams,
        });
    }
    Ok((meta.next_graph_id, graphs))
}

/// The store of `inner`, the graph `meta` describes at `epoch`.
fn store_of(mut inner: Inner, meta: &GraphMeta, epoch: u64) -> RowGroupStore {
    let store = RowGroupStore::default();
    if !inner.listed.is_empty() {
        store.note_listed();
    }
    // The load bypasses `apply`: its account is one walk of what it
    // loaded (C22).
    inner.recount();
    *store.inner.write() = inner;
    store
        .next_node_id
        .store(meta.next_node_id, Ordering::Release);
    store
        .next_edge_id
        .store(meta.next_edge_id, Ordering::Release);
    store.epoch.store(epoch, Ordering::Release);
    store
}

// ── The section of a database file ──────────────────────────────────

/// The row-group store's `LPG_STORE` section (version 5) in a `.grafeo`
/// container: it writes a
/// root and its named graphs (see [`RowGroupStore::write_section_at`]) and
/// reads them back into its root ([`RowGroupStore::read_section`]).
///
/// A checkpoint builds it with the epoch it records ([`at`](Self::at)) while
/// it holds commits off: every commit it holds is stamped at or before that
/// epoch, and the section holds the committed state at it, with nothing a
/// transaction still open wrote. No committed copy and no change sets of
/// open transactions are needed, as the writer reads each row as a reader
/// at the epoch does.
///
/// The section holds data only: the indexes are the catalog's, which the
/// loader builds from the rows once the section is read.
pub struct RowGroupStoreSection {
    store: Arc<RowGroupStore>,
    /// The checkpoint's snapshot to write, which sets the epoch and the
    /// history (see [`from_snapshot`](Self::from_snapshot)).
    snapshot: Option<Arc<CheckpointSnapshot>>,
    /// The epoch to write at; `None`: the latest any graph reached.
    epoch: Option<EpochId>,
    /// The epoch the history it writes or reads starts at; `None`: no
    /// history.
    history_from: Option<EpochId>,
    /// What the read left out of the store.
    left_out: LeftOut,
    caps: ChunkCaps,
    dirty: AtomicBool,
    /// Of the section it read last.
    damaged_streams: Vec<DamagedStreams>,
}

impl RowGroupStoreSection {
    /// The section of `store`, a root, writing chunks of at most
    /// [`ChunkCaps::current`] (the caps a test set on this thread, or the
    /// default ones) at the latest epoch any of its graphs reached.
    #[must_use]
    pub fn new(store: Arc<RowGroupStore>) -> Self {
        Self::with_caps(store, ChunkCaps::current())
    }

    /// The section of `store`, a root, writing chunks of at most `caps`.
    #[must_use]
    pub fn with_caps(store: Arc<RowGroupStore>, caps: ChunkCaps) -> Self {
        Self {
            store,
            snapshot: None,
            epoch: None,
            history_from: None,
            left_out: LeftOut::default(),
            caps,
            dirty: AtomicBool::new(false),
            damaged_streams: Vec::new(),
        }
    }

    /// The section a checkpoint writes from `snapshot`, which it took of
    /// `store` and its named graphs while it held commits off (see
    /// [`CheckpointSnapshot`] and [`write_lpg_snapshot`]), with chunks of at
    /// most [`ChunkCaps::current`].
    #[must_use]
    pub fn from_snapshot(store: Arc<RowGroupStore>, snapshot: Arc<CheckpointSnapshot>) -> Self {
        Self {
            epoch: Some(snapshot.epoch()),
            snapshot: Some(snapshot),
            ..Self::new(store)
        }
    }

    /// Writes the committed state at `epoch` (see
    /// [`RowGroupStore::write_section_at`]).
    #[must_use]
    pub fn at(mut self, epoch: EpochId) -> Self {
        self.epoch = Some(epoch);
        self
    }

    /// Writes the history from `from` too, with the epoch [`at`](Self::at)
    /// gave (see [`RowGroupStore::write_section_with_history`]): a
    /// checkpoint of a database that keeps history passes the start of its
    /// retention window. An open passes the start the file records, as what
    /// the section reads holds it.
    #[must_use]
    pub fn with_history_from(mut self, from: EpochId) -> Self {
        self.history_from = Some(from);
        self
    }

    /// What the read left out of the store (see [`LeftOut`]).
    #[must_use]
    pub fn left_out(&self) -> LeftOut {
        self.left_out
    }

    /// The root store it writes and reads into.
    #[must_use]
    pub fn store(&self) -> &Arc<RowGroupStore> {
        &self.store
    }

    /// The graphs whose counts or bounds of values were damaged in the section
    /// it read (see [`DamagedStreams`]).
    #[must_use]
    pub fn damaged_streams(&self) -> &[DamagedStreams] {
        &self.damaged_streams
    }
}

impl Section for RowGroupStoreSection {
    fn section_type(&self) -> SectionType {
        SectionType::LpgStore
    }

    fn version(&self) -> u8 {
        LPG_SECTION_VERSION
    }

    /// It has no form as one blob: it is written as chunks
    /// ([`write_to`](Section::write_to)).
    fn serialize(&self) -> Result<Vec<u8>> {
        Err(Error::Internal(
            "the row-group LPG section (version 5) is written as chunks, not as one blob"
                .to_string(),
        ))
    }

    /// Migrates the LPG section of 0.5.x, the block layout `data`, into the
    /// root and its named graphs, every row through the replay writer (see
    /// [`LoadTarget`](crate::graph::load::LoadTarget)).
    fn deserialize(&mut self, data: &[u8]) -> Result<()> {
        crate::graph::lpg::load_0_5_blocks(&*self.store, data)
    }

    fn write_to(&self, sink: &mut dyn SectionSink) -> Result<()> {
        if let Some(snapshot) = &self.snapshot {
            return write_lpg_snapshot(snapshot, self.caps, sink);
        }
        match self.epoch {
            Some(epoch) => {
                self.store
                    .write_section_with_history(epoch, self.history_from, self.caps, sink)
            }
            None => self.store.write_section(self.caps, sink),
        }
    }

    /// Reads the chunks of version 4 or 5 into the root (see
    /// [`RowGroupStore::read_section`]), and migrates the sections earlier
    /// releases wrote: the chunks of version 3 (0.6.0-beta.1, read by the
    /// reader of `graph::lpg`), and the one raw chunk of 0.5.x
    /// ([`deserialize`](Section::deserialize)). A migrated section's rows
    /// come in through the replay writer, its dictionaries and ids as the
    /// file holds them, and the versions they were stamped with collapse
    /// once each graph is in, so the root holds what a section of version 5
    /// with the same rows would load; the older versions a temporal file
    /// keeps are dropped: the history of a migrated file starts at its
    /// epoch.
    ///
    /// # Errors
    ///
    /// [`Error::Serialization`] for a section of another version;
    /// [`Error::Corruption`] for chunks the reader refuses.
    fn read_from(&mut self, source: &dyn SectionSource) -> Result<()> {
        if let Some(bytes) = legacy_bytes(source)? {
            return self.deserialize(&bytes);
        }
        if source.section_version() == crate::graph::lpg::LPG_SECTION_VERSION_3 {
            return crate::graph::lpg::read_version_3_chunks(&*self.store, source);
        }
        (self.left_out, self.damaged_streams) =
            self.store.read_section_from(source, self.history_from)?;
        Ok(())
    }

    fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    fn mark_clean(&self) {
        self.dirty.store(false, Ordering::Release);
    }

    /// The bytes the store's grants hold, its named graphs' with it: what the
    /// account counts, without a walk.
    fn memory_usage(&self) -> usize {
        self.store.granted_bytes()
    }
}

/// Asserts that each graph's streams in `source` say what its chunks hold:
/// the counts a whole read counts, of each property chunk the zone of the
/// values it decodes to, and the lengths of the lists a whole read finds.
#[cfg(test)]
pub(super) fn assert_streams(source: &dyn SectionSource, what: &str) {
    use crate::codec::column_chunk::decode_column_chunk_bytes;

    let chunks = source.chunks();
    let meta = decode_meta(&source.fetch(chunks.len() - 1).unwrap()).unwrap();
    let (_, graphs) = read_lpg_section(source).unwrap();
    for (graph, loaded) in meta.graphs.iter().zip(graphs) {
        let saved = read_streams(source, graph, meta.caps).unwrap();
        let Streams {
            counts: saved,
            zones,
            lists,
        } = saved.unwrap_or_else(|error| panic!("{what}: {error}"));
        let inner = loaded.store.inner.read();
        let found = [true, false].map(|outgoing| {
            let groups = inner.nodes.values().map(move |group| {
                let part = if outgoing {
                    &group.outgoing
                } else {
                    &group.incoming
                };
                part.get().expect("a whole read")
            });
            groups.collect::<Vec<_>>().into_iter()
        });
        if graph.adjacency_written == WrittenAdjacency::Both {
            assert_eq!(
                lists.sums(),
                SavedLists::of(found),
                "{what}: the list lengths"
            );
        }
        let counted = inner.saved_counts(&inner.counts);
        assert_eq!(
            (saved.nodes, saved.edges, &saved.labels, &saved.edge_types),
            (
                counted.nodes,
                counted.edges,
                &counted.labels,
                &counted.edge_types
            ),
            "{what}: the counts of {:?}",
            graph.name
        );
        for (index, chunk) in chunks.iter().enumerate() {
            if chunk.graph_id != graph.id || !Zones::has_entry(chunk) {
                continue;
            }
            let bytes = source.fetch(index).unwrap();
            let decoded = decode_column_chunk_bytes(&bytes, chunk.codec, chunk.row_count).unwrap();
            assert_eq!(
                zones.get(chunk),
                Some(&Zone::of(chunk, &decoded.values, &bytes).unwrap()),
                "{what}: the zone of {:?}",
                chunk.identity()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    use bytes::Bytes;
    use grafeo_common::storage::{
        ChunkCaps, ChunkKind, ChunkMeta, ChunkNamespace, SectionSink, SectionSource,
    };
    use grafeo_common::types::ReadView;
    use grafeo_common::types::{ArcStr, EdgeId, EpochId, NodeId, Value};
    use grafeo_common::utils::error::{Error, Result};

    use super::{
        COUNTS_STREAM, GraphToWrite, LISTS_STREAM, LPG_SECTION_VERSION, LPG_SECTION_VERSION_4,
        LeftOut, Values, WrittenAdjacency, ZONES_STREAM, assert_streams, check_lpg_section,
        decode_meta, encode_meta, is_stream, read_lpg_section, read_lpg_section_into,
        read_lpg_section_with_backward_edges, write_lpg_section, write_lpg_section_with_history,
    };
    use crate::codec::column_chunk::encode_column_chunk;
    use crate::graph::Direction;
    use crate::graph::apply::GraphBackend;
    use crate::graph::conformance::{
        LABELS, Reader, Rng, Tx, committed, counts, image, people, random_write,
    };
    use crate::graph::rowgroup::RowGroupStore;
    use crate::graph::rowgroup::checkpoint::tests::{Written, checkpoint_with, image_id};
    use crate::graph::traits::GraphStore;

    /// A section in memory: what a writer wrote, for a reader, open to
    /// tampering.
    #[derive(Default, Clone)]
    struct Chunks {
        metas: Vec<ChunkMeta>,
        bytes: Vec<Bytes>,
        version: u8,
    }

    impl SectionSink for Chunks {
        fn write_chunk(&mut self, meta: ChunkMeta, bytes: &[u8]) -> Result<()> {
            self.metas.push(meta);
            self.bytes.push(Bytes::copy_from_slice(bytes));
            Ok(())
        }
    }

    impl SectionSource for Chunks {
        fn chunks(&self) -> &[ChunkMeta] {
            &self.metas
        }

        fn fetch(&self, index: usize) -> Result<Bytes> {
            Ok(self.bytes[index].clone())
        }

        fn stored_length(&self, index: usize) -> Result<u64> {
            Ok(self.bytes[index].len() as u64)
        }

        fn section_version(&self) -> u8 {
            self.version
        }
    }

    impl Chunks {
        fn remove(&mut self, index: usize) {
            self.metas.remove(index);
            self.bytes.remove(index);
        }

        fn insert(&mut self, index: usize, meta: ChunkMeta, bytes: Vec<u8>) {
            self.metas.insert(index, meta);
            self.bytes.insert(index, Bytes::from(bytes));
        }

        fn position(&self, wanted: impl Fn(&ChunkMeta) -> bool) -> usize {
            self.metas.iter().position(wanted).expect("such a chunk")
        }
    }

    fn write(store: &RowGroupStore, caps: ChunkCaps) -> Chunks {
        let mut chunks = Chunks {
            version: LPG_SECTION_VERSION,
            ..Chunks::default()
        };
        let graphs = [GraphToWrite {
            id: 0,
            name: "",
            store,
        }];
        write_lpg_section(&graphs, 1, store.current_epoch(), caps, &mut chunks).unwrap();
        assert_streams(&chunks, "a written section");
        chunks
    }

    /// `chunks` as 0.6.0 to 0.6.3 wrote the section: version 4, without the
    /// three streams.
    fn as_version_4(chunks: &Chunks) -> Chunks {
        let mut older = chunks.clone();
        while let Some(index) = older.metas.iter().position(is_stream) {
            older.remove(index);
        }
        older.version = LPG_SECTION_VERSION_4;
        older
    }

    fn read(chunks: &Chunks) -> RowGroupStore {
        let (next_graph_id, mut graphs) = read_lpg_section(chunks).unwrap();
        assert_eq!((next_graph_id, graphs.len()), (1, 1));
        graphs.remove(0).store
    }

    /// Checks that `loaded` holds what `store` had committed: the data
    /// through every access path, the counts, the names, the epoch and ids.
    fn assert_same(loaded: &RowGroupStore, store: &RowGroupStore, what: &str) {
        let (found, expected) = (committed(loaded), committed(store));
        found.consistent(what).unwrap();
        assert_eq!(
            (&found.nodes, &found.edges),
            (&expected.nodes, &expected.edges),
            "{what}"
        );
        assert_eq!(
            counts(loaded, &LABELS),
            counts(store, &LABELS),
            "{what}: the counts"
        );
        assert_eq!(
            loaded.all_labels().unwrap(),
            store.all_labels().unwrap(),
            "{what}: the labels"
        );
        assert_eq!(
            loaded.all_edge_types().unwrap(),
            store.all_edge_types().unwrap(),
            "{what}: the edge types"
        );
        assert_eq!(
            loaded.current_epoch(),
            store.current_epoch(),
            "{what}: the epoch"
        );
        let next = |store: &RowGroupStore| {
            (
                store.reserve_node_ids(1).unwrap().start,
                store.reserve_edge_ids(1).unwrap().start,
            )
        };
        assert_eq!(next(loaded), next(store), "{what}: the next ids");
    }

    /// An empty store, the root of a new database, writes the smallest
    /// metadata a graph has (57 bytes for it), and reads back: the reader
    /// refused it, taking a graph to need 60 bytes.
    #[test]
    fn an_empty_store_round_trips() {
        let store = RowGroupStore::new();
        let chunks = write(&store, ChunkCaps::DEFAULT);
        assert_same(&read(&chunks), &store, "an empty store");
    }

    /// A store after a seeded workload of commits and rollbacks.
    fn workload(seed: u64) -> RowGroupStore {
        workload_on(RowGroupStore::new(), seed)
    }

    /// `store` after the seeded workload of [`workload`].
    fn workload_on(store: RowGroupStore, seed: u64) -> RowGroupStore {
        let mut rng = Rng::new(seed);
        for transaction in 0..14_u64 {
            let mut tx = Tx::begin(&store, 100 + transaction);
            for _ in 0..12 {
                random_write(&mut tx, &mut rng).unwrap();
            }
            if rng.below(4) == 0 {
                tx.roll_back().unwrap();
            } else {
                tx.commit().unwrap();
            }
        }
        store
    }

    /// What a checkpoint wrote reads back as the committed state, at the
    /// default caps and at caps that cut every table into many row groups
    /// and chunks; and the loaded store writes the same chunks again.
    #[test]
    fn a_seeded_workload_round_trips_at_every_cap() {
        for caps in [
            ChunkCaps::DEFAULT,
            ChunkCaps {
                max_rows: 3,
                max_bytes: 4_096,
            },
            ChunkCaps {
                max_rows: 7,
                max_bytes: 160,
            },
        ] {
            for seed in 1..=10 {
                let store = workload(seed);
                let chunks = write(&store, caps);
                let loaded = read(&chunks);
                let what = format!("seed {seed}, caps {caps:?}");
                // Before the comparison, which takes an id from each store.
                let again = write(&loaded, caps);
                assert_same(&loaded, &store, &what);
                assert!(
                    again.metas == chunks.metas && again.bytes == chunks.bytes,
                    "{what}: the loaded store writes the same chunks"
                );
            }
        }
    }

    /// The store a section of one graph loads into, keeping backward edges
    /// or not.
    fn read_keeping(chunks: &Chunks, backward_edges: bool) -> RowGroupStore {
        let (next_graph_id, mut graphs) =
            read_lpg_section_with_backward_edges(chunks, backward_edges).unwrap();
        assert_eq!((next_graph_id, graphs.len()), (1, 1));
        graphs.remove(0).store
    }

    /// The namespaces of a section's adjacency chunks, and its graph's
    /// adjacency byte.
    fn adjacency_of(chunks: &Chunks) -> (usize, usize, WrittenAdjacency) {
        let count = |namespace: ChunkNamespace| {
            chunks
                .metas
                .iter()
                .filter(|meta| meta.namespace == namespace)
                .count()
        };
        (
            count(ChunkNamespace::OutgoingAdjacency),
            count(ChunkNamespace::IncomingAdjacency),
            decode_meta(chunks.bytes.last().unwrap()).unwrap().graphs[0].adjacency_written,
        )
    }

    /// A store without backward edges (10b) checkpoints its outgoing
    /// adjacency only, and says so in the metadata (byte 2); the section
    /// reads back into such a store as the committed state, every incoming
    /// read included (the image checks them), with no incoming adjacency,
    /// and the loaded store writes the same chunks again. At the default
    /// caps and at caps that cut the tables into many row groups.
    #[test]
    fn a_store_without_backward_edges_checkpoints_no_incoming_adjacency() {
        for caps in [
            ChunkCaps::DEFAULT,
            ChunkCaps {
                max_rows: 3,
                max_bytes: 4_096,
            },
        ] {
            for seed in 1..=6 {
                let store = workload_on(RowGroupStore::with_backward_edges(false), seed);
                let chunks = write(&store, caps);
                let what = format!("seed {seed}, caps {caps:?}");
                let (outgoing, incoming, written) = adjacency_of(&chunks);
                assert_eq!(
                    outgoing > 0,
                    !committed(&store).edges.is_empty(),
                    "{what}: the outgoing adjacency is written"
                );
                assert_eq!(
                    (incoming, written),
                    (0, WrittenAdjacency::Outgoing),
                    "{what}"
                );
                let loaded = read_keeping(&chunks, false);
                assert!(!loaded.keeps_backward_edges(), "{what}");
                let again = write(&loaded, caps);
                assert_same(&loaded, &store, &what);
                assert_eq!(loaded.memory().incoming_bytes, 0, "{what}");
                assert!(
                    again.metas == chunks.metas && again.bytes == chunks.bytes,
                    "{what}: the loaded store writes the same chunks"
                );
            }
        }
    }

    /// The store decides the adjacency a section loads into (10b ruling): a
    /// section written with incoming adjacency loads into a store without
    /// backward edges with its incoming lists checked and dropped; one
    /// written without it loads into a store with backward edges with them
    /// built from the edge table, which then writes what a store that
    /// always kept them writes.
    #[test]
    fn the_store_decides_the_adjacency_a_section_loads() {
        for seed in 1..=6 {
            let what = format!("seed {seed}");
            let kept = workload(seed);
            let scanned = workload_on(RowGroupStore::with_backward_edges(false), seed);
            let (with_incoming, without_incoming) = (
                write(&kept, ChunkCaps::DEFAULT),
                write(&scanned, ChunkCaps::DEFAULT),
            );
            assert_eq!(adjacency_of(&with_incoming).2, WrittenAdjacency::Both);

            let dropped = read_keeping(&with_incoming, false);
            assert!(!dropped.keeps_backward_edges());
            let rewritten = write(&dropped, ChunkCaps::DEFAULT);
            assert_same(&dropped, &kept, &what);
            assert_eq!(dropped.memory().incoming_bytes, 0, "{what}: dropped");
            assert!(
                rewritten.metas == without_incoming.metas
                    && rewritten.bytes == without_incoming.bytes,
                "{what}: it writes what a store without backward edges writes"
            );

            let built = read_keeping(&without_incoming, true);
            assert!(built.keeps_backward_edges());
            let rewritten = write(&built, ChunkCaps::DEFAULT);
            // `assert_same` took an id of `kept`: compared with its twin.
            assert_same(&built, &scanned, &what);
            // The writer reads the incoming lists from the built adjacency.
            assert!(
                rewritten.metas == with_incoming.metas && rewritten.bytes == with_incoming.bytes,
                "{what}: it writes what a store that kept them writes"
            );
        }
    }

    /// The adjacency byte names none, both directions or the outgoing one
    /// only; any other byte is no adjacency the format knows.
    #[test]
    fn the_adjacency_byte_names_what_was_written() {
        for written in [
            WrittenAdjacency::None,
            WrittenAdjacency::Both,
            WrittenAdjacency::Outgoing,
        ] {
            assert_eq!(
                WrittenAdjacency::from_byte(written.to_byte()),
                Some(written)
            );
        }
        assert_eq!(
            [0, 1, 2]
                .map(|byte| WrittenAdjacency::from_byte(byte)
                    .map(|w| (w.holds(true), w.holds(false)))),
            [
                Some((false, false)),
                Some((true, true)),
                Some((true, false))
            ]
        );
        assert_eq!(WrittenAdjacency::from_byte(3), None);
    }

    /// After `collect` at the store's epoch, with no transaction open, the
    /// version info costs what a store loaded from its checkpoint holds: one
    /// bit per row, no stamps.
    #[test]
    fn after_collect_the_versions_cost_what_a_loaded_stores_do() {
        for seed in 1..=10 {
            let store = workload(seed);
            let flat = read(&write(&store, ChunkCaps::DEFAULT)).version_bytes();
            assert!(
                store.stamped_vectors() > 0,
                "seed {seed}: the workload stamped its vectors"
            );
            store.collect(store.current_epoch());
            assert_eq!(store.version_bytes(), flat, "seed {seed}");
            assert_same(
                &read(&write(&store, ChunkCaps::DEFAULT)),
                &store,
                "after it",
            );
        }
    }

    /// A checkpoint writes the committed state: what an open transaction
    /// created is not in it, and what it deleted still is.
    #[test]
    fn an_open_transactions_writes_are_not_in_the_section() {
        let store = RowGroupStore::new();
        let people = people(&store).unwrap();
        let before = committed(&store);
        let mut tx = Tx::begin(&store, 10);
        let jules = tx
            .create_node(&["Person"], &[("name", Value::from("Jules"))])
            .unwrap();
        tx.create_edge(jules, people.alix, "KNOWS", &[]).unwrap();
        tx.delete_edge(people.gus_mia).unwrap();
        tx.delete_node(people.mia).unwrap();
        let loaded = read(&write(&store, ChunkCaps::DEFAULT));
        let found = committed(&loaded);
        found.consistent("the loaded store").unwrap();
        assert_eq!((&found.nodes, &found.edges), (&before.nodes, &before.edges));
    }

    /// The labels and property keys of the section's label and property
    /// columns, by name.
    fn written_names(chunks: &Chunks) -> (Vec<String>, Vec<String>) {
        let meta = decode_meta(chunks.bytes.last().unwrap()).unwrap();
        let name = |names: &[(u32, String)], id: u32| {
            names
                .iter()
                .find(|(named, _)| *named == id)
                .map(|(_, name)| name.clone())
                .unwrap()
        };
        let mut labels = Vec::new();
        let mut keys = Vec::new();
        for chunk in &chunks.metas {
            match chunk.namespace {
                ChunkNamespace::NodeLabels => {
                    labels.push(name(&meta.graphs[0].labels.names, chunk.column_id));
                }
                ChunkNamespace::NodeProperties | ChunkNamespace::EdgeProperties => {
                    keys.push(name(&meta.graphs[0].keys.names, chunk.column_id));
                }
                _ => {}
            }
        }
        labels.sort();
        labels.dedup();
        keys.sort();
        keys.dedup();
        (labels, keys)
    }

    /// A checkpoint during an open write writes values and labels as they
    /// were committed: what the open transaction set, removed, added or took
    /// away is not in the section, on nodes and edges, nor a label or key
    /// only it wrote; after its commit the next checkpoint holds it all.
    #[test]
    fn an_open_transactions_values_and_labels_are_not_in_the_section() {
        let (store, [alix, gus, mia, vincent]) = four_people();
        let before = committed(&store);
        let mut tx = Tx::begin(&store, 20);
        tx.set_node(alix, "age", Value::Int64(88)).unwrap();
        tx.set_node(vincent, "nickname", Value::from("Vince"))
            .unwrap();
        tx.remove_node_value(gus, "name").unwrap();
        tx.add_label(mia, "Traveller").unwrap();
        tx.remove_label(gus, "Employee").unwrap();
        tx.set_edge(EdgeId::new(0), "since", Value::Int64(2030))
            .unwrap();
        tx.remove_edge_value(EdgeId::new(1), "since").unwrap();

        let chunks = write(&store, ChunkCaps::DEFAULT);
        let loaded = read(&chunks);
        let found = committed(&loaded);
        found.consistent("the loaded store").unwrap();
        assert_eq!((&found.nodes, &found.edges), (&before.nodes, &before.edges));
        let (labels, keys) = written_names(&chunks);
        assert_eq!(labels, ["Employee", "Person"], "no Traveller column");
        assert_eq!(keys, ["age", "city", "name", "since"], "no nickname column");
        assert_eq!(
            counts(&loaded, &LABELS),
            counts(&store, &LABELS),
            "the counts of the committed state"
        );

        tx.commit().unwrap();
        assert_same(
            &read(&write(&store, ChunkCaps::DEFAULT)),
            &store,
            "after the commit",
        );
    }

    /// A checkpoint at an epoch before the last commit writes what a reader
    /// at that epoch sees: the creates, deletes, values and labels of the
    /// later commit are not in it, though its versions are still chained.
    #[test]
    fn a_checkpoint_at_an_earlier_epoch_writes_what_a_reader_then_saw() {
        use crate::graph::conformance::{Reader, image};

        let (store, [alix, gus, mia, _]) = four_people();
        let earlier = store.current_epoch();
        let then = image(&store, Reader::At(earlier));
        let mut tx = Tx::begin(&store, 20);
        tx.set_node(alix, "age", Value::Int64(88)).unwrap();
        tx.add_label(alix, "Traveller").unwrap();
        tx.remove_label(gus, "Employee").unwrap();
        tx.delete_edge(EdgeId::new(1)).unwrap();
        tx.delete_node(mia).unwrap();
        let jules = tx
            .create_node(&["Person"], &[("name", Value::from("Jules"))])
            .unwrap();
        tx.create_edge(jules, alix, "KNOWS", &[]).unwrap();
        tx.commit().unwrap();
        assert!(
            store.update_nodes() > 0,
            "the commit's versions are chained"
        );

        let mut chunks = Chunks {
            version: LPG_SECTION_VERSION,
            ..Chunks::default()
        };
        let graphs = [GraphToWrite {
            id: 0,
            name: "",
            store: &store,
        }];
        write_lpg_section(&graphs, 1, earlier, ChunkCaps::DEFAULT, &mut chunks).unwrap();
        let loaded = read(&chunks);
        let found = committed(&loaded);
        found.consistent("the loaded store").unwrap();
        assert_eq!((&found.nodes, &found.edges), (&then.nodes, &then.edges));
        assert_eq!(loaded.current_epoch(), earlier, "the section's epoch");
        assert_eq!(
            (
                loaded.node_count(ReadView::latest()).unwrap(),
                loaded.edge_count(ReadView::latest()).unwrap()
            ),
            (then.nodes.len(), then.edges.len())
        );
    }

    /// The section of a database file writes its root at the epoch it was
    /// given, as the container holds sections, and reads it back into a
    /// root; it refuses bytes that are no 0.5.x section and has no form as
    /// one blob.
    #[test]
    fn the_file_section_writes_at_its_epoch_and_reads_into_a_root() {
        use std::sync::Arc;

        use grafeo_common::storage::{ImageSource, MemoryImage, Section, SectionType};
        use grafeo_common::types::ReadView;

        use super::RowGroupStoreSection;

        let (store, [alix, ..]) = four_people();
        let store = Arc::new(store);
        let earlier = store.current_epoch();
        let mut tx = Tx::begin(&*store, 20);
        tx.set_node(alix, "age", Value::Int64(88)).unwrap();
        tx.commit().unwrap();

        let section =
            RowGroupStoreSection::with_caps(Arc::clone(&store), ChunkCaps::DEFAULT).at(earlier);
        assert_eq!(
            (section.section_type(), section.version()),
            (SectionType::LpgStore, LPG_SECTION_VERSION)
        );
        let mut image = MemoryImage::new();
        image
            .begin_section(section.section_type(), section.version())
            .unwrap();
        section.write_to(&mut image).unwrap();
        let root = Arc::new(RowGroupStore::new());
        RowGroupStoreSection::new(Arc::clone(&root))
            .read_from(&*image.section_source(SectionType::LpgStore).unwrap())
            .unwrap();
        assert_eq!(root.current_epoch(), earlier);
        assert_eq!(
            root.node_property(alix, "age", ReadView::committed(earlier))
                .unwrap(),
            Some(Value::Int64(19)),
            "Alix's age before the later commit"
        );
        assert_eq!(root.node_count(ReadView::latest()).unwrap(), 4);

        // A 0.5.x blob is migrated (see `load`); bytes that are none are
        // refused as damage, and load nothing.
        let legacy =
            MemoryImage::from_raw(vec![(SectionType::LpgStore, vec![1, 9, 8, 8])]).unwrap();
        let empty = Arc::new(RowGroupStore::new());
        let error = RowGroupStoreSection::new(Arc::clone(&empty))
            .read_from(&*legacy.section_source(SectionType::LpgStore).unwrap())
            .unwrap_err();
        assert!(matches!(error, Error::Corruption(_)), "{error}");
        assert_eq!(empty.node_count(ReadView::latest()).unwrap(), 0);
        assert!(section.serialize().is_err(), "no blob form");
    }

    /// Nodes in several of the store's row groups, with edges within and
    /// across them and a hub whose incoming list goes in pieces in a later
    /// group: the load builds each group's adjacency from its chunks as
    /// they come (#429), and the section reads back as the committed state,
    /// keeping backward edges or not, at the default caps and at caps that
    /// cut the tables into many chunks and the hub's list into pieces; and
    /// the loaded store that keeps backward edges writes the same chunks
    /// again.
    #[test]
    fn adjacency_in_several_row_groups_round_trips() {
        let build = || {
            let store = RowGroupStore::new();
            let mut tx = Tx::begin(&store, 10);
            let mut groups: Vec<Vec<NodeId>> = Vec::new();
            for group in 0..3 {
                if group > 0 {
                    // The next node starts the store's next row group.
                    store.reserve_node_ids(super::ROWS_PER_GROUP).unwrap();
                }
                groups.push(
                    (0..30)
                        .map(|_| tx.create_node(&["Person"], &[]).unwrap())
                        .collect(),
                );
            }
            let hub = groups[2][29];
            for (at, group) in groups.iter().enumerate() {
                for pair in group.windows(2) {
                    tx.create_edge(pair[0], pair[1], "KNOWS", &[]).unwrap();
                }
                let next = &groups[(at + 1) % groups.len()];
                tx.create_edge(group[0], next[3], "LIVES_IN", &[]).unwrap();
                for other in group {
                    if *other != hub {
                        tx.create_edge(*other, hub, "LIKES", &[]).unwrap();
                    }
                }
            }
            tx.commit().unwrap();
            (store, hub)
        };
        for caps in [
            ChunkCaps::DEFAULT,
            ChunkCaps {
                max_rows: 7,
                max_bytes: 256,
            },
        ] {
            for backward_edges in [true, false] {
                let what = format!("caps {caps:?}, backward edges {backward_edges}");
                // A store of its own each time: the comparison takes an id
                // from each store.
                let (store, hub) = build();
                let chunks = write(&store, caps);
                let loaded = read_keeping(&chunks, backward_edges);
                // A store without backward edges writes its outgoing lists
                // alone.
                if backward_edges {
                    let again = write(&loaded, caps);
                    assert!(
                        again.metas == chunks.metas && again.bytes == chunks.bytes,
                        "{what}: the loaded store writes the same chunks"
                    );
                }
                assert_same(&loaded, &store, &what);
                assert_eq!(
                    loaded
                        .edges(hub, Direction::Incoming, &[], ReadView::latest())
                        .unwrap()
                        .len(),
                    89 + 1,
                    "{what}: the hub's incoming edges"
                );
            }
        }
    }

    /// A node whose list fills a chunk alone is written in pieces with
    /// their own column ids, and reads back whole and sorted.
    #[test]
    fn a_long_adjacency_list_goes_in_pieces() {
        let store = RowGroupStore::new();
        let mut tx = Tx::begin(&store, 10);
        let hub = tx.create_node(&["City"], &[]).unwrap();
        let others: Vec<NodeId> = (0..40)
            .map(|_| tx.create_node(&["Person"], &[]).unwrap())
            .collect();
        for round in 0..12 {
            for other in &others {
                let edge_type = ["LIVES_IN", "KNOWS"][round % 2];
                tx.create_edge(*other, hub, edge_type, &[]).unwrap();
            }
        }
        tx.commit().unwrap();
        let caps = ChunkCaps {
            max_rows: 65_536,
            max_bytes: 512,
        };
        let chunks = write(&store, caps);
        let pieces: Vec<u32> = chunks
            .metas
            .iter()
            .filter(|meta| {
                meta.namespace == ChunkNamespace::IncomingAdjacency
                    && meta.row_start == hub.as_u64()
            })
            .map(|meta| meta.column_id)
            .collect();
        assert!(
            pieces.len() > 5,
            "the hub's 480 incoming edges take pieces: {pieces:?}"
        );
        let numbered: Vec<u32> = (0..u32::try_from(pieces.len()).unwrap()).collect();
        assert_eq!(pieces, numbered, "numbered from 0");
        let loaded = read(&chunks);
        assert_same(&loaded, &store, "pieces");
        assert_eq!(
            loaded
                .edges(hub, Direction::Incoming, &[], ReadView::latest())
                .unwrap()
                .len(),
            480
        );
        assert_eq!(
            loaded
                .edges(
                    hub,
                    Direction::Incoming,
                    &[ArcStr::from("KNOWS")],
                    ReadView::latest()
                )
                .unwrap()
                .len(),
            240
        );
    }

    /// A section whose metadata says adjacency was not written reads with
    /// adjacency built from the edge table.
    #[test]
    fn a_section_without_adjacency_is_rebuilt_from_the_edges() {
        let store = workload(3);
        let mut chunks = write(&store, ChunkCaps::DEFAULT);
        while let Some(index) = chunks
            .metas
            .iter()
            .position(|meta| meta.kind == ChunkKind::Adjacency)
        {
            chunks.remove(index);
        }
        let last = chunks.bytes.len() - 1;
        let mut meta = decode_meta(&chunks.bytes[last]).unwrap();
        meta.graphs[0].adjacency_written = WrittenAdjacency::None;
        chunks.bytes[last] = Bytes::from(encode_meta(&meta).unwrap());
        assert_same(&read(&chunks), &store, "rebuilt adjacency");
    }

    /// A loaded store keeps its property columns as the file's chunks until
    /// a write decodes one. Reads of every kind stay encoded, and writes
    /// preserve the column's other rows.
    #[test]
    fn loaded_columns_stay_encoded_until_a_write() {
        use grafeo_common::change::DataOp;
        use grafeo_common::types::{EpochId, PropertyKey};

        use crate::graph::apply::Writer;

        let (store, [alix, gus, mia, _]) = four_people();
        let loaded = read(&write(&store, ChunkCaps::DEFAULT));
        // The nodes' name, age and city, and the edges' since.
        assert_eq!(loaded.cold_columns(), 4, "nothing is decoded by the load");
        assert_eq!(
            (
                loaded.node_count(ReadView::latest()).unwrap(),
                loaded.edge_count(ReadView::latest()).unwrap()
            ),
            (4, 2)
        );
        assert_eq!(
            loaded
                .nodes_by_label("Person", ReadView::latest())
                .unwrap()
                .len(),
            4
        );
        assert_eq!(
            loaded
                .edges(gus, Direction::Outgoing, &[], ReadView::latest())
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            loaded.cold_columns(),
            4,
            "counts, labels and adjacency read no property column"
        );
        let cold_bytes = loaded.heap_bytes();

        assert_eq!(
            loaded
                .node_property(gus, "age", ReadView::latest())
                .unwrap(),
            Some(Value::Int64(3))
        );
        assert_eq!(loaded.cold_columns(), 4, "a scalar read stays encoded");
        assert_eq!(loaded.heap_bytes(), cold_bytes);

        let name = PropertyKey::new("name");
        assert_eq!(
            loaded
                .node_property(mia, name.as_str(), ReadView::latest())
                .unwrap(),
            Some(Value::from("Mia"))
        );
        assert_eq!(loaded.cold_columns(), 4, "a string read stays encoded");
        assert_eq!(loaded.heap_bytes(), cold_bytes);

        // A write to the cold age column: Alix's age changes, Gus keeps his.
        let op = DataOp::SetNodeProperty {
            id: alix,
            key: PropertyKey::new("age"),
            value: Value::Int64(88),
        };
        let epoch = EpochId::new(loaded.current_epoch().as_u64() + 1);
        loaded
            .apply(
                &op,
                Writer::Immediate {
                    epoch,
                    before_images: false,
                },
            )
            .unwrap();
        assert_eq!(
            loaded.cold_columns(),
            3,
            "the write decoded the age column alone"
        );
        let age = PropertyKey::new("age");
        assert_eq!(
            loaded
                .node_property(alix, age.as_str(), ReadView::latest())
                .unwrap(),
            Some(Value::Int64(88))
        );
        assert_eq!(
            loaded
                .node_property(gus, age.as_str(), ReadView::latest())
                .unwrap(),
            Some(Value::Int64(3))
        );

        // Whole entities read through the same point views.
        assert!(loaded.node(alix, ReadView::latest()).unwrap().is_some());
        assert!(
            loaded
                .edge(grafeo_common::types::EdgeId::new(0), ReadView::latest())
                .unwrap()
                .is_some()
        );
        assert_eq!(loaded.cold_columns(), 3, "whole entity reads stay encoded");
        assert!(
            loaded.heap_bytes() != cold_bytes,
            "the decoded column is counted"
        );
    }

    /// A transaction's write to a cold column thaws it (#412 decision Q9)
    /// and keeps the loaded value for every other reader until its commit,
    /// and for readers before the commit until a collect at its epoch.
    #[test]
    fn a_write_to_a_cold_column_keeps_the_loaded_value_for_other_readers() {
        use grafeo_common::types::{PropertyKey, ReadView};

        let (store, [alix, gus, ..]) = four_people();
        let age = PropertyKey::new("age");
        let (alix_age, gus_age) = (
            store
                .node_property(alix, age.as_str(), ReadView::latest())
                .unwrap(),
            store
                .node_property(gus, age.as_str(), ReadView::latest())
                .unwrap(),
        );
        assert!(alix_age.is_some());
        let loaded = read(&write(&store, ChunkCaps::DEFAULT));
        let before = ReadView::committed(loaded.current_epoch());
        let cold = loaded.cold_columns();

        let mut tx = Tx::begin(&loaded, 20);
        tx.set_node(alix, "age", Value::Int64(88)).unwrap();
        assert_eq!(
            loaded.cold_columns(),
            cold - 1,
            "the write thawed the column"
        );
        let own = ReadView::transaction(tx.id, tx.snapshot);
        assert_eq!(
            loaded.node_property(alix, "age", own).unwrap(),
            Some(Value::Int64(88))
        );
        assert_eq!(loaded.node_property(alix, "age", before).unwrap(), alix_age);
        assert_eq!(loaded.node_property(gus, "age", before).unwrap(), gus_age);

        let epoch = tx.commit().unwrap();
        let after = ReadView::committed(epoch);
        assert_eq!(loaded.node_property(alix, "age", before).unwrap(), alix_age);
        assert_eq!(
            loaded.node_property(alix, "age", after).unwrap(),
            Some(Value::Int64(88))
        );
        assert_eq!(loaded.update_nodes(), 1);
        loaded.collect(epoch);
        assert_eq!(loaded.update_nodes(), 0);
        assert_eq!(
            loaded.node_property(alix, "age", after).unwrap(),
            Some(Value::Int64(88))
        );
        assert_eq!(loaded.node_property(gus, "age", after).unwrap(), gus_age);
    }

    /// A bitmap chunk of `rows` (ids) in `namespace`, column `column`.
    fn bitmap(namespace: ChunkNamespace, column: u32, rows: &[u64]) -> (ChunkMeta, Vec<u8>) {
        let first = rows[0];
        let values: Vec<(u32, Value)> = rows
            .iter()
            .map(|row| (u32::try_from(row - first).unwrap(), Value::Bool(true)))
            .collect();
        let row_count = u32::try_from(rows[rows.len() - 1] - first + 1).unwrap();
        let (codec, bytes) = encode_column_chunk(row_count, &values, None).unwrap();
        (
            ChunkMeta::column(0, column, first, row_count, codec.to_byte()).in_namespace(namespace),
            bytes,
        )
    }

    /// Alix knows Gus, who knows Mia; Vincent stands alone.
    fn four_people() -> (RowGroupStore, [NodeId; 4]) {
        let store = RowGroupStore::new();
        let people = people(&store).unwrap();
        let mut tx = Tx::begin(&store, 10);
        let vincent = tx
            .create_node(&["Person"], &[("name", Value::from("Vincent"))])
            .unwrap();
        tx.commit().unwrap();
        (store, [people.alix, people.gus, people.mia, vincent])
    }

    /// The first chunk of the edge table: delete chunks of nodes go before it.
    fn first_edge_chunk(chunks: &Chunks) -> usize {
        chunks.position(|meta| meta.namespace == ChunkNamespace::EdgeStructure)
    }

    /// A reader applies delete chunks: the rows they name are no nodes or
    /// edges, with no adjacency entry left.
    #[test]
    fn delete_chunks_take_their_rows_out() {
        let (store, [alix, gus, _, vincent]) = four_people();
        let mut chunks = write(&store, ChunkCaps::DEFAULT);
        let flat = read(&chunks).version_bytes();
        let at = first_edge_chunk(&chunks);
        let (meta, bytes) = bitmap(ChunkNamespace::NodeDeletes, 0, &[vincent.as_u64()]);
        chunks.insert(at, meta, bytes);
        // The edge from Alix to Gus (edge 0) goes too.
        let end = chunks.metas.len() - 1;
        let (meta, bytes) = bitmap(ChunkNamespace::EdgeDeletes, 0, &[0]);
        chunks.insert(end, meta, bytes);
        let loaded = read(&chunks);
        let found = committed(&loaded);
        found.consistent("after the delete chunks").unwrap();
        assert!(!found.nodes.contains_key(&vincent.as_u64()) && found.nodes.len() == 3);
        assert_eq!(found.edges.keys().copied().collect::<Vec<_>>(), [1]);
        assert_eq!(
            loaded
                .edges(alix, Direction::Outgoing, &[], ReadView::latest())
                .unwrap(),
            Vec::new()
        );
        assert_eq!(
            loaded
                .edges(gus, Direction::Incoming, &[], ReadView::latest())
                .unwrap(),
            Vec::new()
        );
        assert_eq!(
            (
                loaded.node_count(ReadView::latest()).unwrap(),
                loaded.edge_count(ReadView::latest()).unwrap()
            ),
            (3, 1)
        );
        assert_eq!(
            loaded.version_bytes(),
            flat,
            "the deleted rows leave every vector flat, with one bit per row"
        );
    }

    /// A section of version 4 reads as one of version 5 does, at every cap;
    /// a stream in it is a chunk it does not have.
    #[test]
    fn a_section_of_version_4_reads_the_same() {
        for max_rows in [3, ChunkCaps::DEFAULT.max_rows] {
            let caps = ChunkCaps {
                max_rows,
                ..ChunkCaps::DEFAULT
            };
            let store = workload(4);
            let chunks = write(&store, caps);
            let older = as_version_4(&chunks);
            assert_eq!(older.metas.len() + 3, chunks.metas.len(), "three streams");
            assert_same(&read(&older), &store, "version 4");

            let mut with_streams = chunks.clone();
            with_streams.version = LPG_SECTION_VERSION_4;
            let error = read_lpg_section(&with_streams).unwrap_err();
            assert!(
                matches!(error, Error::Corruption(_)) && error.to_string().contains("a namespace"),
                "{error}"
            );
        }
    }

    /// A graph whose streams are damaged or gone reads whole all the same: its rows and its own counts, without an estimate of its indexes.
    /// The load says which graph, and no other, and so does the check of the
    /// whole section.
    #[test]
    fn damaged_streams_leave_the_rows_readable() {
        let store = workload(5);
        store.create_property_index("name").unwrap();
        let good = write(&store, ChunkCaps::DEFAULT);
        let estimate = |chunks: &Chunks| {
            let loaded = read(chunks);
            loaded.declare_index(None, "name");
            loaded.indexed_distinct_values(&[], "name")
        };
        let told = |chunks: &Chunks| {
            let (_, damaged) = RowGroupStore::new()
                .read_section_from(chunks, None)
                .unwrap();
            damaged.into_iter().map(|one| one.graph).collect::<Vec<_>>()
        };
        assert!(estimate(&good).is_some(), "the untampered section");
        assert_eq!(told(&good), Vec::<String>::new());

        let of = |stream: u32| good.position(|meta| is_stream(meta) && meta.column_id == stream);
        for stream in [COUNTS_STREAM, ZONES_STREAM, LISTS_STREAM] {
            let at = of(stream);
            let cases: [(&str, fn(&mut Chunks, usize)); 4] = [
                ("gone", Chunks::remove),
                ("another layout", |chunks, at| {
                    let mut bytes = chunks.bytes[at].to_vec();
                    bytes[0] ^= 0xFF;
                    chunks.bytes[at] = Bytes::from(bytes);
                }),
                ("cut short", |chunks, at| {
                    let bytes = &mut chunks.bytes[at];
                    bytes.truncate(bytes.len() - 1);
                }),
                ("not of its rows", |chunks, at| {
                    let stream = chunks.metas[at].column_id;
                    let bytes = if stream == COUNTS_STREAM {
                        // More nodes than the row groups hold.
                        let mut bytes = chunks.bytes[at].to_vec();
                        bytes[1..9].copy_from_slice(&u64::MAX.to_le_bytes());
                        Bytes::from(bytes)
                    } else {
                        let caps = ChunkCaps {
                            max_rows: 2,
                            ..ChunkCaps::DEFAULT
                        };
                        let other = write(&four_people().0, caps);
                        let of_other =
                            other.position(|meta| is_stream(meta) && meta.column_id == stream);
                        other.bytes[of_other].clone()
                    };
                    chunks.bytes[at] = bytes;
                }),
            ];
            for (case, damage) in cases {
                let mut chunks = good.clone();
                damage(&mut chunks, at);
                assert_eq!(estimate(&chunks), None, "stream {stream} {case}");
                assert_eq!(told(&chunks), [""], "stream {stream} {case}");
                let checked = check_lpg_section(&chunks, None, None).unwrap();
                let checked: Vec<_> = checked.into_iter().map(|one| one.graph).collect();
                assert_eq!(checked, [""], "stream {stream} {case}, checked");
                // Each comparison reserves ids in both stores: a fresh one each.
                assert_same(
                    &read(&chunks),
                    &read(&good),
                    &format!("stream {stream} {case}"),
                );
            }
        }
    }

    /// The distinct values a property index holds are the estimate of the
    /// same index declared after a load, until it is built, and what a
    /// checkpoint before its first use writes again.
    #[test]
    fn a_declared_index_has_the_files_distinct_values() {
        let store = workload(6);
        store.create_property_index("name").unwrap();
        store.create_label_index("Person", "age").unwrap();
        // On names no row has: nothing to count.
        store.create_property_index("motto").unwrap();
        store.create_label_index("Writer", "age").unwrap();
        let distinct = |store: &RowGroupStore| {
            [
                store.indexed_distinct_values(&[], "name"),
                store.indexed_distinct_values(&["Person"], "age"),
            ]
        };
        let expected = distinct(&store);
        assert!(
            expected
                .iter()
                .all(|count| count.is_some_and(|count| count > 1)),
            "{expected:?}"
        );

        let mut chunks = write(&store, ChunkCaps::DEFAULT);
        for load in ["the first", "the second"] {
            let loaded = read(&chunks);
            loaded.declare_index(None, "name");
            loaded.declare_index(Some("Person"), "age");
            loaded.declare_index(None, "city");
            loaded.declare_index(None, "motto");
            loaded.declare_index(Some("Writer"), "age");
            assert_eq!(distinct(&loaded), expected, "{load} load");
            for (labels, key) in [
                (&[][..], "city"),
                (&[][..], "motto"),
                (&["Writer"][..], "age"),
            ] {
                assert_eq!(
                    loaded.indexed_distinct_values(labels, key),
                    None,
                    "{load} load: the file counted none on {labels:?} {key}"
                );
            }
            assert_eq!(loaded.waiting_indexes().len(), 5, "{load} load built none");
            chunks = write(&loaded, ChunkCaps::DEFAULT);
        }
        let older = read(&as_version_4(&chunks));
        older.declare_index(None, "name");
        assert_eq!(older.indexed_distinct_values(&[], "name"), None);
    }

    #[cfg(feature = "testing-residency")]
    /// What an open that leaves the parts in the file makes of a section the
    /// whole read refuses, and then a load of every part.
    #[derive(Debug)]
    enum Lazily<Text = &'static str> {
        /// The open refuses it, saying this.
        Open(Text),
        /// The load of a part does.
        Load(Text),
        /// The open has the section read whole.
        Whole,
        /// Nothing: two parts disagree, which no load of one shows.
        Unseen,
    }

    #[cfg(feature = "testing-residency")]
    impl Lazily<String> {
        fn of(chunks: &Chunks) -> Self {
            let refusal = |error: Error| {
                assert!(matches!(error, Error::Corruption(_)), "{error}");
                error.to_string()
            };
            let file = Written::of(chunks.metas.clone(), chunks.bytes.clone());
            let graphs = match super::read_lpg_section_lazily(&file, true, None) {
                Err(error) => return Self::Open(refusal(error)),
                Ok(None) => return Self::Whole,
                Ok(Some((_, graphs))) => graphs,
            };
            for graph in graphs {
                graph.store.attach_files(file.files());
                if let Err(error) = graph.store.load_every_part() {
                    let again = graph.store.load_every_part().map_err(refusal);
                    let error = refusal(error);
                    assert_eq!(again, Err(error.clone()), "the next load says it again");
                    return Self::Load(error);
                }
            }
            Self::Unseen
        }
    }

    #[cfg(feature = "testing-residency")]
    impl Lazily {
        /// Whether it is what `found` is, whose text holds its own.
        fn is(&self, found: &Lazily<String>) -> bool {
            match (self, found) {
                (Self::Open(expected), Lazily::Open(text))
                | (Self::Load(expected), Lazily::Load(text)) => text.contains(expected),
                (Self::Whole, Lazily::Whole) | (Self::Unseen, Lazily::Unseen) => true,
                _ => false,
            }
        }
    }

    #[cfg(feature = "testing-residency")]
    /// Every section a writer does not write is refused as corruption,
    /// naming what is wrong; a section of another version as such. An
    /// open that leaves the parts in the file refuses it there or at the load
    /// of the part, or finds the streams damaged and leaves it to the read of
    /// the whole section.
    #[test]
    fn tampered_sections_are_refused_as_corruption() {
        use Lazily::{Load, Open, Whole};

        let (store, [alix, gus, _, _]) = four_people();
        let good = write(&store, ChunkCaps::DEFAULT);
        assert_same(&read(&good), &store, "the untampered section");
        let first = |namespace: ChunkNamespace| good.position(|meta| meta.namespace == namespace);
        let without = |index: usize| {
            let mut chunks = good.clone();
            chunks.remove(index);
            chunks
        };
        let with_meta = |change: fn(&mut super::Meta)| {
            let mut chunks = good.clone();
            let last = chunks.bytes.len() - 1;
            let mut meta = decode_meta(&chunks.bytes[last]).unwrap();
            change(&mut meta);
            chunks.bytes[last] = Bytes::from(encode_meta(&meta).unwrap());
            chunks
        };
        let with_chunk = |at: usize, (meta, bytes): (ChunkMeta, Vec<u8>)| {
            let mut chunks = good.clone();
            chunks.insert(at, meta, bytes);
            chunks
        };
        let label = first(ChunkNamespace::NodeLabels);
        let edges = first_edge_chunk(&good);
        let cases: Vec<(&str, Chunks, &str, Lazily)> = vec![
            (
                "the node existence chunk missing",
                without(first(ChunkNamespace::NodeStructure)),
                "is no node of its group",
                Open("no rows before it"),
            ),
            (
                "an outgoing adjacency chunk missing",
                without(first(ChunkNamespace::OutgoingAdjacency)),
                "adjacency lists 0 edges in direction 0",
                Whole,
            ),
            (
                "a label chunk twice",
                with_chunk(label + 1, (good.metas[label], good.bytes[label].to_vec())),
                "overlap",
                Open("overlap"),
            ),
            (
                "a label the dictionary does not hold",
                {
                    let mut chunks = good.clone();
                    chunks.metas[label].column_id = 999;
                    chunks
                },
                "label 999 is not in the graph's dictionary",
                Open("label 999 is not in the graph's dictionary"),
            ),
            (
                "an edge target without its source",
                without(edges),
                "comes without column 1",
                Open("comes without column 1"),
            ),
            (
                "the edge table before the node table",
                {
                    let mut chunks = good.clone();
                    for step in 0..3 {
                        let meta = chunks.metas.remove(edges + step);
                        let bytes = chunks.bytes.remove(edges + step);
                        chunks.insert(step, meta, bytes.to_vec());
                    }
                    chunks
                },
                "out of order",
                Open("out of order"),
            ),
            (
                "an edge to what is no node",
                {
                    let mut chunks = good.clone();
                    let values = [(0, Value::Int64(1)), (1, Value::Int64(77))];
                    let (codec, bytes) = encode_column_chunk(2, &values, None).unwrap();
                    chunks.metas[edges + 1].codec = codec.to_byte();
                    chunks.bytes[edges + 1] = Bytes::from(bytes);
                    // No adjacency, which would name the edge's right end.
                    while let Some(at) = chunks
                        .metas
                        .iter()
                        .position(|meta| meta.kind == ChunkKind::Adjacency)
                    {
                        chunks.remove(at);
                    }
                    let last = chunks.bytes.len() - 1;
                    let mut meta = decode_meta(&chunks.bytes[last]).unwrap();
                    meta.graphs[0].adjacency_written = WrittenAdjacency::None;
                    chunks.bytes[last] = Bytes::from(encode_meta(&meta).unwrap());
                    chunks
                },
                "edge 1 runs 1 to 77, which are not both nodes",
                Whole,
            ),
            (
                "a delete chunk of a node with an edge",
                with_chunk(
                    edges,
                    bitmap(ChunkNamespace::NodeDeletes, 0, &[gus.as_u64()]),
                ),
                "is deleted, an edge of it is not",
                Whole,
            ),
            (
                "a delete chunk past the table",
                with_chunk(edges, bitmap(ChunkNamespace::NodeDeletes, 0, &[3_000])),
                "past the table's next id",
                Whole,
            ),
            (
                "a column chunk in an adjacency namespace",
                with_chunk(
                    edges,
                    bitmap(ChunkNamespace::IncomingAdjacency, 0, &[alix.as_u64()]),
                ),
                "a chunk kind its namespace does not hold",
                Open("a chunk kind its namespace does not hold"),
            ),
            (
                "adjacency chunks in a graph that wrote none",
                with_meta(|meta| meta.graphs[0].adjacency_written = WrittenAdjacency::None),
                "says none was written",
                Whole,
            ),
            (
                "incoming adjacency chunks in a graph that wrote the outgoing only",
                with_meta(|meta| meta.graphs[0].adjacency_written = WrittenAdjacency::Outgoing),
                "says only the outgoing one was written",
                Whole,
            ),
            (
                "an incoming adjacency chunk missing",
                without(first(ChunkNamespace::IncomingAdjacency)),
                "adjacency lists 0 edges in direction 1",
                Whole,
            ),
            (
                "a node count the chunks do not hold",
                with_meta(|meta| meta.graphs[0].node_groups[0].1 += 1),
                "where the metadata counts",
                Load("rows"),
            ),
            (
                "an edge group the chunks do not hold",
                with_meta(|meta| meta.graphs[0].edge_groups.push((9, 1))),
                "where the metadata counts",
                Open("where the metadata counts"),
            ),
            (
                "rows past the next node id",
                with_meta(|meta| meta.graphs[0].next_node_id = 2),
                "past the table's next id",
                Open("past the table's next id"),
            ),
            (
                "no metadata chunk",
                without(good.metas.len() - 1),
                "metadata chunk",
                Open("metadata chunk"),
            ),
        ];
        let mut otherwise = Vec::new();
        for (case, chunks, expected, lazily) in cases {
            let error = read_lpg_section(&chunks)
                .err()
                .unwrap_or_else(|| panic!("{case}: the reader took it"));
            assert!(
                matches!(error, Error::Corruption(_)) && error.to_string().contains(expected),
                "{case}: {error}"
            );
            let checked = check_lpg_section(&chunks, None, None);
            let checked = checked.unwrap_err().to_string();
            assert_eq!(checked, error.to_string(), "{case}: the check alone");
            let found = Lazily::of(&chunks);
            if !lazily.is(&found) {
                otherwise.push(format!("{case}: {found:?}, not {lazily:?}"));
            }
        }
        assert!(
            otherwise.is_empty(),
            "opened lazily:\n{}",
            otherwise.join("\n")
        );

        for version in [3, LPG_SECTION_VERSION + 1] {
            let mut other = good.clone();
            other.version = version;
            let error = read_lpg_section(&other).unwrap_err();
            assert!(
                matches!(error, Error::Serialization(_))
                    && error.to_string().contains("another version"),
                "{error}"
            );
        }
    }

    #[cfg(feature = "testing-residency")]
    /// A chunk whose bytes are not what the open took from the directory, the
    /// metadata and the zones is refused by the load of its part, which says
    /// so again at the next: the open itself reads none of them.
    #[test]
    fn a_part_that_is_not_what_the_open_took_it_for_fails_its_load() {
        use crate::graph::rowgroup::adjacency::Adjacent;
        use crate::graph::rowgroup::adjacency_chunk;

        let (store, _) = four_people();
        let good = write(&store, ChunkCaps::DEFAULT);
        let first = |namespace: ChunkNamespace| good.position(|meta| meta.namespace == namespace);
        // The chunk at `at` with `values` for its own, of the same rows.
        let holding = |at: usize, values: &[Value]| {
            let mut chunks = good.clone();
            let values: Vec<(u32, Value)> = (0..).zip(values.iter().cloned()).collect();
            let rows = good.metas[at].row_count;
            let (codec, bytes) = encode_column_chunk(rows, &values, None).unwrap();
            chunks.metas[at].codec = codec.to_byte();
            chunks.bytes[at] = Bytes::from(bytes);
            chunks
        };
        let listing = |entry: Adjacent| {
            let at = first(ChunkNamespace::OutgoingAdjacency);
            let mut chunks = good.clone();
            let lists: [&[Adjacent]; 1] = [&[entry]];
            chunks.metas[at].row_count = 1;
            chunks.bytes[at] = Bytes::from(adjacency_chunk::encode(&lists, 0, 65_536).unwrap());
            chunks
        };
        let entry = Adjacent {
            edge_type: 0,
            other: 1,
            edge: 0,
        };
        let edges = first_edge_chunk(&good);
        let values = first(ChunkNamespace::NodeProperties);
        let cases: Vec<(&str, Chunks, &str)> = vec![
            (
                "fewer nodes than counted",
                holding(first(ChunkNamespace::NodeStructure), &[Value::Bool(true)]),
                "1 rows, where the metadata counts 4",
            ),
            (
                "a label chunk of numbers",
                holding(first(ChunkNamespace::NodeLabels), &[Value::Int64(1)]),
                "row group 0",
            ),
            (
                "an edge from a node never given",
                holding(edges, &[Value::Int64(0), Value::Int64(77)]),
                "edge 1 ends at node 77",
            ),
            (
                "an edge to a node never given",
                holding(edges + 1, &[Value::Int64(1), Value::Int64(77)]),
                "edge 1 ends at node 77",
            ),
            (
                "an edge without a target",
                holding(edges + 1, &[Value::Int64(1)]),
                "1 targets",
            ),
            (
                "an edge type the dictionary does not hold",
                holding(edges + 2, &[Value::Int64(0), Value::Int64(99)]),
                "edge type 99 is not in the graph's dictionary",
            ),
            (
                "a list with an edge never given",
                listing(Adjacent { edge: 88, ..entry }),
                "lists edge 88",
            ),
            (
                "a list to a node never given",
                listing(Adjacent { other: 77, ..entry }),
                "to node 77",
            ),
            (
                "a list of an edge type the dictionary does not hold",
                listing(Adjacent {
                    edge_type: 99,
                    ..entry
                }),
                "edge type 99 is not in the graph's dictionary",
            ),
            (
                "bytes that do not decode",
                {
                    let mut chunks = good.clone();
                    chunks.bytes[values].truncate(good.bytes[values].len() / 2);
                    chunks
                },
                "row group 0",
            ),
        ];
        let mut otherwise = Vec::new();
        for (case, chunks, expected) in cases {
            let checked = check_lpg_section(&chunks, None, None);
            assert!(
                matches!(checked, Err(Error::Corruption(_))),
                "{case}: the check alone: {checked:?}"
            );
            let found = Lazily::of(&chunks);
            if !Lazily::Load(expected).is(&found) {
                otherwise.push(format!("{case}: {found:?}, not {expected:?}"));
            }
        }
        assert!(otherwise.is_empty(), "{}", otherwise.join("\n"));
    }

    #[cfg(feature = "testing-residency")]
    /// A property chunk whose values are not in the bounds its zone gives is
    /// refused by its load: a read may have skipped it by them.
    #[test]
    fn a_chunk_outside_its_zones_bounds_fails_its_load() {
        let of_age = |age: i64| {
            let store = RowGroupStore::new();
            store.create_node_with_props(&["Person"], &[("age".into(), Value::Int64(age))]);
            write(&store, ChunkCaps::DEFAULT)
        };
        let (mut chunks, older) = (of_age(30), of_age(31));
        assert_eq!(chunks.metas, older.metas, "two files of one shape");
        assert!(matches!(Lazily::of(&chunks), Lazily::Unseen));
        let age = chunks.position(|meta| meta.namespace == ChunkNamespace::NodeProperties);
        chunks.bytes[age] = older.bytes[age].clone();
        let found = Lazily::of(&chunks);
        let expected = "not in the bounds the zone stream gives them";
        assert!(Lazily::Load(expected).is(&found), "{found:?}");
        let error = check_lpg_section(&chunks, None, None)
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "the check alone: {error}");
        assert_eq!(
            read(&chunks).node_count(ReadView::latest()).unwrap(),
            1,
            "a whole read goes by the rows"
        );
    }

    #[cfg(feature = "testing-residency")]
    /// A chunk of any values whose range is not the one its zone gives is
    /// refused by its load too, though its header holds no zone map.
    #[test]
    fn a_chunk_of_any_values_outside_its_zones_range_fails_its_load() {
        let of_age = |age: i64| {
            let store = RowGroupStore::new();
            store.create_node_with_props(&["Person"], &[("age".into(), Value::Int64(age))]);
            store.create_node_with_props(&["Person"], &[("age".into(), Value::Float64(0.5))]);
            write(&store, ChunkCaps::DEFAULT)
        };
        let (mut chunks, older) = (of_age(30), of_age(31));
        assert_eq!(chunks.metas, older.metas, "two files of one shape");
        let age = chunks.position(|meta| meta.namespace == ChunkNamespace::NodeProperties);
        assert_eq!(
            chunks.metas[age].codec,
            crate::codec::column_chunk::ChunkCodec::Values.to_byte()
        );
        assert!(matches!(Lazily::of(&chunks), Lazily::Unseen));
        chunks.bytes[age] = older.bytes[age].clone();
        let found = Lazily::of(&chunks);
        let expected = "not in the bounds the zone stream gives them";
        assert!(Lazily::Load(expected).is(&found), "{found:?}");
    }

    /// What the check of a section holds is counted while it runs, past a limit
    /// it does not fit in too, and is given back after it, also after one that
    /// fails at the last chunk. Its values are not kept.
    #[test]
    fn the_check_counts_what_it_holds_while_it_runs() {
        use std::cell::Cell;

        use grafeo_common::memory::buffer::BufferManager;

        /// A section, with the most its manager gave out at a fetch.
        struct Watched<'c>(&'c Chunks, &'c Arc<BufferManager>, Cell<usize>);
        impl SectionSource for Watched<'_> {
            fn chunks(&self) -> &[ChunkMeta] {
                self.0.chunks()
            }
            fn fetch(&self, index: usize) -> Result<Bytes> {
                self.2.set(self.2.get().max(self.1.allocated()));
                self.0.fetch(index)
            }
            fn stored_length(&self, index: usize) -> Result<u64> {
                self.0.stored_length(index)
            }
            fn section_version(&self) -> u8 {
                self.0.section_version()
            }
        }

        let store = RowGroupStore::new();
        store.set_keeps_history(true);
        let nodes: Vec<NodeId> = (0..2_000)
            .map(|n| {
                let bio = Value::from("Pied Piper ".repeat(20) + &n.to_string());
                store.create_node_with_props(&["Person"], &[("bio".into(), bio)])
            })
            .collect();
        for pair in nodes.windows(2) {
            store.create_edge(pair[0], pair[1], "KNOWS");
        }
        let from = store.current_epoch();
        for (tx, node) in nodes.iter().take(100).enumerate() {
            let mut tx = Tx::begin(&store, 100 + tx as u64);
            tx.set_node(*node, "bio", Value::from("Hooli")).unwrap();
            tx.commit().unwrap();
        }
        let memory = BufferManager::with_budget(64 << 10);
        let checked = |chunks: &Chunks, from: Option<EpochId>| {
            let watched = Watched(chunks, &memory, Cell::new(0));
            let result = check_lpg_section(&watched, from, Some(&memory));
            assert_eq!(memory.allocated(), 0, "given back");
            (result, watched.2.get())
        };
        let good = write(&store, ChunkCaps::DEFAULT);
        let (result, held) = checked(&good, None);
        assert!(result.unwrap().is_empty());
        // Each edge in two lists; the 440,000 bytes of text are in no figure.
        assert!((64 << 10..400_000).contains(&held), "{held} bytes held");

        let (result, with_history) = checked(
            &write_from(&store, Some(from), ChunkCaps::DEFAULT),
            Some(from),
        );
        assert!(result.unwrap().is_empty());
        assert!(
            with_history > held + 100 * 220,
            "{with_history} bytes with 100 old values, {held} without"
        );

        let mut damaged = good.clone();
        let last = damaged
            .metas
            .iter()
            .rposition(|meta| meta.kind == ChunkKind::Column);
        let last = last.expect("a column chunk");
        damaged.bytes[last] = Bytes::from_static(b"no column");
        let (result, held) = checked(&damaged, None);
        assert!(matches!(result, Err(Error::Corruption(_))), "{result:?}");
        assert!(held > 64 << 10, "{held} bytes held before it failed");
    }

    #[cfg(feature = "testing-residency")]
    /// Counts that read well and are not those of the rows are found by the
    /// check of the whole section alone: an open takes them as they are.
    #[test]
    fn counts_of_other_rows_fail_the_check() {
        let with = |labels: &[&str]| {
            let store = RowGroupStore::new();
            store.create_node(&["Person"]);
            store.create_node(labels);
            write(&store, ChunkCaps::DEFAULT)
        };
        let (mut chunks, one) = (with(&["Person"]), with(&[]));
        let damaged = check_lpg_section(&chunks, None, None).unwrap();
        assert!(damaged.is_empty(), "{damaged:?}");
        let counts = |meta: &ChunkMeta| is_stream(meta) && meta.column_id == COUNTS_STREAM;
        let at = chunks.position(counts);
        chunks.bytes[at] = one.bytes[one.position(counts)].clone();
        assert!(matches!(Lazily::of(&chunks), Lazily::Unseen));
        let error = check_lpg_section(&chunks, None, None).unwrap_err();
        assert!(
            matches!(error, Error::Corruption(_)) && error.to_string().contains("counts stream"),
            "{error}"
        );
    }

    #[cfg(feature = "testing-residency")]
    /// List lengths that read well and are not those of the lists are found by
    /// the check of the whole section alone: an open takes them as they are.
    #[test]
    fn list_lengths_of_other_lists_fail_the_check() {
        let with = |edges: [(usize, usize); 2]| {
            let store = RowGroupStore::new();
            let nodes = [(); 3].map(|()| store.create_node(&["Person"]));
            for (from, to) in edges {
                store.create_edge(nodes[from], nodes[to], "KNOWS");
            }
            write(&store, ChunkCaps::DEFAULT)
        };
        // The same counts: two edges from one node, and one from each of two.
        let (mut chunks, spread) = (with([(0, 1), (0, 2)]), with([(0, 1), (1, 2)]));
        let lists = |meta: &ChunkMeta| is_stream(meta) && meta.column_id == LISTS_STREAM;
        let at = chunks.position(lists);
        chunks.bytes[at] = spread.bytes[spread.position(lists)].clone();
        assert!(matches!(Lazily::of(&chunks), Lazily::Unseen));
        let error = check_lpg_section(&chunks, None, None).unwrap_err();
        assert!(
            matches!(error, Error::Corruption(_)) && error.to_string().contains("list lengths"),
            "{error}"
        );
    }

    /// Adjacency that disagrees with the edge table is refused: an entry
    /// naming another end, and a piece that does not continue its list.
    #[test]
    fn adjacency_that_disagrees_with_the_edges_is_refused() {
        use crate::graph::rowgroup::adjacency::Adjacent;
        use crate::graph::rowgroup::adjacency_chunk;

        let (store, [alix, _, mia, _]) = four_people();
        let good = write(&store, ChunkCaps::DEFAULT);
        let at = good.position(|meta| meta.namespace == ChunkNamespace::OutgoingAdjacency);
        // Alix's edge 0 to Gus, said to end at Mia.
        let to_mia = |edge: u64| {
            vec![Adjacent {
                edge_type: 0,
                other: mia.as_u64(),
                edge,
            }]
        };
        let lists = [to_mia(0), to_mia(1)];
        let borrowed: Vec<&[Adjacent]> = lists.iter().map(Vec::as_slice).collect();
        let mut chunks = good.clone();
        chunks.bytes[at] = Bytes::from(adjacency_chunk::encode(&borrowed, 0, 65_536).unwrap());
        let error = read_lpg_section(&chunks).unwrap_err();
        let expected = format!("node {}'s adjacency names edge 0", alix.as_u64());
        assert!(
            matches!(error, Error::Corruption(_)) && error.to_string().contains(&expected),
            "{error}"
        );

        // An entry of an edge id the graph never gave.
        let lists = [to_mia(0), to_mia(7)];
        let borrowed: Vec<&[Adjacent]> = lists.iter().map(Vec::as_slice).collect();
        let mut chunks = good.clone();
        chunks.bytes[at] = Bytes::from(adjacency_chunk::encode(&borrowed[1..], 0, 65_536).unwrap());
        chunks.metas[at].row_count = 1;
        let error = read_lpg_section(&chunks).unwrap_err();
        assert!(
            matches!(error, Error::Corruption(_))
                && error.to_string().contains("adjacency names edge 7"),
            "{error}"
        );

        let mut chunks = good.clone();
        let mut piece = good.metas[at];
        piece.column_id = 1;
        chunks.insert(at + 1, piece, good.bytes[at].to_vec());
        let error = read_lpg_section(&chunks).unwrap_err();
        assert!(
            matches!(error, Error::Corruption(_))
                && error.to_string().contains("does not continue the list"),
            "{error}"
        );
    }

    /// `store` written at its epoch with its history from `from`.
    fn write_from(store: &RowGroupStore, from: Option<EpochId>, caps: ChunkCaps) -> Chunks {
        let mut chunks = Chunks {
            version: LPG_SECTION_VERSION,
            ..Chunks::default()
        };
        let graphs = [GraphToWrite {
            id: 0,
            name: "",
            store,
        }];
        let epoch = store.current_epoch();
        write_lpg_section_with_history(&graphs, 1, epoch, from, caps, &mut chunks).unwrap();
        chunks
    }

    /// `new` with the row groups `stale` picks as `old` holds them, the
    /// metadata counting what is there: two sections of one store and epoch.
    /// A section of version 4, as the releases that wrote such ones did.
    /// Returns the row groups picked too, those of the edge table with `true`.
    fn spliced(
        old: &Chunks,
        new: &Chunks,
        mut stale: impl FnMut() -> bool,
    ) -> (Chunks, BTreeSet<(bool, u64)>) {
        let (old, new) = (&as_version_4(old), &as_version_4(new));
        let metadata = |chunks: &Chunks| decode_meta(chunks.bytes.last().unwrap()).unwrap();
        let (old_meta, mut meta) = (metadata(old), metadata(new));
        let max_rows = u64::from(meta.caps.max_rows);
        // Each chunk's table (the node table first) and row group.
        let group = |chunk: &ChunkMeta| {
            let edges = matches!(
                chunk.namespace,
                ChunkNamespace::EdgeStructure | ChunkNamespace::EdgeProperties
            );
            (edges, chunk.row_start / max_rows)
        };
        let mut picked = BTreeSet::new();
        let groups: BTreeSet<(bool, u64)> = [old, new]
            .into_iter()
            .flat_map(|chunks| chunks.metas.split_last().unwrap().1)
            .map(group)
            .collect();
        let (nodes_before, edges_before) = (
            std::mem::take(&mut meta.graphs[0].node_groups),
            std::mem::take(&mut meta.graphs[0].edge_groups),
        );
        let mut mixed = Chunks {
            version: LPG_SECTION_VERSION_4,
            ..Chunks::default()
        };
        for (edges, index) in groups {
            let from_old = stale();
            if from_old {
                picked.insert((edges, index));
            }
            let source = if from_old { old } else { new };
            for (at, chunk) in source.metas.split_last().unwrap().1.iter().enumerate() {
                if group(chunk) == (edges, index) {
                    mixed.metas.push(*chunk);
                    mixed.bytes.push(source.bytes[at].clone());
                }
            }
            let counted = match (from_old, edges) {
                (true, false) => &old_meta.graphs[0].node_groups,
                (true, true) => &old_meta.graphs[0].edge_groups,
                (false, false) => &nodes_before,
                (false, true) => &edges_before,
            };
            let count = counted.iter().find(|(group, _)| *group == index).copied();
            if edges {
                meta.graphs[0].edge_groups.extend(count);
            } else {
                meta.graphs[0].node_groups.extend(count);
            }
        }
        mixed.metas.push(*new.metas.last().unwrap());
        mixed.bytes.push(Bytes::from(encode_meta(&meta).unwrap()));
        (mixed, picked)
    }

    /// The node row groups of `nodes` with the edge row groups of `edges`:
    /// two sections of one store, with the same row groups.
    fn nodes_with_edges_of(nodes: &Chunks, edges: &Chunks) -> Chunks {
        let node_groups = decode_meta(nodes.bytes.last().unwrap()).unwrap().graphs[0]
            .node_groups
            .len();
        let mut picked = 0;
        // `spliced` asks for the node groups first, then the edge groups.
        spliced(edges, nodes, || {
            picked += 1;
            picked > node_groups
        })
        .0
    }

    /// An edge deleted inside the history that the adjacency lacks, as a
    /// checkpoint up to 0.6.3 could leave it after history was turned on
    /// beside an older reader, is put back: a read before the delete sees it
    /// again, from both ends. A live edge the adjacency lacks is still
    /// refused.
    #[test]
    fn a_deleted_edge_of_the_history_the_adjacency_lacks_is_put_back() {
        for backward_edges in [true, false] {
            let what = format!("backward edges {backward_edges}");
            let store = RowGroupStore::with_backward_edges(backward_edges);
            store.set_keeps_history(true);
            let people = people(&store).unwrap();
            let start = store.current_epoch();
            let live = write_from(&store, None, ChunkCaps::DEFAULT);
            let mut tx = Tx::begin(&store, 10);
            tx.delete_edge(people.gus_mia).unwrap();
            let deleted = tx.commit().unwrap();
            let with_history = write_from(&store, Some(start), ChunkCaps::DEFAULT);
            let without = write_from(&store, None, ChunkCaps::DEFAULT);
            let load = |chunks: &Chunks| {
                read_lpg_section_into(chunks, backward_edges, Values::Kept(None), Some(start))
                    .map(|(_, mut graphs)| graphs.remove(0))
            };

            let loaded = load(&nodes_with_edges_of(&without, &with_history))
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            assert_eq!(
                loaded.left_out,
                LeftOut {
                    edges: 0,
                    entries: 0,
                    restored: 1 + u64::from(backward_edges),
                },
                "{what}"
            );
            for at in [start, deleted] {
                let found = image(&loaded.store, Reader::At(at));
                found.consistent(&what).unwrap();
                let expected = image(&store, Reader::At(at));
                assert_eq!(
                    (&found.nodes, &found.edges),
                    (&expected.nodes, &expected.edges),
                    "{what}: at {at:?}"
                );
            }

            let error = load(&nodes_with_edges_of(&without, &live)).map(|graph| graph.left_out);
            assert!(
                matches!(&error, Err(error @ Error::Corruption(_)) if error.to_string().contains("adjacency lists")),
                "{what}: a live edge the adjacency lacks: {error:?}"
            );
        }
    }

    /// An edge deleted inside the history with an end whose row the node
    /// table lost, as a checkpoint up to 0.6.3 could leave it, is left out:
    /// the graph reads as it was written from the delete on. An end at or past
    /// the next node id is no lost row, so that edge is still refused.
    #[test]
    fn a_deleted_edge_of_the_history_with_a_lost_end_is_left_out() {
        for backward_edges in [true, false] {
            let what = format!("backward edges {backward_edges}");
            let store = RowGroupStore::with_backward_edges(backward_edges);
            store.set_keeps_history(true);
            let people = people(&store).unwrap();
            let start = store.current_epoch();
            let mut tx = Tx::begin(&store, 10);
            tx.delete_edge(people.gus_mia).unwrap();
            tx.delete_node(people.mia).unwrap();
            let deleted = tx.commit().unwrap();
            let with_history = write_from(&store, Some(start), ChunkCaps::DEFAULT);
            let without = write_from(&store, None, ChunkCaps::DEFAULT);
            let lost = nodes_with_edges_of(&without, &with_history);
            let load = |chunks: &Chunks| {
                read_lpg_section_into(chunks, backward_edges, Values::Kept(None), Some(start))
                    .map(|(_, mut graphs)| graphs.remove(0))
            };

            let loaded = load(&lost).unwrap_or_else(|error| panic!("{what}: {error}"));
            assert_eq!(
                loaded.left_out,
                LeftOut {
                    edges: 1,
                    entries: 0,
                    restored: 0,
                },
                "{what}"
            );
            let found = image(&loaded.store, Reader::At(deleted));
            found.consistent(&what).unwrap();
            let expected = image(&store, Reader::At(deleted));
            assert_eq!(
                (&found.nodes, &found.edges),
                (&expected.nodes, &expected.edges),
                "{what}"
            );

            let mut past = lost.clone();
            let mut meta = decode_meta(past.bytes.last().unwrap()).unwrap();
            meta.graphs[0].next_node_id = people.mia.as_u64();
            *past.bytes.last_mut().unwrap() = Bytes::from(encode_meta(&meta).unwrap());
            let error = load(&past).map(|graph| graph.left_out);
            assert!(
                matches!(&error, Err(error @ Error::Corruption(_)) if error.to_string().contains("not both nodes")),
                "{what}: an end at the next node id: {error:?}"
            );
        }
    }

    /// A live edge created inside the history is no repair: a list that lacks
    /// it, or an end whose row is lost, is still refused.
    #[test]
    fn a_live_edge_of_the_history_a_list_lacks_is_refused() {
        for backward_edges in [true, false] {
            for lost_end in [false, true] {
                let what = format!("backward edges {backward_edges}, lost end {lost_end}");
                let store = RowGroupStore::with_backward_edges(backward_edges);
                store.set_keeps_history(true);
                let people = people(&store).unwrap();
                let start = store.current_epoch();
                let before = write_from(&store, None, ChunkCaps::DEFAULT);
                let mut tx = Tx::begin(&store, 10);
                let dst = if lost_end {
                    tx.create_node(&["Person"], &[]).unwrap()
                } else {
                    people.mia
                };
                tx.create_edge(people.alix, dst, "KNOWS", &[]).unwrap();
                tx.commit().unwrap();
                let with_history = write_from(&store, Some(start), ChunkCaps::DEFAULT);
                // The node row groups as written before the create, with the
                // metadata of the section that holds it.
                let node_groups = decode_meta(before.bytes.last().unwrap()).unwrap().graphs[0]
                    .node_groups
                    .len();
                let mut picked = 0;
                let (chunks, _) = spliced(&before, &with_history, || {
                    picked += 1;
                    picked <= node_groups
                });

                let error =
                    read_lpg_section_into(&chunks, backward_edges, Values::Kept(None), Some(start))
                        .map(|(_, mut graphs)| graphs.remove(0).left_out);
                assert!(
                    matches!(&error, Err(error @ Error::Corruption(_)) if error.to_string().contains("adjacency lists")),
                    "{what}: {error:?}"
                );
            }
        }
    }

    /// A section whose row groups were written with different starts of the
    /// history loads: what of a deleted edge only some of them hold is left
    /// out, and nothing else. The loaded store reads as the one written at
    /// every epoch the history answers, and writes what that one writes; the
    /// next checkpoint, which follows the section, leaves nothing of it. With
    /// a start before such a delete the edge is still of the history, so its
    /// absence somewhere is refused.
    #[test]
    fn row_groups_of_different_history_starts_load_without_what_they_hold_in_part() {
        let caps = ChunkCaps {
            max_rows: 4,
            max_bytes: 4_096,
        };
        let mut total = LeftOut::default();
        for seed in 1..=40_u64 {
            for backward_edges in [true, false] {
                let store = RowGroupStore::with_backward_edges(backward_edges);
                store.set_keeps_history(true);
                people(&store).unwrap();
                let mut rng = Rng::new(seed);
                let mut epochs = vec![store.current_epoch()];
                for transaction in 0..14 {
                    let mut tx = Tx::begin(&store, 100 + transaction);
                    for _ in 0..8 {
                        random_write(&mut tx, &mut rng).unwrap();
                    }
                    epochs.push(tx.commit().unwrap());
                }
                let images: Vec<_> = epochs
                    .iter()
                    .map(|at| (*at, image(&store, Reader::At(*at))))
                    .collect();
                let old = write_from(&store, Some(epochs[0]), caps);
                for from in [Some(epochs[3 + rng.below(10)]), None] {
                    let new = write_from(&store, from, caps);
                    let from_epoch = from.unwrap_or(store.current_epoch());
                    let (before, kept): (Vec<_>, Vec<_>) =
                        images.iter().partition(|(at, _)| *at < from_epoch);
                    // The edges the new section lacks, and their ends.
                    let gone: BTreeMap<u64, (u64, u64)> = before
                        .iter()
                        .flat_map(|(_, image)| &image.edges)
                        .filter(|(id, _)| !kept[0].1.edges.contains_key(id))
                        .map(|(id, edge)| (*id, (edge.0, edge.1)))
                        .collect();
                    for pick in 0..8 {
                        let what = format!(
                            "seed {seed}, backward edges {backward_edges}, from {from:?}, pick {pick}"
                        );
                        let (chunks, stale) = spliced(&old, &new, || match pick {
                            0 => false,
                            1 => true,
                            _ => rng.below(2) == 0,
                        });
                        let load = |from: Option<EpochId>| {
                            read_lpg_section_into(&chunks, backward_edges, Values::Kept(None), from)
                                .map(|(_, mut graphs)| graphs.remove(0))
                        };
                        let loaded = load(from).unwrap_or_else(|error| panic!("{what}: {error}"));
                        let (loaded, left_out) = (loaded.store, loaded.left_out);
                        // Each of those edges the stale groups hold in part.
                        let mut expected = LeftOut::default();
                        for (id, (src, dst)) in &gone {
                            let [edge, src_stale, dst_stale] =
                                [(true, *id), (false, *src), (false, *dst)]
                                    .map(|(edges, row)| stale.contains(&(edges, row / 4)));
                            let dst_there = if backward_edges {
                                dst_stale
                            } else {
                                dst_stale
                                    || kept.iter().any(|(_, image)| image.nodes.contains_key(dst))
                            };
                            if !edge {
                                expected.entries +=
                                    u64::from(src_stale) + u64::from(backward_edges && dst_stale);
                            } else if !src_stale || !dst_there {
                                expected.edges += 1;
                            }
                        }
                        assert_eq!(left_out, expected, "{what}");
                        // What is left out is gone from the lists as well:
                        // every entry names an edge the table holds.
                        {
                            let inner = loaded.inner.read();
                            for (index, group) in &inner.nodes {
                                for outgoing in [true, false] {
                                    if !outgoing && !backward_edges {
                                        continue;
                                    }
                                    let adjacency =
                                        group.adjacency(outgoing).unwrap_or_else(|error| {
                                            panic!("{what}: node group {index}: {error:?}")
                                        });
                                    for (row, list) in adjacency.sorted_rows() {
                                        for adjacent in list {
                                            assert!(
                                                matches!(inner.edge(adjacent.edge), Ok(Some(_))),
                                                "{what}: row {row} of node group {index} lists \
                                                 edge {} (outgoing {outgoing}), which the table \
                                                 lacks",
                                                adjacent.edge
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        if !left_out.is_empty() {
                            let mut current = chunks.clone();
                            current.version = LPG_SECTION_VERSION;
                            let refused = read_lpg_section_into(
                                &current,
                                backward_edges,
                                Values::Kept(None),
                                from,
                            );
                            let refused = refused.map(|_| ());
                            assert!(
                                matches!(&refused, Err(Error::Corruption(error))
                                    if error.to_string().contains("in part")),
                                "{what}: version 5: {refused:?}"
                            );
                        }
                        for (index, group) in &loaded.inner.read().edges {
                            for (row, _, _) in group.columns.stamped_kept() {
                                assert!(
                                    group.ends(row).is_ok()
                                        && group
                                            .versions()
                                            .unwrap()
                                            .rows()
                                            .any(|(of, _)| of == row),
                                    "{what}: a value of edge row {row} of group {index}, which is gone"
                                );
                            }
                        }
                        assert_eq!(counts(&loaded, &LABELS), counts(&store, &LABELS), "{what}");
                        let reads_as_written = |loaded: &RowGroupStore, what: &str| {
                            for (at, expected) in &kept {
                                let found = image(loaded, Reader::At(*at));
                                found.consistent(what).unwrap();
                                assert_eq!(
                                    (&found.nodes, &found.edges),
                                    (&expected.nodes, &expected.edges),
                                    "{what}: at {at:?}"
                                );
                            }
                        };
                        reads_as_written(&loaded, &what);
                        let again = write_from(&loaded, from, caps);
                        assert!(
                            again.metas == new.metas && again.bytes == new.bytes,
                            "{what}: writes the same chunks"
                        );
                        if left_out.edges > 0 {
                            // Inside the history the edge is put back where an
                            // adjacency lacks it, left out where an end's row
                            // is lost, or refused.
                            let earlier = load(Some(epochs[0])).map(|graph| graph.left_out);
                            assert!(
                                match &earlier {
                                    Ok(earlier) => !earlier.is_empty(),
                                    Err(error) => matches!(error, Error::Corruption(_)),
                                },
                                "{what}: a delete inside the history: {earlier:?}"
                            );
                        }
                        total += left_out;

                        let loaded = Arc::new(loaded);
                        loaded.set_checkpoint_baseline(image_id(1));
                        let file = Written::of(chunks.metas.clone(), chunks.bytes.clone());
                        let next =
                            checkpoint_with(&loaded, Some((image_id(1), &file)), 2, caps, from);
                        let next = read_lpg_section_into(
                            &next.image,
                            backward_edges,
                            Values::Kept(None),
                            from,
                        )
                        .unwrap_or_else(|error| panic!("{what}, the next: {error}"))
                        .1
                        .remove(0);
                        assert!(
                            next.left_out.is_empty(),
                            "{what}, the next: {:?}",
                            next.left_out
                        );
                        reads_as_written(&next.store, &what);
                    }
                }
            }
        }
        assert!(
            total.edges > 200 && total.entries > 200,
            "enough was left out: {total:?}"
        );
    }
}
