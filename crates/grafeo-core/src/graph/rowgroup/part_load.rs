//! Reading a row group's part back from the database file (#713).
//!
//! A read or a write that meets a part on file stops with [`Missing`]; the
//! store then loads the part here, outside its lock, and runs the call
//! again. A load takes the part's chunks under the read lock, fetches them
//! through the database file ([`ChunkFetch`]) with the lock released,
//! decodes them with the reader's own decoders (`section`), and installs the
//! value under the write lock: a part a concurrent load put in first keeps
//! its value ([`Installed::Raced`]), and a part a checkpoint gave other
//! chunks meanwhile is read again from those ([`Installed::Moved`]).
//!
//! What a load puts in memory is granted before it is installed, with the
//! store's lock released: asked of the memory limit, once more after the
//! buffer manager freed what it can, and then refused or taken past the
//! limit, as its caller's [`Room`] says.
//!
//! A fetch checks each chunk's CRC, and a load that the bytes are what the
//! directory, the metadata and the zones say of them, which is all an open
//! reads: rows of the group, as many as the metadata counts, values in their
//! bounds, ids of the graph. What is wrong is a corruption that names the
//! file, the part and the chunk; the part stays on file, so every read of it
//! says the same.

use std::collections::BTreeSet;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use grafeo_common::change::Table;
use grafeo_common::memory::buffer::{MemoryGrant, MemoryRegion};
use grafeo_common::storage::{ChunkFetch, ChunkMeta, SectionType};
use grafeo_common::utils::error::{Error, LimitBound, Result};

use super::account::{bytes_by_region, holding};
use super::adjacency::Adjacency;
use super::adjacency_chunk;
use super::bitset::Bitset;
use super::column::FileChunk;
use super::residency::{ChunkRef, ChunkRefs, Installed, Missing, PartKind, ResidencyCounters};
use super::section::{Bounds, id_rows, true_rows};
use super::versions::Versions;
use super::{EdgeEnds, Inner, RowGroupStore, locate};

/// How many times one load reads chunks that a checkpoint moved before it
/// gives up: each checkpoint that overtakes it costs one more read, and a
/// load that keeps losing the race reports it instead of running on.
pub(super) const MAX_MOVES: usize = 64;

/// What a load does when the memory limit has no room for it, after the
/// buffer manager freed what it can.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Room {
    /// It fails with the limit's refusal, and nothing changed: a write's.
    Refusable,
    /// It takes its grant past the limit: a read's, which keeps working, and
    /// an undo's or a replay's, which must not fail.
    Forced,
}

impl Room {
    /// Whether the memory limit may refuse `writer`: a transaction or an
    /// immediate write. Replay never refuses (the log holds what committed).
    pub(super) fn of(writer: crate::graph::apply::Writer) -> Self {
        match writer {
            crate::graph::apply::Writer::Replay { .. } => Self::Forced,
            _ => Self::Refusable,
        }
    }
}

/// The grants one load takes, outside the store's lock.
struct Grants<'a> {
    store: &'a RowGroupStore,
    room: Room,
    /// Whether one was taken past the limit.
    forced: bool,
}

impl<'a> Grants<'a> {
    fn new(store: &'a RowGroupStore, room: Room) -> Self {
        Self {
            store,
            room,
            forced: false,
        }
    }

    /// A grant of `bytes` in `region`; `None` without a buffer manager.
    ///
    /// # Errors
    ///
    /// The memory limit's refusal of a refusable load.
    fn take(&mut self, bytes: usize, region: MemoryRegion) -> Result<Option<MemoryGrant>> {
        let Some(manager) = self.store.memory.get() else {
            return Ok(None);
        };
        let mut grant = manager.empty_grant(region);
        if grant.try_grow(bytes) || (manager.make_room(bytes) && grant.try_grow(bytes)) {
            return Ok(Some(grant));
        }
        if self.room == Room::Refusable {
            ResidencyCounters::add(&self.store.residency.loads_refused, 1);
            return Err(manager.refusal(LimitBound::MemoryLimit, bytes).into());
        }
        self.forced = true;
        grant.grow_forced(bytes);
        Ok(Some(grant))
    }

    /// Counts the part they were taken for, once it is installed.
    fn installed(&self) {
        let counters = &self.store.residency;
        ResidencyCounters::add(&counters.parts_loaded, 1);
        let taken = if self.forced {
            &counters.loads_forced
        } else {
            &counters.loads_granted
        };
        ResidencyCounters::add(taken, 1);
    }
}

/// The chunks a load reads for a part.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Reading {
    /// The part's own chunks, rows ascending.
    own: ChunkRefs,
    /// For an edge group's ends, the source chunks its versions are read
    /// from (they hold each edge's source); empty otherwise.
    sources: ChunkRefs,
    /// For a column chunk no load has read yet, what the zone stream says
    /// bounds its values: this load checks it.
    bounds: Option<Bounds>,
    /// For the versions, the rows the metadata counts in the chunks, while
    /// they are the ones the open knew (see [`super::NodeGroup::rows_on_file`]).
    rows: Option<u32>,
}

impl Reading {
    /// A read of the chunks `own` alone.
    fn of(own: ChunkRefs) -> Self {
        Self {
            own,
            sources: ChunkRefs::new(),
            bounds: None,
            rows: None,
        }
    }

    /// A read of a column's chunk.
    fn of_column(chunk: FileChunk) -> Self {
        Self {
            bounds: (!chunk.checked).then_some(chunk.bounds),
            ..Self::of(std::iter::once(chunk.file).collect())
        }
    }
}

/// A part read from its chunks, to install.
enum Loaded {
    Versions(Versions),
    Label(Bitset),
    /// With what it takes decoded, from the chunk's first load, and whether
    /// its bytes are in a spill file (a column kept on disk) and not on the
    /// heap.
    Chunk(Bytes, Option<usize>, bool),
    Adjacency(Adjacency),
    Ends(EdgeEnds),
}

impl Loaded {
    /// The heap bytes it holds, and the region its grant is of.
    fn held(&self) -> (usize, MemoryRegion) {
        match self {
            Self::Versions(versions) => (versions.heap_bytes(), MemoryRegion::GraphStorage),
            Self::Label(bits) => (bits.heap_bytes(), MemoryRegion::GraphStorage),
            Self::Chunk(_, _, true) => (0, MemoryRegion::GraphStorage),
            Self::Chunk(bytes, _, false) => (bytes.len(), MemoryRegion::GraphStorage),
            Self::Adjacency(adjacency) => (adjacency.heap_bytes(), MemoryRegion::IndexBuffers),
            Self::Ends(ends) => (ends.heap_bytes(), MemoryRegion::GraphStorage),
        }
    }
}

impl Inner {
    /// `missing`, or the `Whole` of its group when the file holds the
    /// group's history: such a group loads as one.
    fn whole_of(&self, missing: Missing) -> Missing {
        let whole = match missing.table() {
            Table::Nodes => self
                .nodes
                .get(&missing.group())
                .is_some_and(|group| group.whole.is_some()),
            Table::Edges => self
                .edges
                .get(&missing.group())
                .is_some_and(|group| group.whole.is_some()),
        };
        if whole {
            missing.with_kind(PartKind::Whole)
        } else {
            missing
        }
    }
}

impl Inner {
    /// What a load of `missing` reads, under the read lock: `None` when the
    /// part is in memory now (or its group is gone).
    fn reading(&self, missing: Missing) -> Option<Reading> {
        let own = |refs: &ChunkRefs| Some(Reading::of(refs.clone()));
        match missing.table() {
            Table::Nodes => {
                let group = self.nodes.get(&missing.group())?;
                match missing.kind() {
                    PartKind::Versions => (!group.versions.is_resident()).then(|| Reading {
                        rows: group.rows_on_file,
                        ..Reading::of(group.versions.refs().clone())
                    }),
                    PartKind::Label(label) => {
                        let part = group.labels.get(&label)?;
                        (!part.is_resident()).then(|| own(part.refs()))?
                    }
                    PartKind::Adjacency { outgoing } => {
                        let part = if outgoing {
                            &group.outgoing
                        } else {
                            &group.incoming
                        };
                        (!part.is_resident()).then(|| own(part.refs()))?
                    }
                    PartKind::ColumnChunk { key, chunk } => group
                        .columns
                        .chunk_on_file(key, chunk)
                        .map(Reading::of_column),
                    PartKind::Ends | PartKind::Whole => None,
                }
            }
            Table::Edges => {
                let group = self.edges.get(&missing.group())?;
                match missing.kind() {
                    PartKind::Versions => (!group.versions.is_resident()).then(|| Reading {
                        rows: group.rows_on_file,
                        ..Reading::of(group.versions.refs().clone())
                    }),
                    // One read of the group gives both: a checkpoint cannot
                    // pair an old target chunk with a new source chunk.
                    PartKind::Ends => (!group.ends.is_resident()).then(|| Reading {
                        sources: group.versions.refs().clone(),
                        ..Reading::of(group.ends.refs().clone())
                    }),
                    PartKind::ColumnChunk { key, chunk } => group
                        .columns
                        .chunk_on_file(key, chunk)
                        .map(Reading::of_column),
                    PartKind::Label(_) | PartKind::Adjacency { .. } | PartKind::Whole => None,
                }
            }
        }
    }

    /// Puts `loaded`, read as `reading` says, into its part, and `grant`, taken
    /// for it, into the account's; a part not installed drops both.
    fn install(
        &mut self,
        missing: Missing,
        reading: &Reading,
        loaded: Loaded,
        grant: Option<MemoryGrant>,
    ) -> Result<Installed> {
        // A load changes what a group holds behind an open bracket's reading.
        self.close_bracket();
        let thaws = self.account.sink(missing.table());
        let installed = match (missing.table(), loaded) {
            (Table::Nodes, loaded) => {
                let Some(group) = self.nodes.get_mut(&missing.group()) else {
                    return Ok(Installed::Raced);
                };
                let held = group.lines();
                let installed = match (missing.kind(), loaded) {
                    (PartKind::Versions, Loaded::Versions(versions)) => {
                        group.versions.install(&reading.own, versions)
                    }
                    (PartKind::Label(label), Loaded::Label(bits)) => {
                        match group.labels.get_mut(&label) {
                            Some(part) => part.install(&reading.own, bits),
                            None => Installed::Raced,
                        }
                    }
                    (PartKind::Adjacency { outgoing }, Loaded::Adjacency(adjacency)) => {
                        let part = if outgoing {
                            &mut group.outgoing
                        } else {
                            &mut group.incoming
                        };
                        part.install(&reading.own, adjacency)
                    }
                    (
                        PartKind::ColumnChunk { key, chunk },
                        Loaded::Chunk(bytes, decoded, spilled),
                    ) => {
                        let loaded = (bytes, decoded, spilled);
                        group
                            .columns
                            .install_chunk(key, chunk, &reading.own[0], loaded, &thaws)?
                    }
                    _ => return Err(Error::Internal(format!("{missing}: read as another part"))),
                };
                if installed == Installed::Done {
                    group.label_bytes = group.label_bytes_now();
                }
                self.account.moved(&held, &group.lines());
                installed
            }
            (Table::Edges, loaded) => {
                let Some(group) = self.edges.get_mut(&missing.group()) else {
                    return Ok(Installed::Raced);
                };
                let held = group.lines();
                let installed = match (missing.kind(), loaded) {
                    (PartKind::Versions, Loaded::Versions(versions)) => {
                        group.versions.install(&reading.own, versions)
                    }
                    (PartKind::Ends, Loaded::Ends(ends)) => {
                        if group.versions.refs() == &reading.sources {
                            group.ends.install(&reading.own, ends)
                        } else if group.ends.is_resident() {
                            Installed::Raced
                        } else {
                            Installed::Moved
                        }
                    }
                    (
                        PartKind::ColumnChunk { key, chunk },
                        Loaded::Chunk(bytes, decoded, spilled),
                    ) => {
                        let loaded = (bytes, decoded, spilled);
                        group
                            .columns
                            .install_chunk(key, chunk, &reading.own[0], loaded, &thaws)?
                    }
                    _ => return Err(Error::Internal(format!("{missing}: read as another part"))),
                };
                self.account.moved(&held, &group.lines());
                installed
            }
        };
        if installed == Installed::Done {
            self.on_file = self.on_file.saturating_sub(1);
            if let Some(grant) = grant {
                self.account.adopt(grant);
            }
            // The grants cover what the load put in memory.
            self.settle();
        }
        Ok(installed)
    }
}

/// Fetches `refs` from `files`, counting each; an error names the part
/// `missing` names and the rows of the chunk.
fn fetch(
    files: &dyn ChunkFetch,
    missing: Missing,
    refs: &ChunkRefs,
    counters: &ResidencyCounters,
) -> Result<Vec<Bytes>> {
    refs.iter()
        .map(|chunk| {
            ResidencyCounters::add(&counters.chunks_fetched, 1);
            grafeo_common::testing::residency::run_instead_of_fetch()?;
            files
                .fetch(SectionType::LpgStore, &chunk.meta, chunk.place)
                .map_err(|error| error.wrapped(part_of(missing, &chunk.meta)))
        })
        .collect()
}

/// Where chunk `meta` of the part `missing` names is, for an error.
fn part_of(missing: Missing, meta: &ChunkMeta) -> String {
    format!(
        "LPG section, the {} of {:?} row group {}, rows {} to {}",
        missing.kind(),
        missing.table(),
        missing.group(),
        meta.row_start,
        meta.row_start + u64::from(meta.row_count).saturating_sub(1)
    )
}

/// What a graph knows that a load checks the ids in a chunk against: an open
/// reads none of them.
struct Known<'a> {
    store: &'a RowGroupStore,
    next_node: u64,
    next_edge: u64,
}

impl<'a> Known<'a> {
    fn of(store: &'a RowGroupStore) -> Self {
        Self {
            store,
            next_node: store.next_node_id.load(Ordering::Acquire),
            next_edge: store.next_edge_id.load(Ordering::Acquire),
        }
    }

    /// Checks that `node`, an end of edge `edge`, has an id the graph gave.
    fn check_node(&self, edge: u64, node: u64) -> std::result::Result<(), String> {
        if node < self.next_node {
            Ok(())
        } else {
            Err(format!(
                "edge {edge} ends at node {node}, past the last one the graph gave an id"
            ))
        }
    }

    /// Checks that the graph has an edge type for each of `types`.
    fn check_edge_types(
        &self,
        types: impl IntoIterator<Item = u32>,
    ) -> std::result::Result<(), String> {
        let types: BTreeSet<u32> = types.into_iter().collect();
        let inner = self.store.inner.read();
        match types
            .iter()
            .find(|id| inner.edge_types.get_name(**id).is_none())
        {
            Some(id) => Err(format!("edge type {id} is not in the graph's dictionary")),
            None => Ok(()),
        }
    }
}

/// Decodes the part `missing` names from its chunks, `own` and `sources` as
/// [`Reading`] holds them, keeping the rows of its store group only (a
/// chunk of a file row group may run into the next store group). The error
/// says where what is wrong is.
fn decode(
    missing: Missing,
    reading: &Reading,
    own: &[Bytes],
    sources: &[Bytes],
    known: &Known<'_>,
) -> std::result::Result<Loaded, String> {
    let group = missing.group();
    let in_group = |id: u64| {
        let (at, row) = locate(id);
        (at == group).then_some(row)
    };
    let chunks = || reading.own.iter().zip(own);
    let at = |chunk: &ChunkRef, what: String| format!("{}: {what}", part_of(missing, &chunk.meta));
    let anywhere = |what: String| match reading.own.first() {
        Some(chunk) => at(chunk, what),
        None => what,
    };
    match missing.kind() {
        PartKind::Versions => {
            let mut versions = Versions::default();
            let mut rows = 0;
            for (chunk, bytes) in chunks() {
                let ids: Vec<u64> = match missing.table() {
                    Table::Nodes => true_rows(bytes, &chunk.meta),
                    Table::Edges => id_rows(bytes, &chunk.meta)
                        .map(|rows| rows.into_iter().map(|(id, _)| id).collect()),
                }
                .map_err(|what| at(chunk, what))?;
                for row in ids.into_iter().filter_map(in_group) {
                    versions.set_always(row);
                    rows += 1;
                }
            }
            if let Some(counted) = reading.rows.filter(|counted| *counted != rows) {
                return Err(anywhere(format!(
                    "{rows} rows, where the metadata counts {counted}"
                )));
            }
            Ok(Loaded::Versions(versions))
        }
        PartKind::Label(_) => {
            let mut bits = Bitset::default();
            for (chunk, bytes) in chunks() {
                for row in true_rows(bytes, &chunk.meta)
                    .map_err(|what| at(chunk, what))?
                    .into_iter()
                    .filter_map(in_group)
                {
                    bits.set(row);
                }
            }
            Ok(Loaded::Label(bits))
        }
        PartKind::ColumnChunk { .. } => {
            let (chunk, bytes) = chunks()
                .next()
                .ok_or_else(|| anywhere("no bytes".to_string()))?;
            let decoded = reading
                .bounds
                .as_ref()
                .map(|bounds| super::column::checked_size(&chunk.meta, bytes, bounds))
                .transpose()
                .map_err(|what| at(chunk, what))?;
            Ok(Loaded::Chunk(bytes.clone(), decoded, false))
        }
        PartKind::Adjacency { .. } => {
            let mut adjacency = Adjacency::default();
            let mut types = BTreeSet::new();
            // The row of the last list, its chunk's rows, the next piece of it
            // and the entries so far.
            let mut list_so_far = None;
            for (chunk, bytes) in chunks() {
                // The format's cap, not one an image was written with: the
                // store's image changes with every checkpoint.
                let cap = grafeo_common::storage::ChunkCaps::DEFAULT.max_rows;
                let decoded = adjacency_chunk::decode(bytes, chunk.meta.row_count, cap)
                    .map_err(|error| at(chunk, error.to_string()))?;
                let first_entry = decoded.first_entry as usize;
                for (offset, list) in decoded.lists.iter().enumerate() {
                    let node = chunk.meta.row_start + offset as u64;
                    for entry in list {
                        if entry.edge >= known.next_edge || entry.other >= known.next_node {
                            return Err(at(
                                chunk,
                                format!(
                                    "node {node} lists edge {} to node {}, past the last ones the \
                                     graph gave an id",
                                    entry.edge, entry.other
                                ),
                            ));
                        }
                        types.insert(entry.edge_type);
                    }
                }
                if chunk.meta.column_id > 0 {
                    // A piece continues the list of its row, which the chunk
                    // before it began.
                    let expected = (chunk.meta.row_start, 1, chunk.meta.column_id, first_entry);
                    let list = decoded.lists.into_iter().next().unwrap_or_default();
                    let sorts = adjacency
                        .last_sorted()
                        .is_none_or(|last| list.first().is_none_or(|first| last < first));
                    if list_so_far != Some(expected) || !sorts {
                        return Err(at(
                            chunk,
                            format!(
                                "piece {} from entry {first_entry} does not continue the list \
                                 before it",
                                chunk.meta.column_id
                            ),
                        ));
                    }
                    list_so_far = Some((
                        chunk.meta.row_start,
                        1,
                        chunk.meta.column_id + 1,
                        first_entry + list.len(),
                    ));
                    adjacency.extend_last_sorted(list);
                    continue;
                }
                if first_entry != 0 {
                    return Err(at(chunk, format!("a first chunk from entry {first_entry}")));
                }
                list_so_far = Some((
                    chunk.meta.row_start,
                    chunk.meta.row_count,
                    1,
                    decoded.lists.first().map_or(0, Vec::len),
                ));
                for (offset, list) in decoded.lists.into_iter().enumerate() {
                    if list.is_empty() {
                        continue;
                    }
                    if let Some(row) = in_group(chunk.meta.row_start + offset as u64) {
                        adjacency.push_sorted(row, list);
                    }
                }
            }
            known.check_edge_types(types).map_err(anywhere)?;
            adjacency.shrink_to_fit();
            Ok(Loaded::Adjacency(adjacency))
        }
        PartKind::Ends => {
            // The sources come from the versions' chunks, the targets and
            // types from the part's own, chunk for chunk in the same order.
            let mut ends = EdgeEnds::default();
            let rows_of = |refs: &ChunkRefs, bytes: &[Bytes], column: u32| {
                let mut rows = Vec::new();
                for (chunk, bytes) in refs.iter().zip(bytes) {
                    if chunk.meta.column_id == column {
                        rows.extend(id_rows(bytes, &chunk.meta).map_err(|what| at(chunk, what))?);
                    }
                }
                Ok::<_, String>(rows)
            };
            let sources = rows_of(&reading.sources, sources, super::section::COLUMN_SOURCE)?;
            let targets = rows_of(&reading.own, own, super::section::COLUMN_TARGET)?;
            let types = rows_of(&reading.own, own, super::section::COLUMN_EDGE_TYPE)?;
            let ids = |rows: &[(u64, u64)]| rows.iter().map(|(id, _)| *id).collect::<Vec<_>>();
            if ids(&targets) != ids(&sources) || ids(&types) != ids(&sources) {
                return Err(anywhere(format!(
                    "{} sources, {} targets and {} types, not of the same rows",
                    sources.len(),
                    targets.len(),
                    types.len()
                )));
            }
            let mut seen = BTreeSet::new();
            for ((&(id, src), &(_, dst)), &(_, edge_type)) in
                sources.iter().zip(&targets).zip(&types)
            {
                let Some(row) = in_group(id) else {
                    continue;
                };
                known.check_node(id, src).map_err(anywhere)?;
                known.check_node(id, dst).map_err(anywhere)?;
                let edge_type = u32::try_from(edge_type)
                    .map_err(|_| anywhere(format!("edge {id} has type {edge_type}")))?;
                seen.insert(edge_type);
                ends.put(row, src, dst, edge_type);
            }
            known.check_edge_types(seen).map_err(anywhere)?;
            Ok(Loaded::Ends(ends))
        }
        PartKind::Whole => Err("a whole group is read by `load_whole`".to_string()),
    }
}

impl RowGroupStore {
    /// `loaded`, a chunk of a vector-indexed node property column of a store
    /// that keeps those on disk, written into a spill file and read there; any
    /// other part as it is. A file that cannot be written leaves the chunk on
    /// the heap: the read goes on. Under no lock, so the write blocks no
    /// reader.
    fn kept_off_the_heap(&self, missing: Missing, loaded: Loaded) -> Loaded {
        let (Some(spill), Table::Nodes, PartKind::ColumnChunk { key, .. }) =
            (self.kept_on_disk(), missing.table(), missing.kind())
        else {
            return loaded;
        };
        let Loaded::Chunk(bytes, decoded, false) = loaded else {
            return loaded;
        };
        // Only a build with vector indexes has a column to keep on disk.
        #[cfg(feature = "vector-index")]
        let indexed = {
            let inner = self.inner.read();
            inner
                .keys
                .get_name(key)
                .is_some_and(|name| inner.has_vector_index_on(name.as_str()))
        };
        #[cfg(not(feature = "vector-index"))]
        let indexed = {
            let _ = key;
            false
        };
        if !indexed {
            return Loaded::Chunk(bytes, decoded, false);
        }
        // A spill file that cannot be written (the spill limit, a full disk) leaves the chunk
        // on the heap, where the vector consumer reports it: its tier then says so.
        match spill.write(&bytes) {
            Ok(mapped) => Loaded::Chunk(mapped, decoded, true),
            Err(_) => Loaded::Chunk(bytes, decoded, false),
        }
    }

    /// Loads `missing` from the database file and installs it; the caller
    /// runs again. Its size is known once it is decoded, so until its grant
    /// each load holds one part the memory limit does not count.
    ///
    /// # Errors
    ///
    /// The fetch's corruption or I/O error, or a decode that fails, naming
    /// the database file; the memory limit's refusal, as `room` says; an
    /// internal error for a store without a file, a part on file that names
    /// no chunk or a load a checkpoint keeps overtaking.
    pub(super) fn load(&self, missing: Missing, room: Room) -> Result<()> {
        let Some(files) = self.files() else {
            return Err(Error::Internal(format!(
                "{missing}, and the store has no database file to read it from"
            )));
        };
        for _ in 0..MAX_MOVES {
            let reading = {
                let inner = self.inner.read();
                // At every try: the checkpoint that moved the chunks may have
                // written the group's first history, and no part of the group
                // has chunks of its own from then on.
                let whole = inner.whole_of(missing);
                if whole.kind() == PartKind::Whole {
                    drop(inner);
                    return self.load_whole(files.as_ref(), whole, room);
                }
                match inner.reading(missing) {
                    None => return Ok(()),
                    Some(reading) => reading,
                }
            };
            // Read from no chunk, it would come back empty, its rows gone.
            if reading.own.is_empty() {
                return Err(Error::Internal(format!(
                    "{missing}, and it names no chunk of the file"
                )));
            }
            let fetch = |refs| fetch(files.as_ref(), missing, refs, &self.residency);
            let fetched = fetch(&reading.own).and_then(|own| Ok((own, fetch(&reading.sources)?)));
            let (own, sources) = match fetched {
                Ok(fetched) => fetched,
                Err(error) => {
                    // A checkpoint may have moved the chunks and trimmed the
                    // old ones: read the new ones.
                    if self.inner.read().reading(missing).as_ref() != Some(&reading) {
                        ResidencyCounters::add(&self.residency.moved_retries, 1);
                        continue;
                    }
                    return Err(files.in_file(error));
                }
            };
            let loaded = decode(missing, &reading, &own, &sources, &Known::of(self))
                .map_err(|what| files.in_file(Error::corruption(what)))?;
            let loaded = self.kept_off_the_heap(missing, loaded);
            let mut grants = Grants::new(self, room);
            let (bytes, region) = loaded.held();
            let (loaded, grant) = match (loaded, grants.take(bytes, region)?) {
                // A chunk in memory holds its grant, as the open's do.
                (Loaded::Chunk(bytes, decoded, false), Some(grant)) => {
                    (Loaded::Chunk(holding(bytes, grant), decoded, false), None)
                }
                taken => taken,
            };
            grafeo_common::testing::residency::run_before_install();
            let installed = self
                .inner
                .write()
                .install(missing, &reading, loaded, grant)?;
            match installed {
                Installed::Done => {
                    grants.installed();
                    return Ok(());
                }
                Installed::Raced => {
                    ResidencyCounters::add(&self.residency.duplicate_installs, 1);
                    return Ok(());
                }
                Installed::Moved => ResidencyCounters::add(&self.residency.moved_retries, 1),
            }
        }
        Err(Error::Internal(format!(
            "{missing}: checkpoints moved its chunks {MAX_MOVES} times while it loaded"
        )))
    }
}

/// A row group read back whole from all its chunks.
enum WholeGroup {
    Nodes(Box<super::NodeGroup>),
    Edges(Box<super::EdgeGroup>),
}

impl WholeGroup {
    /// What it holds by its walk, as its install counts it.
    fn walk_lines(&self) -> super::account::Lines {
        match self {
            Self::Nodes(group) => group.walk_lines(),
            Self::Edges(group) => group.walk_lines(),
        }
    }
}

/// Whether a property chunk of row group `group` stays encoded in its column:
/// it lies inside the group, where one that runs into the next is decoded.
fn stays_encoded(meta: &grafeo_common::storage::ChunkMeta, group: u64) -> bool {
    let end = meta.row_start + u64::from(meta.row_count) - 1;
    locate(meta.row_start).0 == group && locate(end).0 == group
}

/// Builds the group `missing` names from `refs`, every chunk of it in file
/// order, with the parts' own decoders and the reader's history restore.
fn build_whole(
    missing: Missing,
    refs: &ChunkRefs,
    bytes: &[Bytes],
    keeps_incoming: bool,
    thaws: &super::account::ThawSink,
    (known, rows): (&Known<'_>, Option<u32>),
) -> std::result::Result<WholeGroup, String> {
    use grafeo_common::storage::{ChunkKind, ChunkNamespace};

    let index = missing.group();
    let nodes = missing.table() == Table::Nodes;
    // The group's chunks by the part they hold.
    let mut parts: std::collections::BTreeMap<PartKind, (ChunkRefs, Vec<Bytes>)> =
        std::collections::BTreeMap::new();
    let mut sources = (ChunkRefs::new(), Vec::new());
    let mut properties = Vec::new();
    let mut history = Vec::new();
    for (chunk, bytes) in refs.iter().zip(bytes) {
        let meta = &chunk.meta;
        let kind = match (meta.kind, meta.namespace) {
            (ChunkKind::History, _) => {
                history.push((*meta, bytes.clone()));
                continue;
            }
            (_, ChunkNamespace::NodeProperties | ChunkNamespace::EdgeProperties) => {
                properties.push((*meta, bytes.clone()));
                continue;
            }
            (_, ChunkNamespace::NodeStructure) => PartKind::Versions,
            (_, ChunkNamespace::NodeLabels) => PartKind::Label(meta.column_id),
            (_, ChunkNamespace::OutgoingAdjacency) => PartKind::Adjacency { outgoing: true },
            (_, ChunkNamespace::IncomingAdjacency) if keeps_incoming => {
                PartKind::Adjacency { outgoing: false }
            }
            (_, ChunkNamespace::IncomingAdjacency) => continue,
            (_, ChunkNamespace::EdgeStructure)
                if meta.column_id == super::section::COLUMN_SOURCE =>
            {
                sources.0.push(*chunk);
                sources.1.push(bytes.clone());
                PartKind::Versions
            }
            (_, ChunkNamespace::EdgeStructure) => PartKind::Ends,
            _ => return Err(format!("a chunk a row group does not hold: {meta:?}")),
        };
        let entry = parts.entry(kind).or_default();
        entry.0.push(*chunk);
        entry.1.push(bytes.clone());
    }
    let part = |kind: PartKind| {
        let (own, bytes) = parts.get(&kind).cloned().unwrap_or_default();
        let ends = kind == PartKind::Ends;
        let reading = Reading {
            own,
            sources: if ends {
                sources.0.clone()
            } else {
                ChunkRefs::new()
            },
            rows: rows.filter(|_| kind == PartKind::Versions),
            ..Reading::of(ChunkRefs::new())
        };
        let source_bytes: &[Bytes] = if ends { &sources.1 } else { &[] };
        decode(
            missing.with_kind(kind),
            &reading,
            &bytes,
            source_bytes,
            known,
        )
    };
    // The history's thaws are in the group's walk, which its install counts:
    // reported to a sink of their own, then the store's from the install on.
    let build_sink = super::account::ThawSink::scratch(missing.table());
    let mut scratch = Inner::default();
    if nodes {
        let mut group = super::NodeGroup::new(index);
        if let Loaded::Versions(versions) = part(PartKind::Versions)? {
            group.versions = super::residency::Part::in_memory(versions);
        }
        for kind in parts.keys().copied().collect::<Vec<_>>() {
            match (kind, part(kind)?) {
                (PartKind::Label(label), Loaded::Label(bits)) => {
                    group
                        .labels
                        .insert(label, super::residency::Part::in_memory(bits));
                }
                (PartKind::Adjacency { outgoing: true }, Loaded::Adjacency(adjacency)) => {
                    group.outgoing = super::residency::Part::in_memory(adjacency);
                }
                (PartKind::Adjacency { outgoing: false }, Loaded::Adjacency(adjacency)) => {
                    group.incoming = super::residency::Part::in_memory(adjacency);
                }
                _ => {}
            }
        }
        add_properties(&mut group.columns, index, &properties, &build_sink)?;
        scratch.nodes.insert(index, group);
    } else {
        let mut group = super::EdgeGroup::new(index);
        if let Loaded::Versions(versions) = part(PartKind::Versions)? {
            group.versions = super::residency::Part::in_memory(versions);
        }
        if let Loaded::Ends(ends) = part(PartKind::Ends)? {
            group.ends = super::residency::Part::in_memory(ends);
        }
        add_properties(&mut group.columns, index, &properties, &build_sink)?;
        scratch.edges.insert(index, group);
    }
    // The history, as the reader restores it, on the group alone. The store's
    // epoch is at or after the image's.
    let epoch = known.store.epoch.load(Ordering::Acquire);
    let mut kept = super::section::LoadedHistory::default();
    for (meta, bytes) in &history {
        super::section::read_history_into(
            &scratch,
            &mut kept,
            meta,
            bytes,
            epoch,
            false,
            Some(index),
        )
        .map_err(|what| format!("{}: {what}", part_of(missing, meta)))?;
    }
    if let Some(label) = kept.unknown_label(&known.store.inner.read().labels) {
        return Err(format!(
            "its label history names label {label}, which is not in the graph's dictionary"
        ));
    }
    kept.apply(&mut scratch)?;
    let built = if nodes {
        scratch.nodes.remove(&index).map(|mut group| {
            group.columns.report_thaws_to(thaws);
            group.retally();
            WholeGroup::Nodes(Box::new(group))
        })
    } else {
        scratch.edges.remove(&index).map(|mut group| {
            group.columns.report_thaws_to(thaws);
            group.retally();
            WholeGroup::Edges(Box::new(group))
        })
    };
    built.ok_or_else(|| "the group left its scratch store".to_string())
}

/// Adds a whole group's property chunks to its columns as the reader does:
/// a chunk inside the group stays as its bytes, one that runs into the next
/// group is decoded into the values of this group's rows.
fn add_properties(
    columns: &mut super::column::Columns,
    index: u64,
    properties: &[(grafeo_common::storage::ChunkMeta, Bytes)],
    thaws: &super::account::ThawSink,
) -> std::result::Result<(), String> {
    use crate::codec::column_chunk::decode_column_chunk_bytes;

    for (meta, bytes) in properties {
        let decoded = decode_column_chunk_bytes(bytes, meta.codec, meta.row_count)
            .map_err(|error| error.to_string())?;
        if decoded.epochs.is_some() || decoded.values.iter().any(|(_, value)| value.is_null()) {
            return Err(format!(
                "column {} from row {} holds epochs or a null, which are not written",
                meta.column_id, meta.row_start
            ));
        }
        if stays_encoded(meta, index) {
            let first_row = locate(meta.row_start).1;
            let decoded_bytes = super::column::decoded_size(first_row, &decoded.values);
            columns.add_cold_reporting(
                meta.column_id,
                first_row,
                meta.row_count,
                meta.codec,
                bytes.clone(),
                Some(thaws.clone()),
                decoded_bytes,
                None,
            );
            continue;
        }
        for (offset, value) in decoded.values {
            let (at, row) = locate(meta.row_start + u64::from(offset));
            if at == index {
                columns
                    .set(meta.column_id, row, &value)
                    .map_err(|missing| missing.to_string())?;
            }
        }
    }
    Ok(())
}

impl Inner {
    /// The rows the metadata counts in the group `missing` names, while its
    /// chunks are the ones the open knew.
    fn rows_on_file(&self, missing: Missing) -> Option<u32> {
        match missing.table() {
            Table::Nodes => self.nodes.get(&missing.group())?.rows_on_file,
            Table::Edges => self.edges.get(&missing.group())?.rows_on_file,
        }
    }

    /// The `whole` chunks of the group `missing` names while it is on file.
    fn whole_on_file(&self, missing: Missing) -> Option<ChunkRefs> {
        match missing.table() {
            Table::Nodes => self
                .nodes
                .get(&missing.group())
                .filter(|group| !group.versions.is_resident())
                .and_then(|group| group.whole.clone()),
            Table::Edges => self
                .edges
                .get(&missing.group())
                .filter(|group| !group.versions.is_resident())
                .and_then(|group| group.whole.clone()),
        }
    }

    /// The bytes the chunks a load of `missing` reads take in the file; 0
    /// when the part is in memory.
    pub(super) fn stored_bytes(&self, missing: Missing) -> usize {
        let whole = self.whole_of(missing);
        let chunks = if whole.kind() == PartKind::Whole {
            self.whole_on_file(whole)
        } else {
            self.reading(missing).map(|reading| reading.own)
        };
        let bytes: u64 = chunks
            .iter()
            .flatten()
            .map(|chunk| chunk.place.length)
            .sum();
        usize::try_from(bytes).unwrap_or(usize::MAX)
    }

    /// Swaps in a group read back whole, when it is still on file and read
    /// from `refs`, with the `grants` taken for it; lists its vectors.
    fn install_whole(
        &mut self,
        missing: Missing,
        refs: &ChunkRefs,
        built: WholeGroup,
        grants: [Option<MemoryGrant>; 2],
    ) -> Installed {
        self.close_bracket();
        let found = match missing.table() {
            Table::Nodes => self.nodes.get(&missing.group()).map(|group| {
                (
                    group.versions.is_resident(),
                    group.whole.as_ref() == Some(refs),
                    group.walk_lines(),
                    group.listed,
                )
            }),
            Table::Edges => self.edges.get(&missing.group()).map(|group| {
                (
                    group.versions.is_resident(),
                    group.whole.as_ref() == Some(refs),
                    group.walk_lines(),
                    group.listed,
                )
            }),
        };
        let (held, before) = match found {
            None | Some((true, _, _, _)) => return Installed::Raced,
            Some((false, false, _, _)) => return Installed::Moved,
            Some((false, true, held, before)) => (held, before),
        };
        let (after, keys) = match built {
            WholeGroup::Nodes(mut group) => {
                let Some(old) = self.nodes.get_mut(&missing.group()) else {
                    return Installed::Raced;
                };
                group.marks = std::mem::take(&mut old.marks);
                group.whole = old.whole.take();
                group.rows_on_file = old.rows_on_file;
                group.listed = before;
                *old = *group;
                (old.walk_lines(), old.columns.keys().collect::<Vec<_>>())
            }
            WholeGroup::Edges(mut group) => {
                let Some(old) = self.edges.get_mut(&missing.group()) else {
                    return Installed::Raced;
                };
                group.marks = std::mem::take(&mut old.marks);
                group.whole = old.whole.take();
                group.rows_on_file = old.rows_on_file;
                group.listed = before;
                *old = *group;
                (old.walk_lines(), old.columns.keys().collect::<Vec<_>>())
            }
        };
        self.account.moved(&held, &after);
        // On file it had no column to count.
        for key in keys {
            self.account.column_made(missing.table(), key);
        }
        self.relist_group(missing.table() == Table::Nodes, missing.group(), before);
        self.on_file = self.on_file.saturating_sub(1);
        for grant in grants.into_iter().flatten() {
            self.account.adopt(grant);
        }
        // The grants cover what the load put in memory.
        self.settle();
        Installed::Done
    }
}

impl RowGroupStore {
    /// Loads a group the file holds `History` chunks of, as one part.
    fn load_whole(&self, files: &dyn ChunkFetch, missing: Missing, room: Room) -> Result<()> {
        for _ in 0..MAX_MOVES {
            let (refs, keeps_incoming, thaws, rows) = {
                let inner = self.inner.read();
                let Some(refs) = inner.whole_on_file(missing) else {
                    return Ok(());
                };
                (
                    refs,
                    inner.keeps_incoming(),
                    inner.account.sink(missing.table()),
                    inner.rows_on_file(missing),
                )
            };
            let mut bytes = match fetch(files, missing, &refs, &self.residency) {
                Ok(bytes) => bytes,
                Err(error) => {
                    if self.inner.read().whole_on_file(missing).as_ref() != Some(&refs) {
                        ResidencyCounters::add(&self.residency.moved_retries, 1);
                        continue;
                    }
                    return Err(files.in_file(error));
                }
            };
            let mut grants = Grants::new(self, room);
            // The property chunks that stay encoded hold their grants, as the
            // open's do.
            for (chunk, bytes) in refs.iter().zip(&mut bytes) {
                use grafeo_common::storage::{ChunkKind, ChunkNamespace};
                let meta = &chunk.meta;
                if meta.kind != ChunkKind::History
                    && matches!(
                        meta.namespace,
                        ChunkNamespace::NodeProperties | ChunkNamespace::EdgeProperties
                    )
                    && stays_encoded(meta, missing.group())
                    && let Some(grant) = grants.take(bytes.len(), MemoryRegion::GraphStorage)?
                {
                    *bytes = holding(std::mem::take(bytes), grant);
                }
            }
            let known = (&Known::of(self), rows);
            let built = build_whole(missing, &refs, &bytes, keeps_incoming, &thaws, known)
                .map_err(|what| {
                    files.in_file(Error::corruption(format!("LPG section, {missing}: {what}")))
                })?;
            let [storage, indexes] = bytes_by_region(&built.walk_lines());
            let taken = [
                grants.take(storage, MemoryRegion::GraphStorage)?,
                grants.take(indexes, MemoryRegion::IndexBuffers)?,
            ];
            grafeo_common::testing::residency::run_before_install();
            let installed = self
                .inner
                .write()
                .install_whole(missing, &refs, built, taken);
            match installed {
                Installed::Done => {
                    grants.installed();
                    ResidencyCounters::add(&self.residency.wholes_loaded, 1);
                    if !self.inner.read().listed.is_empty() {
                        self.note_listed();
                    }
                    return Ok(());
                }
                Installed::Raced => {
                    ResidencyCounters::add(&self.residency.duplicate_installs, 1);
                    return Ok(());
                }
                Installed::Moved => ResidencyCounters::add(&self.residency.moved_retries, 1),
            }
        }
        Err(Error::Internal(format!(
            "{missing}: checkpoints moved its chunks {MAX_MOVES} times while it loaded"
        )))
    }
}

/// What a store's parts hold, by whether an eviction may drop them.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ClassBytes {
    /// Clean: the file holds them too.
    pub(super) clean: usize,
    /// Pinned: only memory holds them, or a reader needs them there.
    pub(super) pinned: usize,
}

impl ClassBytes {
    /// Adds `bytes` to the class `clean` says.
    pub(super) fn add(&mut self, clean: bool, bytes: usize) {
        if clean {
            self.clean += bytes;
        } else {
            self.pinned += bytes;
        }
    }
}

/// The clean rule (#713): what an eviction may drop back to the file, and what
/// the report counts as clean. A part goes when its group may
/// (`parts_may_go`) and it is clean itself (`is_clean`); a group read back as
/// one goes whole.
impl super::NodeGroup {
    /// Whether its clean parts may go, with `published` checkpoints of the
    /// store published: no checkpoint runs on its marks, no row of it changed
    /// since its chunks, no dead row's data waits for a reclamation (the file
    /// still holds it), and no stamp or chain lives, which the chunks do not
    /// hold. A parked row's values are in no image a checkpoint that took the
    /// marks after its park wrote; once one is published, the group may go.
    ///
    /// A group read as one goes with nothing of it changed; its chunks hold
    /// its chains too, so with `whole` set (the reload mode) it goes whatever
    /// it lists.
    fn parts_may_go(&self, whole: bool, published: u64) -> bool {
        let unlisted = self.listed == 0;
        !self.diverged
            && self.marks.rows.is_empty()
            && self.dead.is_empty()
            && (self.parked.is_empty() || published > self.parked_at)
            && if self.whole.is_some() {
                (whole || unlisted) && self.versions.is_resident() && self.marks.is_empty()
            } else {
                unlisted
            }
    }

    /// Whether its part `kind` is in memory as its file chunks hold it. A
    /// column's chunks answer for themselves
    /// ([`Columns::add_class_bytes`](super::column::Columns::add_class_bytes)).
    fn is_clean(&self, kind: PartKind) -> bool {
        match kind {
            PartKind::Versions => self.versions.has_file_copy(),
            PartKind::Label(label) => {
                !self.marks.labels.contains(label)
                    && self
                        .labels
                        .get(&label)
                        .is_some_and(super::residency::Part::has_file_copy)
            }
            PartKind::Adjacency { outgoing } => {
                let part = if outgoing {
                    &self.outgoing
                } else {
                    &self.incoming
                };
                !self.marks.adjacency_changed(outgoing) && part.has_file_copy()
            }
            PartKind::ColumnChunk { .. } | PartKind::Ends | PartKind::Whole => false,
        }
    }

    /// Adds what its parts hold to `classes`, from their counts.
    pub(super) fn add_class_bytes(&self, published: u64, classes: &mut ClassBytes) {
        let may_go = self.parts_may_go(false, published);
        // A group read as one goes whole, so all of it is of one class.
        let whole = may_go && self.whole.is_some();
        let clean = |kind| whole || (may_go && self.is_clean(kind));
        classes.add(
            clean(PartKind::Versions),
            self.versions.get().map_or(0, Versions::counted_bytes),
        );
        for (&label, part) in &self.labels {
            classes.add(
                clean(PartKind::Label(label)),
                part.get().map_or(0, Bitset::heap_bytes),
            );
        }
        for (outgoing, part) in [(true, &self.outgoing), (false, &self.incoming)] {
            classes.add(
                clean(PartKind::Adjacency { outgoing }),
                part.get().map_or(0, Adjacency::counted_bytes),
            );
        }
        classes.add(whole, self.label_updates.counted_bytes());
        let pinned = classes.pinned;
        self.columns.add_class_bytes(whole, may_go, classes);
        // The parked rows go with the last column: one that stays may hold their values.
        classes.add(may_go && classes.pinned == pinned, self.waiting_bytes());
    }
}

/// As [`NodeGroup`](super::NodeGroup)'s.
impl super::EdgeGroup {
    fn parts_may_go(&self, whole: bool, published: u64) -> bool {
        let unlisted = self.listed == 0;
        !self.diverged
            && self.marks.rows.is_empty()
            && self.dead.is_empty()
            && (self.parked.is_empty() || published > self.parked_at)
            && if self.whole.is_some() {
                (whole || unlisted) && self.versions.is_resident() && self.marks.is_empty()
            } else {
                unlisted
            }
    }

    fn is_clean(&self, kind: PartKind) -> bool {
        match kind {
            PartKind::Versions => self.versions.has_file_copy(),
            PartKind::Ends => self.ends.has_file_copy(),
            PartKind::Label(_)
            | PartKind::Adjacency { .. }
            | PartKind::ColumnChunk { .. }
            | PartKind::Whole => false,
        }
    }

    pub(super) fn add_class_bytes(&self, published: u64, classes: &mut ClassBytes) {
        let may_go = self.parts_may_go(false, published);
        let whole = may_go && self.whole.is_some();
        let clean = |kind| whole || (may_go && self.is_clean(kind));
        classes.add(
            clean(PartKind::Versions),
            self.versions.get().map_or(0, Versions::counted_bytes),
        );
        classes.add(clean(PartKind::Ends), self.ends_bytes());
        let pinned = classes.pinned;
        self.columns.add_class_bytes(whole, may_go, classes);
        // As for a node group's.
        classes.add(may_go && classes.pinned == pinned, self.waiting_bytes());
    }
}

#[cfg(feature = "testing-residency")]
/// Values a sweep took out of the store, dropped once its lock is released.
type Dropped = Vec<Box<dyn std::any::Any + Send>>;

#[cfg(feature = "testing-residency")]
/// Takes `part`'s value back to the file into `dropped`; whether it did.
fn evict_part<T: Send + 'static>(
    part: &mut super::residency::Part<T>,
    dropped: &mut Dropped,
) -> bool {
    match part.evict() {
        Some(value) => {
            dropped.push(Box::new(value));
            true
        }
        None => false,
    }
}

#[cfg(feature = "testing-residency")]
/// Takes every part of a group read as one back to the file.
fn evict_whole_parts<T: Send + 'static>(
    part: &mut super::residency::Part<T>,
    dropped: &mut Dropped,
) {
    if let Some(value) = part.evict_with_group() {
        dropped.push(Box::new(value));
    }
}

#[cfg(feature = "testing-residency")]
impl super::NodeGroup {
    /// Drops its clean parts back to the file (a group read as one only
    /// when nothing of it is listed, or with `whole` set: the reload mode);
    /// how many parts it dropped, `Whole` counted once. A column it drops
    /// reports its next thaw to `thaws`.
    fn evict_clean(
        &mut self,
        whole: bool,
        published: u64,
        dropped: &mut Dropped,
        thaws: &super::account::ThawSink,
    ) -> usize {
        if !self.parts_may_go(whole, published) {
            return 0;
        }
        let evicted = self.evict_parts(dropped, thaws);
        if evicted > 0 {
            forget_parked_on_file(&mut self.parked, &mut self.columns);
        }
        evicted
    }

    /// What [`evict_clean`](Self::evict_clean) drops once the group may go.
    fn evict_parts(&mut self, dropped: &mut Dropped, thaws: &super::account::ThawSink) -> usize {
        if self.whole.is_some() {
            evict_whole_parts(&mut self.versions, dropped);
            for part in self.labels.values_mut() {
                evict_whole_parts(part, dropped);
            }
            evict_whole_parts(&mut self.outgoing, dropped);
            evict_whole_parts(&mut self.incoming, dropped);
            let columns = std::mem::replace(
                &mut self.columns,
                super::column::Columns::new(Table::Nodes, self.index),
            );
            dropped.push(Box::new(columns));
            dropped.push(Box::new(std::mem::take(&mut self.label_updates)));
            return 1;
        }
        let mut evicted = usize::from(evict_part(&mut self.versions, dropped));
        let clean: Vec<u32> = self
            .labels
            .keys()
            .copied()
            .filter(|&label| self.is_clean(PartKind::Label(label)))
            .collect();
        for label in clean {
            if let Some(part) = self.labels.get_mut(&label) {
                evicted += usize::from(evict_part(part, dropped));
            }
        }
        if self.is_clean(PartKind::Adjacency { outgoing: true }) {
            evicted += usize::from(evict_part(&mut self.outgoing, dropped));
        }
        if self.is_clean(PartKind::Adjacency { outgoing: false }) {
            evicted += usize::from(evict_part(&mut self.incoming, dropped));
        }
        evicted += self.columns.evict_chunks(dropped, thaws);
        self.label_bytes = self.label_bytes_now();
        evicted
    }
}

#[cfg(feature = "testing-residency")]
impl super::EdgeGroup {
    /// As [`NodeGroup::evict_clean`](super::NodeGroup).
    fn evict_clean(
        &mut self,
        whole: bool,
        published: u64,
        dropped: &mut Dropped,
        thaws: &super::account::ThawSink,
    ) -> usize {
        if !self.parts_may_go(whole, published) {
            return 0;
        }
        let evicted = self.evict_parts(dropped, thaws);
        if evicted > 0 {
            forget_parked_on_file(&mut self.parked, &mut self.columns);
        }
        evicted
    }

    /// What [`evict_clean`](Self::evict_clean) drops once the group may go.
    fn evict_parts(&mut self, dropped: &mut Dropped, thaws: &super::account::ThawSink) -> usize {
        if self.whole.is_some() {
            evict_whole_parts(&mut self.versions, dropped);
            evict_whole_parts(&mut self.ends, dropped);
            let columns = std::mem::replace(
                &mut self.columns,
                super::column::Columns::new(Table::Edges, self.index),
            );
            dropped.push(Box::new(columns));
            return 1;
        }
        let mut evicted = usize::from(evict_part(&mut self.versions, dropped));
        evicted += usize::from(evict_part(&mut self.ends, dropped));
        evicted += self.columns.evict_chunks(dropped, thaws);
        evicted
    }
}

/// Unparks the rows of `parked` no column of `columns` in memory holds a
/// value of any more, once their group's parts went back to the file: their
/// values went with them, and the file holds none (`evict_clean`). A hot
/// column that stayed keeps its rows parked.
#[cfg(feature = "testing-residency")]
fn forget_parked_on_file(parked: &mut super::bitset::Bitset, columns: &mut super::column::Columns) {
    let rows: Vec<usize> = parked.rows().collect();
    for row in rows {
        if !columns.in_memory_holds(row) {
            parked.clear(row);
        }
    }
    if parked.is_empty() {
        *parked = super::bitset::Bitset::default();
    }
}

#[cfg(feature = "testing-residency")]
impl Inner {
    /// Drops every clean part back to the file (`whole`: groups read as one
    /// too, whatever they list); how many it dropped.
    fn evict_clean(&mut self, whole: bool, dropped: &mut Dropped) -> usize {
        // A read's thaw is in a column's walk before it is in the account:
        // folded first, so moving the account by the walk takes out only
        // what it holds.
        self.account.fold_thaws();
        self.close_bracket();
        // By the walk: a group dropped whole takes out what it holds, its
        // thaws included, which its columns' count leaves out.
        let mut evicted = 0;
        let published = self.marks_published;
        let thaws = self.account.sink(Table::Nodes);
        for group in self.nodes.values_mut() {
            let held = group.walk_lines();
            let keys: Vec<u32> = group.columns.keys().collect();
            let dropped = group.evict_clean(whole, published, dropped, &thaws);
            self.account.moved(&held, &group.walk_lines());
            if dropped > 0 && group.whole.is_some() {
                // Its columns went with it, where other groups' stay, on file.
                self.account.columns_gone(Table::Nodes, keys);
            }
            evicted += dropped;
        }
        let thaws = self.account.sink(Table::Edges);
        for group in self.edges.values_mut() {
            let held = group.walk_lines();
            let keys: Vec<u32> = group.columns.keys().collect();
            let dropped = group.evict_clean(whole, published, dropped, &thaws);
            self.account.moved(&held, &group.walk_lines());
            if dropped > 0 && group.whole.is_some() {
                // Its columns went with it, where other groups' stay, on file.
                self.account.columns_gone(Table::Edges, keys);
            }
            evicted += dropped;
        }
        self.on_file += evicted;
        // As after a spill: what was dropped leaves the buffer manager's
        // count now, not at the next write's settle.
        self.settle_tight();
        evicted
    }
}

impl Inner {
    /// The bytes of its parts that are only on file: what a read of every
    /// row loads.
    fn bytes_on_file(&self) -> u64 {
        fn length(refs: &ChunkRefs) -> u64 {
            refs.iter().map(|chunk| chunk.place.length).sum()
        }
        fn on_file<T>(part: &super::residency::Part<T>) -> u64 {
            if part.is_resident() {
                0
            } else {
                length(part.refs())
            }
        }
        let mut bytes = 0;
        for group in self.nodes.values() {
            if let Some(whole) = &group.whole {
                if !group.versions.is_resident() {
                    bytes += length(whole);
                }
                continue;
            }
            bytes += on_file(&group.versions)
                + group.labels.values().map(on_file).sum::<u64>()
                + on_file(&group.outgoing)
                + on_file(&group.incoming)
                + group.columns.bytes_on_file();
        }
        for group in self.edges.values() {
            if let Some(whole) = &group.whole {
                if !group.versions.is_resident() {
                    bytes += length(whole);
                }
                continue;
            }
            bytes +=
                on_file(&group.versions) + on_file(&group.ends) + group.columns.bytes_on_file();
        }
        bytes
    }
}

impl RowGroupStore {
    /// The bytes of the store's parts, and its named graphs', that are only
    /// on file (#713): what a read of every row loads. An open adds them to
    /// what it holds to tell whether the database passes its memory limit,
    /// as a release up to 0.6.3, which read the file whole, did.
    #[must_use]
    pub fn bytes_on_file(&self) -> u64 {
        let own = self.inner.read().bytes_on_file();
        own + self
            .graph_names()
            .iter()
            .filter_map(|name| self.graph(name))
            .map(|graph| graph.inner.read().bytes_on_file())
            .sum::<u64>()
    }
}

#[cfg(feature = "testing-residency")]
impl RowGroupStore {
    /// Drops every clean part of the store and its named graphs back to the
    /// database file, as an eviction would (#713): a part read from the file
    /// and unchanged since, not one built in memory, changed, or holding
    /// versions or chains a reader may need. Returns how many it dropped.
    pub fn drop_clean_parts(&self) -> usize {
        self.evict_every_part(false)
    }

    /// [`drop_clean_parts`](Self::drop_clean_parts), and also the groups
    /// that keep history, which their live chains pin otherwise: unchanged
    /// since their chunks, they read back whole, chains included (the
    /// reload mode's drop). Returns how many parts it dropped.
    pub fn drop_every_part(&self) -> usize {
        self.evict_every_part(true)
    }

    /// [`drop_clean_parts`](Self::drop_clean_parts), groups read as one
    /// included whatever they list when `whole` is set (the reload mode).
    fn evict_every_part(&self, whole: bool) -> usize {
        let mut total = self.evict_here(whole);
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                total += graph.evict_here(whole);
            }
        }
        total
    }

    /// The one drop of this store's own parts, not its named graphs'
    /// (`whole`: groups read as one too): [`drop_clean_parts`](Self::drop_clean_parts),
    /// [`drop_every_part`](Self::drop_every_part) and the reload mode all
    /// drop through it.
    fn evict_here(&self, whole: bool) -> usize {
        if self.files().is_none() {
            return 0;
        }
        let mut dropped: Dropped = Vec::new();
        let evicted = self.inner.write().evict_clean(whole, &mut dropped);
        drop(dropped);
        ResidencyCounters::add(&self.residency.parts_evicted, evicted as u64);
        evicted
    }

    /// What its loads and evictions did (#713, for tests).
    #[must_use]
    pub fn residency_counts(&self) -> super::residency::ResidencyCounts {
        self.residency.read()
    }

    /// A reader's clone of the first chunk of key `key`'s column in row group
    /// `group` of `table` (`"nodes"` or `"edges"`), loaded for it; `None` when
    /// there is none or the column is decoded (#713, for tests).
    ///
    /// # Panics
    ///
    /// When the chunk cannot be loaded, or `table` is another name.
    #[must_use]
    pub fn held_chunk(&self, table: &str, group: u64, key: &str) -> Option<Bytes> {
        self.read_with(|inner| {
            let Some(key) = inner.keys.get_id(key) else {
                return Ok(None);
            };
            let columns = match table {
                "nodes" => inner.nodes.get(&group).map(|group| &group.columns),
                "edges" => inner.edges.get(&group).map(|group| &group.columns),
                _ => panic!("no table {table:?}: \"nodes\" or \"edges\""),
            };
            columns.map_or(Ok(None), |columns| columns.first_chunk(key))
        })
        .unwrap_or_else(|error| panic!("the chunk of {key} could not be loaded: {error}"))
    }

    /// Every part of the store and its named graphs that names file chunks,
    /// with them and whether it is in memory (#713, for tests).
    #[must_use]
    pub fn part_refs(&self) -> Vec<PartRefs> {
        let mut parts = Vec::new();
        self.add_part_refs(None, &mut parts);
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                graph.add_part_refs(Some(&name), &mut parts);
            }
        }
        parts
    }

    fn add_part_refs(&self, graph: Option<&str>, parts: &mut Vec<PartRefs>) {
        let inner = self.inner.read();
        let mut push =
            |table: &'static str, group: u64, part: String, refs: &ChunkRefs, resident: bool| {
                if !refs.is_empty() {
                    parts.push(PartRefs {
                        graph: graph.map(str::to_string),
                        table,
                        group,
                        part,
                        refs: refs.iter().map(|chunk| (chunk.meta, chunk.place)).collect(),
                        resident,
                    });
                }
            };
        for (&index, group) in &inner.nodes {
            if let Some(whole) = &group.whole {
                push(
                    "nodes",
                    index,
                    PartKind::Whole.to_string(),
                    whole,
                    group.versions.is_resident(),
                );
                continue;
            }
            push(
                "nodes",
                index,
                PartKind::Versions.to_string(),
                group.versions.refs(),
                group.versions.is_resident(),
            );
            for (&label, part) in &group.labels {
                push(
                    "nodes",
                    index,
                    PartKind::Label(label).to_string(),
                    part.refs(),
                    part.is_resident(),
                );
            }
            push(
                "nodes",
                index,
                PartKind::Adjacency { outgoing: true }.to_string(),
                group.outgoing.refs(),
                group.outgoing.is_resident(),
            );
            push(
                "nodes",
                index,
                PartKind::Adjacency { outgoing: false }.to_string(),
                group.incoming.refs(),
                group.incoming.is_resident(),
            );
            for (key, chunk, file, resident) in group.columns.chunk_refs() {
                push(
                    "nodes",
                    index,
                    PartKind::ColumnChunk { key, chunk }.to_string(),
                    &std::iter::once(file).collect(),
                    resident,
                );
            }
        }
        for (&index, group) in &inner.edges {
            if let Some(whole) = &group.whole {
                push(
                    "edges",
                    index,
                    PartKind::Whole.to_string(),
                    whole,
                    group.versions.is_resident(),
                );
                continue;
            }
            push(
                "edges",
                index,
                PartKind::Versions.to_string(),
                group.versions.refs(),
                group.versions.is_resident(),
            );
            push(
                "edges",
                index,
                PartKind::Ends.to_string(),
                group.ends.refs(),
                group.ends.is_resident(),
            );
            for (key, chunk, file, resident) in group.columns.chunk_refs() {
                push(
                    "edges",
                    index,
                    PartKind::ColumnChunk { key, chunk }.to_string(),
                    &std::iter::once(file).collect(),
                    resident,
                );
            }
        }
    }
}

#[cfg(feature = "testing-residency")]
/// A part that names file chunks, as [`RowGroupStore::part_refs`] lists it.
#[derive(Debug, Clone)]
pub struct PartRefs {
    /// Its named graph; `None` for the default graph.
    pub graph: Option<String>,
    /// `"nodes"` or `"edges"`.
    pub table: &'static str,
    /// Its store row group.
    pub group: u64,
    /// Which part: `versions`, `label N`, `column K chunk C`, `outgoing
    /// adjacency`, `incoming adjacency`, `ends` or `whole`.
    pub part: String,
    /// The chunks it is read from, with their places.
    pub refs: Vec<(
        grafeo_common::storage::ChunkMeta,
        grafeo_common::storage::ChunkPlace,
    )>,
    /// Whether it is in memory.
    pub resident: bool,
}

#[cfg(feature = "testing-residency")]
impl Inner {
    /// What each group's parts hold, by group: every field a part holds,
    /// and the chains and listed vectors.
    fn digest(&self) -> Vec<(String, String)> {
        let mut groups = Vec::new();
        for (index, group) in &self.nodes {
            let labels: std::collections::BTreeMap<u32, Option<&Bitset>> = group
                .labels
                .iter()
                .map(|(label, part)| (*label, part.get()))
                .collect();
            groups.push((
                format!("nodes group {index}"),
                format!(
                    "versions {:?}\nlabels {labels:?}\nlabel chains {:?}\ncolumns {}\noutgoing {:?}\nincoming {:?}\nlisted {}",
                    group.versions.get(),
                    group.label_updates,
                    group.columns.digest(),
                    group.outgoing.get(),
                    group.incoming.get(),
                    group.listed,
                ),
            ));
        }
        for (index, group) in &self.edges {
            groups.push((
                format!("edges group {index}"),
                format!(
                    "versions {:?}\nends {:?}\ncolumns {}\nlisted {}",
                    group.versions.get(),
                    group.ends.get(),
                    group.columns.digest(),
                    group.listed,
                ),
            ));
        }
        groups
    }

    /// Every part only the file holds, as the misses that load it.
    pub(super) fn every_missing(&self) -> Vec<Missing> {
        let mut missing = Vec::new();
        for (&index, group) in &self.nodes {
            let part = |kind| Missing::new(Table::Nodes, index, kind);
            if group.whole.is_some() {
                if !group.versions.is_resident() {
                    missing.push(part(PartKind::Whole));
                }
                continue;
            }
            if !group.versions.is_resident() {
                missing.push(part(PartKind::Versions));
            }
            for (&label, bits) in &group.labels {
                if !bits.is_resident() {
                    missing.push(part(PartKind::Label(label)));
                }
            }
            for (outgoing, adjacency) in [(true, &group.outgoing), (false, &group.incoming)] {
                if !adjacency.is_resident() {
                    missing.push(part(PartKind::Adjacency { outgoing }));
                }
            }
            for (key, chunk, _, resident) in group.columns.chunk_refs() {
                if !resident {
                    missing.push(part(PartKind::ColumnChunk { key, chunk }));
                }
            }
        }
        for (&index, group) in &self.edges {
            let part = |kind| Missing::new(Table::Edges, index, kind);
            if group.whole.is_some() {
                if !group.versions.is_resident() {
                    missing.push(part(PartKind::Whole));
                }
                continue;
            }
            if !group.versions.is_resident() {
                missing.push(part(PartKind::Versions));
            }
            if !group.ends.is_resident() {
                missing.push(part(PartKind::Ends));
            }
            for (key, chunk, _, resident) in group.columns.chunk_refs() {
                if !resident {
                    missing.push(part(PartKind::ColumnChunk { key, chunk }));
                }
            }
        }
        missing
    }
}

#[cfg(feature = "testing-residency")]
impl RowGroupStore {
    /// The reload mode (#713 p1, `GRAFEO_TEST_RELOAD_PARTS` set): after a
    /// section is read, drops every part that names file chunks, whole
    /// groups included, loads each back through [`load`](Self::load), and
    /// panics where a group then holds other than it did, naming the group
    /// and what differs. Every test that opens a file then checks the load,
    /// and by a read of the whole section what no load of one part sees:
    /// `source`, its history from `history_from`, must pass every check
    /// between its parts and hold what the loads gave.
    pub(super) fn check_reload_mode(
        &self,
        source: &dyn grafeo_common::storage::SectionSource,
        history_from: Option<grafeo_common::types::EpochId>,
    ) {
        use super::section::{Values, check_lpg_section, read_lpg_section_into};

        if std::env::var_os("GRAFEO_TEST_RELOAD_PARTS").is_none() || self.files().is_none() {
            return;
        }
        self.reload_and_compare();
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                graph.reload_and_compare();
            }
        }
        let whole = check_lpg_section(source, history_from, None).and_then(|_| {
            let backward_edges = self.keeps_backward_edges();
            read_lpg_section_into(source, backward_edges, Values::Kept(None), history_from)
        });
        let (_, graphs) =
            whole.unwrap_or_else(|error| panic!("the reload mode read the file whole: {error}"));
        for read in graphs {
            let named = (read.id != 0).then(|| self.graph(&read.name));
            let graph = match &named {
                None => self,
                Some(graph) => graph.as_deref().expect("the graph the section names"),
            };
            let (parts, whole) = (
                graph.inner.read().digest(),
                read.store.inner.read().digest(),
            );
            for ((group, part), (_, whole)) in parts.iter().zip(&whole) {
                assert_eq!(
                    part, whole,
                    "the reload mode read {group} of {:?} otherwise by parts",
                    read.name
                );
            }
            assert_eq!(parts.len(), whole.len(), "the groups of {:?}", read.name);
        }
    }

    /// Loads every part only the file holds, the named graphs' too: the
    /// opposite of [`drop_every_part`](Self::drop_every_part) (#713, for
    /// tests).
    ///
    /// # Errors
    ///
    /// The error of the first part that cannot be read.
    pub fn load_every_part(&self) -> Result<()> {
        self.load_here()?;
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                graph.load_here()?;
            }
        }
        Ok(())
    }

    /// [`load_every_part`](Self::load_every_part) of this store alone.
    fn load_here(&self) -> Result<()> {
        let missing = self.inner.read().every_missing();
        missing
            .into_iter()
            .try_for_each(|part| self.load(part, Room::Forced))
    }

    /// Drops every part with file chunks, loads them back, and panics on a
    /// difference. What is on file already loads first: the digests compare
    /// values, not where they are.
    ///
    /// # Panics
    ///
    /// When a part cannot be loaded, or a group reads back otherwise.
    pub fn reload_and_compare(&self) {
        let load_every_part = || {
            if let Err(error) = self.load_here() {
                panic!("the reload mode could not load a part: {error}");
            }
        };
        load_every_part();
        let before = self.inner.read().digest();
        self.evict_here(true);
        load_every_part();
        let after = self.inner.read().digest();
        for ((group, was), (_, is)) in before.iter().zip(&after) {
            assert_eq!(was, is, "the reload mode read {group} back otherwise");
        }
        assert_eq!(
            before.len(),
            after.len(),
            "the reload mode changed the groups"
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use grafeo_common::change::Table;
    use grafeo_common::storage::{ChunkFetch, ChunkMeta, ChunkPlace, SectionType};
    use grafeo_common::types::ReadView;
    use grafeo_common::utils::error::{Error, Result};

    use super::super::residency::{ChunkRef, ChunkRefs, Part};
    use crate::graph::conformance::Tx;
    use crate::graph::rowgroup::{Inner, RowGroupStore};
    use crate::graph::traits::GraphStore;

    /// A file no chunk is read from.
    struct NoChunks;

    impl ChunkFetch for NoChunks {
        fn fetch(&self, _: SectionType, _: &ChunkMeta, _: ChunkPlace) -> Result<bytes::Bytes> {
            Err(Error::Internal("a fetch of a part without chunks".into()))
        }

        fn in_file(&self, error: Error) -> Error {
            error
        }
    }

    /// Puts `part` on file without a chunk to read it from.
    fn without_chunks<T>(part: &mut Part<T>) {
        let chunk = ChunkRef {
            meta: ChunkMeta::meta(),
            place: ChunkPlace {
                offset: 4096,
                length: 8,
                crc: 1,
            },
        };
        part.set_refs(std::iter::once(chunk).collect());
        assert!(part.evict().is_some());
        part.set_refs(ChunkRefs::new());
    }

    /// A bulk range is recorded before its rows are in: the undo of one whose write could not
    /// load a part finds no row, and needs that part as little, so it succeeds and the database
    /// goes on.
    #[test]
    fn the_undo_of_a_bulk_range_without_rows_loads_nothing() {
        type PutOnFile = fn(&mut Inner);
        let cases: [(&str, PutOnFile); 3] = [
            ("the nodes' versions", |inner| {
                without_chunks(&mut inner.nodes.get_mut(&0).unwrap().versions);
            }),
            ("the nodes' labels", |inner| {
                let group = inner.nodes.get_mut(&0).unwrap();
                group.labels.values_mut().for_each(without_chunks);
            }),
            ("the edges' versions", |inner| {
                without_chunks(&mut inner.edges.get_mut(&0).unwrap().versions);
            }),
        ];
        for (what, put_on_file) in cases {
            let store = RowGroupStore::new();
            let alix = store.create_node_with_props(&["Person"], &[]);
            store.create_edge(alix, alix, "KNOWS");
            store.attach_files(Arc::new(NoChunks));
            {
                let mut inner = store.inner.write();
                put_on_file(&mut inner);
                inner.on_file = 1;
            }
            for table in [Table::Nodes, Table::Edges] {
                let mut tx = Tx::begin(&store, 7);
                tx.push_bulk(table, 1..3).unwrap();
                tx.roll_back()
                    .unwrap_or_else(|error| panic!("{what} on file, {table:?}: {error}"));
            }
        }
    }

    /// The undo of a bulk range takes out only the rows its transaction created: a row of the range
    /// another transaction created stays.
    #[test]
    fn the_undo_of_a_bulk_range_takes_out_only_the_rows_it_created() {
        for table in [Table::Nodes, Table::Edges] {
            let store = RowGroupStore::new();
            let alix = store.create_node_with_props(&["Person"], &[]);
            let knows = store.create_edge(alix, alix, "KNOWS");
            let mut tx = Tx::begin(&store, 7);
            tx.push_bulk(table, 0..3).unwrap();
            tx.roll_back().unwrap();
            let read = ReadView::latest();
            assert!(
                store.node(alix, read).unwrap().is_some(),
                "{table:?}: the node stays"
            );
            assert!(
                store.edge(knows, read).unwrap().is_some(),
                "{table:?}: the edge stays"
            );
        }
    }

    /// A part on file that names no chunk is an error, never an empty part: an empty one would
    /// take its group's rows out of every read without a word.
    #[test]
    fn a_part_on_file_without_chunks_is_an_error() {
        let store = RowGroupStore::new();
        let alix = store.create_node_with_props(&["Person"], &[]);
        store.attach_files(Arc::new(NoChunks));
        without_chunks(&mut store.inner.write().nodes.get_mut(&0).unwrap().versions);
        let error = store.node(alix, ReadView::latest()).unwrap_err();
        assert!(
            error.to_string().contains("names no chunk of the file"),
            "{error}"
        );
        assert!(
            !store.inner.read().nodes[&0].versions.is_resident(),
            "nothing is installed"
        );
    }
}
