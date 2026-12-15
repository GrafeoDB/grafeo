//! An open that leaves a graph's data in the file (#713): it reads the
//! metadata and the streams of a section, and each part of a row group
//! becomes the chunks it is read from at its first use (`part_load`).
//!
//! What can be checked without the chunks' bytes is checked here, by the
//! [`Directory`] pass the other reader makes too; the rest by each part's
//! load, and what two parts say of one edge by the checkpoint that writes its
//! adjacency again.

use grafeo_common::storage::{ChunkKind, ChunkNamespace, SectionSource};
use grafeo_common::types::EpochId;
use grafeo_common::utils::error::{Error, Result};
use grafeo_common::utils::hash::FxHashSet;

use super::directory::{Directory, Placed};
use super::{
    COLUMN_SOURCE, GraphMeta, LPG_SECTION_VERSION, LeftOut, LoadedGraph, SavedCounts, Streams,
    Zones, place, read_meta, read_streams, store_of,
};
use crate::graph::rowgroup::column::FileChunk;
use crate::graph::rowgroup::residency::{ChunkRef, Part};
use crate::graph::rowgroup::{Counts, EdgeGroup, Inner, NodeGroup, ROWS_PER_GROUP, locate};

/// A graph whose chunks are being placed.
struct Opening<'m> {
    meta: &'m GraphMeta,
    inner: Inner,
    counts: SavedCounts,
    zones: Zones,
    /// The file row groups with a structure chunk, of nodes and of edges:
    /// those the metadata counts rows of.
    structures: [Vec<u64>; 2],
    /// The row group the last chunk was of, and its property chunks so far.
    open: (bool, u64),
    columns: Vec<FileChunk>,
    /// The graph holds a `History` chunk.
    has_history: bool,
}

/// Reads an `LPG_STORE` section as `read_lpg_section_into` does, with every
/// part of its graphs left in the file `source` is of. `None` for a section
/// that has to be read whole: one of version 4, of damaged streams, of row
/// groups the store's do not hold whole, with rows deleted beside their
/// chunks or without an adjacency the store keeps, or no file's.
///
/// # Errors
///
/// As `read_lpg_section_into`, for what the metadata and the directory show.
pub(in crate::graph::rowgroup) fn read_lpg_section_lazily(
    source: &dyn SectionSource,
    backward_edges: bool,
    history_from: Option<EpochId>,
) -> Result<Option<(u32, Vec<LoadedGraph>)>> {
    if source.section_version() != LPG_SECTION_VERSION {
        return Ok(None);
    }
    let meta = read_meta(source)?;
    let max_rows = u64::from(meta.caps.max_rows);
    let data = &source.chunks()[..source.chunks().len() - 1];
    if !ROWS_PER_GROUP.is_multiple_of(max_rows)
        || data.iter().any(|chunk| {
            matches!(
                chunk.namespace,
                ChunkNamespace::NodeDeletes | ChunkNamespace::EdgeDeletes
            )
        })
    {
        return Ok(None);
    }
    let mut graphs = Vec::with_capacity(meta.graphs.len());
    for graph in &meta.graphs {
        let written = graph.adjacency_written;
        let lacks = !written.holds(true) || (backward_edges && !written.holds(false));
        if lacks && !graph.edge_groups.is_empty() {
            return Ok(None);
        }
        let Ok(Streams {
            counts,
            zones,
            lists,
        }) = read_streams(source, graph, meta.caps)?
        else {
            return Ok(None);
        };
        let mut inner = graph.empty(backward_edges)?;
        inner.saved_lists = lists.sums();
        graphs.push(Opening {
            meta: graph,
            inner,
            counts,
            zones,
            structures: [Vec::new(), Vec::new()],
            open: (true, 0),
            columns: Vec::new(),
            has_history: false,
        });
    }

    // The row groups read as one: their `History` chunks come after others.
    let whole: FxHashSet<(u32, bool, u64)> = data
        .iter()
        .filter(|chunk| chunk.kind == ChunkKind::History)
        .map(|chunk| {
            let nodes = matches!(
                chunk.namespace,
                ChunkNamespace::NodeStructure | ChunkNamespace::NodeProperties
            );
            (chunk.graph_id, nodes, locate(chunk.row_start).0)
        })
        .collect();

    let mut directory = Directory::new(LPG_SECTION_VERSION, &meta, data);
    let mut index = 0;
    while index < data.len() {
        let Some(placed) = directory.check(index, |graph| &graphs[graph].inner)? else {
            index += 1;
            continue;
        };
        let graph = &mut graphs[placed.graph];
        for (index, chunk) in data.iter().enumerate().take(placed.next).skip(index) {
            let Some(at) = source.place(index) else {
                return Ok(None);
            };
            let file = ChunkRef {
                meta: *chunk,
                place: at,
            };
            let group = locate(chunk.row_start).0;
            let whole = whole.contains(&(chunk.graph_id, placed.node_table, group));
            graph
                .leave(&placed, file, whole)
                .map_err(|what| Error::corruption(format!("{}: {what}", place(index, chunk))))?;
        }
        index = placed.next;
    }

    let history_from = history_from.map_or(0, |from| from.as_u64());
    let graphs = graphs
        .into_iter()
        .map(|graph| graph.finish(max_rows, meta.epoch, history_from))
        .collect::<Result<_>>()?;
    Ok(Some((meta.next_graph_id, graphs)))
}

impl Opening<'_> {
    /// Leaves `file`, a chunk the directory `placed`, in the file: one of the
    /// part it holds, or of its group as a whole.
    fn leave(
        &mut self,
        placed: &Placed,
        file: ChunkRef,
        whole: bool,
    ) -> std::result::Result<(), String> {
        let chunk = &file.meta;
        let current = chunk.kind == ChunkKind::Column;
        let structures = &mut self.structures[usize::from(!placed.node_table)];
        let has_rows = structures.last() == Some(&placed.file_group);
        if current
            && match chunk.namespace {
                ChunkNamespace::NodeStructure => true,
                ChunkNamespace::EdgeStructure => chunk.column_id == COLUMN_SOURCE,
                _ => false,
            }
        {
            if !has_rows {
                structures.push(placed.file_group);
            }
        } else if !has_rows {
            return Err("its row group has no rows before it".to_string());
        }

        let group = locate(chunk.row_start).0;
        if self.open != (placed.node_table, group) {
            self.close_group();
            self.open = (placed.node_table, group);
        }
        if placed.node_table {
            self.leave_node(group, file, whole);
        } else {
            self.leave_edge(group, file, whole);
        }
        Ok(())
    }

    fn leave_node(&mut self, index: u64, file: ChunkRef, whole: bool) {
        let chunk = file.meta;
        let group = self
            .inner
            .nodes
            .entry(index)
            .or_insert_with(|| NodeGroup::new(index));
        if whole {
            self.has_history = true;
            if group.whole.is_none() {
                group.versions = Part::on_file_whole();
                group.outgoing = Part::on_file_whole();
                group.incoming = Part::on_file_whole();
                self.inner.on_file += 1;
            }
            if chunk.namespace == ChunkNamespace::NodeLabels {
                group.labels.insert(chunk.column_id, Part::on_file_whole());
            }
            group.whole.get_or_insert_default().push(file);
            return;
        }
        let first = match chunk.namespace {
            ChunkNamespace::NodeStructure => group.versions.leave_on_file(file),
            ChunkNamespace::NodeLabels => group
                .labels
                .entry(chunk.column_id)
                .or_insert_with(|| Part::in_memory(Default::default()))
                .leave_on_file(file),
            ChunkNamespace::OutgoingAdjacency => group.outgoing.leave_on_file(file),
            // A store that keeps no incoming edges reads none back.
            ChunkNamespace::IncomingAdjacency => {
                self.inner.incoming_edges == super::IncomingEdges::Kept
                    && group.incoming.leave_on_file(file)
            }
            _ => self.leave_values(file),
        };
        self.inner.on_file += usize::from(first);
    }

    fn leave_edge(&mut self, index: u64, file: ChunkRef, whole: bool) {
        let chunk = file.meta;
        let group = self
            .inner
            .edges
            .entry(index)
            .or_insert_with(|| EdgeGroup::new(index));
        if whole {
            self.has_history = true;
            if group.whole.is_none() {
                group.versions = Part::on_file_whole();
                group.ends = Part::on_file_whole();
                self.inner.on_file += 1;
            }
            // It may hold deleted edges, which a checkpoint asks for by the
            // list (`mark_left_history`): listed until its load says which.
            if chunk.kind == ChunkKind::History
                && chunk.namespace == ChunkNamespace::EdgeStructure
                && group.listed == 0
            {
                group.listed = u32::MAX;
                self.inner.listed.edges.push(index);
            }
            group.whole.get_or_insert_default().push(file);
            return;
        }
        let first = match (chunk.namespace, chunk.column_id) {
            (ChunkNamespace::EdgeStructure, COLUMN_SOURCE) => group.versions.leave_on_file(file),
            (ChunkNamespace::EdgeStructure, _) => group.ends.leave_on_file(file),
            _ => self.leave_values(file),
        };
        self.inner.on_file += usize::from(first);
    }

    /// Keeps `file`, a property chunk, for the columns of its group; always
    /// one part more on file.
    fn leave_values(&mut self, file: ChunkRef) -> bool {
        // The stream's reader checked that each property chunk has its zone.
        // Taken, not copied: an open holds no second copy of the zones it keeps.
        let zone = self.zones.take(&file.meta);
        let decoded = zone
            .as_ref()
            .and_then(|zone| usize::try_from(zone.decoded).ok())
            .unwrap_or(0);
        self.columns.push(FileChunk {
            file,
            bounds: zone.map_or(super::Bounds::Unknown, |zone| zone.bounds),
            decoded,
            checked: false,
        });
        true
    }

    /// Gives the group the chunks came from last its columns.
    fn close_group(&mut self) {
        let chunks = std::mem::take(&mut self.columns);
        if chunks.is_empty() {
            return;
        }
        let (node_table, index) = self.open;
        let columns = if node_table {
            self.inner
                .nodes
                .get_mut(&index)
                .map(|group| &mut group.columns)
        } else {
            self.inner
                .edges
                .get_mut(&index)
                .map(|group| &mut group.columns)
        };
        if let Some(columns) = columns {
            columns.add_on_file(chunks);
        }
    }

    /// The graph at `epoch`, once every chunk is placed: its row groups those
    /// the metadata counts rows of, `max_rows` at most in each.
    fn finish(mut self, max_rows: u64, epoch: u64, history_from: u64) -> Result<LoadedGraph> {
        self.close_group();
        let Self {
            meta,
            mut inner,
            counts: saved,
            structures: [nodes, edges],
            has_history,
            ..
        } = self;
        for (what, found, counted) in [
            ("node", nodes, &meta.node_groups),
            ("edge", edges, &meta.edge_groups),
        ] {
            if !found.iter().eq(counted.iter().map(|(group, _)| group)) {
                return Err(Error::corruption(format!(
                    "LPG section, graph {}: its chunks are of the {what} row groups {found:?}, \
                     where the metadata counts {counted:?}",
                    meta.id
                )));
            }
        }
        for (group, rows) in &meta.node_groups {
            if let Some(group) = inner.nodes.get_mut(&locate(group * max_rows).0) {
                *group.rows_on_file.get_or_insert(0) += rows;
            }
        }
        for (group, rows) in &meta.edge_groups {
            if let Some(group) = inner.edges.get_mut(&locate(group * max_rows).0) {
                *group.rows_on_file.get_or_insert(0) += rows;
            }
        }

        // No more than the rows of the groups, so each fits.
        let mut counts = Counts {
            nodes: saved.nodes.cast_signed(),
            edges: saved.edges.cast_signed(),
            ..Counts::default()
        };
        for (id, count) in &saved.labels {
            counts.label(*id, count.cast_signed());
        }
        for (id, count) in &saved.edge_types {
            counts.edge_type(*id, count.cast_signed());
        }
        inner.counts = counts;
        inner.indexes.set_saved_distinct(&saved);
        inner.image_history = has_history.then_some(history_from);
        Ok(LoadedGraph {
            id: meta.id,
            name: meta.name.clone(),
            store: store_of(inner, meta, epoch),
            left_out: LeftOut::default(),
            damaged_streams: None,
        })
    }
}
