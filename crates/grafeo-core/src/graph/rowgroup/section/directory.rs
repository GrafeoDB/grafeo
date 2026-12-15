//! What the chunk directory of an `LPG_STORE` section must hold, whatever the
//! bytes of its chunks are: the checks both readers make, the one that reads
//! every chunk and the one that leaves them on file (#713).

use grafeo_common::storage::{ChunkKind, ChunkMeta, ChunkNamespace};
use grafeo_common::utils::error::{Error, Result};
use grafeo_common::utils::hash::FxHashMap;

use super::{
    COLUMN_EDGE_TYPE, COLUMN_EXISTS, COLUMN_SOURCE, COLUMN_TARGET, GraphMeta, HISTORY_LABELS,
    HISTORY_VERSIONS, LPG_SECTION_VERSION, Meta, WrittenAdjacency, is_stream, place,
};
use crate::graph::rowgroup::Inner;

/// A data chunk the directory may hold where it is.
pub(super) struct Placed {
    /// Its graph's index in the metadata.
    pub(super) graph: usize,
    /// Whether it is of the node table.
    pub(super) node_table: bool,
    /// Its file row group.
    pub(super) file_group: u64,
    /// Whether it continues the adjacency list of the chunk before it.
    pub(super) piece: bool,
    /// The chunk to look at next: past an edge source chunk's two partners,
    /// which are of the same rows.
    pub(super) next: usize,
}

/// One pass over the data chunks of a section, in order.
pub(super) struct Directory<'m> {
    version: u8,
    meta: &'m Meta,
    data: &'m [ChunkMeta],
    /// Each graph's index in the metadata, by id.
    position: FxHashMap<u32, usize>,
    /// The end of the last chunk of each column, against overlaps.
    ends: FxHashMap<(u32, u8, u8, u32), u64>,
    /// Per graph and direction, the last first chunk of adjacency lists: its
    /// first row, its rows and the next piece of its one list.
    lists: FxHashMap<(u32, u8), (u64, u32, u32)>,
    order: (usize, u8, u64),
}

impl<'m> Directory<'m> {
    /// The directory of a section of `version`: `data`, its chunks before the
    /// metadata chunk, which holds `meta`.
    pub(super) fn new(version: u8, meta: &'m Meta, data: &'m [ChunkMeta]) -> Self {
        Self {
            version,
            meta,
            data,
            position: meta
                .graphs
                .iter()
                .enumerate()
                .map(|(index, graph)| (graph.id, index))
                .collect(),
            ends: FxHashMap::default(),
            lists: FxHashMap::default(),
            order: (0, 0, 0),
        }
    }

    /// Checks chunk `index`, the one after the last it checked, against the
    /// metadata, the dictionaries of its graph (`graph`, by index) and the
    /// chunks before it. `None` for a piece of a stream.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Corruption`], naming the chunk, for one no writer
    /// writes there.
    pub(super) fn check<'g>(
        &mut self,
        index: usize,
        graph: impl FnOnce(usize) -> &'g Inner,
    ) -> Result<Option<Placed>> {
        let chunk = &self.data[index];
        let refuse = |what: String| Error::corruption(format!("{}: {what}", place(index, chunk)));
        let Some(&at) = self.position.get(&chunk.graph_id) else {
            return Err(refuse("a graph the metadata does not list".to_string()));
        };
        if self.version == LPG_SECTION_VERSION && is_stream(chunk) {
            return Ok(None);
        }
        let graph_meta = &self.meta.graphs[at];
        let max_rows = u64::from(self.meta.caps.max_rows);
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
            _ => {
                return Err(refuse(
                    "a namespace an LPG section does not have".to_string(),
                ));
            }
        };
        let next_id = if node_table {
            graph_meta.next_node_id
        } else {
            graph_meta.next_edge_id
        };
        let end = chunk.row_start + u64::from(chunk.row_count);
        let file_group = chunk.row_start / max_rows;
        if chunk.row_count == 0
            || u64::from(chunk.row_count) > max_rows
            || (end - 1) / max_rows != file_group
        {
            return Err(refuse(format!(
                "rows that do not lie in one row group of {max_rows}"
            )));
        }
        if end > next_id {
            return Err(refuse(format!("rows past the table's next id {next_id}")));
        }
        let here = (at, u8::from(!node_table), file_group);
        if here < self.order {
            return Err(refuse(
                "out of order: graphs, then the node and the edge table, then row groups"
                    .to_string(),
            ));
        }
        self.order = here;
        let adjacency = matches!(
            chunk.namespace,
            ChunkNamespace::OutgoingAdjacency | ChunkNamespace::IncomingAdjacency
        );
        if adjacency != (chunk.kind == ChunkKind::Adjacency)
            || !matches!(
                chunk.kind,
                ChunkKind::Column | ChunkKind::Adjacency | ChunkKind::History
            )
        {
            return Err(refuse(
                "a chunk kind its namespace does not hold".to_string(),
            ));
        }
        let piece = adjacency && chunk.column_id > 0;
        if !piece {
            let identity = (
                chunk.graph_id,
                chunk.namespace.to_byte(),
                chunk.kind.to_byte(),
                chunk.column_id,
            );
            let before = self.ends.insert(identity, end);
            if before.is_some_and(|before| chunk.row_start < before) {
                return Err(refuse(
                    "rows that overlap or come before the column's chunk before it".to_string(),
                ));
            }
        }
        let inner = graph(at);
        let mut next = index + 1;
        if chunk.kind == ChunkKind::History {
            check_history(chunk, inner).map_err(refuse)?;
        } else if adjacency {
            self.check_adjacency(chunk, graph_meta, piece)
                .map_err(refuse)?;
        } else {
            check_column(chunk, inner).map_err(refuse)?;
            if chunk.namespace == ChunkNamespace::EdgeStructure {
                self.check_partners(index).map_err(refuse)?;
                next += 2;
            }
        }
        Ok(Some(Placed {
            graph: at,
            node_table,
            file_group,
            piece,
            next,
        }))
    }

    /// The target and type columns of the rows of chunk `index`, a source
    /// column, follow it.
    fn check_partners(&self, index: usize) -> std::result::Result<(), String> {
        let chunk = &self.data[index];
        for (step, column_id) in [(1, COLUMN_TARGET), (2, COLUMN_EDGE_TYPE)] {
            let follows = self.data.get(index + step).is_some_and(|partner| {
                partner.kind == ChunkKind::Column
                    && partner.namespace == ChunkNamespace::EdgeStructure
                    && partner.graph_id == chunk.graph_id
                    && partner.column_id == column_id
                    && partner.row_start == chunk.row_start
                    && partner.row_count == chunk.row_count
            });
            if !follows {
                return Err(format!(
                    "column {column_id} of the same rows does not follow"
                ));
            }
        }
        Ok(())
    }

    /// An adjacency chunk of a direction the metadata says was written, a
    /// `piece` one that continues the one list of the chunk before it.
    fn check_adjacency(
        &mut self,
        chunk: &ChunkMeta,
        graph: &GraphMeta,
        piece: bool,
    ) -> std::result::Result<(), String> {
        match graph.adjacency_written {
            WrittenAdjacency::None => {
                return Err(
                    "an adjacency chunk in a graph whose metadata says none was written"
                        .to_string(),
                );
            }
            WrittenAdjacency::Outgoing if chunk.namespace == ChunkNamespace::IncomingAdjacency => {
                return Err(
                    "an incoming adjacency chunk in a graph whose metadata says only the \
                     outgoing one was written"
                        .to_string(),
                );
            }
            WrittenAdjacency::Both | WrittenAdjacency::Outgoing => {}
        }
        let key = (chunk.graph_id, chunk.namespace.to_byte());
        if !piece {
            self.lists
                .insert(key, (chunk.row_start, chunk.row_count, 1));
            return Ok(());
        }
        let Some((row, rows, next_piece)) = self.lists.get_mut(&key) else {
            return Err("a piece without its list's first chunk".to_string());
        };
        if *row != chunk.row_start
            || *rows != 1
            || chunk.row_count != 1
            || *next_piece != chunk.column_id
        {
            return Err(format!(
                "piece {} does not continue the list of row {row}",
                chunk.column_id
            ));
        }
        *next_piece += 1;
        Ok(())
    }
}

/// A `History` chunk of a column that has history, a property's of a key of
/// the graph.
fn check_history(chunk: &ChunkMeta, inner: &Inner) -> std::result::Result<(), String> {
    match (chunk.namespace, chunk.column_id) {
        (ChunkNamespace::NodeStructure, HISTORY_VERSIONS | HISTORY_LABELS)
        | (ChunkNamespace::EdgeStructure, HISTORY_VERSIONS) => Ok(()),
        (ChunkNamespace::NodeProperties | ChunkNamespace::EdgeProperties, key) => {
            check_key(key, inner)
        }
        _ => Err("a history chunk of a column that has no history".to_string()),
    }
}

/// A `Column` chunk of a column its namespace has.
fn check_column(chunk: &ChunkMeta, inner: &Inner) -> std::result::Result<(), String> {
    let column = chunk.column_id;
    match chunk.namespace {
        ChunkNamespace::NodeStructure if column != COLUMN_EXISTS => Err(format!(
            "the node structure holds column {COLUMN_EXISTS} only"
        )),
        ChunkNamespace::NodeLabels if inner.labels.get_name(column).is_none() => {
            Err(format!("label {column} is not in the graph's dictionary"))
        }
        ChunkNamespace::NodeProperties | ChunkNamespace::EdgeProperties => check_key(column, inner),
        ChunkNamespace::NodeDeletes | ChunkNamespace::EdgeDeletes if column != 0 => {
            Err("a delete chunk has column 0".to_string())
        }
        ChunkNamespace::EdgeStructure if column != COLUMN_SOURCE => Err(format!(
            "column {column} comes without column {COLUMN_SOURCE} of the same rows before it"
        )),
        _ => Ok(()),
    }
}

fn check_key(key: u32, inner: &Inner) -> std::result::Result<(), String> {
    match inner.keys.get_name(key) {
        Some(_) => Ok(()),
        None => Err(format!("column {key} is no property key of the graph")),
    }
}
