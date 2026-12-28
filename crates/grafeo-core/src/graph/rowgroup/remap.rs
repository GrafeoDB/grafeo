//! A checkpoint's published image gives every part its new chunks (#713).
//!
//! Once a checkpoint's image is active (`written_as`), each part that
//! nothing changed since the checkpoint's snapshot is read from the new
//! image's chunks; a part changed since keeps none and stays in memory until
//! a later checkpoint writes it. The image's chunks are sorted into parts by
//! the rules the open uses (`section`'s `note`).

use std::collections::{BTreeMap, BTreeSet};

use grafeo_common::storage::{ChunkKind, ChunkMeta, ChunkNamespace, ChunkPlace};

use super::Inner;
use super::residency::{ChunkRef, ChunkRefs, PartKind};
use super::section::COLUMN_SOURCE;

/// The chunks of one graph's section, sorted into parts.
#[derive(Debug, Default)]
pub(super) struct Placed {
    /// Each part's chunks: by table (nodes `true`), store group and part.
    refs: BTreeMap<(bool, u64, PartKind), ChunkRefs>,
    /// Each column's chunks of a store group, rows ascending: by table,
    /// group and key, with whether the chunk lies inside the group.
    columns: BTreeMap<(bool, u64, u32), Vec<(ChunkRef, bool)>>,
    /// Every chunk of each store group, in file order.
    groups: BTreeMap<(bool, u64), ChunkRefs>,
    /// The store groups holding `History` chunks.
    history: BTreeSet<(bool, u64)>,
}

/// Sorts the chunks of graph `graph_id` among `chunks` into parts.
pub(super) fn place_chunks(chunks: &[(ChunkMeta, ChunkPlace)], graph_id: u32) -> Placed {
    let mut placed = Placed::default();
    for &(meta, place) in chunks {
        if meta.graph_id != graph_id || meta.kind == ChunkKind::Meta || meta.row_count == 0 {
            continue;
        }
        let chunk = ChunkRef { meta, place };
        let (node_table, kind) = match meta.namespace {
            ChunkNamespace::NodeStructure if meta.kind == ChunkKind::History => (true, None),
            ChunkNamespace::NodeStructure => (true, Some(PartKind::Versions)),
            ChunkNamespace::NodeLabels => (true, Some(PartKind::Label(meta.column_id))),
            ChunkNamespace::NodeProperties => (true, None),
            ChunkNamespace::OutgoingAdjacency => {
                (true, Some(PartKind::Adjacency { outgoing: true }))
            }
            ChunkNamespace::IncomingAdjacency => {
                (true, Some(PartKind::Adjacency { outgoing: false }))
            }
            ChunkNamespace::EdgeStructure if meta.kind == ChunkKind::History => (false, None),
            ChunkNamespace::EdgeStructure if meta.column_id == COLUMN_SOURCE => {
                (false, Some(PartKind::Versions))
            }
            ChunkNamespace::EdgeStructure => (false, Some(PartKind::Ends)),
            ChunkNamespace::EdgeProperties => (false, None),
            // Delete chunks no writer writes; nothing else is in the section.
            _ => continue,
        };
        let end = meta.row_start + u64::from(meta.row_count) - 1;
        let (first, last) = (super::locate(meta.row_start).0, super::locate(end).0);
        for group in first..=last {
            placed
                .groups
                .entry((node_table, group))
                .or_default()
                .push(chunk);
            if meta.kind == ChunkKind::History {
                placed.history.insert((node_table, group));
            } else if let Some(kind) = kind {
                placed
                    .refs
                    .entry((node_table, group, kind))
                    .or_default()
                    .push(chunk);
            } else {
                placed
                    .columns
                    .entry((node_table, group, meta.column_id))
                    .or_default()
                    .push((chunk, first == last));
            }
        }
    }
    placed
}

impl Inner {
    /// The first part on file that `placed` holds no chunks for, named: the
    /// remap would leave it with nothing to read, so it could never load.
    /// A part on file is unchanged since its image (a write loads it first),
    /// so the image a checkpoint wrote holds its chunks; this checks it.
    pub(super) fn unplaced_on_file(&self, placed: &Placed) -> Option<String> {
        let has = |node_table: bool, group: u64, kind: PartKind| {
            placed
                .refs
                .get(&(node_table, group, kind))
                .is_some_and(|refs| !refs.is_empty())
        };
        let has_column = |node_table: bool, group: u64, key: u32| {
            placed
                .columns
                .get(&(node_table, group, key))
                .is_some_and(|chunks| !chunks.is_empty())
        };
        let has_whole = |node_table: bool, group: u64| {
            placed
                .groups
                .get(&(node_table, group))
                .is_some_and(|refs| !refs.is_empty())
        };
        for (&index, group) in &self.nodes {
            if placed.history.contains(&(true, index)) {
                if !group.versions.is_resident() && !has_whole(true, index) {
                    return Some(format!("node row group {index}, read whole"));
                }
                continue;
            }
            if !group.versions.is_resident() && !has(true, index, PartKind::Versions) {
                return Some(format!("the versions of node row group {index}"));
            }
            for (&label, part) in &group.labels {
                if !part.is_resident() && !has(true, index, PartKind::Label(label)) {
                    return Some(format!("label {label} of node row group {index}"));
                }
            }
            for (outgoing, part) in [(true, &group.outgoing), (false, &group.incoming)] {
                if !part.is_resident() && !has(true, index, PartKind::Adjacency { outgoing }) {
                    return Some(format!(
                        "the {} adjacency of node row group {index}",
                        if outgoing { "outgoing" } else { "incoming" }
                    ));
                }
            }
            for key in group.columns.keys() {
                if group.columns.column_on_file(key).is_some() && !has_column(true, index, key) {
                    return Some(format!("column {key} of node row group {index}"));
                }
            }
        }
        for (&index, group) in &self.edges {
            if placed.history.contains(&(false, index)) {
                if !group.versions.is_resident() && !has_whole(false, index) {
                    return Some(format!("edge row group {index}, read whole"));
                }
                continue;
            }
            if !group.versions.is_resident() && !has(false, index, PartKind::Versions) {
                return Some(format!("the versions of edge row group {index}"));
            }
            if !group.ends.is_resident() && !has(false, index, PartKind::Ends) {
                return Some(format!("the ends of edge row group {index}"));
            }
            for key in group.columns.keys() {
                if group.columns.column_on_file(key).is_some() && !has_column(false, index, key) {
                    return Some(format!("column {key} of edge row group {index}"));
                }
            }
        }
        None
    }

    /// Gives every part the chunks `placed` holds for it, when nothing
    /// changed it since the checkpoint's snapshot (its marks are the writes
    /// since); clears `diverged`.
    pub(super) fn remap(&mut self, mut placed: Placed) {
        // What the columns hold of their chunks changes behind an open
        // bracket's reading.
        self.close_bracket();
        let keeps_incoming = self.keeps_incoming();
        self.marks_published = self.marks_taken;
        // Counted apart: the groups borrow `self` mutably below.
        let mut on_file = self.on_file;
        let mut take = |node_table: bool, group: u64, kind: PartKind| {
            placed
                .refs
                .remove(&(node_table, group, kind))
                .unwrap_or_default()
        };
        for (&index, group) in &mut self.nodes {
            group.diverged = false;
            group.rows_on_file = None;
            if placed.history.contains(&(true, index)) {
                // A group with marks since the snapshot, a settle included,
                // gets no `whole`: its parts name no chunks, so it stays in
                // memory until the next checkpoint gives it `whole` again.
                group.whole = group
                    .marks
                    .is_empty()
                    .then(|| placed.groups.remove(&(true, index)))
                    .flatten();
                debug_assert!(
                    group.whole.is_some() || group.all_resident(),
                    "a group written with its history and changed since is in memory"
                );
                // Read as one, from `whole`: no part keeps the chunks of an image before.
                group.versions.set_refs(ChunkRefs::new());
                for part in group.labels.values_mut() {
                    part.set_refs(ChunkRefs::new());
                }
                group.outgoing.set_refs(ChunkRefs::new());
                group.incoming.set_refs(ChunkRefs::new());
                group.columns.forget_files();
                continue;
            }
            group.whole = None;
            let rows = !group.marks.rows.is_empty();
            let versions = take(true, index, PartKind::Versions);
            group
                .versions
                .set_refs(if rows { ChunkRefs::new() } else { versions });
            for (&label, part) in &mut group.labels {
                let refs = take(true, index, PartKind::Label(label));
                let changed = rows || group.marks.labels.contains(label);
                part.set_refs(if changed { ChunkRefs::new() } else { refs });
            }
            for (outgoing, part) in [(true, &mut group.outgoing), (false, &mut group.incoming)] {
                let refs = take(true, index, PartKind::Adjacency { outgoing });
                let changed =
                    group.marks.adjacency_changed(outgoing) || (!outgoing && !keeps_incoming);
                part.set_refs(if changed { ChunkRefs::new() } else { refs });
            }
            // A later change to a column's values goes through `hot_mut`, which
            // forgets its files: only the writes since the snapshot count here.
            let settled = !rows;
            let held = group.lines();
            let marks = &group.marks;
            let (was, is) = group.columns.remap(
                |key| {
                    placed
                        .columns
                        .remove(&(true, index, key))
                        .unwrap_or_default()
                },
                |key| settled && !marks.keys.contains(key),
            );
            self.account.moved(&held, &group.lines());
            on_file = on_file - was + is;
        }
        for (&index, group) in &mut self.edges {
            group.diverged = false;
            group.rows_on_file = None;
            if placed.history.contains(&(false, index)) {
                group.whole = group
                    .marks
                    .is_empty()
                    .then(|| placed.groups.remove(&(false, index)))
                    .flatten();
                debug_assert!(
                    group.whole.is_some() || group.all_resident(),
                    "a group written with its history and changed since is in memory"
                );
                group.versions.set_refs(ChunkRefs::new());
                group.ends.set_refs(ChunkRefs::new());
                group.columns.forget_files();
                continue;
            }
            group.whole = None;
            let rows = !group.marks.rows.is_empty();
            let versions = take(false, index, PartKind::Versions);
            group
                .versions
                .set_refs(if rows { ChunkRefs::new() } else { versions });
            let ends = take(false, index, PartKind::Ends);
            group
                .ends
                .set_refs(if rows { ChunkRefs::new() } else { ends });
            // A later change to a column's values goes through `hot_mut`, which
            // forgets its files: only the writes since the snapshot count here.
            let settled = !rows;
            let held = group.lines();
            let marks = &group.marks;
            let (was, is) = group.columns.remap(
                |key| {
                    placed
                        .columns
                        .remove(&(false, index, key))
                        .unwrap_or_default()
                },
                |key| settled && !marks.keys.contains(key),
            );
            self.account.moved(&held, &group.lines());
            on_file = on_file - was + is;
        }
        self.on_file = on_file;
        self.settle();
    }
}
