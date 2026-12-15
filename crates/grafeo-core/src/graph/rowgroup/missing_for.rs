//! The parts a write reads or writes (#713): `missing_for` names the first one
//! only the file holds, so the store loads it and applies the op again before
//! anything changes.
//!
//! Each op kind lists a superset of what `apply_op` touches, its index
//! maintenance included: a write that changes a column decodes the whole
//! column, so it names every chunk of it; a write that keeps a vector index
//! names the versions and the indexed key's chunks of every row group that
//! holds the index's label, since the index walks other members' vectors.
//! `missing_for_index` does the same for the creation of an index.

use grafeo_common::change::{Change, DataOp, Table};
use grafeo_common::storage::{ChunkKind, ChunkNamespace};
use grafeo_common::types::{EdgeId, NodeId};

use super::residency::{ChunkRef, Missing, PartKind};
use super::{EdgeGroup, Inner, NodeGroup, locate};

impl NodeGroup {
    /// The versions, when only the file holds them.
    fn versions_on_file(&self) -> Option<Missing> {
        (!self.versions.is_resident()).then(|| self.missing(PartKind::Versions))
    }

    /// The first label part only the file holds.
    fn labels_on_file(&self) -> Option<Missing> {
        self.labels
            .iter()
            .find(|(_, part)| !part.is_resident())
            .map(|(&label, _)| self.missing(PartKind::Label(label)))
    }

    /// Label `label`'s part, when only the file holds it.
    fn label_on_file(&self, label: u32) -> Option<Missing> {
        self.labels
            .get(&label)
            .filter(|part| !part.is_resident())
            .map(|_| self.missing(PartKind::Label(label)))
    }

    /// The adjacency of one direction, when only the file holds it.
    fn adjacency_on_file(&self, outgoing: bool) -> Option<Missing> {
        let part = if outgoing {
            &self.outgoing
        } else {
            &self.incoming
        };
        (!part.is_resident()).then(|| self.missing(PartKind::Adjacency { outgoing }))
    }
}

impl EdgeGroup {
    /// The versions, when only the file holds them.
    fn versions_on_file(&self) -> Option<Missing> {
        (!self.versions.is_resident()).then(|| self.missing(PartKind::Versions))
    }

    /// The ends, when only the file holds them.
    fn ends_on_file(&self) -> Option<Missing> {
        (!self.ends.is_resident()).then(|| self.missing(PartKind::Ends))
    }
}

impl Inner {
    /// The first part only the file holds that `op` reads or writes, its
    /// index maintenance included; `None` when every one is in memory, so
    /// `apply_op` meets none. Without a part on file it is one compare.
    pub(super) fn missing_for(&self, op: &DataOp) -> Option<Missing> {
        if self.on_file == 0 {
            return None;
        }
        match op {
            DataOp::CreateNode {
                id,
                labels,
                properties,
            } => {
                let keys = || properties.iter().map(|(key, _)| key.as_str());
                self.node_group_of(*id)
                    .and_then(|group| {
                        group
                            .versions_on_file()
                            .or_else(|| group.labels_on_file())
                            .or_else(|| self.columns_on_file(&group.columns, keys()))
                    })
                    .or_else(|| {
                        labels.iter().find_map(|label| {
                            keys().find_map(|key| self.vector_members_on_file(label, key))
                        })
                    })
            }
            DataOp::DeleteNode { id } => self.node_group_of(*id).and_then(|group| {
                group
                    .versions_on_file()
                    .or_else(|| group.labels_on_file())
                    .or_else(|| group.columns.first_on_file())
                    .or_else(|| group.adjacency_on_file(true))
                    .or_else(|| group.adjacency_on_file(false))
                    .or_else(|| self.incoming_scan_on_file())
                    .or_else(|| self.vector_indexes_on_file(group, id.as_u64()))
            }),
            DataOp::SetNodeProperty { id, key, .. } | DataOp::RemoveNodeProperty { id, key } => {
                self.node_group_of(*id).and_then(|group| {
                    group
                        .versions_on_file()
                        .or_else(|| self.columns_on_file(&group.columns, [key.as_str()]))
                        .or_else(|| {
                            self.indexes
                                .labels_indexing(key.as_str())
                                .into_iter()
                                .find_map(|label| {
                                    self.labels
                                        .get_id(label)
                                        .and_then(|label| group.label_on_file(label))
                                })
                        })
                        .or_else(|| {
                            self.indexes
                                .vector_labels(key.as_str())
                                .into_iter()
                                .find_map(|label| self.vector_members_on_file(label, key.as_str()))
                        })
                })
            }
            DataOp::AddNodeLabel { id, label } | DataOp::RemoveNodeLabel { id, label } => {
                self.node_group_of(*id).and_then(|group| {
                    let keys = self.indexes.keys_indexed_on(label.as_str());
                    group
                        .versions_on_file()
                        .or_else(|| group.labels_on_file())
                        .or_else(|| self.columns_on_file(&group.columns, keys.iter().copied()))
                        .or_else(|| {
                            self.indexes
                                .vector_keys(label.as_str())
                                .into_iter()
                                .find_map(|key| self.vector_members_on_file(label.as_str(), key))
                        })
                })
            }
            DataOp::CreateEdge {
                id,
                src,
                dst,
                properties,
                ..
            } => {
                let end = |node: NodeId, outgoing: bool| {
                    self.node_group_of(node).and_then(|group| {
                        group
                            .versions_on_file()
                            .or_else(|| group.adjacency_on_file(outgoing))
                    })
                };
                end(*src, true).or_else(|| end(*dst, false)).or_else(|| {
                    self.edge_group_of(*id).and_then(|group| {
                        group
                            .versions_on_file()
                            .or_else(|| group.ends_on_file())
                            .or_else(|| {
                                self.columns_on_file(
                                    &group.columns,
                                    properties.iter().map(|(key, _)| key.as_str()),
                                )
                            })
                    })
                })
            }
            DataOp::DeleteEdge { id } => self.edge_group_of(*id).and_then(|group| {
                group
                    .versions_on_file()
                    .or_else(|| group.ends_on_file())
                    .or_else(|| group.columns.first_on_file())
                    .or_else(|| {
                        // The ends are in memory here: both ends' adjacency.
                        let (index, row) = locate(id.as_u64());
                        debug_assert_eq!(index, group.index);
                        let (src, dst, _) = group.ends(row).ok()?;
                        self.node_group_of(NodeId::new(src))
                            .and_then(|end| end.adjacency_on_file(true))
                            .or_else(|| {
                                self.node_group_of(NodeId::new(dst))
                                    .and_then(|end| end.adjacency_on_file(false))
                            })
                    })
            }),
            DataOp::SetEdgeProperty { id, key, .. } | DataOp::RemoveEdgeProperty { id, key } => {
                self.edge_group_of(*id).and_then(|group| {
                    group
                        .versions_on_file()
                        .or_else(|| self.columns_on_file(&group.columns, [key.as_str()]))
                })
            }
            // The RDF store's: a row-group store refuses them unchanged.
            DataOp::InsertTriple { .. } | DataOp::DeleteTriple { .. } => None,
        }
    }

    /// The first part only the file holds, among the node groups `groups`, that the build of an
    /// index on key `property` of the nodes with `label` (`None`: of every node) reads: the
    /// versions, the label's rows and the key's chunks of every group that has or had the
    /// label, or is read as one, since its history may name it. `None` when every one is in
    /// memory, so the build of any kind of index meets none. Without a part on file it is
    /// one compare.
    pub(super) fn missing_for_index(
        &self,
        label: Option<&str>,
        property: &str,
        groups: std::ops::RangeInclusive<u64>,
    ) -> Option<Missing> {
        if self.on_file == 0 {
            return None;
        }
        let key = self.keys.get_id(property);
        let label_id = label.and_then(|label| self.labels.get_id(label));
        self.nodes
            .range(groups)
            .map(|(_, group)| group)
            .filter(|group| {
                // A group read as one has its history in the file: what it keeps shows once it
                // is loaded. In any other, a label a kept version names is in `labels`, without
                // rows when no node has it now.
                group.whole.is_some()
                    || key.is_some()
                        && (label.is_none()
                            || label_id.is_some_and(|label| group.labels.contains_key(&label)))
            })
            .find_map(|group| {
                group
                    .versions_on_file()
                    .or_else(|| group.label_on_file(label_id?))
                    .or_else(|| group.columns.column_on_file(key?))
            })
    }

    /// The row group of node `id`, if the store has one.
    fn node_group_of(&self, id: NodeId) -> Option<&NodeGroup> {
        self.node_group(locate(id.as_u64()).0)
    }

    /// The row group of edge `id`, if the store has one.
    fn edge_group_of(&self, id: EdgeId) -> Option<&EdgeGroup> {
        self.edge_group(locate(id.as_u64()).0)
    }

    /// The first chunk only the file holds of the columns of `keys`.
    fn columns_on_file<'a>(
        &self,
        columns: &super::column::Columns,
        keys: impl IntoIterator<Item = &'a str>,
    ) -> Option<Missing> {
        keys.into_iter()
            .find_map(|key| columns.column_on_file(self.keys.get_id(key)?))
    }

    /// Without the incoming edges kept, a node's incoming edges are found by
    /// a scan of every edge group's ends.
    fn incoming_scan_on_file(&self) -> Option<Missing> {
        if self.keeps_incoming() {
            return None;
        }
        self.edges
            .values()
            .find_map(|group| group.versions_on_file().or_else(|| group.ends_on_file()))
    }

    /// The parts the removal of node `raw` from each vector index whose label
    /// it has reads: its labels first, then each such index's
    /// ([`vector_members_on_file`](Self::vector_members_on_file)). A write
    /// and a collect check it before they change anything.
    pub(super) fn vector_indexes_on_file(&self, group: &NodeGroup, raw: u64) -> Option<Missing> {
        let (_, row) = locate(raw);
        let labels = match group.labels_of(row) {
            Ok(labels) => labels,
            Err(missing) => return Some(missing),
        };
        labels.iter().find_map(|&label| {
            let name = self.labels.get_name(label)?;
            self.indexes
                .vector_keys(name.as_str())
                .into_iter()
                .find_map(|key| self.vector_members_on_file(name.as_str(), key))
        })
    }

    /// Whether the removal of node `raw` from a vector index waits for a part
    /// on file, as [`vector_indexes_on_file`](Self::vector_indexes_on_file)
    /// finds, each label's answer kept in `known`: a reclamation asks once
    /// per label per slice, not once per row.
    pub(super) fn vector_removal_waits(
        &self,
        group: &NodeGroup,
        raw: u64,
        known: &mut Vec<(u32, bool)>,
    ) -> bool {
        if self.on_file == 0 {
            return false;
        }
        let (_, row) = locate(raw);
        let Ok(labels) = group.labels_of(row) else {
            return true;
        };
        labels.into_iter().any(|label| {
            if let Some(&(_, waits)) = known.iter().find(|(known, _)| *known == label) {
                return waits;
            }
            let waits = self.labels.get_name(label).is_some_and(|name| {
                self.indexes
                    .vector_keys(name.as_str())
                    .into_iter()
                    .any(|key| self.vector_members_on_file(name.as_str(), key).is_some())
            });
            known.push((label, waits));
            waits
        })
    }

    /// The parts a write to the vector index on `label`.`key` reads, when
    /// there is one: the versions and the key's chunks of every node group
    /// that holds the label (a superset of the groups holding a member).
    pub(super) fn vector_members_on_file(&self, label: &str, key: &str) -> Option<Missing> {
        if !self.indexes.has_vector(label, key) {
            return None;
        }
        self.label_column_on_file(label, key)
    }

    /// The first part only the file holds of the versions or the column of
    /// key `key` of a node group that holds label `label`.
    pub(super) fn label_column_on_file(&self, label: &str, key: &str) -> Option<Missing> {
        if self.on_file == 0 {
            return None;
        }
        let label = self.labels.get_id(label)?;
        let key = self.keys.get_id(key)?;
        self.nodes
            .values()
            .filter(|group| group.labels.contains_key(&label))
            .find_map(|group| {
                group
                    .versions_on_file()
                    .or_else(|| group.columns.column_on_file(key))
            })
    }
}

impl Inner {
    /// The first part only the file holds that the undo of `change` reads:
    /// what its write read ([`missing_for`](Self::missing_for)), and for a
    /// bulk range of nodes what the removal of each node `pending` created
    /// from the vector indexes reads. The transaction's own rows are changed,
    /// so in memory; the vector indexes' other members are not.
    pub(super) fn missing_for_undo(&self, change: &Change, pending: u64) -> Option<Missing> {
        if self.on_file == 0 {
            return None;
        }
        match change {
            Change::Data { op, .. } => self.missing_for(op),
            Change::Bulk(range) if range.table == Table::Nodes => range
                .ids
                .clone()
                .filter(|raw| self.created_by(Table::Nodes, *raw, pending))
                .find_map(|raw| {
                    self.node_group_of(NodeId::new(raw))
                        .and_then(|group| self.vector_indexes_on_file(group, raw))
                }),
            Change::Bulk(_) | Change::RdfGraph { .. } => None,
        }
    }

    /// The first part only the file holds that a collect at `horizon` needs
    /// to take out the rows deleted by then: every part of a listed group
    /// holding one, and what a deleted node's removal from each vector index
    /// reads (its neighbours, in any group). A node group the file holds whole
    /// is not listed: one with versions there may hold a deleted node, so it
    /// is loaded, which lists it. `None` when the collect waits on nothing;
    /// without a part on file it is one compare.
    pub(super) fn missing_for_collect(&self, horizon: u64) -> Option<Missing> {
        if self.on_file == 0 {
            return None;
        }
        for group in self.nodes.values() {
            let versions = |file: &ChunkRef| {
                file.meta.kind == ChunkKind::History
                    && file.meta.namespace == ChunkNamespace::NodeStructure
            };
            if group.whole.iter().flatten().any(versions)
                && let Some(missing) = group.versions_on_file()
            {
                return Some(missing);
            }
        }
        for &index in &self.listed.nodes {
            let Some(group) = self.nodes.get(&index) else {
                continue;
            };
            let Some(versions) = group.versions.get() else {
                return group.versions_on_file();
            };
            let mut rows = versions.deleted_by(horizon).peekable();
            if rows.peek().is_none() {
                continue;
            }
            let whole = group
                .labels_on_file()
                .or_else(|| group.columns.first_on_file())
                .or_else(|| group.adjacency_on_file(true))
                .or_else(|| group.adjacency_on_file(false));
            if whole.is_some() {
                return whole;
            }
            #[cfg(feature = "vector-index")]
            for row in rows {
                let raw = index * super::ROWS_PER_GROUP + row as u64;
                if let Some(missing) = self.vector_indexes_on_file(group, raw) {
                    return Some(missing);
                }
            }
        }
        for &index in &self.listed.edges {
            let Some(group) = self.edges.get(&index) else {
                continue;
            };
            let Some(versions) = group.versions.get() else {
                return group.versions_on_file();
            };
            if versions.deleted_by(horizon).next().is_none() {
                continue;
            }
            let whole = group
                .ends_on_file()
                .or_else(|| group.columns.first_on_file());
            if whole.is_some() {
                return whole;
            }
        }
        None
    }
}
