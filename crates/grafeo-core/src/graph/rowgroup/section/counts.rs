//! The counts stream of a graph (version 5): what a reader at the section's
//! epoch counts, so an open knows it without reading a data chunk (#713).
//!
//! Layout, little-endian, in the pieces of stream [`COUNTS_STREAM`]:
//!
//! | Field | Size | Meaning |
//! | --- | --- | --- |
//! | layout | u8 | [`COUNTS_LAYOUT`] |
//! | nodes, edges | u64 each | the graph's nodes and edges |
//! | labels | u32, then (u32, u64) each | the nodes of each label that has some, label ids ascending |
//! | edge types | u32, then (u32, u64) each | the edges of each type that has some, type ids ascending |
//! | property indexes | u32, then (u32, u64) each | the distinct values of each index on every label, key ids ascending |
//! | label indexes | u32, then (u32, u32, u64) each | the distinct values of each index on one label, (label id, key id) ascending |
//!
//! The distinct values are an estimate: an index holds old values until a
//! collect, and one still to be built gives what the file before said. The
//! planner reads them until the index is built.
//!
//! A stream that does not read, or does not agree with the metadata, makes
//! the open read the graph whole and count it.

use grafeo_common::utils::error::Result;

use super::{GraphMeta, MetaReader, put_count};
use crate::graph::rowgroup::residency::Missing;
use crate::graph::rowgroup::{Counts, Inner, Read};

/// The stream of a graph's counts.
pub(super) const COUNTS_STREAM: u32 = 1;

/// The layout byte of the counts stream.
const COUNTS_LAYOUT: u8 = 1;

/// The counts of a graph as its stream holds them.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(in crate::graph::rowgroup) struct SavedCounts {
    pub(in crate::graph::rowgroup) nodes: u64,
    pub(in crate::graph::rowgroup) edges: u64,
    /// The nodes of each label with some, by label id, ascending.
    pub(in crate::graph::rowgroup) labels: Vec<(u32, u64)>,
    /// The edges of each type with some, by type id, ascending.
    pub(in crate::graph::rowgroup) edge_types: Vec<(u32, u64)>,
    /// The distinct values of each index on every label, by key id,
    /// ascending.
    pub(in crate::graph::rowgroup) property_indexes: Vec<(u32, u64)>,
    /// The distinct values of each index on one label, by label and key id,
    /// ascending.
    pub(in crate::graph::rowgroup) label_indexes: Vec<((u32, u32), u64)>,
}

fn put_counts(out: &mut Vec<u8>, counts: &[(u32, u64)], what: &str) -> Result<()> {
    put_count(out, counts.len(), what)?;
    for (id, count) in counts {
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
    }
    Ok(())
}

impl SavedCounts {
    /// Whether it counts the rows `other` does; the distinct values are of the
    /// indexes.
    pub(super) fn same_rows(&self, other: &Self) -> bool {
        (self.nodes, self.edges, &self.labels, &self.edge_types)
            == (other.nodes, other.edges, &other.labels, &other.edge_types)
    }

    /// The stream's bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Internal`](grafeo_common::utils::error::Error::Internal) for more entries than a u32 counts.
    pub(super) fn encode(&self) -> Result<Vec<u8>> {
        let mut out = vec![COUNTS_LAYOUT];
        out.extend_from_slice(&self.nodes.to_le_bytes());
        out.extend_from_slice(&self.edges.to_le_bytes());
        put_counts(&mut out, &self.labels, "label counts")?;
        put_counts(&mut out, &self.edge_types, "edge type counts")?;
        put_counts(&mut out, &self.property_indexes, "property indexes")?;
        put_count(&mut out, self.label_indexes.len(), "label indexes")?;
        for ((label, key), distinct) in &self.label_indexes {
            out.extend_from_slice(&label.to_le_bytes());
            out.extend_from_slice(&key.to_le_bytes());
            out.extend_from_slice(&distinct.to_le_bytes());
        }
        Ok(out)
    }

    /// Reads the stream of the graph `meta` describes, checked against it:
    /// no more nodes and edges than its row groups hold (they hold the
    /// history's deleted rows too), ids of its dictionaries, no label with
    /// more nodes than there are, and as many edges as the types together.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Corruption`](grafeo_common::utils::error::Error::Corruption) for anything a writer does not write.
    pub(super) fn decode(bytes: &[u8], meta: &GraphMeta) -> Result<Self> {
        let mut reader = MetaReader::new("LPG counts stream", bytes);
        let layout = reader.take::<1>("the layout")?[0];
        if layout != COUNTS_LAYOUT {
            return Err(reader.refuse(format!(
                "layout {layout}, where this version reads {COUNTS_LAYOUT}"
            )));
        }
        let nodes = rows_within(&mut reader, &meta.node_groups, "nodes")?;
        let edges = rows_within(&mut reader, &meta.edge_groups, "edges")?;
        let labels = counts(&mut reader, meta.labels.next_id, "label counts")?;
        if let Some((id, count)) = labels
            .iter()
            .find(|(_, count)| !(1..=nodes).contains(count))
        {
            return Err(reader.refuse(format!("label {id} has {count} of {nodes} nodes")));
        }
        let edge_types = counts(&mut reader, meta.edge_types.next_id, "edge type counts")?;
        let of_types = edge_types
            .iter()
            .try_fold(0_u64, |sum, (_, count)| sum.checked_add(*count));
        if of_types != Some(edges) || edge_types.iter().any(|(_, count)| *count == 0) {
            return Err(reader.refuse(format!("the edge types do not add up to {edges} edges")));
        }
        let property_indexes = counts(&mut reader, meta.keys.next_id, "property indexes")?;
        let count = reader.count(16, "label indexes")?;
        let mut label_indexes: Vec<((u32, u32), u64)> = Vec::with_capacity(count);
        for _ in 0..count {
            let named = (reader.u32("label indexes")?, reader.u32("label indexes")?);
            if named.0 >= meta.labels.next_id
                || named.1 >= meta.keys.next_id
                || label_indexes.last().is_some_and(|(last, _)| *last >= named)
            {
                return Err(reader.refuse(format!(
                    "the index on key {} of label {} is not ascending below the next ids",
                    named.1, named.0
                )));
            }
            label_indexes.push((named, reader.u64("label indexes")?));
        }
        reader.finish("the last index")?;
        Ok(Self {
            nodes,
            edges,
            labels,
            edge_types,
            property_indexes,
            label_indexes,
        })
    }
}

impl Inner {
    /// Adds to `counts` what a reader at `at` counts in node row group `index`.
    pub(super) fn count_nodes(
        &self,
        index: u64,
        at: Read,
        counts: &mut Counts,
    ) -> std::result::Result<(), Missing> {
        let Some(group) = self.nodes.get(&index) else {
            return Ok(());
        };
        for (row, version) in group.versions()?.rows() {
            if version.visible(at) {
                counts.nodes += 1;
                for label in group.labels_at(row, at)? {
                    counts.label(label, 1);
                }
            }
        }
        Ok(())
    }

    /// Adds to `counts` what a reader at `at` counts in edge row group `index`.
    pub(super) fn count_edges(
        &self,
        index: u64,
        at: Read,
        counts: &mut Counts,
    ) -> std::result::Result<(), Missing> {
        let Some(group) = self.edges.get(&index) else {
            return Ok(());
        };
        for (row, version) in group.versions()?.rows() {
            if version.visible(at) {
                counts.edges += 1;
                counts.edge_type(group.ends(row)?.2, 1);
            }
        }
        Ok(())
    }

    /// `counts`, of this graph, as the stream holds them, with the distinct
    /// values of its property indexes now.
    pub(in crate::graph::rowgroup) fn saved_counts(&self, counts: &Counts) -> SavedCounts {
        let count = |count: i64| u64::try_from(count).unwrap_or(0);
        let by_id = |counts: &[i64]| {
            (0..)
                .zip(counts)
                .map(|(id, of_id)| (id, count(*of_id)))
                .filter(|(_, of_id)| *of_id > 0)
                .collect()
        };
        let mut saved = SavedCounts {
            nodes: count(counts.nodes),
            edges: count(counts.edges),
            labels: by_id(&counts.labels),
            edge_types: by_id(&counts.edge_types),
            ..SavedCounts::default()
        };
        for (label, key, distinct) in self.indexes.distinct_values() {
            // An index on a name without an id holds nothing.
            let Some(key) = self.keys.get_id(key.as_str()) else {
                continue;
            };
            match label.map(|label| self.label_id(label)) {
                None => saved.property_indexes.push((key, distinct)),
                Some(Some(label)) => saved.label_indexes.push(((label, key), distinct)),
                Some(None) => {}
            }
        }
        saved.property_indexes.sort_unstable();
        saved.label_indexes.sort_unstable();
        saved
    }
}

/// A table's count, at most the rows its row groups hold.
fn rows_within(reader: &mut MetaReader<'_>, groups: &[(u64, u32)], what: &str) -> Result<u64> {
    let count = reader.u64(what)?;
    let held: u64 = groups.iter().map(|(_, rows)| u64::from(*rows)).sum();
    if count > held {
        return Err(reader.refuse(format!("{count} {what}, where the row groups hold {held}")));
    }
    Ok(count)
}

/// A list of counts by id, ids ascending below `next_id`.
fn counts(reader: &mut MetaReader<'_>, next_id: u32, what: &str) -> Result<Vec<(u32, u64)>> {
    let count = reader.count(12, what)?;
    let mut counts: Vec<(u32, u64)> = Vec::with_capacity(count);
    for _ in 0..count {
        let id = reader.u32(what)?;
        if id >= next_id || counts.last().is_some_and(|(last, _)| *last >= id) {
            return Err(reader.refuse(format!(
                "id {id} of the {what} is not ascending below the next id {next_id}"
            )));
        }
        counts.push((id, reader.u64(what)?));
    }
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use grafeo_common::utils::error::Error;

    use super::*;
    use crate::graph::rowgroup::section::DictionaryMeta;

    /// The metadata of a graph of 10 nodes and 6 edges in its row groups,
    /// with 4 labels, 3 edge types and 5 keys.
    fn meta() -> GraphMeta {
        let names = |next_id| DictionaryMeta {
            next_id,
            names: Vec::new(),
        };
        GraphMeta {
            labels: names(4),
            edge_types: names(3),
            keys: names(5),
            node_groups: vec![(0, 7), (2, 3)],
            edge_groups: vec![(0, 6)],
            ..GraphMeta::default()
        }
    }

    fn saved() -> SavedCounts {
        SavedCounts {
            nodes: 9,
            edges: 6,
            labels: vec![(0, 9), (3, 2)],
            edge_types: vec![(0, 1), (2, 5)],
            property_indexes: vec![(1, 9), (4, 0)],
            label_indexes: vec![((0, 1), 8), ((0, 2), 3), ((3, 0), 2)],
        }
    }

    /// The text of the refusal of `counts`.
    fn refusal(counts: &SavedCounts) -> String {
        let error = SavedCounts::decode(&counts.encode().unwrap(), &meta()).unwrap_err();
        assert!(matches!(error, Error::Corruption(_)), "{error}");
        error.to_string()
    }

    /// What a checkpoint counted reads back, an empty graph's too.
    #[test]
    fn counts_round_trip() {
        for counts in [saved(), SavedCounts::default()] {
            let bytes = counts.encode().unwrap();
            assert_eq!(SavedCounts::decode(&bytes, &meta()).unwrap(), counts);
        }
        let empty = SavedCounts::default().encode().unwrap();
        assert_eq!(
            SavedCounts::decode(&empty, &GraphMeta::default()).unwrap(),
            SavedCounts::default()
        );
    }

    /// The stream's bytes are part of the file format.
    #[test]
    fn the_stream_keeps_its_bytes() {
        let counts = SavedCounts {
            nodes: 3,
            edges: 2,
            labels: vec![(1, 3)],
            edge_types: vec![(0, 2)],
            property_indexes: vec![(4, 7)],
            label_indexes: vec![((1, 2), 5)],
        };
        let expected: Vec<u8> = [
            &[1][..],
            &[3, 0, 0, 0, 0, 0, 0, 0],
            &[2, 0, 0, 0, 0, 0, 0, 0],
            &[1, 0, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0],
            &[1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0],
            &[1, 0, 0, 0, 4, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0],
            &[1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0],
        ]
        .concat();
        assert_eq!(counts.encode().unwrap(), expected);
    }

    /// A stream cut short anywhere (a missing one is empty), one with bytes
    /// after its end and one of another layout are refused.
    #[test]
    fn a_stream_of_another_length_or_layout_is_refused() {
        let bytes = saved().encode().unwrap();
        for length in 0..bytes.len() {
            let error = SavedCounts::decode(&bytes[..length], &meta()).unwrap_err();
            assert!(matches!(error, Error::Corruption(_)), "{length}: {error}");
        }
        let longer = [&bytes[..], &[0]].concat();
        let error = SavedCounts::decode(&longer, &meta()).unwrap_err();
        assert!(error.to_string().contains("1 bytes after"), "{error}");
        let mut other = bytes;
        other[0] = COUNTS_LAYOUT + 1;
        let error = SavedCounts::decode(&other, &meta()).unwrap_err();
        assert!(error.to_string().contains("layout 2"), "{error}");
    }

    /// A count of entries past the stream's bytes is refused before anything
    /// of its size is allocated.
    #[test]
    fn a_crafted_entry_count_allocates_nothing() {
        let mut bytes = saved().encode().unwrap();
        bytes[17..21].copy_from_slice(&u32::MAX.to_le_bytes());
        let error = SavedCounts::decode(&bytes, &meta()).unwrap_err();
        assert!(
            error.to_string().contains("more than the chunk has bytes"),
            "{error}"
        );
    }

    /// Counts the graph's metadata does not allow are refused: each of these
    /// would give the planner, or `count(*)`, a number no reader finds.
    #[test]
    fn counts_the_metadata_does_not_allow_are_refused() {
        type Change = fn(&mut SavedCounts);
        let cases: [(&str, Change, &str); 14] = [
            ("more nodes than rows", |c| c.nodes = 11, "11 nodes"),
            (
                "more edges than rows",
                |c| {
                    c.edges = 7;
                    c.edge_types[1].1 = 6;
                },
                "7 edges",
            ),
            ("a label of no node", |c| c.labels[1].1 = 0, "label 3"),
            (
                "a label of more nodes than there are",
                |c| c.labels[0].1 = 10,
                "label 0",
            ),
            ("an unknown label", |c| c.labels[1].0 = 4, "id 4"),
            ("a label twice", |c| c.labels[1].0 = 0, "id 0"),
            ("an edge missing", |c| c.edge_types[0].1 = 2, "6 edges"),
            (
                "a type of no edge",
                |c| c.edge_types = vec![(0, 0), (2, 6)],
                "6 edges",
            ),
            (
                "edges past a u64",
                |c| c.edge_types = vec![(0, u64::MAX), (2, 7)],
                "6 edges",
            ),
            ("an unknown type", |c| c.edge_types[1].0 = 3, "id 3"),
            (
                "an unknown key",
                |c| c.property_indexes[1].0 = 5,
                "id 5 of the property indexes",
            ),
            (
                "an index on an unknown label",
                |c| c.label_indexes[2].0 = (4, 0),
                "label 4",
            ),
            (
                "an index on an unknown key",
                |c| c.label_indexes[2].0 = (3, 5),
                "key 5",
            ),
            (
                "an index twice",
                |c| c.label_indexes[1].0 = (0, 1),
                "key 1 of label 0",
            ),
        ];
        for (what, change, text) in cases {
            let mut counts = saved();
            change(&mut counts);
            let error = refusal(&counts);
            assert!(error.contains(text), "{what}: {error}");
        }
    }
}
