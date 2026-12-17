//! The list lengths of a graph (version 5): how the edges of each type spread
//! over the nodes, so the planner can price a hop whose adjacency is on file
//! without loading it (#713).
//!
//! Layout, little-endian, in the pieces of stream [`LISTS_STREAM`]:
//!
//! | Field | Size | Meaning |
//! | --- | --- | --- |
//! | layout | u8 | [`LISTS_LAYOUT`] |
//! | entries | u32 | one per file row group and direction with adjacency chunks, row groups ascending, outgoing before incoming |
//!
//! Per entry:
//!
//! | Field | Size | Meaning |
//! | --- | --- | --- |
//! | row group | u64 | the file row group of the nodes |
//! | direction | u8 | the namespace of its adjacency chunks |
//! | edge types | u32, then (u32, u32, u64) each | per type with an edge, ids ascending: the nodes with one, and the sum of the squares of how many each has |
//!
//! They count what the adjacency chunks hold: with a history, the edges a
//! reader of it still sees too. A sum past a u64 stays at its largest.
//!
//! An entry per row group lets a checkpoint copy those of the row groups it
//! reuses; memory holds the sums over the graph alone ([`SavedLists`]). Each
//! row group and direction with adjacency chunks has one entry, and no entry
//! is of another. A stream that does not read, or not of the directory, makes
//! the open read the graph whole, as the other two do.

use std::collections::{BTreeMap, BTreeSet};

use grafeo_common::storage::{ChunkCaps, ChunkKind, ChunkMeta, ChunkNamespace};
use grafeo_common::utils::error::{Error, Result};

use super::{GraphMeta, MetaReader, put_count};
use crate::graph::Direction;
#[cfg(feature = "testing-residency")]
use crate::graph::rowgroup::RowGroupStore;
use crate::graph::rowgroup::adjacency::{Adjacency, Adjacent};
use crate::graph::rowgroup::{Inner, Touched};
use crate::graph::traits::ListLengths;

/// The stream of a graph's list lengths.
pub(super) const LISTS_STREAM: u32 = 3;

/// The layout byte of the list lengths stream.
const LISTS_LAYOUT: u8 = 1;

/// Which adjacency an entry is of: its file row group and its namespace's
/// byte.
type Name = (u64, u8);

/// The name of the entry for adjacency chunk `chunk`, in row groups of
/// `max_rows` rows.
fn name(chunk: &ChunkMeta, max_rows: u32) -> Option<Name> {
    (chunk.kind == ChunkKind::Adjacency).then(|| {
        (
            chunk.row_start / u64::from(max_rows),
            chunk.namespace.to_byte(),
        )
    })
}

/// The lengths of `lists`, the sorted lists of nodes, by edge type.
fn lengths<'a>(lists: impl Iterator<Item = &'a [Adjacent]>) -> BTreeMap<u32, ListLengths> {
    let mut by_type: BTreeMap<u32, ListLengths> = BTreeMap::new();
    for list in lists {
        // The type is the first thing a list is sorted by.
        for run in list.chunk_by(|a, b| a.edge_type == b.edge_type) {
            by_type
                .entry(run[0].edge_type)
                .or_default()
                .add(ListLengths::of_list(run.len()));
        }
    }
    by_type
}

/// The list lengths of a graph's adjacency, by file row group and direction,
/// then by edge type.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct Lists(BTreeMap<Name, BTreeMap<u32, ListLengths>>);

impl Lists {
    /// Enters the lengths of `lists`, the sorted lists of file row group
    /// `group` written as `namespace`. Without an edge there is no chunk, and
    /// no entry.
    pub(super) fn insert(
        &mut self,
        group: u64,
        namespace: ChunkNamespace,
        lists: &[(u32, Vec<Adjacent>)],
    ) {
        let lengths = lengths(lists.iter().map(|(_, list)| list.as_slice()));
        if !lengths.is_empty() {
            self.0.insert((group, namespace.to_byte()), lengths);
        }
    }

    /// Enters what `from` has of reused chunk `chunk`, of any kind, in row
    /// groups of `caps`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Internal`] for an adjacency chunk `from` has no entry
    /// for.
    pub(super) fn reuse(&mut self, from: &Self, chunk: &ChunkMeta, caps: ChunkCaps) -> Result<()> {
        let Some(name) = name(chunk, caps.max_rows) else {
            return Ok(());
        };
        if self.0.contains_key(&name) {
            return Ok(());
        }
        // Its stream was read, so it names every such chunk.
        let lengths = from.0.get(&name).cloned().ok_or_else(|| {
            Error::Internal(format!(
                "no list lengths of the reused chunk {:?}",
                chunk.identity()
            ))
        })?;
        self.0.insert(name, lengths);
        Ok(())
    }

    /// The sums over the graph.
    pub(super) fn sums(&self) -> SavedLists {
        let of = |namespace: ChunkNamespace| {
            SavedLists::sum(
                self.0
                    .iter()
                    .filter(|((_, byte), _)| *byte == namespace.to_byte())
                    .map(|(_, lengths)| lengths.clone()),
            )
        };
        SavedLists([
            of(ChunkNamespace::OutgoingAdjacency),
            of(ChunkNamespace::IncomingAdjacency),
        ])
    }

    /// The stream's bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Internal`] for more entries, types or nodes than a u32
    /// counts.
    pub(super) fn encode(&self) -> Result<Vec<u8>> {
        let mut out = vec![LISTS_LAYOUT];
        put_count(&mut out, self.0.len(), "list lengths")?;
        for ((group, namespace), lengths) in &self.0 {
            out.extend_from_slice(&group.to_le_bytes());
            out.push(*namespace);
            put_count(&mut out, lengths.len(), "edge types of a row group")?;
            for (edge_type, ListLengths { lists, squares }) in lengths {
                out.extend_from_slice(&edge_type.to_le_bytes());
                let lists = u32::try_from(*lists)
                    .map_err(|_| Error::Internal(format!("{lists} lists in a row group")))?;
                out.extend_from_slice(&lists.to_le_bytes());
                out.extend_from_slice(&squares.to_le_bytes());
            }
        }
        Ok(out)
    }

    /// Reads the stream of the graph `meta` describes, whose chunks, in row
    /// groups of `caps`, are among those of the directory, `chunks`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Corruption`] for anything a writer does not write, and
    /// for entries that are not of the graph's adjacency chunks one for one.
    pub(super) fn decode(
        bytes: &[u8],
        meta: &GraphMeta,
        caps: ChunkCaps,
        chunks: &[ChunkMeta],
    ) -> Result<Self> {
        let expected: BTreeSet<Name> = chunks
            .iter()
            .filter(|chunk| chunk.graph_id == meta.id)
            .filter_map(|chunk| name(chunk, caps.max_rows))
            .collect();
        let mut expected = expected.into_iter();

        let mut reader = MetaReader::new("LPG list lengths stream", bytes);
        let layout = reader.take::<1>("the layout")?[0];
        if layout != LISTS_LAYOUT {
            return Err(reader.refuse(format!(
                "layout {layout}, where this version reads {LISTS_LAYOUT}"
            )));
        }
        let mut entries = BTreeMap::new();
        // An entry takes at least its 13 bytes and a type's 16.
        for _ in 0..reader.count(29, "list lengths")? {
            let named = (
                reader.u64("a row group")?,
                reader.take::<1>("a direction")?[0],
            );
            if expected.next() != Some(named) {
                return Err(reader.refuse(format!(
                    "the lists of row group {} (namespace {}) are not the next of the directory",
                    named.0, named.1
                )));
            }
            let rows = meta
                .node_groups
                .binary_search_by_key(&named.0, |(group, _)| *group)
                .map_or(0, |at| u64::from(meta.node_groups[at].1));
            let types = reader.count(16, "edge types of a row group")?;
            if types == 0 {
                return Err(reader.refuse(format!("no edge type in row group {}", named.0)));
            }
            let mut lengths: BTreeMap<u32, ListLengths> = BTreeMap::new();
            for _ in 0..types {
                let edge_type = reader.u32("an edge type")?;
                if edge_type >= meta.edge_types.next_id
                    || lengths
                        .last_key_value()
                        .is_some_and(|(last, _)| *last >= edge_type)
                {
                    return Err(reader.refuse(format!(
                        "edge type {edge_type} of row group {} is not ascending below the next \
                         id {}",
                        named.0, meta.edge_types.next_id
                    )));
                }
                let lists = u64::from(reader.u32("the lists of a type")?);
                let squares = reader.u64("the squares of a type")?;
                if !(1..=rows).contains(&lists) || squares < lists {
                    return Err(reader.refuse(format!(
                        "{lists} lists of edge type {edge_type} with squares of {squares}, in row \
                         group {} of {rows} nodes",
                        named.0
                    )));
                }
                lengths.insert(edge_type, ListLengths { lists, squares });
            }
            entries.insert(named, lengths);
        }
        if let Some((group, namespace)) = expected.next() {
            return Err(reader.refuse(format!(
                "no entry for the lists of row group {group} (namespace {namespace})"
            )));
        }
        reader.finish("the last row group")?;
        Ok(Self(entries))
    }
}

/// The list lengths of a graph in the image its chunks were last written to or
/// read from: per direction, outgoing then incoming, the sums by edge type,
/// ascending.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(in crate::graph::rowgroup) struct SavedLists([Box<[(u32, ListLengths)]>; 2]);

impl SavedLists {
    /// The sums of `parts`, the lengths by edge type of parts of a graph.
    fn sum(parts: impl Iterator<Item = BTreeMap<u32, ListLengths>>) -> Box<[(u32, ListLengths)]> {
        let mut sums: BTreeMap<u32, ListLengths> = BTreeMap::new();
        for (edge_type, lengths) in parts.flatten() {
            sums.entry(edge_type).or_default().add(lengths);
        }
        sums.into_iter().collect()
    }

    /// The sums of `directions`, the adjacency of a graph read whole, outgoing
    /// then incoming.
    pub(super) fn of<'a, G>(directions: [G; 2]) -> Self
    where
        G: Iterator<Item = &'a Adjacency>,
    {
        Self(directions.map(|groups| {
            Self::sum(groups.map(|group| lengths(group.sorted_rows().map(|(_, list)| list))))
        }))
    }

    /// The sums of `edge_type` in `direction`, both added up for
    /// [`Direction::Both`]; `None` for a type without an edge there.
    pub(in crate::graph::rowgroup) fn get(
        &self,
        edge_type: u32,
        direction: Direction,
    ) -> Option<ListLengths> {
        let of = |direction: usize| {
            let sums = &self.0[direction];
            let at = sums.binary_search_by_key(&edge_type, |(id, _)| *id).ok()?;
            Some(sums[at].1)
        };
        match direction {
            Direction::Outgoing => of(0),
            Direction::Incoming => of(1),
            Direction::Both => {
                let mut both = of(0)?;
                both.add(of(1)?);
                Some(both)
            }
        }
    }

    /// The heap bytes it holds.
    pub(in crate::graph::rowgroup) fn heap_bytes(&self) -> usize {
        self.0
            .iter()
            .map(|sums| std::mem::size_of_val(&**sums))
            .sum()
    }
}

impl Inner {
    /// Takes `lists`, the sums of the image a checkpoint wrote.
    pub(super) fn set_saved_lists(&mut self, lists: SavedLists) {
        self.counting(Touched::none(), |inner| inner.saved_lists = lists);
        self.settle();
    }

    /// The lengths of the lists of `edge_type` in `direction` in the newest
    /// image.
    pub(in crate::graph::rowgroup) fn list_lengths(
        &self,
        edge_type: &str,
        direction: Direction,
    ) -> Option<ListLengths> {
        self.saved_lists
            .get(self.edge_types.get_id(edge_type)?, direction)
    }
}

#[cfg(feature = "testing-residency")]
impl RowGroupStore {
    /// The lengths of the lists of `edge_type` in `direction` as the newest
    /// image says, with parts on file or without: for tests.
    #[must_use]
    pub fn list_lengths(&self, edge_type: &str, direction: Direction) -> Option<ListLengths> {
        self.inner.read().list_lengths(edge_type, direction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::rowgroup::section::DictionaryMeta;

    const OUT: ChunkNamespace = ChunkNamespace::OutgoingAdjacency;
    const IN: ChunkNamespace = ChunkNamespace::IncomingAdjacency;

    /// A node's list with `lengths` edges of the types 0, 1 and so on.
    fn list(lengths: &[u64]) -> Vec<Adjacent> {
        (0..)
            .zip(lengths)
            .flat_map(|(edge_type, length)| {
                (0..*length).map(move |edge| Adjacent {
                    edge_type,
                    other: edge,
                    edge,
                })
            })
            .collect()
    }

    /// Graph 3: 7 and 3 nodes in row groups 0 and 2 of 8 rows, three edge
    /// types.
    fn meta() -> GraphMeta {
        GraphMeta {
            id: 3,
            edge_types: DictionaryMeta {
                next_id: 3,
                names: Vec::new(),
            },
            node_groups: vec![(0, 7), (2, 3)],
            ..GraphMeta::default()
        }
    }

    fn caps() -> ChunkCaps {
        ChunkCaps {
            max_rows: 8,
            ..ChunkCaps::DEFAULT
        }
    }

    fn chunk(namespace: ChunkNamespace, row_start: u64) -> ChunkMeta {
        ChunkMeta {
            kind: ChunkKind::Adjacency,
            ..ChunkMeta::column(3, 0, row_start, 1, 0).in_namespace(namespace)
        }
    }

    /// The lengths of a hub and of plain lists in both row groups, and the
    /// chunks of them: group 0's outgoing lists in two.
    fn saved() -> (Lists, Vec<ChunkMeta>) {
        let mut lists = Lists::default();
        lists.insert(
            0,
            OUT,
            &[
                (0, list(&[3, 0, 1])),
                (4, list(&[1])),
                (6, list(&[0, 0, 2])),
            ],
        );
        lists.insert(0, IN, &[(1, list(&[2]))]);
        lists.insert(2, OUT, &[(0, list(&[0, 5]))]);
        lists.insert(2, IN, &[(2, list(&[2, 5, 3]))]);
        let chunks = vec![
            chunk(OUT, 0),
            chunk(OUT, 4),
            chunk(IN, 1),
            chunk(OUT, 16),
            chunk(IN, 18),
        ];
        (lists, chunks)
    }

    fn read(lists: &Lists, chunks: &[ChunkMeta]) -> Result<Lists> {
        Lists::decode(&lists.encode().unwrap(), &meta(), caps(), chunks)
    }

    fn refusal(lists: &Lists, chunks: &[ChunkMeta]) -> String {
        let error = read(lists, chunks).unwrap_err();
        assert!(matches!(error, Error::Corruption(_)), "{error}");
        error.to_string()
    }

    fn lengths_of(lists: u64, squares: u64) -> ListLengths {
        ListLengths { lists, squares }
    }

    /// What a writer entered reads back, beside chunks without an entry, and
    /// sums up per type and direction over the row groups.
    #[test]
    fn list_lengths_round_trip_and_add_up() {
        let (lists, mut chunks) = saved();
        chunks.push(ChunkMeta::column(3, 0, 8, 1, 0).in_namespace(ChunkNamespace::NodeLabels));
        chunks.push(ChunkMeta {
            graph_id: 4,
            ..chunk(OUT, 8)
        });
        assert_eq!(read(&lists, &chunks).unwrap(), lists);
        let none = Lists::default();
        assert_eq!(read(&none, &[]).unwrap(), none);

        let sums = lists.sums();
        let of = |edge_type, direction| sums.get(edge_type, direction);
        assert_eq!(of(0, Direction::Outgoing), Some(lengths_of(2, 9 + 1)));
        assert_eq!(of(1, Direction::Outgoing), Some(lengths_of(1, 25)));
        assert_eq!(of(2, Direction::Outgoing), Some(lengths_of(2, 1 + 4)));
        assert_eq!(of(0, Direction::Incoming), Some(lengths_of(2, 4 + 4)));
        assert_eq!(of(0, Direction::Both), Some(lengths_of(4, 10 + 8)));
        assert_eq!(of(3, Direction::Outgoing), None, "an unknown type");
        assert_eq!(none.sums().get(0, Direction::Both), None);
        assert_eq!(
            sums.heap_bytes(),
            6 * std::mem::size_of::<(u32, ListLengths)>()
        );
    }

    /// A row group without an edge in a direction has no chunk, so no entry.
    #[test]
    fn no_edges_take_no_entry() {
        let mut lists = Lists::default();
        lists.insert(0, OUT, &[]);
        assert_eq!(lists, Lists::default());
    }

    /// A reused chunk's entry is copied, once for several of a row group; a
    /// chunk of another kind takes none.
    #[test]
    fn reused_chunks_take_their_entries_along() {
        let (lists, chunks) = saved();
        let mut copied = Lists::default();
        for chunk in &chunks {
            copied.reuse(&lists, chunk, caps()).unwrap();
        }
        assert_eq!(copied, lists);
        let label = ChunkMeta::column(3, 0, 8, 1, 0).in_namespace(ChunkNamespace::NodeLabels);
        copied.reuse(&lists, &label, caps()).unwrap();
        assert_eq!(copied, lists);
        let error = copied.reuse(&lists, &chunk(OUT, 8), caps()).unwrap_err();
        assert!(matches!(error, Error::Internal(_)), "{error}");
    }

    /// A sum past a u64 stays at its largest, in a row group and over them.
    #[test]
    fn a_sum_past_its_room_stays_at_the_largest() {
        let mut lists = saved().0;
        for lengths in lists.0.values_mut() {
            for of_type in lengths.values_mut() {
                of_type.squares = u64::MAX - 1;
            }
        }
        let sums = lists.sums();
        let of = |direction| sums.get(0, direction).unwrap().squares;
        assert_eq!(of(Direction::Incoming), u64::MAX);
        assert_eq!(of(Direction::Both), u64::MAX);
        assert_eq!(
            ListLengths::of_list(usize::MAX).squares,
            u64::MAX,
            "one list"
        );
    }

    /// The stream's bytes are part of the file format.
    #[test]
    fn the_stream_keeps_its_bytes() {
        let mut lists = Lists::default();
        lists.insert(2, OUT, &[(0, list(&[0, 5])), (1, list(&[1, 2]))]);
        let expected: Vec<u8> = [
            &[1, 1, 0, 0, 0][..],
            &[2, 0, 0, 0, 0, 0, 0, 0],
            &[OUT.to_byte()],
            &[2, 0, 0, 0],
            &[0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            &[1, 0, 0, 0, 2, 0, 0, 0, 29, 0, 0, 0, 0, 0, 0, 0],
        ]
        .concat();
        assert_eq!(lists.encode().unwrap(), expected);
    }

    /// A stream cut short anywhere (a missing one is empty), one with bytes
    /// after its end and one of another layout are refused; a count past its
    /// bytes allocates nothing.
    #[test]
    fn a_stream_that_does_not_read_is_refused() {
        let (lists, chunks) = saved();
        let bytes = lists.encode().unwrap();
        let read = |bytes: &[u8]| Lists::decode(bytes, &meta(), caps(), &chunks);
        for length in 0..bytes.len() {
            let error = read(&bytes[..length]).unwrap_err();
            assert!(matches!(error, Error::Corruption(_)), "{length}: {error}");
        }
        let error = read(&[&bytes[..], &[0]].concat()).unwrap_err();
        assert!(error.to_string().contains("1 bytes after"), "{error}");
        let mut layout = bytes.clone();
        layout[0] = LISTS_LAYOUT + 1;
        let error = read(&layout).unwrap_err();
        assert!(error.to_string().contains("layout 2"), "{error}");
        // The entries, and the types of the first.
        for at in [1, 14] {
            let mut crafted = bytes.clone();
            crafted[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            let error = read(&crafted).unwrap_err();
            assert!(
                error.to_string().contains("more than the chunk has bytes"),
                "{at}: {error}"
            );
        }
    }

    /// Entries that are not of the directory's adjacency one for one are
    /// refused, whichever is the one too many.
    #[test]
    fn entries_of_other_chunks_are_refused() {
        let (lists, chunks) = saved();
        // Group 0's outgoing lists are in two chunks: the others in one each.
        for at in 2..chunks.len() {
            let mut fewer = chunks.clone();
            fewer.remove(at);
            let error = refusal(&lists, &fewer);
            assert!(error.contains("not the next of the directory"), "{error}");
            let mut moved = chunks.clone();
            moved[at].row_start += 8;
            refusal(&lists, &moved);
        }
        for name in lists.0.keys() {
            let mut fewer = lists.clone();
            fewer.0.remove(name);
            refusal(&fewer, &chunks);
        }
        let mut more = chunks.clone();
        more.push(chunk(OUT, 24));
        let error = refusal(&lists, &more);
        assert!(error.contains("no entry for the lists"), "{error}");
        let mut other_graph = chunks;
        for chunk in &mut other_graph {
            chunk.graph_id = 4;
        }
        refusal(&lists, &other_graph);
    }

    /// Lengths the metadata does not allow are refused.
    #[test]
    fn lengths_the_metadata_does_not_allow_are_refused() {
        let cases = [
            ("a type of no list", 0, lengths_of(0, 0), "0 lists"),
            ("more lists than nodes", 0, lengths_of(8, 8), "8 lists"),
            (
                "fewer squares than lists",
                0,
                lengths_of(2, 1),
                "squares of 1",
            ),
            ("an unknown type", 3, lengths_of(1, 1), "edge type 3"),
        ];
        for (what, edge_type, lengths, text) in cases {
            let (mut lists, chunks) = saved();
            let first = lists.0.get_mut(&(0, OUT.to_byte())).unwrap();
            first.insert(edge_type, lengths);
            let error = refusal(&lists, &chunks);
            assert!(error.contains(text), "{what}: {error}");
        }
        // A type twice: the second of the first entry named as the first.
        let (lists, chunks) = saved();
        let mut bytes = lists.encode().unwrap();
        let second = 1 + 4 + 13 + 16;
        bytes[second..second + 4].copy_from_slice(&0_u32.to_le_bytes());
        let error = Lists::decode(&bytes, &meta(), caps(), &chunks).unwrap_err();
        assert!(error.to_string().contains("edge type 0"), "{error}");
        // An entry without a type.
        let empty = [&[LISTS_LAYOUT, 1, 0, 0, 0][..], &[0; 8], &[OUT.to_byte()]].concat();
        let padded = [&empty[..], &[0; 4 + 16]].concat();
        let error = Lists::decode(&padded, &meta(), caps(), &chunks).unwrap_err();
        assert!(error.to_string().contains("no edge type"), "{error}");
    }
}
