//! Incremental checkpoints on the row-group store: what a checkpoint
//! reuses of the image it follows, what it writes again, and that the image
//! it writes reads back as the store's committed state at its epoch.

use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use parking_lot::Mutex;

use grafeo_common::change::DataOp;
use grafeo_common::storage::{
    ChunkCaps, ChunkFetch, ChunkKind, ChunkMeta, ChunkNamespace, ChunkPlace, ImageId,
    PublishedImage, SectionSink, SectionSource, SectionType,
};
use grafeo_common::types::{ArcStr, EdgeId, EpochId, NodeId, PropertyKey, Value};
use grafeo_common::utils::error::{Error, Result};

use super::{CheckpointSnapshot, Marks};
use crate::graph::apply::{GraphBackend, Writer};
use crate::graph::conformance::{
    Reader, Rng, Tx, committed, image, labels, next_epoch, people, properties, random_write,
};
#[cfg(feature = "testing-residency")]
use crate::graph::rowgroup::section::batches;
use crate::graph::rowgroup::section::{LPG_SECTION_VERSION, assert_streams, write_lpg_snapshot};
use crate::graph::rowgroup::{ROWS_PER_GROUP, RowGroupStore};

mod cuts;

/// The chunks of every image that follows another, each once, a chunk's place
/// its index: the database file of a store that leaves its parts there.
#[derive(Default)]
struct File {
    chunks: Mutex<Vec<Bytes>>,
    /// The chunks the store read from it.
    fetched: Mutex<Vec<ChunkMeta>>,
}

impl File {
    /// Stores `bytes`; where.
    fn store(&self, bytes: &[u8]) -> ChunkPlace {
        let mut chunks = self.chunks.lock();
        chunks.push(Bytes::copy_from_slice(bytes));
        ChunkPlace {
            offset: chunks.len() as u64 - 1,
            length: bytes.len() as u64,
            crc: 0,
        }
    }
}

impl ChunkFetch for File {
    fn fetch(&self, _: SectionType, meta: &ChunkMeta, place: ChunkPlace) -> Result<Bytes> {
        self.fetched.lock().push(*meta);
        Ok(self.chunks.lock()[usize::try_from(place.offset).unwrap()].clone())
    }

    fn in_file(&self, error: Error) -> Error {
        error
    }
}

/// An image's LPG section in memory.
#[derive(Default, Clone)]
pub(in crate::graph::rowgroup) struct Written {
    pub(in crate::graph::rowgroup) metas: Vec<ChunkMeta>,
    pub(in crate::graph::rowgroup) bytes: Vec<Bytes>,
    /// The chunks fetched.
    pub(in crate::graph::rowgroup) fetched: Arc<Mutex<Vec<ChunkMeta>>>,
    /// Where each chunk is in `file`.
    places: Vec<ChunkPlace>,
    file: Arc<File>,
}

impl Written {
    /// The image of the chunks `metas` with `bytes`, in a file of its own.
    pub(in crate::graph::rowgroup) fn of(metas: Vec<ChunkMeta>, bytes: Vec<Bytes>) -> Self {
        let file = Arc::<File>::default();
        Self {
            places: bytes.iter().map(|bytes| file.store(bytes)).collect(),
            metas,
            bytes,
            fetched: Arc::default(),
            file,
        }
    }

    /// The file the chunks are in.
    pub(in crate::graph::rowgroup) fn files(&self) -> Arc<dyn ChunkFetch> {
        Arc::clone(&self.file) as Arc<dyn ChunkFetch>
    }

    /// The number of chunks of rows, which a checkpoint may reuse.
    fn data_chunks(&self) -> usize {
        self.metas.iter().filter(|meta| is_data(meta)).count()
    }
}

/// Whether `meta` is a chunk of rows: not the metadata nor a piece of a
/// stream, which every checkpoint writes.
fn is_data(meta: &ChunkMeta) -> bool {
    !matches!(meta.kind, ChunkKind::Meta | ChunkKind::Stream)
}

impl SectionSource for Written {
    fn chunks(&self) -> &[ChunkMeta] {
        &self.metas
    }

    fn fetch(&self, index: usize) -> Result<Bytes> {
        self.fetched.lock().push(self.metas[index]);
        Ok(self.bytes[index].clone())
    }

    fn stored_length(&self, index: usize) -> Result<u64> {
        Ok(self.bytes[index].len() as u64)
    }

    fn section_version(&self) -> u8 {
        LPG_SECTION_VERSION
    }

    fn place(&self, index: usize) -> Option<ChunkPlace> {
        self.places.get(index).copied()
    }
}

/// A sink that writes a new image following `previous`, as the file's
/// checkpoint writer does: a reused chunk is the previous image's, as it is.
pub(in crate::graph::rowgroup) struct Following<'p> {
    previous: Option<(ImageId, &'p Written)>,
    pub(in crate::graph::rowgroup) image: Written,
    /// The chunks written, the streams and the metadata chunk included.
    written: Vec<ChunkMeta>,
    reused: usize,
}

impl SectionSink for Following<'_> {
    fn write_chunk(&mut self, meta: ChunkMeta, bytes: &[u8]) -> Result<()> {
        self.image.metas.push(meta);
        self.image.bytes.push(Bytes::copy_from_slice(bytes));
        self.image.places.push(self.image.file.store(bytes));
        self.written.push(meta);
        Ok(())
    }

    fn previous(&self) -> Option<(ImageId, &dyn SectionSource)> {
        self.previous
            .map(|(image, previous)| (image, previous as &dyn SectionSource))
    }

    fn reuse_chunk(&mut self, index: usize) -> Result<()> {
        let (_, previous) = self.previous.expect("a sink that follows an image");
        self.image.metas.push(previous.metas[index]);
        self.image.bytes.push(previous.bytes[index].clone());
        self.image.places.push(previous.places[index]);
        self.reused += 1;
        Ok(())
    }
}

pub(in crate::graph::rowgroup) fn image_id(iteration: u64) -> ImageId {
    ImageId {
        database_id: 88,
        iteration,
    }
}

/// Checkpoints `root` at its epoch into a new image following `previous`,
/// which becomes image `iteration`.
fn checkpoint<'p>(
    root: &Arc<RowGroupStore>,
    previous: Option<(ImageId, &'p Written)>,
    iteration: u64,
) -> Following<'p> {
    checkpoint_with(root, previous, iteration, ChunkCaps::DEFAULT, None)
}

/// [`checkpoint`] with chunks of `caps`, and the history from
/// `history_from`.
pub(in crate::graph::rowgroup) fn checkpoint_with<'p>(
    root: &Arc<RowGroupStore>,
    previous: Option<(ImageId, &'p Written)>,
    iteration: u64,
    caps: ChunkCaps,
    history_from: Option<EpochId>,
) -> Following<'p> {
    checkpoint_around(root, previous, iteration, caps, history_from, || {}, || {})
}

/// [`checkpoint_with`] with what happens to the store while it runs:
/// `after_snapshot` before a chunk is written, `before_publish` once all are.
fn checkpoint_around<'p>(
    root: &Arc<RowGroupStore>,
    previous: Option<(ImageId, &'p Written)>,
    iteration: u64,
    caps: ChunkCaps,
    history_from: Option<EpochId>,
    after_snapshot: impl FnOnce(),
    before_publish: impl FnOnce(),
) -> Following<'p> {
    let snapshot = CheckpointSnapshot::take(root, root.current_epoch(), history_from);
    after_snapshot();
    let mut sink = Following {
        previous,
        image: Written {
            file: previous.map_or_else(Arc::default, |(_, image)| Arc::clone(&image.file)),
            ..Written::default()
        },
        written: Vec::new(),
        reused: 0,
    };
    write_lpg_snapshot(&snapshot, caps, &mut sink).unwrap();
    before_publish();
    if root.files().is_some() {
        let Written { metas, places, .. } = &sink.image;
        let chunks = |_| metas.iter().copied().zip(places.iter().copied()).collect();
        snapshot
            .written_as(&PublishedImage {
                image: image_id(iteration),
                chunks: &chunks,
            })
            .unwrap();
    } else {
        snapshot
            .written_as(&published(image_id(iteration)))
            .unwrap();
    }
    sink
}

/// An image published without chunk places (a sink in memory): no part
/// gets chunks.
pub(in crate::graph::rowgroup) fn published(
    image: grafeo_common::storage::ImageId,
) -> grafeo_common::storage::PublishedImage<'static> {
    fn no_chunks(
        _: grafeo_common::storage::SectionType,
    ) -> Vec<(
        grafeo_common::storage::ChunkMeta,
        grafeo_common::storage::ChunkPlace,
    )> {
        Vec::new()
    }
    grafeo_common::storage::PublishedImage {
        image,
        chunks: &no_chunks,
    }
}

/// A root loaded from `written`, whose streams say what its chunks hold.
fn loaded(written: &Written) -> RowGroupStore {
    assert_streams(written, "a checkpoint's image");
    let store = RowGroupStore::new();
    store.read_section(written).unwrap();
    store
}

/// `store`, empty, opened from `written` with its history from `history_from`:
/// its parts stay in the image's file, unless its row groups do not lie in the
/// store's.
fn opened(
    store: RowGroupStore,
    written: &Written,
    caps: ChunkCaps,
    history_from: Option<EpochId>,
) -> RowGroupStore {
    store.attach_files(written.files());
    let before = written.fetched.lock().len();
    store.read_section_from(written, history_from).unwrap();
    if ROWS_PER_GROUP.is_multiple_of(u64::from(caps.max_rows)) {
        let fetched = written.fetched.lock();
        let data: Vec<_> = fetched[before..]
            .iter()
            .filter(|meta| is_data(meta))
            .collect();
        assert!(data.is_empty(), "the open reads no rows: {data:?}");
    }
    store
}

/// The data chunks written (the streams and the metadata chunk left out).
fn data(sink: &Following<'_>) -> Vec<ChunkMeta> {
    sink.written
        .iter()
        .filter(|meta| is_data(meta))
        .copied()
        .collect()
}

/// Writes at once at the next epoch.
fn immediately(store: &RowGroupStore, op: &DataOp) {
    let epoch = EpochId::new(store.current_epoch().as_u64() + 1);
    store
        .apply(
            op,
            Writer::Immediate {
                epoch,
                before_images: false,
            },
        )
        .unwrap();
}

/// The people, and Vincent and Jules in the second row group of the node
/// table (from id 65,536), Vincent knowing Alix.
fn people_in_two_groups() -> (Arc<RowGroupStore>, NodeId, NodeId) {
    let root = Arc::new(RowGroupStore::new());
    let people = people(&*root).unwrap();
    let vincent = NodeId::new(65_536);
    let jules = NodeId::new(65_537);
    for (id, name) in [(vincent, "Vincent"), (jules, "Jules")] {
        immediately(
            &root,
            &DataOp::CreateNode {
                id,
                labels: labels(&["Person"]),
                properties: properties(&[("name", Value::from(name)), ("age", Value::Int64(40))]),
            },
        );
    }
    let edge = root.reserve_edge_ids(1).unwrap().start;
    immediately(
        &root,
        &DataOp::CreateEdge {
            id: EdgeId::new(edge),
            src: vincent,
            dst: people.alix,
            edge_type: ArcStr::from("KNOWS"),
            properties: properties(&[]),
        },
    );
    (root, vincent, jules)
}

/// A checkpoint of a store none of whose rows changed since the image it
/// follows writes its streams and its metadata chunk alone, and the image
/// reads back.
#[test]
fn an_unchanged_store_is_its_previous_image() {
    let (root, _, _) = people_in_two_groups();
    let first = checkpoint(&root, None, 1);
    assert_eq!(first.reused, 0, "the first image follows none");
    let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
    assert_eq!(
        data(&second),
        Vec::<ChunkMeta>::new(),
        "no data chunk written"
    );
    assert_eq!(second.reused, first.image.data_chunks());
    assert_eq!(second.image.metas, first.image.metas);
    assert_eq!(second.image.bytes, first.image.bytes);
    assert_eq!(committed(&loaded(&second.image)), committed(&*root));
}

/// A checkpoint takes the counts and bounds of what it reuses from the
/// image's streams: it fetches no chunk of rows.
#[test]
fn a_checkpoint_fetches_no_reused_chunk() {
    let (root, vincent, _) = people_in_two_groups();
    let first = checkpoint(&root, None, 1);
    immediately(
        &root,
        &DataOp::SetNodeProperty {
            id: vincent,
            key: PropertyKey::new("age"),
            value: Value::Int64(41),
        },
    );
    let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
    assert!(second.reused > 0);
    let fetched = first.image.fetched.lock().clone();
    assert_ne!(fetched, [], "the streams of the image before");
    assert!(!fetched.iter().any(is_data), "{fetched:?}");
    assert_streams(&second.image, "after one value set");
}

/// A graph whose zones or list lengths do not read in the image a checkpoint
/// follows is written whole, with streams that read; the checkpoint after it
/// reuses its chunks again.
#[test]
fn damaged_zones_or_lengths_make_the_next_checkpoint_write_the_graph_whole() {
    // The zones and the list lengths are the last streams, before the metadata
    // chunk.
    for before_the_end in [3, 2] {
        let (root, _, _) = people_in_two_groups();
        let mut first = checkpoint(&root, None, 1).image;
        let at = first.metas.len() - before_the_end;
        assert_eq!(first.metas[at].kind, ChunkKind::Stream);
        let mut bytes = first.bytes[at].to_vec();
        bytes[0] ^= 0xFF;
        first.bytes[at] = Bytes::from(bytes);

        let second = checkpoint(&root, Some((image_id(1), &first)), 2);
        assert_eq!(second.reused, 0);
        assert_eq!(data(&second).len(), first.data_chunks());
        assert_eq!(committed(&loaded(&second.image)), committed(&*root));

        let third = checkpoint(&root, Some((image_id(2), &second.image)), 3);
        assert_eq!(third.reused, second.image.data_chunks());
    }
}

/// One value set in the second node row group writes that column's chunk
/// of that group alone; the first group, the edges and the other columns
/// are reused.
#[test]
fn a_value_set_writes_its_column_of_its_row_group_alone() {
    let (root, vincent, _) = people_in_two_groups();
    let first = checkpoint(&root, None, 1);
    immediately(
        &root,
        &DataOp::SetNodeProperty {
            id: vincent,
            key: PropertyKey::new("age"),
            value: Value::Int64(41),
        },
    );
    let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
    let written = data(&second);
    assert_eq!(written.len(), 1, "one chunk: {written:?}");
    assert_eq!(
        (written[0].namespace, written[0].row_start),
        (ChunkNamespace::NodeProperties, 65_536),
        "the age column of the second group"
    );
    assert_eq!(committed(&loaded(&second.image)), committed(&*root));
}

/// A checkpoint after a delete parks a row (its values only in compressed
/// columns, #660) writes the row's group without them: no chunk of the
/// image holds the deleted value, a load reads the row nowhere, and the
/// next checkpoint, which reuses that group, keeps it out.
#[test]
fn a_parked_row_is_in_no_image_a_later_checkpoint_writes() {
    use grafeo_common::types::ReadView;

    use crate::graph::traits::GraphStore;

    let (root, _, jules) = people_in_two_groups();
    // Rows like Vincent's, enough that compress() encodes the group's columns.
    for raw in 65_538..65_794 {
        immediately(
            &root,
            &DataOp::CreateNode {
                id: NodeId::new(raw),
                labels: labels(&["Person"]),
                properties: properties(&[
                    ("name", Value::from("Vincent")),
                    ("age", Value::Int64(40)),
                ]),
            },
        );
    }
    root.compress().unwrap();
    let first = checkpoint(&root, None, 1);
    let holds = |image: &Written| {
        image
            .bytes
            .iter()
            .any(|bytes| bytes.windows(5).any(|window| window == b"Jules"))
    };
    assert!(holds(&first.image), "the first image holds Jules's name");

    immediately(&root, &DataOp::DeleteNode { id: jules });
    root.collect(root.current_epoch());
    assert_eq!(root.parked_rows(), 1, "Jules is parked");

    let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
    assert!(!holds(&second.image), "no chunk holds the deleted name");
    let reloaded = loaded(&second.image);
    assert_eq!(committed(&reloaded), committed(&*root));
    assert!(reloaded.node(jules, ReadView::latest()).unwrap().is_none());
    assert_eq!(
        reloaded
            .node_property(jules, "name", ReadView::latest())
            .unwrap(),
        None
    );

    let third = checkpoint(&root, Some((image_id(2), &second.image)), 3);
    assert!(third.reused > 0, "the third image reuses the second");
    assert!(
        !holds(&third.image),
        "a reused chunk brings no deleted name back"
    );
    assert!(
        loaded(&third.image)
            .node(jules, ReadView::latest())
            .unwrap()
            .is_none()
    );
}

/// A label added in the second group writes that label's chunk; a node
/// created there writes the group whole; the first group is reused each
/// time.
#[test]
fn labels_and_creates_write_their_row_group_only() {
    let (root, vincent, _) = people_in_two_groups();
    let first = checkpoint(&root, None, 1);
    immediately(
        &root,
        &DataOp::AddNodeLabel {
            id: vincent,
            label: ArcStr::from("Boxer"),
        },
    );
    let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
    let written = data(&second);
    assert_eq!(
        written
            .iter()
            .map(|meta| (meta.namespace, meta.row_start))
            .collect::<Vec<_>>(),
        [(ChunkNamespace::NodeLabels, 65_536)],
        "the new label's chunk alone"
    );
    assert_eq!(committed(&loaded(&second.image)), committed(&*root));

    immediately(
        &root,
        &DataOp::CreateNode {
            id: NodeId::new(65_538),
            labels: labels(&["Person"]),
            properties: properties(&[("name", Value::from("Mia"))]),
        },
    );
    let third = checkpoint(&root, Some((image_id(2), &second.image)), 3);
    let written = data(&third);
    assert!(
        written
            .iter()
            .all(|meta| meta.row_start >= 65_536 && meta.namespace != ChunkNamespace::EdgeStructure),
        "only the second node group: {written:?}"
    );
    assert!(
        written
            .iter()
            .any(|meta| meta.namespace == ChunkNamespace::NodeStructure),
        "its rows changed, so it is written whole"
    );
    assert_eq!(committed(&loaded(&third.image)), committed(&*root));
}

/// A bulk range marks the adjacency of its own edges' ends only, not of every edge of the
/// groups it touches: of two edges in one edge group, one between the first node group's
/// people and one between the second's, each range marks its own node group.
#[test]
fn a_bulk_range_marks_only_its_own_edges_ends() {
    use grafeo_common::change::{BulkRange, ChangeSet, DataModel, GraphRef, Table};

    let (root, vincent, jules) = people_in_two_groups();
    let gus = NodeId::new(1);
    let alix = NodeId::new(0);
    let ids = root.reserve_edge_ids(2).unwrap();
    for (id, src, dst) in [(ids.start, gus, alix), (ids.start + 1, vincent, jules)] {
        immediately(
            &root,
            &DataOp::CreateEdge {
                id: EdgeId::new(id),
                src,
                dst,
                edge_type: ArcStr::from("KNOWS"),
                properties: properties(&[]),
            },
        );
    }
    let graph = ChangeSet::new()
        .slot(GraphRef {
            model: DataModel::Lpg,
            key: None,
        })
        .unwrap();
    let marked = |id: u64| {
        let mut inner = root.inner.write();
        for group in inner.nodes.values_mut() {
            group.marks = Marks::default();
        }
        inner.mark_bulk(&BulkRange {
            graph,
            table: Table::Edges,
            ids: id..id + 1,
        });
        inner
            .nodes
            .iter()
            .map(|(index, group)| (*index, group.marks.adjacency))
            .filter(|(_, adjacency)| *adjacency != super::AdjacencyMarks::default())
            .map(|(index, adjacency)| (index, adjacency.outgoing, adjacency.incoming))
            .collect::<Vec<_>>()
    };
    assert_eq!(marked(ids.start), [(0, true, true)], "Gus to Alix");
    assert_eq!(marked(ids.start + 1), [(1, true, true)], "Vincent to Jules");
}

/// An edge created between the groups writes the edge group, Gus's
/// outgoing adjacency in the first node group and Jules's incoming one in
/// the second, and none of the nodes' columns.
#[test]
fn an_edge_writes_its_group_and_both_ends_adjacency() {
    let (root, _, jules) = people_in_two_groups();
    let first = checkpoint(&root, None, 1);
    let gus = NodeId::new(1);
    let edge = root.reserve_edge_ids(1).unwrap().start;
    immediately(
        &root,
        &DataOp::CreateEdge {
            id: EdgeId::new(edge),
            src: gus,
            dst: jules,
            edge_type: ArcStr::from("KNOWS"),
            properties: properties(&[("since", Value::Int64(1994))]),
        },
    );
    let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
    let mut kinds: Vec<(ChunkNamespace, u64)> = data(&second)
        .iter()
        .map(|meta| (meta.namespace, meta.row_start))
        .collect();
    kinds.sort_by_key(|(namespace, row)| (namespace.to_byte(), *row));
    assert!(
        !kinds.iter().any(|(namespace, _)| matches!(
            namespace,
            ChunkNamespace::NodeStructure | ChunkNamespace::NodeProperties
        )),
        "no node column is written: {kinds:?}"
    );
    assert!(kinds.contains(&(ChunkNamespace::OutgoingAdjacency, 0)));
    assert!(kinds.contains(&(ChunkNamespace::IncomingAdjacency, 65_537)));
    assert!(
        kinds
            .iter()
            .any(|(namespace, _)| *namespace == ChunkNamespace::EdgeStructure)
    );
    assert_eq!(committed(&loaded(&second.image)), committed(&*root));
}

/// A checkpoint writes the state at its epoch: a commit after the snapshot
/// is not in the image, and the next checkpoint writes what it changed.
#[test]
fn a_commit_after_the_snapshot_waits_for_the_next_checkpoint() {
    let (root, vincent, _) = people_in_two_groups();
    let first = checkpoint(&root, None, 1);
    let at = root.current_epoch();
    let snapshot = CheckpointSnapshot::take(&root, at, None);
    let mut tx = Tx::begin(&*root, 30);
    tx.set_node(vincent, "age", Value::Int64(52)).unwrap();
    tx.delete_node(NodeId::new(65_537)).unwrap();
    tx.commit().unwrap();
    let mut sink = Following {
        previous: Some((image_id(1), &first.image)),
        image: Written::default(),
        written: Vec::new(),
        reused: 0,
    };
    write_lpg_snapshot(&snapshot, ChunkCaps::DEFAULT, &mut sink).unwrap();
    snapshot.written_as(&published(image_id(2))).unwrap();
    assert_eq!(data(&sink), Vec::<ChunkMeta>::new(), "nothing changed by E");
    assert_eq!(
        committed(&loaded(&sink.image)),
        image(&*root, Reader::At(at)),
        "the image holds the state at its epoch"
    );
    let third = checkpoint(&root, Some((image_id(2), &sink.image)), 3);
    assert!(!data(&third).is_empty(), "the commit is written now");
    assert_eq!(committed(&loaded(&third.image)), committed(&*root));
}

/// A reclamation between a checkpoint's snapshot and its publish (#660)
/// marks what it takes out. The snapshot keeps history from before a
/// delete, so its image holds the deleted node and its name (and its edge,
/// in both ends' groups); the horizon then passes the delete and a
/// reclamation takes them out of memory before the publish. The next
/// checkpoint, with the same history, writes those groups again: no image
/// after it holds the node's name, it loads (its lists name only edges it
/// holds), and it reads as a full image at every epoch of the history.
/// Jules has no edge, so only his own group's mark covers him; Vincent's
/// edge to Alix leaves a list in another group.
#[test]
fn a_reclamation_between_the_snapshot_and_the_publish_is_written_by_the_next_checkpoint() {
    use crate::graph::rowgroup::{ReclaimBudget, ReclaimCause};

    for (deleted, rows) in [("Jules", 1), ("Vincent", 2)] {
        let (root, vincent, jules) = people_in_two_groups();
        root.set_reclaim_limit(usize::MAX);
        let node = if deleted == "Jules" { jules } else { vincent };
        let holds = |image: &Written| {
            image.bytes.iter().any(|bytes| {
                bytes
                    .windows(deleted.len())
                    .any(|window| window == deleted.as_bytes())
            })
        };
        let start = root.current_epoch();
        let history_from = Some(start);
        let first = checkpoint_with(&root, None, 1, ChunkCaps::DEFAULT, history_from);
        let mut tx = Tx::begin(&*root, 34);
        tx.detach_delete(node).unwrap();
        tx.commit().unwrap();

        let snapshot = CheckpointSnapshot::take(&root, root.current_epoch(), history_from);
        let mut sink = Following {
            previous: Some((image_id(1), &first.image)),
            image: Written::default(),
            written: Vec::new(),
            reused: 0,
        };
        write_lpg_snapshot(&snapshot, ChunkCaps::DEFAULT, &mut sink).unwrap();
        assert!(holds(&sink.image), "{deleted}: the history holds the name");
        root.collect(root.current_epoch());
        let reclaimed = root.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
        assert_eq!(reclaimed.rows, rows, "{deleted}: {reclaimed:?}");
        snapshot.written_as(&published(image_id(2))).unwrap();

        let next = |previous: Option<(ImageId, &Written)>, iteration| {
            checkpoint_with(&root, previous, iteration, ChunkCaps::DEFAULT, history_from).image
        };
        let third = next(Some((image_id(2), &sink.image)), 3);
        assert!(
            !holds(&third),
            "{deleted}: no chunk holds the reclaimed name"
        );
        // A load checks every list against the edge table.
        let reloaded = loaded(&third);
        let full = loaded(&next(None, 4));
        let window = start.as_u64()..=root.current_epoch().as_u64();
        for epoch in window {
            let at = Reader::At(EpochId::new(epoch));
            assert_eq!(
                image(&reloaded, at),
                image(&full, at),
                "{deleted}: the image reads as a full one at epoch {epoch}"
            );
        }
    }
}

/// A transaction's writes mark at its commit: one applied before the
/// snapshot and committed after it is written by the next checkpoint.
#[test]
fn a_transaction_committed_after_the_snapshot_is_marked_for_the_next() {
    let (root, vincent, _) = people_in_two_groups();
    let first = checkpoint(&root, None, 1);
    let mut tx = Tx::begin(&*root, 31);
    tx.set_node(vincent, "age", Value::Int64(60)).unwrap();
    let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
    assert_eq!(data(&second), Vec::<ChunkMeta>::new(), "nothing committed");
    tx.commit().unwrap();
    let third = checkpoint(&root, Some((image_id(2), &second.image)), 3);
    assert_eq!(data(&third).len(), 1, "the age chunk of the second group");
    assert_eq!(committed(&loaded(&third.image)), committed(&*root));
}

/// A group whose rows changed after the snapshot names none of the image's
/// chunks for its versions once the image is written: they hold its rows
/// before the change. A group whose rows did not change names its own.
#[cfg(feature = "testing-residency")]
#[test]
fn a_group_whose_rows_changed_after_the_snapshot_names_no_versions_chunk() {
    let (root, vincent, jules) = people_in_two_groups();
    let first = checkpoint(&root, None, 1);
    let named = |table: &str, group: u64, part: &str| {
        root.part_refs()
            .iter()
            .any(|refs| refs.table == table && refs.group == group && refs.part == part)
    };
    let snapshot = CheckpointSnapshot::take(&root, root.current_epoch(), None);
    let mut tx = Tx::begin(&*root, 33);
    tx.delete_node(jules).unwrap();
    tx.create_edge(vincent, vincent, "KNOWS", &[]).unwrap();
    tx.commit().unwrap();
    let mut sink = Following {
        previous: Some((image_id(1), &first.image)),
        image: Written::default(),
        written: Vec::new(),
        reused: 0,
    };
    write_lpg_snapshot(&snapshot, ChunkCaps::DEFAULT, &mut sink).unwrap();
    // The image's chunks at places of their own, so the remap can name them.
    let chunks = |_: grafeo_common::storage::SectionType| {
        (0_u64..)
            .zip(&sink.image.metas)
            .map(|(offset, meta)| {
                let place = grafeo_common::storage::ChunkPlace {
                    offset,
                    length: 1,
                    crc: 0,
                };
                (*meta, place)
            })
            .collect()
    };
    snapshot
        .written_as(&grafeo_common::storage::PublishedImage {
            image: image_id(2),
            chunks: &chunks,
        })
        .unwrap();
    assert!(named("nodes", 0, "versions"), "unchanged rows");
    assert!(!named("nodes", 1, "versions"), "a node deleted");
    assert!(!named("edges", 0, "versions"), "an edge created");
    assert!(!named("edges", 0, "ends"), "an edge created");
}

/// A rolled-back write marks nothing, and its image is the previous one.
#[test]
fn a_rollback_writes_nothing() {
    let (root, vincent, _) = people_in_two_groups();
    let first = checkpoint(&root, None, 1);
    let mut tx = Tx::begin(&*root, 32);
    tx.set_node(vincent, "age", Value::Int64(60)).unwrap();
    tx.roll_back().unwrap();
    let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
    assert_eq!(data(&second), Vec::<ChunkMeta>::new());
    assert_eq!(committed(&loaded(&second.image)), committed(&*root));
}

/// Chunks are reused only from the image the store's chunks are in: a sink
/// following another image, or a store whose checkpoint failed, writes
/// every chunk.
#[test]
fn another_image_or_a_failed_checkpoint_writes_everything() {
    let (root, _, _) = people_in_two_groups();
    let first = checkpoint(&root, None, 1);
    let every = first.image.metas.len();
    let other = checkpoint(&root, Some((image_id(9), &first.image)), 2);
    assert_eq!((other.reused, other.written.len()), (0, every));

    let snapshot = CheckpointSnapshot::take(&root, root.current_epoch(), None);
    snapshot.failed();
    let after_failure = checkpoint(&root, Some((image_id(2), &other.image)), 3);
    assert_eq!(
        (after_failure.reused, after_failure.written.len()),
        (0, every)
    );
    assert_eq!(committed(&loaded(&after_failure.image)), committed(&*root));
}

/// A store loaded from an image and given it as its baseline writes only
/// what changed since, and a value removed and a node deleted read back.
#[test]
fn a_loaded_store_follows_the_image_it_was_read_from() {
    let (root, vincent, jules) = people_in_two_groups();
    let first = checkpoint(&root, None, 1);
    let reloaded = Arc::new(loaded(&first.image));
    reloaded.set_checkpoint_baseline(image_id(1));
    immediately(
        &reloaded,
        &DataOp::RemoveNodeProperty {
            id: vincent,
            key: PropertyKey::new("age"),
        },
    );
    let second = checkpoint(&reloaded, Some((image_id(1), &first.image)), 2);
    assert_eq!(data(&second).len(), 1);
    assert_eq!(committed(&loaded(&second.image)), committed(&*reloaded));

    immediately(&reloaded, &DataOp::DeleteNode { id: jules });
    let third = checkpoint(&reloaded, Some((image_id(2), &second.image)), 3);
    assert!(
        data(&third).iter().all(|meta| meta.row_start >= 65_536),
        "the second group alone"
    );
    assert_eq!(committed(&loaded(&third.image)), committed(&*reloaded));
}

/// A seeded workload, checkpointed after every transaction into an image
/// that follows the one before, reads back as the committed state at
/// every cap, and the checkpoints reuse chunks and write columns alone.
#[test]
fn seeded_writes_between_incremental_checkpoints_read_back_at_every_cap() {
    let (mut reused, mut partial) = (0, 0);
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
        for seed in 1..=10_u64 {
            let root = Arc::new(RowGroupStore::new());
            people(&*root).unwrap();
            let mut rng = Rng::new(seed);
            let mut current = checkpoint_with(&root, None, 1, caps, None).image;
            for transaction in 0..14_u64 {
                let mut tx = Tx::begin(&*root, 100 + transaction);
                for _ in 0..=rng.below(5) {
                    random_write(&mut tx, &mut rng).unwrap();
                }
                if rng.below(4) == 0 {
                    tx.roll_back().unwrap();
                } else {
                    tx.commit().unwrap();
                }
                let iteration = transaction + 1;
                let next = checkpoint_with(
                    &root,
                    Some((image_id(iteration), &current)),
                    iteration + 1,
                    caps,
                    None,
                );
                let what = format!("seed {seed}, caps {caps:?}, transaction {transaction}");
                assert_eq!(committed(&loaded(&next.image)), committed(&*root), "{what}");
                let opened = opened(RowGroupStore::new(), &next.image, caps, None);
                assert_eq!(committed(&opened), committed(&*root), "{what}, opened");
                reused += usize::from(next.reused > 0);
                partial += usize::from(
                    next.reused > 0
                        && next.written.iter().any(|meta| {
                            meta.namespace == ChunkNamespace::NodeProperties
                                && !next.written.iter().any(|other| {
                                    other.namespace == ChunkNamespace::NodeStructure
                                        && other.row_start == meta.row_start
                                })
                        }),
                );
                current = next.image;
            }
        }
    }
    assert!(reused >= 200, "{reused} checkpoints reused chunks");
    assert!(partial >= 20, "{partial} checkpoints wrote a column alone");
}

/// With history kept, incremental checkpoints of a seeded workload read
/// back alike at every epoch of their window, also where a row group was
/// reused from an image written with an earlier window.
#[test]
fn seeded_history_checkpoints_read_alike_at_every_epoch_of_the_window() {
    for seed in 1..=8_u64 {
        let root = Arc::new(RowGroupStore::new());
        root.set_keeps_history(true);
        people(&*root).unwrap();
        let from = root.current_epoch();
        let mut rng = Rng::new(seed);
        let caps = if seed % 2 == 0 {
            ChunkCaps {
                max_rows: 4,
                max_bytes: 256,
            }
        } else {
            ChunkCaps::DEFAULT
        };
        let mut current = checkpoint_with(&root, None, 1, caps, Some(from)).image;
        for transaction in 0..16_u64 {
            let mut tx = Tx::begin(&*root, 100 + transaction);
            for _ in 0..=rng.below(3) {
                random_write(&mut tx, &mut rng).unwrap();
            }
            tx.commit().unwrap();
            if rng.below(3) == 0 {
                let seen = committed(&*root);
                if let Some(id) = rng.pick(&seen.nodes.keys().copied().collect::<Vec<_>>()) {
                    root.apply(
                        &DataOp::SetNodeProperty {
                            id: NodeId::new(*id),
                            key: PropertyKey::new("city"),
                            value: Value::from(["Amsterdam", "Berlin", "Paris"][rng.below(3)]),
                        },
                        Writer::Immediate {
                            epoch: next_epoch(&*root),
                            before_images: false,
                        },
                    )
                    .unwrap();
                }
            }
            let iteration = transaction + 1;
            current = checkpoint_with(
                &root,
                Some((image_id(iteration), &current)),
                iteration + 1,
                caps,
                Some(from),
            )
            .image;
        }
        let loaded = loaded(&current);
        for at in from.as_u64()..=root.current_epoch().as_u64() {
            let reader = Reader::At(EpochId::new(at));
            let want = image(&*root, reader);
            assert_eq!(image(&loaded, reader), want, "seed {seed}, epoch {at}");
            // The first read of an open of its own.
            let opened = opened(RowGroupStore::new(), &current, caps, Some(from));
            assert_eq!(
                image(&opened, reader),
                want,
                "seed {seed}, epoch {at}, opened"
            );
        }
    }
}

/// An edge deleted inside the history, between nodes of two row groups: once
/// the history starts after the delete, a checkpoint writes every group that
/// holds the edge, whichever of them a write changed, and the next one writes
/// none of them again. Alike in a store opened after the delete, whose groups
/// are in the file until a write or the checkpoint reads them.
#[test]
fn a_delete_that_left_the_history_leaves_every_group_that_holds_it() {
    for (collected, reopened) in [(false, false), (true, false), (false, true), (true, true)] {
        for write in ["nothing", "its start", "its end", "an edge"] {
            let (mut root, vincent, _) = people_in_two_groups();
            root.set_keeps_history(true);
            let before = root.current_epoch();
            let edges = committed(&*root).edges;
            let (deleted, _) = edges.last_key_value().expect("Vincent knows Alix");
            let (other, _) = edges.first_key_value().expect("an edge between people");
            let first = checkpoint_with(&root, None, 1, ChunkCaps::DEFAULT, Some(before));
            let id = EdgeId::new(*deleted);
            let mut tx = Tx::begin(&*root, 88);
            tx.delete_edge(id).unwrap();
            tx.commit().unwrap();
            let second = checkpoint_with(
                &root,
                Some((image_id(1), &first.image)),
                2,
                ChunkCaps::DEFAULT,
                Some(before),
            );
            if reopened {
                let (image, caps) = (&second.image, ChunkCaps::DEFAULT);
                root = Arc::new(opened(RowGroupStore::new(), image, caps, Some(before)));
                root.set_keeps_history(true);
                root.set_checkpoint_baseline(image_id(2));
            }
            let mut tx = Tx::begin(&*root, 89);
            match write {
                "its start" => tx.set_node(vincent, "age", Value::Int64(44)).unwrap(),
                "its end" => tx
                    .set_node(NodeId::new(0), "age", Value::Int64(19))
                    .unwrap(),
                "an edge" => tx
                    .set_edge(EdgeId::new(*other), "since", Value::Int64(1994))
                    .unwrap(),
                _ => {}
            }
            tx.commit().unwrap();
            let from = root.current_epoch();
            if collected {
                root.load_for_collect(from).unwrap();
                root.collect(from);
            }
            root.load_left_history(from).unwrap();
            let third = checkpoint_with(
                &root,
                Some((image_id(2), &second.image)),
                3,
                ChunkCaps::DEFAULT,
                Some(from),
            );
            let what = format!("{write} written, collected {collected}, reopened {reopened}");
            assert_eq!(
                committed(&loaded(&third.image)),
                committed(&*root),
                "{what}"
            );
            let fourth = checkpoint_with(
                &root,
                Some((image_id(3), &third.image)),
                4,
                ChunkCaps::DEFAULT,
                Some(from),
            );
            assert_eq!(data(&fourth), Vec::<ChunkMeta>::new(), "{what}: once");
        }
    }
}

/// History turned on while a reader older than the last image is open starts at
/// that reader. The image holds neither the edge deleted since nor the value
/// replaced, so the next one writes every chunk, whatever a write changed, and
/// reads alike from the reader on. The one after it writes what changed only.
#[test]
fn a_history_that_starts_before_the_image_writes_every_chunk() {
    for write in ["nothing", "its start", "its end", "an edge"] {
        let (root, vincent, jules) = people_in_two_groups();
        root.set_keeps_history(true);
        let reader = root.current_epoch();
        let edges = committed(&*root).edges;
        let (deleted, _) = edges.last_key_value().expect("Vincent knows Alix");
        let (other, _) = edges.first_key_value().expect("an edge between people");
        let mut tx = Tx::begin(&*root, 88);
        tx.delete_edge(EdgeId::new(*deleted)).unwrap();
        tx.set_node(jules, "age", Value::Int64(41)).unwrap();
        tx.commit().unwrap();
        let without = checkpoint(&root, None, 1);
        let mut tx = Tx::begin(&*root, 89);
        match write {
            "its start" => tx.set_node(vincent, "age", Value::Int64(44)).unwrap(),
            "its end" => tx
                .set_node(NodeId::new(0), "age", Value::Int64(19))
                .unwrap(),
            "an edge" => tx
                .set_edge(EdgeId::new(*other), "since", Value::Int64(1994))
                .unwrap(),
            _ => {}
        }
        tx.commit().unwrap();

        let with = checkpoint_with(
            &root,
            Some((image_id(1), &without.image)),
            2,
            ChunkCaps::DEFAULT,
            Some(reader),
        );
        let loaded = loaded(&with.image);
        for at in reader.as_u64()..=root.current_epoch().as_u64() {
            let at = Reader::At(EpochId::new(at));
            assert_eq!(image(&loaded, at), image(&*root, at), "{write}, {at:?}");
        }
        let after = checkpoint_with(
            &root,
            Some((image_id(2), &with.image)),
            3,
            ChunkCaps::DEFAULT,
            Some(reader),
        );
        assert_eq!(data(&after), Vec::<ChunkMeta>::new(), "{write}: once");
        let mut tx = Tx::begin(&*root, 90);
        tx.set_node(vincent, "age", Value::Int64(88)).unwrap();
        tx.commit().unwrap();
        let changed = checkpoint_with(
            &root,
            Some((image_id(3), &after.image)),
            4,
            ChunkCaps::DEFAULT,
            Some(reader),
        );
        assert!(
            0 < changed.reused && changed.reused < after.reused,
            "{write}: {} chunks reused of {}",
            changed.reused,
            after.reused
        );
    }
}

/// A node deleted within the history, in a file opened since, whose group no read loaded: what a
/// collect needs is loaded for it, so the node goes at the collect once the history passed the
/// delete.
#[test]
fn a_node_deleted_before_the_open_goes_at_the_collect() {
    let (root, _, jules) = people_in_two_groups();
    root.set_keeps_history(true);
    let before = root.current_epoch();
    assert!(root.delete_node(jules));
    let deleted = root.current_epoch();
    assert!(deleted > before, "the delete is in the history");
    let caps = ChunkCaps::DEFAULT;
    let first = checkpoint_with(&root, None, 1, caps, Some(before));

    let store = opened(RowGroupStore::new(), &first.image, caps, Some(before));
    store.set_keeps_history(true);
    store.load_for_collect(deleted).unwrap();
    assert_eq!(store.collect(deleted), 1, "Jules goes");
    assert!(
        !store.inner.read().nodes[&1]
            .versions()
            .unwrap()
            .is_stamped(1),
        "no stamp of the delete is left"
    );
    assert_eq!(store.listed_vectors(), []);
    assert_eq!(committed(&store), committed(&*root));
}

/// No sample the planner takes loads a part, whichever parts are in memory, and once every part
/// is, they say what those of a store that never left memory do.
#[cfg(feature = "testing-residency")]
#[test]
fn a_planners_sample_loads_no_part() {
    use crate::graph::Direction;
    use crate::graph::rowgroup::part_load::Room;
    use crate::graph::traits::GraphStore;

    let (root, _, _) = people_in_two_groups();
    let caps = ChunkCaps::DEFAULT;
    let first = checkpoint_with(&root, None, 1, caps, None);
    let samples = |store: &RowGroupStore| {
        let mut found = Vec::new();
        for direction in [Direction::Outgoing, Direction::Incoming, Direction::Both] {
            found.push(store.sampled_degree("Person", "KNOWS", direction));
            found.push(store.sampled_max_degree("Person", "KNOWS", direction));
            let mut reads = u64::MAX;
            found.push(store.far_walk_back_within("Person", &["KNOWS"], direction, &mut reads));
            for start in [None, Some("Person")] {
                for types in [&["KNOWS"][..], &[]] {
                    found.push(
                        store.sampled_reached_degree(start, types, direction, types, direction),
                    );
                }
            }
        }
        found
    };
    for newest_first in [false, true] {
        let store = opened(RowGroupStore::new(), &first.image, caps, None);
        loop {
            let on_file = store.inner.read().every_missing();
            let found = samples(&store);
            let after = store.inner.read().every_missing();
            assert_eq!(format!("{after:?}"), format!("{on_file:?}"));
            let next = if newest_first {
                on_file.last()
            } else {
                on_file.first()
            };
            let Some(next) = next else {
                assert_eq!(found, samples(&root));
                assert!(found.iter().any(Option::is_some), "{found:?}");
                break;
            };
            store.load(*next, Room::Forced).unwrap();
        }
    }
}

/// A batch read of a key whose column only the file holds loads its chunk and
/// reads what a store that never left memory reads, for nodes and edges.
#[test]
fn a_batch_read_of_a_column_on_file_reads_its_values() {
    use crate::graph::traits::GraphStore;
    use grafeo_common::types::ReadView;

    let root = Arc::new(RowGroupStore::new());
    let people = people(&*root).unwrap();
    let first = checkpoint_with(&root, None, 1, ChunkCaps::DEFAULT, None);
    let nodes = [people.alix, people.gus, people.mia];
    let edges = [people.alix_gus, people.gus_mia];
    let (name, since) = (PropertyKey::from("name"), PropertyKey::from("since"));
    let view = ReadView::latest();
    let expected = (
        root.node_property_batch(&nodes, &name, view).unwrap(),
        root.edge_property_batch(&edges, &since, view).unwrap(),
    );
    assert!(
        expected.0.iter().chain(&expected.1).all(Option::is_some),
        "{expected:?}"
    );
    let store = opened(RowGroupStore::new(), &first.image, ChunkCaps::DEFAULT, None);
    let read = (
        store.node_property_batch(&nodes, &name, view).unwrap(),
        store.edge_property_batch(&edges, &since, view).unwrap(),
    );
    assert_eq!(read, expected);
}

/// A batch read of text after a reopen reads what a store that never left memory reads, for ids
/// in any order: ascending, descending, repeated, the same rows of both row groups one after the
/// other, an id with no node, back and forth across the chunks of one group; a batch of fewer
/// rows than a chunk's dictionary has entries and batches of more. The first batch loads the
/// chunks it reads, the others read them in memory.
#[test]
fn a_batch_read_after_a_reopen_reads_ids_in_any_order() {
    use crate::graph::traits::GraphStore;
    use grafeo_common::types::ReadView;

    let root = Arc::new(RowGroupStore::new());
    let cities = ["Amsterdam", "", "Kraków", "Zürich"];
    let mut ids = Vec::new();
    for group in [0_u64, 65_536] {
        for (row, city) in (0..300_u64).zip(cities.iter().cycle()) {
            let id = NodeId::new(group + row);
            let name = format!("Mia {group} {row}");
            immediately(
                &root,
                &DataOp::CreateNode {
                    id,
                    labels: labels(&["Person"]),
                    properties: properties(&[
                        ("city", Value::from(*city)),
                        ("name", Value::from(name.as_str())),
                    ]),
                },
            );
            ids.push(id);
        }
    }
    let caps = ChunkCaps {
        max_rows: 64,
        max_bytes: 1 << 20,
    };
    let first = checkpoint_with(&root, None, 1, caps, None);
    let store = opened(RowGroupStore::new(), &first.image, caps, None);
    let view = ReadView::latest();
    let no_node = NodeId::new(400);
    let orders = [
        ids.clone(),
        ids.iter().rev().copied().collect(),
        vec![ids[5], ids[5], ids[305], ids[5], ids[305], ids[305]],
        vec![
            ids[3], no_node, ids[2], ids[1], ids[0], ids[63], ids[64], ids[65], ids[0],
        ],
        vec![ids[299]],
    ];
    for key in ["name", "city"] {
        let key = PropertyKey::from(key);
        for order in &orders {
            let expected = root.node_property_batch(order, &key, view).unwrap();
            assert_eq!(
                expected.iter().filter(|value| value.is_none()).count(),
                order.iter().filter(|id| **id == no_node).count(),
                "{key:?}"
            );
            assert_eq!(
                store.node_property_batch(order, &key, view).unwrap(),
                expected,
                "{key:?}, {} ids from {:?}",
                order.len(),
                order.first()
            );
        }
    }
}

/// A collect marks the edges it takes out, not one that waits in a vector with
/// a later delete: the checkpoint marks that one, in every group that holds it.
#[test]
fn a_collect_marks_no_edge_that_waits() {
    let (root, vincent, jules) = people_in_two_groups();
    root.set_keeps_history(true);
    let first = root.reserve_edge_ids(2).unwrap().start;
    for id in [first, first + 1] {
        immediately(
            &root,
            &DataOp::CreateEdge {
                id: EdgeId::new(id),
                src: vincent,
                dst: jules,
                edge_type: ArcStr::from("KNOWS"),
                properties: properties(&[]),
            },
        );
    }
    let before = root.current_epoch();
    let mut deletes = [first, first + 1].map(|id| {
        let mut tx = Tx::begin(&*root, 88 + id);
        tx.delete_edge(EdgeId::new(id)).unwrap();
        tx.commit().unwrap();
        root.current_epoch()
    });
    deletes.sort_unstable();
    let held = checkpoint_with(&root, None, 1, ChunkCaps::DEFAULT, Some(before));
    let marked = || {
        let inner = root.inner.read();
        let edges = inner
            .edges
            .values()
            .any(|group| !group.marks.lpg_unchanged());
        edges
            || inner
                .nodes
                .values()
                .any(|group| !group.marks.lpg_unchanged())
    };

    root.collect(deletes[0]);
    assert!(!marked(), "both deletes wait in one vector");
    let next = checkpoint_with(
        &root,
        Some((image_id(1), &held.image)),
        2,
        ChunkCaps::DEFAULT,
        Some(deletes[0]),
    );
    assert_eq!(committed(&loaded(&next.image)), committed(&*root));

    root.collect(deletes[1]);
    assert!(marked(), "the second delete left the history and the store");
    let last = checkpoint_with(
        &root,
        Some((image_id(2), &next.image)),
        3,
        ChunkCaps::DEFAULT,
        Some(deletes[1]),
    );
    assert_eq!(committed(&loaded(&last.image)), committed(&*root));
}

/// The same seeded writes in two stores, one collected by its list and one by
/// every vector, at or before the history's start (an older reader holds the
/// collect back): each checkpoint takes the same marks from both, whether the
/// collect marked an edge or left it to the snapshot.
#[test]
fn a_collect_by_list_and_one_of_every_vector_leave_the_same_marks() {
    let taken = |seed: u64, every_vector: bool| {
        let root = Arc::new(RowGroupStore::with_backward_edges(!seed.is_multiple_of(3)));
        root.set_keeps_history(true);
        people(&*root).unwrap();
        let mut from = root.current_epoch().as_u64();
        root.take_checkpoint_marks(root.current_epoch(), Some(EpochId::new(from)));
        let mut rng = Rng::new(seed);
        let mut collected = 0;
        let mut marks = Vec::new();
        for transaction in 0..24_u64 {
            if transaction % 6 == 3 {
                root.reserve_node_ids(65_536).unwrap();
                root.reserve_edge_ids(65_536).unwrap();
            }
            let mut tx = Tx::begin(&*root, 100 + transaction);
            for _ in 0..=rng.below(3) {
                random_write(&mut tx, &mut rng).unwrap();
            }
            tx.commit().unwrap();
            let mut up_to = |start: u64, end: u64| {
                start + u64::try_from(rng.below(usize::try_from(end - start).unwrap() + 1)).unwrap()
            };
            let start = up_to(from, root.current_epoch().as_u64());
            let horizon = EpochId::new(up_to(from, start));
            from = start;
            collected += if every_vector {
                root.collect_all(horizon)
            } else {
                root.collect(horizon)
            };
            let at = root.take_checkpoint_marks(root.current_epoch(), Some(EpochId::new(from)));
            // What the collects settled is the index sections' matter.
            let lpg = |groups: &BTreeMap<u64, Marks>| {
                let written = groups.iter().filter(|(_, marks)| !marks.lpg_unchanged());
                written
                    .map(|(group, marks)| {
                        let settled = false;
                        (
                            *group,
                            format!(
                                "{:?}",
                                Marks {
                                    settled,
                                    ..marks.clone()
                                }
                            ),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            marks.push((lpg(&at.nodes), lpg(&at.edges)));
        }
        (collected, marks)
    };
    let mut rows = 0;
    for seed in 1..=60 {
        let (by_list, listed) = taken(seed, false);
        let (_, every) = taken(seed, true);
        rows += by_list;
        for (transaction, (listed, every)) in listed.iter().zip(&every).enumerate() {
            assert_eq!(listed, every, "seed {seed}, transaction {transaction}");
        }
    }
    assert!(rows >= 100, "{rows} rows taken out");
}

/// Seeded writes over several row groups, with a history whose start stays,
/// moves, or goes with the history itself, collected at that start or not (a
/// reader before it), in a store that goes on or one read back: each
/// checkpoint's image reads back, at every epoch its history answers.
#[test]
fn seeded_checkpoints_read_back_whatever_leaves_the_history() {
    let mut reused = 0;
    for seed in 1..=60_u64 {
        let backward = seed % 3 != 0;
        let empty = || RowGroupStore::with_backward_edges(backward);
        let mut root = Arc::new(empty());
        root.set_keeps_history(true);
        people(&*root).unwrap();
        let mut from = root.current_epoch().as_u64();
        let mut rng = Rng::new(seed);
        let caps = ChunkCaps::DEFAULT;
        let mut current = checkpoint_with(&root, None, 1, caps, Some(EpochId::new(from))).image;
        for transaction in 0..24_u64 {
            if transaction % 6 == 3 {
                // The next nodes, or the next edges, in a row group of their own.
                if rng.below(2) == 0 {
                    root.reserve_node_ids(65_536).unwrap();
                } else {
                    root.reserve_edge_ids(65_536).unwrap();
                }
            }
            let mut tx = Tx::begin(&*root, 100 + transaction);
            for _ in 0..=rng.below(3) {
                random_write(&mut tx, &mut rng).unwrap();
            }
            tx.commit().unwrap();
            let at = root.current_epoch().as_u64();
            let history = rng.below(5) > 0;
            from = match rng.below(3) {
                _ if !history => at,
                0 => from,
                1 => at,
                _ => {
                    from + u64::try_from(rng.below(usize::try_from(at - from).unwrap() + 1))
                        .unwrap()
                }
            };
            match rng.below(4) {
                0 => {}
                1 => _ = root.collect_all(EpochId::new(from)),
                _ => _ = root.collect(EpochId::new(from)),
            }
            let iteration = transaction + 1;
            let next = checkpoint_with(
                &root,
                Some((image_id(iteration), &current)),
                iteration + 1,
                caps,
                history.then(|| EpochId::new(from)),
            );
            reused += usize::from(next.reused > 0);
            current = next.image;
            let what = format!("seed {seed}, transaction {transaction}, from {from} of {at}");
            let mut reread = empty();
            reread
                .read_section(&current)
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            let open = || opened(empty(), &current, caps, history.then(|| EpochId::new(from)));
            let lazy = open();
            for epoch in from..=at {
                let reader = Reader::At(EpochId::new(epoch));
                let want = image(&*root, reader);
                assert_eq!(image(&reread, reader), want, "{what}, read at {epoch}");
                assert_eq!(
                    image(&lazy, reader),
                    want,
                    "{what}, opened, read at {epoch}"
                );
            }
            assert_eq!(lazy.account_mismatches(), [], "{what}, opened, the account");
            #[cfg(feature = "testing-residency")]
            {
                lazy.drop_every_part();
                assert_eq!(lazy.account_mismatches(), [], "{what}, dropped");
                let reader = Reader::At(EpochId::new(from));
                assert_eq!(image(&lazy, reader), image(&*root, reader), "{what}, again");
                assert_eq!(lazy.account_mismatches(), [], "{what}, loaded again");
            }
            if rng.below(4) == 0 {
                // Read back whole, or opened with everything in the file.
                if rng.below(2) == 0 {
                    reread = open();
                }
                reread.set_keeps_history(true);
                reread.set_checkpoint_baseline(image_id(iteration + 1));
                root = Arc::new(reread);
            }
        }
    }
    assert!(reused >= 900, "{reused} checkpoints reused chunks");
}

/// A full copy from a file whose parts all leave memory between any two
/// batches, with and without history: it reads them again, and writes what it
/// writes of a store that keeps them.
#[cfg(feature = "testing-residency")]
#[test]
fn a_copy_reads_again_what_leaves_memory_between_two_batches() {
    let caps = ChunkCaps {
        max_rows: 16,
        max_bytes: 400,
    };
    for seed in 1..=12_u64 {
        let root = Arc::new(RowGroupStore::new());
        root.set_keeps_history(true);
        people(&*root).unwrap();
        let start = root.current_epoch();
        let mut rng = Rng::new(seed);
        for transaction in 0..10 {
            let mut tx = Tx::begin(&*root, 100 + transaction);
            for _ in 0..8 {
                random_write(&mut tx, &mut rng).unwrap();
            }
            tx.commit().unwrap();
        }
        for from in [None, Some(start)] {
            let first = checkpoint_with(&root, None, 1, caps, from).image;
            let copy = |batch, leaves: bool| {
                let store = Arc::new(opened(RowGroupStore::new(), &first, caps, from));
                store.set_keeps_history(from.is_some());
                let evicted = Arc::clone(&store);
                let step = move || {
                    if leaves {
                        evicted.drop_every_part();
                    }
                };
                let (image, _) = batches::with(batch, || {
                    batches::between(step, || checkpoint_with(&store, None, 2, caps, from).image)
                });
                let counts = store.residency_counts();
                (image.metas, image.bytes, counts.parts_evicted)
            };
            let kept = copy(batches::AT_ONCE, false);
            let read_again = copy((1, usize::MAX), true);
            let what = format!("seed {seed}, history from {from:?}");
            // A store whose rows are all deleted has no part to evict.
            let chunks = kept.0.iter().filter(|meta| is_data(meta)).count() as u64;
            assert!(
                read_again.2 >= chunks,
                "{what}: {} parts left",
                read_again.2
            );
            assert!(
                (&read_again.0, &read_again.1) == (&kept.0, &kept.1),
                "{what}: other chunks"
            );
        }
    }
}

/// With caps whose row count does not divide the store's row groups, a file
/// row group can lie across two of them (also when the first holds no row):
/// it is written once, whole, and reads back, before and after a change.
#[test]
fn a_file_row_group_across_two_store_row_groups_is_written_once() {
    let caps = ChunkCaps {
        max_rows: 7,
        max_bytes: 4_096,
    };
    for ids in [65_530..65_545_u64, 65_536..65_540] {
        let root = Arc::new(RowGroupStore::new());
        for id in ids.clone() {
            immediately(
                &root,
                &DataOp::CreateNode {
                    id: NodeId::new(id),
                    labels: labels(&["Person"]),
                    properties: properties(&[("age", Value::Int64(i64::try_from(id).unwrap()))]),
                },
            );
        }
        let first = checkpoint_with(&root, None, 1, caps, None);
        assert_eq!(
            committed(&loaded(&first.image)),
            committed(&*root),
            "{ids:?}"
        );
        immediately(
            &root,
            &DataOp::SetNodeProperty {
                id: NodeId::new(ids.start + 1),
                key: PropertyKey::new("age"),
                value: Value::Int64(19),
            },
        );
        let second = checkpoint_with(&root, Some((image_id(1), &first.image)), 2, caps, None);
        assert_eq!(
            committed(&loaded(&second.image)),
            committed(&*root),
            "{ids:?}"
        );
        // The second set lies in one file row group, across the two store
        // row groups: nothing of it is reused.
        assert_eq!(
            second.reused > 0,
            ids.start == 65_530,
            "{ids:?}: the unchanged groups are reused"
        );
    }
}

/// A collect that settles a node group marks it settled for the index
/// sections, and the LPG section still reuses the group: its state at the
/// next epoch is the one written. A collect that settles nothing marks
/// nothing. With history kept, a group the LPG does not reuse is written
/// anew, so that case shows the reuse.
#[test]
fn a_collect_marks_the_groups_it_settles_and_the_lpg_reuses_them() {
    for (walk_all, with_history) in [(false, false), (true, false), (false, true), (true, true)] {
        let (root, vincent, _) = people_in_two_groups();
        // History from before the change, so the window holds its old value.
        let history_from = with_history.then(|| root.current_epoch());
        let mut tx = Tx::begin(&*root, 33);
        tx.set_node(vincent, "age", Value::Int64(61)).unwrap();
        tx.commit().unwrap();
        let first = checkpoint_with(&root, None, 1, ChunkCaps::DEFAULT, history_from);
        let collect = |root: &RowGroupStore| {
            if walk_all {
                root.collect_all(root.current_epoch())
            } else {
                root.collect(root.current_epoch())
            }
        };
        collect(&root);
        let marks = root.take_checkpoint_marks(root.current_epoch(), history_from);
        let second = marks.nodes.get(&1).expect("the second group is marked");
        assert!(second.settled, "walk_all {walk_all}: settled");
        assert!(
            second.lpg_unchanged(),
            "walk_all {walk_all}: nothing else changed"
        );
        root.inner.write().nodes.get_mut(&1).unwrap().marks = second.clone();
        let next = checkpoint_with(
            &root,
            Some((image_id(1), &first.image)),
            2,
            ChunkCaps::DEFAULT,
            history_from,
        );
        assert_eq!(
            data(&next),
            Vec::<ChunkMeta>::new(),
            "walk_all {walk_all}, history {with_history}: the LPG reuses it"
        );
        assert_eq!(committed(&loaded(&next.image)), committed(&*root));

        collect(&root);
        assert!(
            root.take_checkpoint_marks(root.current_epoch(), history_from)
                .nodes
                .is_empty(),
            "walk_all {walk_all}: a collect that settles nothing marks nothing"
        );
    }
}

/// A publish that would leave a part on file with no chunk to read refuses (#713): the image
/// lacks that part's chunks, so `written_as` names the part, and the part keeps the chunks it
/// is read from.
#[test]
fn a_publish_without_an_on_file_parts_chunks_keeps_its_refs() {
    use grafeo_common::storage::section::ChunkPlace;

    use crate::graph::rowgroup::residency::{ChunkRef, ChunkRefs};

    let (root, _, _) = people_in_two_groups();
    let snapshot = CheckpointSnapshot::take(&root, root.current_epoch(), None);
    let refs: ChunkRefs = smallvec::smallvec![ChunkRef {
        meta: ChunkMeta::meta(),
        place: ChunkPlace {
            offset: 4096,
            length: 8,
            crc: 1,
        },
    }];
    {
        let mut inner = root.inner.write();
        let versions = &mut inner.nodes.get_mut(&0).unwrap().versions;
        versions.set_refs(refs.clone());
        assert!(versions.evict().is_some(), "the versions go to the file");
    }
    // `published` holds no chunk at all: the image lacks every part's.
    let error = snapshot
        .written_as(&published(image_id(2)))
        .expect_err("the publish refuses");
    assert!(
        error.contains("the versions of node row group 0"),
        "names the part: {error}"
    );
    assert_eq!(
        root.inner.read().nodes[&0].versions.refs(),
        &refs,
        "the part keeps its chunks"
    );
}

/// A point read of a node or edge property answers what the whole-row read of a store that never
/// left memory answers, at every residency from every part on file to every part in memory (one
/// part loaded at a time, oldest and newest first), for the newest view and one from before a
/// delete the history holds. The keys cover a value, no value at the row, a key named but without
/// a column in the row's group, a key never named, and a row whose group is absent.
#[cfg(feature = "testing-residency")]
#[test]
fn a_point_read_answers_what_the_whole_row_says_at_every_residency() {
    use crate::graph::rowgroup::part_load::Room;
    use crate::graph::traits::GraphStore;
    use grafeo_common::types::ReadView;

    let root = Arc::new(RowGroupStore::new());
    let people = people(&*root).unwrap();
    let (vincent, jules) = (NodeId::new(65_536), NodeId::new(65_537));
    for (id, name) in [(vincent, "Vincent"), (jules, "Jules")] {
        immediately(
            &root,
            &DataOp::CreateNode {
                id,
                labels: labels(&["Person"]),
                properties: properties(&[("name", Value::from(name)), ("age", Value::Int64(40))]),
            },
        );
    }
    let vincent_alix = EdgeId::new(root.reserve_edge_ids(1).unwrap().start);
    immediately(
        &root,
        &DataOp::CreateEdge {
            id: vincent_alix,
            src: vincent,
            dst: people.alix,
            edge_type: ArcStr::from("KNOWS"),
            properties: properties(&[("since", Value::Int64(1994))]),
        },
    );
    root.set_keeps_history(true);
    let before = root.current_epoch();
    assert!(root.delete_node(jules));
    assert!(root.delete_edge(people.gus_mia));
    let caps = ChunkCaps::DEFAULT;
    let first = checkpoint_with(&root, None, 1, caps, Some(before));

    let absent = 3 * ROWS_PER_GROUP;
    let nodes = [
        people.alix,
        people.gus,
        people.mia,
        vincent,
        jules,
        NodeId::new(absent),
    ];
    let edges = [
        people.alix_gus,
        people.gus_mia,
        vincent_alix,
        EdgeId::new(absent),
    ];
    let keys = ["name", "age", "city", "since", "never named"];
    let views = [ReadView::latest(), ReadView::committed(before)];
    let expected = |id: NodeId, key: &str, view| {
        root.node(id, view)
            .unwrap()
            .and_then(|node| node.properties.get(&PropertyKey::from(key)).cloned())
    };
    let expected_edge = |id: EdgeId, key: &str, view| {
        root.edge(id, view)
            .unwrap()
            .and_then(|edge| edge.properties.get(&PropertyKey::from(key)).cloned())
    };
    let assert_reads = |store: &RowGroupStore, what: &str| {
        let mut values = 0;
        for view in views {
            for key in keys {
                for id in nodes {
                    let read = store.node_property(id, key, view).unwrap();
                    assert_eq!(
                        read,
                        expected(id, key, view),
                        "{what}: {id:?}.{key} at {view:?}"
                    );
                    values += usize::from(read.is_some());
                }
                for id in edges {
                    let read = store.edge_property(id, key, view).unwrap();
                    assert_eq!(
                        read,
                        expected_edge(id, key, view),
                        "{what}: {id:?}.{key} at {view:?}"
                    );
                    values += usize::from(read.is_some());
                }
            }
        }
        values
    };

    let in_memory = assert_reads(&root, "never on file");
    assert!(in_memory > 0, "the cases read values");
    assert_eq!(
        expected(jules, "name", views[0]),
        None,
        "the delete is seen"
    );
    assert_eq!(
        expected(jules, "name", views[1]),
        Some(Value::from("Jules")),
        "the snapshot still sees Jules"
    );
    // An open transaction's writes: its own view reads them, the newest committed view does not.
    let mut open = Tx::begin(&*root, 70);
    let harm = open
        .create_node(&["Person"], &[("name", Value::from("Harm"))])
        .unwrap();
    open.set_node(people.alix, "age", Value::Int64(20)).unwrap();
    let own = ReadView::transaction(open.id, open.snapshot);
    for (id, key, mine) in [
        (harm, "name", Value::from("Harm")),
        (people.alix, "age", Value::Int64(20)),
    ] {
        assert_eq!(root.node_property(id, key, own).unwrap(), Some(mine));
        for view in [ReadView::latest(), own] {
            assert_eq!(
                root.node_property(id, key, view).unwrap(),
                expected(id, key, view),
                "{id:?}.{key} at {view:?}, a transaction open"
            );
        }
    }
    assert_eq!(root.node_property(harm, "name", views[0]).unwrap(), None);
    open.roll_back().unwrap();
    let parts = opened(RowGroupStore::new(), &first.image, caps, Some(before))
        .inner
        .read()
        .every_missing();
    assert!(parts.len() > 2, "{parts:?}");
    for newest_first in [false, true] {
        for loaded in 0..=parts.len() {
            let store = opened(RowGroupStore::new(), &first.image, caps, Some(before));
            let on_file = store.inner.read().every_missing();
            let order: Vec<_> = if newest_first {
                on_file.iter().rev().take(loaded).collect()
            } else {
                on_file.iter().take(loaded).collect()
            };
            for missing in order {
                store.load(*missing, Room::Forced).unwrap();
            }
            let what = format!(
                "{loaded} of {} parts loaded, newest first {newest_first}",
                parts.len()
            );
            assert_eq!(assert_reads(&store, &what), in_memory, "{what}");
        }
    }
}

/// A point read whose part leaves memory again between its load and the read's next try loads it
/// again and answers, for nodes and edges; one whose parts never stay fails once the same part
/// missed after every one of the reload bound's loads.
#[cfg(feature = "testing-residency")]
#[test]
fn a_point_read_loads_again_what_leaves_memory_before_it_runs_again() {
    use crate::graph::rowgroup::AFTER_READ_LOAD;
    use crate::graph::traits::GraphStore;
    use grafeo_common::types::ReadView;

    let root = Arc::new(RowGroupStore::new());
    let people = people(&*root).unwrap();
    let first = checkpoint_with(&root, None, 1, ChunkCaps::DEFAULT, None);
    let view = ReadView::latest();
    for evictions in [0_u32, 3, u32::MAX] {
        let store = Arc::new(opened(
            RowGroupStore::new(),
            &first.image,
            ChunkCaps::DEFAULT,
            None,
        ));
        let evicts = Arc::clone(&store);
        let mut left = evictions;
        AFTER_READ_LOAD.set(Some(Box::new(move || {
            if left > 0 {
                left -= 1;
                assert!(
                    evicts.drop_clean_parts() > 0,
                    "the load left a part to drop"
                );
            }
        })));
        let read = (
            store.node_property(people.alix, "name", view),
            store.edge_property(people.alix_gus, "since", view),
        );
        AFTER_READ_LOAD.set(None);
        if evictions == u32::MAX {
            for error in [read.0.unwrap_err(), read.1.unwrap_err()] {
                assert!(
                    error.to_string().contains("again after 64 loads"),
                    "{error}"
                );
            }
        } else {
            assert_eq!(read.0.unwrap(), Some(Value::from("Alix")), "{evictions}");
            assert_eq!(read.1.unwrap(), Some(Value::Int64(1988)), "{evictions}");
        }
    }
}

/// A batch read whose rows lie in several chunks on file goes on behind the rows it has read when
/// it runs again after a load: with every clean part dropped after any one of its loads, it loads
/// again only what the next row needs, not the chunks of the rows before. And it reads its view
/// when another transaction commits between two tries: a change to a row it has read and to one it
/// has not, and a delete of one it has not. For the batch and map reads of nodes and edges, with
/// ids in order and not.
#[cfg(feature = "testing-residency")]
#[test]
fn a_batch_read_goes_on_behind_the_rows_it_has_read() {
    use crate::graph::rowgroup::AFTER_READ_LOAD;
    use crate::graph::traits::GraphStore;
    use grafeo_common::types::ReadView;
    use std::cell::Cell;
    use std::rc::Rc;

    type Rows = Vec<BTreeMap<String, Value>>;
    type Read = fn(&RowGroupStore, &[u64], ReadView) -> Result<Rows>;
    const KEYS: [&str; 2] = ["city", "name"];
    // What the other transaction changes, the first row and one near the end, and deletes.
    const CHANGED: [u64; 2] = [0, 65_635];
    const DELETED: u64 = 65_634;

    fn keys() -> [PropertyKey; 2] {
        KEYS.map(PropertyKey::from)
    }
    fn nodes(ids: &[u64]) -> Vec<NodeId> {
        ids.iter().copied().map(NodeId::new).collect()
    }
    fn edges(ids: &[u64]) -> Vec<EdgeId> {
        ids.iter().copied().map(EdgeId::new).collect()
    }
    fn names(values: Vec<Option<Value>>) -> Rows {
        let row = |value: Option<Value>| value.map(|value| ("name".to_string(), value));
        values
            .into_iter()
            .map(|value| row(value).into_iter().collect())
            .collect()
    }
    fn maps<M: IntoIterator<Item = (PropertyKey, Value)>>(values: Vec<M>) -> Rows {
        let entry = |(key, value): (PropertyKey, Value)| (key.as_str().to_string(), value);
        values
            .into_iter()
            .map(|values| values.into_iter().map(entry).collect())
            .collect()
    }
    let reads: [(&str, Read); 5] = [
        ("node batch", |store, ids, view| {
            let read = store.node_property_batch(&nodes(ids), &PropertyKey::from("name"), view);
            read.map(names)
        }),
        ("edge batch", |store, ids, view| {
            let read = store.edge_property_batch(&edges(ids), &PropertyKey::from("name"), view);
            read.map(names)
        }),
        ("node maps", |store, ids, view| {
            store.node_properties_batch(&nodes(ids), view).map(maps)
        }),
        ("chosen node values", |store, ids, view| {
            let read = store.node_properties_selective_batch(&nodes(ids), &keys(), view);
            read.map(maps)
        }),
        ("chosen edge values", |store, ids, view| {
            let read = store.edge_properties_selective_batch(&edges(ids), &keys(), view);
            read.map(maps)
        }),
    ];

    let root = Arc::new(RowGroupStore::new());
    let in_order: Vec<u64> = (0..300).chain(65_536..65_636).collect();
    let values = |id: u64| {
        properties(&[
            (
                "city",
                Value::from(["Amsterdam", "Prague"][(id % 2) as usize]),
            ),
            ("name", Value::from(format!("Mia {id}").as_str())),
        ])
    };
    for &id in &in_order {
        let labels = labels(&["Person"]);
        let (id, properties) = (NodeId::new(id), values(id));
        immediately(
            &root,
            &DataOp::CreateNode {
                id,
                labels,
                properties,
            },
        );
    }
    for &id in &in_order {
        let edge = DataOp::CreateEdge {
            id: EdgeId::new(id),
            src: NodeId::new(id),
            dst: NodeId::new(0),
            edge_type: ArcStr::from("KNOWS"),
            properties: values(id),
        };
        immediately(&root, &edge);
    }
    let caps = ChunkCaps {
        max_rows: 64,
        max_bytes: 1 << 20,
    };
    let first = checkpoint_with(&root, None, 1, caps, None);
    let view = ReadView::committed(root.current_epoch());
    // Back and forth between the chunks and the groups: 7 has no factor in common with 400.
    let mixed: Vec<u64> = (0..400).map(|k| in_order[k * 7 % 400]).collect();
    // The parts one row needs at most: its versions and the chunk of each key.
    let of_a_row = 1 + KEYS.len();

    for (what, read) in reads {
        for (order, ids) in [("in order", &in_order), ("mixed", &mixed)] {
            let expected = read(&root, ids, view).unwrap();
            assert!(expected.iter().all(|row| !row.is_empty()), "{what}");
            // Runs the read on a store opened anew, with `change` after load `at`; its loads.
            let run = |at: usize, change: fn(&Arc<RowGroupStore>)| {
                let store = Arc::new(opened(RowGroupStore::new(), &first.image, caps, None));
                let (loads, changed) = (Rc::new(Cell::new(0)), Arc::clone(&store));
                let count = Rc::clone(&loads);
                AFTER_READ_LOAD.set(Some(Box::new(move || {
                    count.set(count.get() + 1);
                    assert!(count.get() < 1_000, "the read never ends");
                    if count.get() == at {
                        change(&changed);
                    }
                })));
                let found = read(&store, ids, view);
                AFTER_READ_LOAD.set(None);
                assert_eq!(found.unwrap(), expected, "{what}, {order}, after load {at}");
                loads.get()
            };
            let loads = run(0, |_| {});
            assert!(loads > 7, "{what}: a load for each chunk, not {loads}");
            for at in 1..=loads {
                let evicted = run(at, |store| assert!(store.drop_clean_parts() > 0));
                if order == "in order" {
                    assert!(
                        evicted <= loads + of_a_row,
                        "{what}: {evicted} loads with an eviction after load {at}, {loads} without"
                    );
                }
                // On a thread of its own: its loads do not run the hook.
                run(at, |store| {
                    let store = Arc::clone(store);
                    let commit = std::thread::spawn(move || {
                        let mut other = Tx::begin(&*store, 90);
                        for id in CHANGED {
                            let changed = Value::from("changed");
                            other
                                .set_node(NodeId::new(id), "name", changed.clone())
                                .unwrap();
                            other.set_edge(EdgeId::new(id), "name", changed).unwrap();
                        }
                        other.detach_delete(NodeId::new(DELETED)).unwrap();
                        other.commit().unwrap();
                        store.drop_clean_parts();
                    });
                    commit.join().unwrap();
                });
            }
        }
    }
    let nobody = PropertyKey::from("nobody");
    let store = opened(RowGroupStore::new(), &first.image, caps, None);
    let none = vec![None; in_order.len()];
    let read = store.node_property_batch(&nodes(&in_order), &nobody, view);
    assert_eq!(read.unwrap(), none, "a key the store does not know");
    let read = store.edge_property_batch(&edges(&in_order), &nobody, view);
    assert_eq!(read.unwrap(), none, "a key the store does not know");
}

/// A label check whose node's label bitmap is on file loads it and answers as the store in memory
/// does, yes and no, for a point check and for the end labels of an edge count: neither a miss
/// read as "has it" nor one read as "has it not" passes.
#[cfg(feature = "testing-residency")]
#[test]
fn a_label_check_on_file_answers_as_in_memory() {
    use crate::graph::Direction;
    use crate::graph::traits::GraphStore;
    use grafeo_common::types::ReadView;

    let root = Arc::new(RowGroupStore::new());
    let people = people(&*root).unwrap();
    let first = checkpoint_with(&root, None, 1, ChunkCaps::DEFAULT, None);
    let view = ReadView::latest();
    let dropped = || {
        let store = opened(RowGroupStore::new(), &first.image, ChunkCaps::DEFAULT, None);
        // Whatever the open read stays in the file only.
        store.drop_every_part();
        store
    };
    for (node, label, has) in [
        (people.gus, "Employee", true),
        (people.alix, "Employee", false),
        (people.mia, "Person", true),
        (people.mia, "Unknown", false),
    ] {
        let want = root.node_has_label(node, label, view).unwrap();
        assert_eq!(want, Some(has), "{node:?} {label} in memory");
        assert_eq!(
            dropped().node_has_label(node, label, view).unwrap(),
            want,
            "{node:?} {label} on file"
        );
    }
    let edge_type = [ArcStr::from("KNOWS")];
    for (node, direction, types, end, count) in [
        (people.alix, Direction::Outgoing, &[][..], "Employee", 1),
        (people.gus, Direction::Outgoing, &[][..], "Employee", 0),
        (people.gus, Direction::Incoming, &edge_type[..], "Person", 1),
        (people.gus, Direction::Both, &edge_type[..], "Person", 2),
    ] {
        let end = [ArcStr::from(end)];
        let want = root
            .count_edges(node, direction, types, &end, view)
            .unwrap();
        assert_eq!(want, count, "{node:?} {direction:?} {end:?} in memory");
        assert_eq!(
            dropped()
                .count_edges(node, direction, types, &end, view)
                .unwrap(),
            want,
            "{node:?} {direction:?} {end:?} on file"
        );
    }
}
