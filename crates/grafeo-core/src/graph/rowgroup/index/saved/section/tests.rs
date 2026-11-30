//! The `VectorStore` section a checkpoint writes from its snapshot: what it
//! reuses of the image it follows, by node row group and quantizer, what it
//! lists (the rows that changed after the epoch, in written and reused
//! groups, and the nodes a write changed while it wrote), copies, failed
//! checkpoints and a definition made again. Each image reads back.

use std::sync::Arc;

use arcstr::ArcStr;
use bytes::Bytes;
use grafeo_common::change::DataOp;
use grafeo_common::storage::catalog_record::{
    DistanceMetricRecord, IndexKindRecord, QuantizationRecord,
};
use grafeo_common::storage::section::{ChunkKind, ChunkMeta, Section, SectionSink, SectionSource};
use grafeo_common::storage::{ChunkCaps, ImageId};
use grafeo_common::types::{EpochId, NodeId, PropertyKey, Value};
use grafeo_common::utils::error::Result;

use super::{VectorIndexRecord, VectorIndexSection};
use crate::graph::apply::{GraphBackend, Writer};
use crate::graph::conformance::{Tx, labels, properties};
use crate::graph::rowgroup::index::saved::{
    SavedMeta, VECTOR_INDEX_SECTION_VERSION, read_meta, read_vector_index,
};
use crate::graph::rowgroup::{CheckpointSnapshot, ROWS_PER_GROUP, RowGroupStore};
use crate::index::vector::{
    DistanceMetric, HnswConfig, HnswIndex, QuantizationType, QuantizedHnswIndex, SavedNode,
    VectorIndexKind,
};

const DIMENSIONS: usize = 4;

/// Pieces of a few nodes each, so a row group has several.
const CAPS: ChunkCaps = ChunkCaps {
    max_rows: 65_536,
    max_bytes: 512,
};

/// An image's `VectorStore` section in memory.
#[derive(Default, Clone)]
struct Image {
    metas: Vec<ChunkMeta>,
    bytes: Vec<Bytes>,
}

impl SectionSource for Image {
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
        VECTOR_INDEX_SECTION_VERSION
    }
}

/// A sink that writes a new image following `previous`, as the file's
/// checkpoint writer does, and runs `on_first_piece` when it is handed its
/// first piece written anew.
struct Following<'p> {
    previous: Option<(ImageId, &'p Image)>,
    image: Image,
    /// The chunks written anew, the metadata chunk included.
    written: Vec<ChunkMeta>,
    reused: Vec<ChunkMeta>,
    on_first_piece: Option<Box<dyn FnOnce() + 'p>>,
}

impl<'p> Following<'p> {
    fn new(previous: Option<(ImageId, &'p Image)>) -> Self {
        Self {
            previous,
            image: Image::default(),
            written: Vec::new(),
            reused: Vec::new(),
            on_first_piece: None,
        }
    }

    /// The pieces written anew.
    fn written_pieces(&self) -> Vec<ChunkMeta> {
        self.written
            .iter()
            .filter(|meta| meta.kind == ChunkKind::Column)
            .copied()
            .collect()
    }

    /// The node row groups of the pieces written anew, ascending.
    fn written_groups(&self) -> Vec<u64> {
        let mut groups: Vec<u64> = self
            .written_pieces()
            .iter()
            .map(|meta| meta.row_start / ROWS_PER_GROUP)
            .collect();
        groups.dedup();
        groups
    }
}

impl SectionSink for Following<'_> {
    fn write_chunk(&mut self, meta: ChunkMeta, bytes: &[u8]) -> Result<()> {
        if meta.kind == ChunkKind::Column
            && let Some(hook) = self.on_first_piece.take()
        {
            hook();
        }
        self.image.metas.push(meta);
        self.image.bytes.push(Bytes::copy_from_slice(bytes));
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
        self.reused.push(previous.metas[index]);
        Ok(())
    }
}

fn image_id(iteration: u64) -> ImageId {
    ImageId {
        database_id: 711,
        iteration,
    }
}

/// What an index is built as.
#[derive(Debug, Clone, Copy)]
enum Build {
    Plain,
    /// Scalar quantization, fitted at the `threshold`th vector.
    Scalar {
        threshold: usize,
    },
}

/// Every form the reuse tests cover: plain, and scalar fitted.
const BUILDS: [Build; 2] = [Build::Plain, Build::Scalar { threshold: 10 }];

/// An empty index of `build`, with `m` links.
fn empty(build: Build, m: usize) -> VectorIndexKind {
    let config = HnswConfig::new(DIMENSIONS, DistanceMetric::Euclidean).with_m(m);
    match build {
        Build::Plain => VectorIndexKind::Hnsw(HnswIndex::new(config)),
        Build::Scalar { threshold } => VectorIndexKind::Quantized(
            QuantizedHnswIndex::new(config, QuantizationType::Scalar)
                .with_training_threshold(threshold),
        ),
    }
}

/// The catalog's record of an index, as the tests' catalog writes it.
fn record() -> VectorIndexRecord {
    Arc::new(|label: &str, property: &str, index: &VectorIndexKind| {
        let config = index.config();
        Ok(IndexKindRecord::Vector {
            label: label.to_string(),
            property: property.to_string(),
            dimensions: u32::try_from(config.dimensions).expect("a few dimensions"),
            metric: DistanceMetricRecord::Euclidean,
            m: u32::try_from(config.m).expect("a few links"),
            ef_construction: u32::try_from(config.ef_construction).expect("a small list"),
            quantization: match index.quantization_type() {
                Some(QuantizationType::Scalar) => QuantizationRecord::Scalar,
                _ => QuantizationRecord::None,
            },
        })
    })
}

/// A vector of `seed`, the same for the same seed: seeds from 100 on lie in
/// a cluster far from the others, so the links of the second row group's
/// docs stay among themselves.
fn vector(seed: u64) -> Value {
    let offset = if seed >= 100 { 1000.0 } else { 0.0 };
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(7);
    let values: Vec<f32> = (0..DIMENSIONS)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            offset + f32::from(u16::try_from((state >> 48) % 1000).expect("below 1000")) / 100.0
        })
        .collect();
    Value::Vector(values.into())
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

/// Creates the doc `id` with the vector of `seed`.
fn insert(store: &RowGroupStore, id: u64, seed: u64) {
    immediately(
        store,
        &DataOp::CreateNode {
            id: NodeId::new(id),
            labels: labels(&["Doc"]),
            properties: properties(&[("emb", vector(seed))]),
        },
    );
}

/// Sets the vector of doc `id` to that of `seed`.
fn set(store: &RowGroupStore, id: u64, seed: u64) {
    immediately(
        store,
        &DataOp::SetNodeProperty {
            id: NodeId::new(id),
            key: PropertyKey::new("emb"),
            value: vector(seed),
        },
    );
}

/// The first doc of row group 1.
const SECOND_GROUP: u64 = ROWS_PER_GROUP + 1;

/// Forty docs in each of the first two node row groups, ids 1 to 40 and
/// from 65,537, indexed on `emb` as `build`.
fn docs(build: Build) -> (Arc<RowGroupStore>, Arc<VectorIndexKind>) {
    let root = Arc::new(RowGroupStore::new());
    let index = Arc::new(empty(build, 4));
    root.add_vector_index("Doc", "emb", Arc::clone(&index));
    for i in 0..40 {
        insert(&root, 1 + i, i);
        insert(&root, SECOND_GROUP + i, 100 + i);
    }
    (root, index)
}

/// Checkpoints `root` at its epoch into a new image following `previous`,
/// which becomes image `iteration`; `between` runs after the snapshot is
/// taken and before the section is written (writes after the epoch).
fn checkpoint_with<'p>(
    root: &Arc<RowGroupStore>,
    previous: Option<(ImageId, &'p Image)>,
    iteration: u64,
    between: impl FnOnce(),
) -> Following<'p> {
    let snapshot = Arc::new(CheckpointSnapshot::take(root, root.current_epoch(), None));
    between();
    let mut sink = Following::new(previous);
    VectorIndexSection::from_snapshot(Arc::clone(&snapshot), record())
        .with_caps(CAPS)
        .write_to(&mut sink)
        .unwrap();
    snapshot.written_as(image_id(iteration));
    sink
}

fn checkpoint<'p>(
    root: &Arc<RowGroupStore>,
    previous: Option<(ImageId, &'p Image)>,
    iteration: u64,
) -> Following<'p> {
    checkpoint_with(root, previous, iteration, || {})
}

/// The image's metadata, its index restored into a fresh index of `build`
/// (every check of the format passed), and its listed nodes.
fn restored(image: &Image, build: Build) -> (SavedMeta, VectorIndexKind, Vec<NodeId>) {
    let meta = read_meta(image).unwrap();
    assert_eq!(meta.indexes.len(), 1, "{meta:?}");
    let index = empty(build, 4);
    let listed = read_vector_index(image, &meta.indexes[0], &index).unwrap();
    (meta, index, listed)
}

/// What an index holds, compared whole: each member's saved form and code.
fn content(index: &VectorIndexKind) -> Vec<String> {
    index
        .hnsw()
        .member_ids()
        .into_iter()
        .map(|id| {
            let code = index
                .as_quantized()
                .and_then(|quantized| quantized.code_of(id));
            format!("{} {:?} {code:?}", id.as_u64(), index.hnsw().saved_form(id))
        })
        .collect()
}

/// A first checkpoint writes every member in its row group's pieces, with
/// the epoch, the per-group counts and no listed node, and the image reads
/// back as the index.
#[test]
fn a_checkpoint_saves_every_vector_index_and_it_reads_back() {
    for build in BUILDS {
        let (root, index) = docs(build);
        let first = checkpoint(&root, None, 1);
        assert!(
            first.reused.is_empty(),
            "{build:?}: the first image follows none"
        );
        assert_eq!(first.written_groups(), vec![0, 1], "{build:?}");
        let (meta, restored, listed) = restored(&first.image, build);
        assert_eq!(meta.epoch, root.current_epoch().as_u64(), "{build:?}");
        assert_eq!(meta.indexes[0].groups, vec![(0, 40), (1, 40)], "{build:?}");
        assert_eq!(listed, Vec::<NodeId>::new(), "{build:?}");
        assert_eq!(content(&restored), content(&index), "{build:?}");
    }
}

/// A checkpoint after which nothing indexed changed reuses every piece and,
/// for a fitted quantizer, its stream: it writes the list stream and the
/// metadata alone.
#[test]
fn an_unchanged_index_reuses_every_piece_and_its_quantizer() {
    for build in BUILDS {
        let (root, index) = docs(build);
        let first = checkpoint(&root, None, 1);
        let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
        let stored = |image: &Image, kind: ChunkKind| {
            image.metas.iter().filter(|meta| meta.kind == kind).count()
        };
        assert_eq!(
            second.written_pieces(),
            Vec::<ChunkMeta>::new(),
            "{build:?}"
        );
        let streams = second
            .written
            .iter()
            .filter(|meta| meta.kind == ChunkKind::Stream)
            .count();
        assert_eq!(streams, 1, "{build:?}: the list stream alone is written");
        let reused_streams = second
            .reused
            .iter()
            .filter(|meta| meta.kind == ChunkKind::Stream)
            .count();
        assert_eq!(
            reused_streams,
            usize::from(matches!(build, Build::Scalar { .. })),
            "{build:?}: the quantizer stream is reused"
        );
        assert_eq!(
            second.reused.len() - reused_streams,
            stored(&first.image, ChunkKind::Column),
            "{build:?}: every piece is reused"
        );
        let (_, restored, _) = restored(&second.image, build);
        assert_eq!(content(&restored), content(&index), "{build:?}");
    }
}

/// A vector set in the second row group rewrites that group's pieces alone;
/// the first group's are reused, and the image reads back. The doc is one
/// of the last of its cluster with one level, so no list of the first group
/// holds it.
#[test]
fn a_write_in_one_group_rewrites_that_group_alone() {
    for build in BUILDS {
        let (root, index) = docs(build);
        let first = checkpoint(&root, None, 1);
        let doc = (SECOND_GROUP + 20..SECOND_GROUP + 40)
            .find(|&id| {
                matches!(
                    index.hnsw().saved_form(NodeId::new(id)),
                    Some(SavedNode::Graph { levels, .. }) if levels.len() == 1
                )
            })
            .expect("a doc with one level");
        set(&root, doc, 999);
        let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
        assert_eq!(second.written_groups(), vec![1], "{build:?}");
        let first_group = |metas: &[ChunkMeta]| {
            metas
                .iter()
                .filter(|meta| meta.kind == ChunkKind::Column && meta.row_start < ROWS_PER_GROUP)
                .count()
        };
        assert_eq!(
            first_group(&second.reused),
            first_group(&first.image.metas),
            "{build:?}"
        );
        let (_, restored, _) = restored(&second.image, build);
        assert_eq!(content(&restored), content(&index), "{build:?}");
    }
}

/// A doc added to the second row group with a vector of the first group's
/// cluster links to members of the first group, whose rows, keys and labels
/// did not change: the write to the index rewrites the first group's pieces
/// too, and the image reads back as the index.
#[test]
fn a_write_that_relinks_another_group_rewrites_that_group_too() {
    for build in BUILDS {
        let (root, index) = docs(build);
        let first = checkpoint(&root, None, 1);
        insert(&root, SECOND_GROUP + 40, 41);
        let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
        assert_eq!(second.written_groups(), vec![0, 1], "{build:?}");
        let (_, restored, _) = restored(&second.image, build);
        assert_eq!(content(&restored), content(&index), "{build:?}");
    }
}

/// A doc of the second row group with one level, so no list of the first
/// group holds it and its writes relink the second group alone.
fn one_level_doc(index: &VectorIndexKind) -> u64 {
    (SECOND_GROUP + 20..SECOND_GROUP + 40)
        .find(|&id| {
            matches!(
                index.hnsw().saved_form(NodeId::new(id)),
                Some(SavedNode::Graph { levels, .. }) if levels.len() == 1
            )
        })
        .expect("a doc with one level")
}

/// Applies `op` in transaction `id`, which then rolls back.
fn rolled_back(root: &RowGroupStore, op: DataOp) {
    let mut transaction = Tx::begin(root, 9);
    transaction.change(op).unwrap();
    transaction.roll_back().unwrap();
}

/// Creates node `id` labelled `Note` with the vector of `seed`: a vector no
/// index on `:Doc` holds.
fn note(root: &RowGroupStore, id: u64, seed: u64) {
    immediately(
        root,
        &DataOp::CreateNode {
            id: NodeId::new(id),
            labels: labels(&["Note"]),
            properties: properties(&[("emb", vector(seed))]),
        },
    );
}

/// A named write to the doc fixture.
type WritePath = (&'static str, Box<dyn Fn(&RowGroupStore)>);

/// Every way a write reaches the index, each in the second row group alone,
/// on its doc `raw` (one of [`one_level_doc`]).
fn write_paths(raw: u64) -> Vec<WritePath> {
    let doc = NodeId::new(raw);
    let seed = 100 + raw - SECOND_GROUP;
    let doc_label = || ArcStr::from("Doc");
    vec![
        (
            "insert",
            Box::new(|root| insert(root, SECOND_GROUP + 40, 140)),
        ),
        // The doc's vector: the index holds it as an alias.
        (
            "insert of a vector it holds",
            Box::new(move |root| insert(root, SECOND_GROUP + 40, seed)),
        ),
        ("value change", Box::new(move |root| set(root, raw, 141))),
        (
            "value removed",
            Box::new(move |root| {
                immediately(
                    root,
                    &DataOp::RemoveNodeProperty {
                        id: doc,
                        key: PropertyKey::new("emb"),
                    },
                );
            }),
        ),
        (
            "label removed",
            Box::new(move |root| {
                immediately(
                    root,
                    &DataOp::RemoveNodeLabel {
                        id: doc,
                        label: doc_label(),
                    },
                );
            }),
        ),
        (
            "label added",
            Box::new(move |root| {
                note(root, SECOND_GROUP + 40, 140);
                immediately(
                    root,
                    &DataOp::AddNodeLabel {
                        id: NodeId::new(SECOND_GROUP + 40),
                        label: doc_label(),
                    },
                );
            }),
        ),
        (
            "node deleted and collected",
            Box::new(move |root| {
                immediately(root, &DataOp::DeleteNode { id: doc });
                root.collect(root.current_epoch());
            }),
        ),
        (
            "insert rolled back",
            Box::new(|root| {
                rolled_back(
                    root,
                    DataOp::CreateNode {
                        id: NodeId::new(SECOND_GROUP + 40),
                        labels: labels(&["Doc"]),
                        properties: properties(&[("emb", vector(140))]),
                    },
                );
            }),
        ),
        (
            "value change rolled back",
            Box::new(move |root| {
                rolled_back(
                    root,
                    DataOp::SetNodeProperty {
                        id: doc,
                        key: PropertyKey::new("emb"),
                        value: vector(141),
                    },
                );
            }),
        ),
        (
            "label removed rolled back",
            Box::new(move |root| {
                rolled_back(
                    root,
                    DataOp::RemoveNodeLabel {
                        id: doc,
                        label: doc_label(),
                    },
                );
            }),
        ),
        (
            "label added rolled back",
            Box::new(move |root| {
                note(root, SECOND_GROUP + 40, 140);
                rolled_back(
                    root,
                    DataOp::AddNodeLabel {
                        id: NodeId::new(SECOND_GROUP + 40),
                        label: doc_label(),
                    },
                );
            }),
        ),
        (
            "delete rolled back",
            Box::new(move |root| rolled_back(root, DataOp::DeleteNode { id: doc })),
        ),
    ]
}

/// Every write path of the index, rolled back or not: each changes what the
/// index holds (a rollback may not), the next checkpoint reads back as the
/// index, the second row group's pieces are written again when the write
/// changed what the index holds, and the first group's, which no write
/// reached, are reused.
#[test]
fn every_write_to_the_index_rewrites_the_groups_it_changed() {
    for build in BUILDS {
        let raw = one_level_doc(&docs(build).1);
        for (name, write) in write_paths(raw) {
            let (root, index) = docs(build);
            let first = checkpoint(&root, None, 1);
            let before = content(&index);
            write(&root);
            let changed = content(&index) != before;
            // A rollback may leave the index as it was; every other path changes it.
            assert!(
                changed || name.ends_with("rolled back"),
                "{build:?}, {name}: the write changes the index"
            );
            let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
            let (_, restored, _) = restored(&second.image, build);
            assert_eq!(content(&restored), content(&index), "{build:?}, {name}");
            assert!(
                !second.written_groups().contains(&0),
                "{build:?}, {name}: the first group is reused"
            );
            if changed {
                assert_eq!(second.written_groups(), vec![1], "{build:?}, {name}");
            }
        }
    }
}

/// An index built again on the same definition (dropped and made again, or
/// rebuilt) holds the same members with other links: every group is
/// written again, and the image reads back as the new index.
#[test]
fn an_index_built_again_on_its_definition_rewrites_every_group() {
    for build in BUILDS {
        let (root, _) = docs(build);
        let first = checkpoint(&root, None, 1);
        assert!(root.remove_vector_index("Doc", "emb"));
        let index = Arc::new(empty(build, 4));
        let vectors = |id: NodeId| {
            let seed = if id.as_u64() >= SECOND_GROUP {
                100 + id.as_u64() - SECOND_GROUP
            } else {
                id.as_u64() - 1
            };
            match vector(seed) {
                Value::Vector(vector) => Some(vector),
                _ => None,
            }
        };
        // In the other order than the first build.
        for id in (1..=40)
            .rev()
            .chain((SECOND_GROUP..SECOND_GROUP + 40).rev())
        {
            let id = NodeId::new(id);
            index.insert(id, &vectors(id).expect("a doc's vector"), &vectors);
        }
        root.add_vector_index("Doc", "emb", Arc::clone(&index));
        let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
        assert_eq!(second.written_groups(), vec![0, 1], "{build:?}");
        let (_, restored, _) = restored(&second.image, build);
        assert_eq!(content(&restored), content(&index), "{build:?}");
    }
}

/// A row group whose rows, keys, labels or settled versions changed while
/// what the index holds of it did not keeps its pieces: a node of another
/// label, a vector on it, a label added to a doc and a committed write
/// that a collect settles, all in the first group.
#[test]
fn a_change_the_index_does_not_hold_keeps_the_groups_pieces() {
    for build in BUILDS {
        let (root, index) = docs(build);
        let first = checkpoint(&root, None, 1);
        let before = content(&index);
        note(&root, 41, 141);
        set(&root, 41, 142);
        immediately(
            &root,
            &DataOp::AddNodeLabel {
                id: NodeId::new(3),
                label: ArcStr::from("Note"),
            },
        );
        let mut transaction = Tx::begin(&*root, 9);
        transaction
            .change(DataOp::SetNodeProperty {
                id: NodeId::new(4),
                key: PropertyKey::new("title"),
                value: Value::from("Prague"),
            })
            .unwrap();
        transaction.commit().unwrap();
        root.collect(root.current_epoch());
        assert_eq!(
            content(&index),
            before,
            "{build:?}: the index did not change"
        );
        let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
        assert_eq!(
            second.written_pieces(),
            Vec::<ChunkMeta>::new(),
            "{build:?}"
        );
        let (_, restored, _) = restored(&second.image, build);
        assert_eq!(content(&restored), content(&index), "{build:?}");
    }
}

/// Writes after the epoch are listed, in a reused group too: a doc inserted
/// after the epoch into the unchanged first group, with a vector of the
/// second group's cluster (so a written piece of the second links to it),
/// and a doc of the second group whose vector changed. A node created in
/// the second group before the epoch (no doc) changes nothing the index
/// holds, so every group is reused, and it is not listed. The image passes
/// every check of the format.
#[test]
fn rows_changed_after_the_epoch_are_listed_in_reused_groups_too() {
    for build in BUILDS {
        let (root, _) = docs(build);
        let first = checkpoint(&root, None, 1);
        immediately(
            &root,
            &DataOp::CreateNode {
                id: NodeId::new(SECOND_GROUP + 50),
                labels: labels(&[]),
                properties: properties(&[]),
            },
        );
        let second = checkpoint_with(&root, Some((image_id(1), &first.image)), 2, || {
            insert(&root, 41, 4100);
            set(&root, SECOND_GROUP + 6, 666);
        });
        assert_eq!(
            second.written_groups(),
            Vec::<u64>::new(),
            "{build:?}: every group is reused"
        );
        let (_, _, listed) = restored(&second.image, build);
        for id in [41, SECOND_GROUP + 6] {
            assert!(
                listed.contains(&NodeId::new(id)),
                "{build:?}: {id} in {listed:?}"
            );
        }
        assert!(
            !listed.contains(&NodeId::new(SECOND_GROUP + 50)),
            "{build:?}: a write before the epoch is not listed: {listed:?}"
        );
    }
}

/// A doc deleted before the epoch stays a member of the index until its
/// version is collected, while the rows at the epoch no longer hold it, so
/// it is listed and an open takes it out. Once collected it is neither a
/// member nor listed.
#[test]
fn a_member_whose_row_is_gone_at_the_epoch_is_listed() {
    for build in BUILDS {
        let (root, index) = docs(build);
        immediately(&root, &DataOp::DeleteNode { id: NodeId::new(7) });
        assert!(
            index.contains(NodeId::new(7)),
            "{build:?}: a delete leaves the index until it is collected"
        );
        let first = checkpoint(&root, None, 1);
        let (_, _, listed) = restored(&first.image, build);
        assert!(
            listed.contains(&NodeId::new(7)),
            "{build:?}: 7 in {listed:?}"
        );
        root.gc_versions(EpochId::new(root.current_epoch().as_u64() + 1));
        assert!(!index.contains(NodeId::new(7)), "{build:?}: collected");
        let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
        let (_, restored_index, listed) = restored(&second.image, build);
        assert!(
            !listed.contains(&NodeId::new(7)) && !restored_index.contains(NodeId::new(7)),
            "{build:?}: a collected delete is gone: {listed:?}"
        );
    }
}

/// A node the image followed lists in a group the next checkpoint reuses
/// stays listed: its content there is still not to be trusted.
#[test]
fn the_listed_nodes_of_a_reused_group_stay_listed() {
    let (root, _) = docs(Build::Plain);
    let mut first = checkpoint(&root, None, 1);
    let list = first
        .image
        .metas
        .iter()
        .position(|meta| meta.kind == ChunkKind::Stream)
        .expect("the list stream");
    first.image.bytes[list] = Bytes::from(super::super::encode_list(&[NodeId::new(7)]));
    let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
    assert_eq!(second.written_pieces(), Vec::<ChunkMeta>::new());
    let (_, _, listed) = restored(&second.image, Build::Plain);
    assert_eq!(listed, vec![NodeId::new(7)]);
}

/// A doc inserted while the section is written (after its members were
/// taken) is listed through the index's saving list, and the image passes
/// every check of the format.
#[test]
fn a_write_while_the_section_is_written_is_listed() {
    for build in BUILDS {
        let (root, _) = docs(build);
        let snapshot = Arc::new(CheckpointSnapshot::take(&root, root.current_epoch(), None));
        let mut sink = Following::new(None);
        let writer = Arc::clone(&root);
        sink.on_first_piece = Some(Box::new(move || insert(&writer, 42, 4242)));
        VectorIndexSection::from_snapshot(Arc::clone(&snapshot), record())
            .with_caps(CAPS)
            .write_to(&mut sink)
            .unwrap();
        let (_, _, listed) = restored(&sink.image, build);
        assert!(listed.contains(&NodeId::new(42)), "{build:?}: {listed:?}");
    }
}

/// A fit after the epoch changes every code: the next checkpoint writes
/// every piece and the quantizer stream anew, and the image reads back with
/// codes.
#[test]
fn a_fit_after_the_epoch_writes_every_piece_and_the_quantizer() {
    let build = Build::Scalar { threshold: 100 };
    let (root, index) = docs(build);
    let first = checkpoint(&root, None, 1);
    assert!(
        index.as_quantized().and_then(|q| q.code_length()).is_none(),
        "not fitted yet"
    );
    let second = checkpoint_with(&root, Some((image_id(1), &first.image)), 2, || {
        for i in 0..20 {
            insert(&root, SECOND_GROUP + 40 + i, 200 + i);
        }
    });
    assert!(
        index.as_quantized().and_then(|q| q.code_length()).is_some(),
        "fitted"
    );
    assert!(second.reused.is_empty(), "{:?}", second.reused);
    assert_eq!(second.written_groups(), vec![0, 1]);
    let streams = second
        .written
        .iter()
        .filter(|meta| meta.kind == ChunkKind::Stream)
        .count();
    assert_eq!(streams, 2, "the list stream and the quantizer stream");
    let (_, restored, _) = restored(&second.image, build);
    assert!(
        restored
            .as_quantized()
            .and_then(|q| q.code_length())
            .is_some()
    );
}

/// A copy (a backup, a save) writes every piece, whatever image it is
/// handed, and leaves the database's own next checkpoint its reuse.
#[test]
fn a_copy_writes_every_piece() {
    let (root, _) = docs(Build::Plain);
    let first = checkpoint(&root, None, 1);
    let snapshot = Arc::new(CheckpointSnapshot::take_copy(
        &root,
        root.current_epoch(),
        None,
    ));
    let mut copy = Following::new(Some((image_id(1), &first.image)));
    VectorIndexSection::from_snapshot(Arc::clone(&snapshot), record())
        .with_caps(CAPS)
        .write_to(&mut copy)
        .unwrap();
    snapshot.written_as(image_id(50));
    assert!(copy.reused.is_empty(), "{:?}", copy.reused);
    assert_eq!(copy.written_groups(), vec![0, 1]);
    let next = checkpoint(&root, Some((image_id(1), &first.image)), 2);
    assert_eq!(
        next.written_pieces(),
        Vec::<ChunkMeta>::new(),
        "the database still follows image 1"
    );
}

/// After a failed checkpoint the next one reuses nothing, and its image
/// reads back.
#[test]
fn after_a_failed_checkpoint_the_next_reuses_nothing() {
    let (root, index) = docs(Build::Plain);
    let first = checkpoint(&root, None, 1);
    drop(CheckpointSnapshot::take(&root, root.current_epoch(), None));
    let third = checkpoint(&root, Some((image_id(1), &first.image)), 3);
    assert!(third.reused.is_empty(), "{:?}", third.reused);
    assert_eq!(third.written_groups(), vec![0, 1]);
    let (_, restored, _) = restored(&third.image, Build::Plain);
    assert_eq!(content(&restored), content(&index));
}

/// An index made again with another definition (more links) gets a new
/// column, reuses nothing, and the next column moves past it.
#[test]
fn an_index_made_again_with_another_definition_gets_a_new_column() {
    let (root, _) = docs(Build::Plain);
    let first = checkpoint(&root, None, 1);
    let before = read_meta(&first.image).unwrap();
    assert!(root.remove_vector_index("Doc", "emb"));
    let index = Arc::new(empty(Build::Plain, 6));
    root.add_vector_index("Doc", "emb", Arc::clone(&index));
    let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
    let after = read_meta(&second.image).unwrap();
    assert!(second.reused.is_empty(), "{:?}", second.reused);
    assert_ne!(after.indexes[0].column, before.indexes[0].column);
    assert_eq!(after.next_column, before.next_column + 1);
    let restored = empty(Build::Plain, 6);
    read_vector_index(&second.image, &after.indexes[0], &restored).unwrap();
    assert_eq!(content(&restored), content(&index));
}
