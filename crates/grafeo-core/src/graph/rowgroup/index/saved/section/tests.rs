//! The `VectorStore` section a checkpoint writes from its snapshot: what it
//! reuses of the image it follows, by node row group and quantizer, what it
//! lists (the rows that changed after the epoch, in written and reused
//! groups, and the nodes a write changed while it wrote), copies, failed
//! checkpoints and a definition made again. Each image reads back.

use crate::graph::rowgroup::checkpoint::tests::published;
use std::collections::BTreeSet;
use std::sync::Arc;

use arcstr::ArcStr;
use bytes::Bytes;
use grafeo_common::change::DataOp;
use grafeo_common::storage::catalog_record::{
    DistanceMetricRecord, IndexKindRecord, QuantizationRecord,
};
use grafeo_common::storage::section::{ChunkKind, ChunkMeta, Section, SectionSink, SectionSource};
use grafeo_common::storage::{ChunkCaps, ImageId};
use grafeo_common::types::{EpochId, NodeId, PropertyKey, ReadView, Value};
use grafeo_common::utils::error::Result;

use super::{VectorIndexRecord, VectorIndexSection};
use crate::graph::apply::{GraphBackend, Writer};
use crate::graph::conformance::{Tx, labels, properties};
use crate::graph::rowgroup::index::saved::{
    SavedMeta, VECTOR_INDEX_SECTION_VERSION, read_meta, read_vector_index,
};
use crate::graph::rowgroup::{CheckpointSnapshot, ROWS_PER_GROUP, RowGroupStore};
use crate::graph::traits::GraphStore;
use crate::index::vector::{
    DistanceMetric, HnswConfig, HnswIndex, QuantizationType, QuantizedHnswIndex, SavedNode,
    VectorIndexKind,
};

mod on_file;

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
    /// Scalar quantization, which fits nothing.
    Scalar {
        threshold: usize,
    },
    /// Product quantization, fitted at the `threshold`th vector.
    Product {
        threshold: usize,
    },
}

/// Every form the reuse tests cover: plain, scalar, and product fitted.
const BUILDS: [Build; 3] = [
    Build::Plain,
    Build::Scalar { threshold: 10 },
    Build::Product { threshold: 10 },
];

/// The quantization of [`Build::Product`].
const PRODUCT: QuantizationType = QuantizationType::Product { num_subvectors: 2 };

/// An empty index of `build`, with `m` links.
fn empty(build: Build, m: usize) -> VectorIndexKind {
    let config = HnswConfig::new(DIMENSIONS, DistanceMetric::Euclidean).with_m(m);
    match build {
        Build::Plain => VectorIndexKind::Hnsw(HnswIndex::new(config)),
        Build::Scalar { threshold } => VectorIndexKind::Quantized(
            QuantizedHnswIndex::new(config, QuantizationType::Scalar)
                .with_training_threshold(threshold),
        ),
        Build::Product { threshold } => VectorIndexKind::Quantized(
            QuantizedHnswIndex::new(config, PRODUCT).with_training_threshold(threshold),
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
                Some(PRODUCT) => QuantizationRecord::Product { num_subvectors: 2 },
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

/// How many streams `chunks` are of: a stream longer than a chunk has several.
fn streams(chunks: &[ChunkMeta]) -> usize {
    let streams = chunks.iter().filter(|meta| meta.kind == ChunkKind::Stream);
    let columns: BTreeSet<_> = streams.map(|meta| meta.column_id).collect();
    columns.len()
}

/// The first doc of row group 1.
const SECOND_GROUP: u64 = ROWS_PER_GROUP + 1;

/// Forty docs in each of the first two node row groups, ids 1 to 40 and
/// from 65,537, indexed on `emb` as `build`.
fn docs(build: Build) -> (Arc<RowGroupStore>, Arc<VectorIndexKind>) {
    let root = Arc::new(RowGroupStore::new());
    let index = Arc::new(empty(build, 4));
    root.add_vector_index("Doc", "emb", Arc::clone(&index))
        .unwrap();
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
    snapshot
        .written_as(&published(image_id(iteration)))
        .unwrap();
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
    let listed = read_vector_index(image, &meta.indexes[0], &index, None).unwrap();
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
/// for a quantized index, its quantizer stream: it writes the list stream and the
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
        assert_eq!(
            streams(&second.written),
            1,
            "{build:?}: the list stream alone is written"
        );
        assert_eq!(
            streams(&second.reused),
            usize::from(!matches!(build, Build::Plain)),
            "{build:?}: the quantizer stream is reused"
        );
        let pieces = second.reused.iter();
        assert_eq!(
            pieces.filter(|meta| meta.kind == ChunkKind::Column).count(),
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
        root.add_vector_index("Doc", "emb", Arc::clone(&index))
            .unwrap();
        let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
        assert_eq!(second.written_groups(), vec![0, 1], "{build:?}");
        let (_, restored, _) = restored(&second.image, build);
        assert_eq!(content(&restored), content(&index), "{build:?}");
    }
}

/// A fresh index of `build` over the first group's docs, with the vectors
/// [`docs`] gave them, for a store whose second group has no member left.
fn built_on_the_first_group(build: Build) -> Arc<VectorIndexKind> {
    let index = Arc::new(empty(build, 4));
    let vectors = |id: NodeId| match vector(id.as_u64() - 1) {
        Value::Vector(vector) => Some(vector),
        _ => None,
    };
    for id in (1..=40).map(NodeId::new) {
        index.insert(id, &vectors(id).expect("a doc's vector"), &vectors);
    }
    index
}

/// An index built again after every member of a row group left it has no
/// piece of that group: the ones the image followed holds are of members the
/// index does not have, and nothing touched the group in the new index.
#[test]
fn an_index_built_again_without_a_group_writes_no_piece_of_it() {
    for build in BUILDS {
        let (root, _) = docs(build);
        let first = checkpoint(&root, None, 1);
        for id in SECOND_GROUP..SECOND_GROUP + 40 {
            immediately(
                &root,
                &DataOp::RemoveNodeProperty {
                    id: NodeId::new(id),
                    key: PropertyKey::new("emb"),
                },
            );
        }
        assert!(root.remove_vector_index("Doc", "emb"));
        let index = built_on_the_first_group(build);
        root.add_vector_index("Doc", "emb", Arc::clone(&index))
            .unwrap();
        let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
        let (meta, restored, _) = restored(&second.image, build);
        assert_eq!(meta.indexes[0].groups, vec![(0, 40)], "{build:?}");
        assert_eq!(content(&restored), content(&index), "{build:?}");
    }
}

/// A search through the index of such an image finds no node that lost the
/// label: the second group's only doc, saved as an alias of doc 7, would come
/// back with its old piece.
#[test]
fn a_search_after_an_index_was_built_again_finds_no_node_without_the_label() {
    let root = Arc::new(RowGroupStore::new());
    let index = Arc::new(empty(Build::Plain, 4));
    root.add_vector_index("Doc", "emb", Arc::clone(&index))
        .unwrap();
    for i in 0..40 {
        insert(&root, 1 + i, i);
    }
    insert(&root, SECOND_GROUP, 6);
    assert_eq!(alias_sets(&index), vec![(SECOND_GROUP, 7)]);
    let first = checkpoint(&root, None, 1);
    immediately(
        &root,
        &DataOp::RemoveNodeLabel {
            id: NodeId::new(SECOND_GROUP),
            label: ArcStr::from("Doc"),
        },
    );
    // Settled, as the rows of an open are: a restore reads a row with a stamp again.
    root.collect(root.current_epoch());
    assert!(root.remove_vector_index("Doc", "emb"));
    root.add_vector_index("Doc", "emb", built_on_the_first_group(Build::Plain))
        .unwrap();
    let found = nearest(&root, &[6]);
    let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
    restored_into(&root, &second.image);
    assert_eq!(nearest(&root, &[6]), found);
    assert_eq!(found[0][0], (7, 0.0));
    assert!(found[0].iter().all(|(id, _)| *id != SECOND_GROUP));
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

/// A doc a collect took out of the rows stays a member of the index until its
/// reclamation, so it is listed while it waits for that: collected before
/// the snapshot, or between the snapshot and the write of the section.
#[test]
fn a_member_that_waits_for_its_reclamation_is_listed() {
    let deleted = NodeId::new(7);
    for build in BUILDS {
        for before_the_snapshot in [true, false] {
            let (root, index) = docs(build);
            root.set_reclaim_limit(usize::MAX);
            immediately(&root, &DataOp::DeleteNode { id: deleted });
            let collect = || {
                root.collect(root.current_epoch());
            };
            if before_the_snapshot {
                collect();
            }
            let image = checkpoint_with(&root, None, 1, || {
                if !before_the_snapshot {
                    collect();
                }
            })
            .image;
            let case = format!("{build:?}, collected before the snapshot: {before_the_snapshot}");
            assert_eq!(root.waiting_rows().0, 1, "{case}: it waits");
            assert!(index.contains(deleted), "{case}: a member still");
            let (_, _, listed) = restored(&image, build);
            assert_eq!(listed, vec![deleted], "{case}");
        }
    }
}

/// Deleted nodes the index never held are not listed, whether they wait for
/// their reclamation or their versions are not yet collected: twenty people
/// with a vector beside the eighty docs. Listed, they would count towards the
/// share past which an open builds the index from the rows instead of
/// restoring it.
#[test]
fn deleted_nodes_the_index_never_held_are_not_listed() {
    let people = 41..61;
    for build in BUILDS {
        let (root, index) = docs(build);
        root.set_reclaim_limit(usize::MAX);
        for id in people.clone() {
            immediately(
                &root,
                &DataOp::CreateNode {
                    id: NodeId::new(id),
                    labels: labels(&["Person"]),
                    properties: properties(&[("emb", vector(id))]),
                },
            );
        }
        for id in people.clone().take(10) {
            immediately(
                &root,
                &DataOp::DeleteNode {
                    id: NodeId::new(id),
                },
            );
        }
        root.collect(root.current_epoch());
        for id in people.clone().skip(10) {
            immediately(
                &root,
                &DataOp::DeleteNode {
                    id: NodeId::new(id),
                },
            );
        }
        assert_eq!(root.waiting_rows().0, 10, "{build:?}: ten wait");
        assert!(
            people.clone().all(|id| !index.contains(NodeId::new(id))),
            "{build:?}: no person is a member"
        );
        let image = checkpoint(&root, None, 1).image;
        let (meta, _, listed) = restored(&image, build);
        assert_eq!(listed, Vec::<NodeId>::new(), "{build:?}");
        assert!(
            !crate::graph::rowgroup::index::vector::built_cheaper(
                listed.len(),
                meta.indexes[0].members()
            ),
            "{build:?}: an open restores the index"
        );
    }
}

/// A search after such an image is restored finds the doc that shares the
/// deleted one's vector: as its alias it would be lost with it, since the rows
/// at the epoch have no vector for the deleted doc.
#[test]
fn a_search_finds_the_living_twin_of_a_deleted_doc() {
    let twin = SECOND_GROUP + 6;
    let (root, index) = docs(Build::Plain);
    root.set_reclaim_limit(usize::MAX);
    set(&root, twin, 6);
    assert_eq!(alias_sets(&index), vec![(twin, 7)]);
    immediately(&root, &DataOp::DeleteNode { id: NodeId::new(7) });
    root.collect(root.current_epoch());
    assert_eq!(root.waiting_rows().0, 1, "doc 7 waits");
    let image = checkpoint(&root, None, 1).image;

    // The rows at the epoch, as an open has them.
    let rows = RowGroupStore::new();
    for i in (0..40).filter(|i| *i != 6) {
        insert(&rows, 1 + i, i);
    }
    for i in 0..40 {
        insert(&rows, SECOND_GROUP + i, if i == 6 { 6 } else { 100 + i });
    }
    restored_into(&rows, &image);
    let found = nearest(&rows, &[6]);
    assert_eq!(found[0][0], (twin, 0.0));
    assert_eq!(found, nearest(&root, &[6]), "what the live store finds");
}

/// The aliases of `index`, each with its representative, by alias.
fn alias_sets(index: &VectorIndexKind) -> Vec<(u64, u64)> {
    let hnsw = index.hnsw();
    hnsw.member_ids()
        .into_iter()
        .filter_map(|id| match hnsw.saved_form(id) {
            Some(SavedNode::Alias { representative }) => {
                Some((id.as_u64(), representative.as_u64()))
            }
            _ => None,
        })
        .collect()
}

/// The eight nearest docs of `store` to the vectors of `seeds`, through its
/// index on `emb`.
fn nearest(store: &RowGroupStore, seeds: &[u64]) -> Vec<Vec<(u64, f64)>> {
    seeds
        .iter()
        .map(|&seed| {
            let Value::Vector(query) = vector(seed) else {
                unreachable!("a vector")
            };
            store
                .vector_search(
                    Some("Doc"),
                    "emb",
                    &query,
                    8,
                    DistanceMetric::Euclidean,
                    ReadView::latest(),
                )
                .unwrap()
                .into_iter()
                .map(|(id, distance)| (id.as_u64(), distance))
                .collect()
        })
        .collect()
}

/// The docs of [`docs`] with the vector of doc 65,543 set to that of seed
/// 106, then `more` (doc and seed) in order, in a store with an index on
/// `emb` built as they are written when `indexed`, else without one.
fn doc_rows(indexed: bool, more: &[(u64, u64)]) -> Arc<RowGroupStore> {
    let store = Arc::new(RowGroupStore::new());
    if indexed {
        store
            .add_vector_index("Doc", "emb", Arc::new(empty(Build::Plain, 4)))
            .unwrap();
    }
    for i in 0..40 {
        insert(&store, 1 + i, i);
        insert(&store, SECOND_GROUP + i, 100 + i);
    }
    set(&store, SECOND_GROUP + 6, 106);
    for &(id, seed) in more {
        insert(&store, id, seed);
    }
    store
}

/// `image`'s index restored into `rows` (which then holds it), with what the
/// restore built: every link leads to a graph node with the level, and every
/// graph node is reachable from the entry point.
fn restored_into(rows: &RowGroupStore, image: &Image) -> Arc<VectorIndexKind> {
    let meta = read_meta(image).unwrap();
    let index = Arc::new(empty(Build::Plain, 4));
    let taken = rows
        .restore_vector_index("Doc", "emb", Arc::clone(&index), image, &meta.indexes[0])
        .unwrap();
    assert!(taken, "restored, not left to a build from the rows");
    assert_eq!(index.hnsw().first_broken_link(), None);
    assert_eq!(index.hnsw().first_unreachable(), None);
    index
}

/// A listed alias whose representative the restore leaves out: doc 41 and doc 65,582 get one
/// vector while the second checkpoint writes, 41 first (so 65,582 is its alias), and only
/// 65,582 commits. The first group is reused, so the image holds no 41; the second is
/// written with 65,582 as 41's alias. Restored into rows without 41, the index holds 65,582
/// with its vector, not 41, every link leads to a member, and searches and aliases equal an
/// index built live on those rows; the same image restored twice builds the same index.
#[test]
fn a_listed_alias_of_a_representative_left_out_is_taken_from_the_rows() {
    let (root, _) = docs(Build::Plain);
    let first = checkpoint(&root, None, 1);
    set(&root, SECOND_GROUP + 6, 106);
    let alias = SECOND_GROUP + 45;
    let second = checkpoint_with(&root, Some((image_id(1), &first.image)), 2, || {
        insert(&root, 41, 4100);
        insert(&root, alias, 4100);
    });
    assert!(
        !second.written_groups().contains(&0),
        "the first group is reused"
    );
    let target = doc_rows(false, &[(alias, 4100)]);
    let index = restored_into(&target, &second.image);
    let Value::Vector(shared) = vector(4100) else {
        unreachable!("a vector")
    };
    assert!(!index.contains(NodeId::new(41)));
    assert!(index.contains(NodeId::new(alias)));
    assert!(index.hnsw().holds_vector(NodeId::new(alias), &shared));
    assert!(index.hnsw().first_broken_link().is_none());

    let live = doc_rows(true, &[(alias, 4100)]);
    let seeds = [4100, 106, 3, 120];
    assert_eq!(nearest(&target, &seeds), nearest(&live, &seeds));
    assert_eq!(alias_sets(&index), Vec::<(u64, u64)>::new());

    let again = doc_rows(false, &[(alias, 4100)]);
    assert_eq!(
        content(&restored_into(&again, &second.image)),
        content(&index),
        "the same image restores to the same index"
    );
}

/// A representative whose vector changes while a checkpoint writes promotes
/// its first alias: doc 65,584 and its alias 65,582 commit before the epoch,
/// doc 41 joins them as an alias while the section is written, and 65,584 then
/// gets another vector, so 41 (of the reused first group, which the image
/// holds no piece of) becomes the representative of 65,582. (A delete would
/// promote only at its collect, which the read the checkpoint holds at its
/// epoch keeps back.) Both are listed, so the image reads, and the restore
/// gives the live index's aliases and searches: 41 and 65,582 at the old
/// vector's distance. The same image restored twice gives each alias set the
/// same representative.
#[test]
fn a_representative_changed_during_a_checkpoint_promotes_an_alias_that_reopens() {
    let (root, index) = docs(Build::Plain);
    let first = checkpoint(&root, None, 1);
    set(&root, SECOND_GROUP + 6, 106);
    let (representative, alias) = (SECOND_GROUP + 47, SECOND_GROUP + 45);
    insert(&root, representative, 4200);
    insert(&root, alias, 4200);
    let second = checkpoint_with(&root, Some((image_id(1), &first.image)), 2, || {
        insert(&root, 41, 4200);
        set(&root, representative, 4300);
    });
    assert!(
        !second.written_groups().contains(&0),
        "the first group is reused"
    );
    assert_eq!(
        alias_sets(&index),
        [(alias, 41)],
        "41 is promoted in 65,584's place"
    );
    let Value::Vector(changed) = vector(4300) else {
        unreachable!("a vector")
    };
    let (_, _, listed) = restored(&second.image, Build::Plain);
    for id in [41, alias, representative] {
        assert!(listed.contains(&NodeId::new(id)), "{id} in {listed:?}");
    }

    let target = doc_rows(false, &[(representative, 4300), (alias, 4200), (41, 4200)]);
    let restored_index = restored_into(&target, &second.image);
    assert!(restored_index.hnsw().first_broken_link().is_none());
    assert!(
        restored_index
            .hnsw()
            .holds_vector(NodeId::new(representative), &changed)
    );
    assert_eq!(alias_sets(&restored_index), alias_sets(&index));
    let seeds = [4200, 106, 3, 120];
    assert_eq!(nearest(&target, &seeds), nearest(&root, &seeds));
    let found = &nearest(&target, &[4200])[0];
    for id in [41, alias] {
        assert!(
            found.contains(&(id, 0.0)),
            "{id} at distance 0 in {found:?}"
        );
    }

    let again = doc_rows(false, &[(representative, 4300), (alias, 4200), (41, 4200)]);
    assert_eq!(
        alias_sets(&restored_into(&again, &second.image)),
        alias_sets(&restored_index),
        "the same image gives each alias set the same representative"
    );
}

/// Panics unless every member `image` does not list is saved there as
/// `live` holds it now, and every member of `live` it does not list is in
/// it: what an open takes on trust is the index at the write's end.
fn assert_unlisted_members_are_live(image: &Image, live: &VectorIndexKind) {
    let (_, back, listed) = restored(image, Build::Plain);
    for id in back.hnsw().member_ids() {
        if listed.binary_search(&id).is_err() {
            assert_eq!(
                back.hnsw().saved_form(id),
                live.hnsw().saved_form(id),
                "{id:?} is not listed and saved as it was"
            );
        }
    }
    for id in live.hnsw().member_ids() {
        assert!(
            listed.binary_search(&id).is_ok() || back.contains(id),
            "{id:?} is neither listed nor saved"
        );
    }
}

/// A write after the snapshot that relinks a node of a reused group (a value
/// change in the second group whose new neighbours mend lists in the first)
/// lists that node: the members the image does not list are saved as the
/// live index holds them, and the restore searches as the live index does.
#[test]
fn a_relink_of_a_reused_group_after_the_snapshot_is_listed() {
    let (root, index) = docs(Build::Plain);
    let first = checkpoint(&root, None, 1);
    set(&root, SECOND_GROUP + 6, 106);
    let second = checkpoint_with(&root, Some((image_id(1), &first.image)), 2, || {
        set(&root, SECOND_GROUP + 8, 666);
    });
    assert!(
        !second.written_groups().contains(&0),
        "the first group is reused"
    );
    assert!(
        index.hnsw().take_touched().contains(&0),
        "the write after the snapshot reached the first group"
    );
    assert_unlisted_members_are_live(&second.image, &index);
    let target = doc_rows(false, &[]);
    set(&target, SECOND_GROUP + 8, 666);
    restored_into(&target, &second.image);
    let seeds = [666, 106, 3, 120];
    assert_eq!(nearest(&target, &seeds), nearest(&root, &seeds));
}

/// An insert after the snapshot whose links reach a reused group (a doc of
/// the second group with a vector among the first group's) lists the nodes
/// of the first group it links back from, as the relink above.
#[test]
fn an_insert_linking_into_a_reused_group_after_the_snapshot_is_listed() {
    let (root, index) = docs(Build::Plain);
    let first = checkpoint(&root, None, 1);
    set(&root, SECOND_GROUP + 6, 106);
    let second = checkpoint_with(&root, Some((image_id(1), &first.image)), 2, || {
        insert(&root, SECOND_GROUP + 50, 55);
    });
    assert!(
        !second.written_groups().contains(&0),
        "the first group is reused"
    );
    assert!(
        index.hnsw().take_touched().contains(&0),
        "the insert after the snapshot reached the first group"
    );
    assert_unlisted_members_are_live(&second.image, &index);
    let target = doc_rows(false, &[(SECOND_GROUP + 50, 55)]);
    restored_into(&target, &second.image);
    let seeds = [55, 106, 3, 120];
    assert_eq!(nearest(&target, &seeds), nearest(&root, &seeds));
}

/// A snapshot dropped without its section (a checkpoint or a copy that
/// failed before it) ends the save it began, the bytes its list held in the
/// store's account until then, and the next checkpoint, which follows the
/// image before, and the next copy restore as the live index.
#[test]
fn a_snapshot_dropped_without_its_section_ends_its_save() {
    let no_mismatch = Vec::<(String, usize, usize)>::new();
    let (root, index) = docs(Build::Plain);
    let first = checkpoint(&root, None, 1);
    assert_eq!(root.account_mismatches(), no_mismatch);
    let snapshot = CheckpointSnapshot::take(&root, root.current_epoch(), None);
    assert!(index.hnsw().is_saving());
    insert(&root, 42, 4242);
    assert!(index.hnsw().saving_bytes() > 0, "the list is counted");
    assert_eq!(
        index.hnsw().saving_bytes(),
        index.hnsw().saving_walk_bytes()
    );
    assert_eq!(root.account_mismatches(), no_mismatch, "during the save");
    drop(snapshot);
    assert!(!index.hnsw().is_saving());
    assert_eq!(index.hnsw().saving_bytes(), 0);
    assert_eq!(root.account_mismatches(), no_mismatch, "after the save");
    let copy = CheckpointSnapshot::take_copy(&root, root.current_epoch(), None);
    assert!(index.hnsw().is_saving());
    insert(&root, 43, 4343);
    drop(copy);
    assert!(!index.hnsw().is_saving());
    assert_eq!(index.hnsw().saving_bytes(), 0);
    assert_eq!(
        root.account_mismatches(),
        no_mismatch,
        "after the copy's save"
    );
    insert(&root, 44, 4444);
    let third = checkpoint(&root, Some((image_id(1), &first.image)), 3);
    let (_, back, _) = restored(&third.image, Build::Plain);
    assert_eq!(content(&back), content(&index));
    let copy = Arc::new(CheckpointSnapshot::take_copy(
        &root,
        root.current_epoch(),
        None,
    ));
    let mut sink = Following::new(None);
    VectorIndexSection::from_snapshot(Arc::clone(&copy), record())
        .with_caps(CAPS)
        .write_to(&mut sink)
        .unwrap();
    drop(copy);
    let (_, back, _) = restored(&sink.image, Build::Plain);
    assert_eq!(content(&back), content(&index), "the next copy");
    assert_eq!(index.hnsw().saving_bytes(), 0);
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

/// No fit while a checkpoint saves the index (from its snapshot to its
/// section): a fit changes every code. The first insert after it fits, and
/// the next checkpoint writes every piece and the quantizer stream anew,
/// and the image reads back with codes.
#[test]
fn a_fit_after_the_epoch_writes_every_piece_and_the_quantizer() {
    let build = Build::Product { threshold: 100 };
    let (root, index) = docs(build);
    let fitted = || index.as_quantized().and_then(|q| q.code_length()).is_some();
    let first = checkpoint(&root, None, 1);
    assert!(!fitted(), "not fitted yet");
    let second = checkpoint_with(&root, Some((image_id(1), &first.image)), 2, || {
        for i in 0..20 {
            insert(&root, SECOND_GROUP + 40 + i, 200 + i);
        }
    });
    assert!(!fitted(), "no fit while the checkpoint saves the index");
    insert(&root, SECOND_GROUP + 60, 220);
    assert!(fitted(), "the first insert after it fits");
    let third = checkpoint(&root, Some((image_id(2), &second.image)), 3);
    assert!(third.reused.is_empty(), "{:?}", third.reused);
    assert_eq!(third.written_groups(), vec![0, 1]);
    assert_eq!(
        streams(&third.written),
        2,
        "the list stream and the quantizer stream"
    );
    let (_, restored, _) = restored(&third.image, build);
    assert!(
        restored
            .as_quantized()
            .and_then(|q| q.code_length())
            .is_some()
    );
}

/// Scalar quantization fits nothing at the vector where product does: the next checkpoint writes
/// the pieces it writes of a plain index, and the image reads back without codes.
#[test]
fn a_scalar_index_past_its_threshold_reuses_what_did_not_change() {
    // The 81st doc, after the first checkpoint, reaches the threshold.
    for build in [Build::Plain, Build::Scalar { threshold: 81 }] {
        let (root, index) = docs(build);
        let first = checkpoint(&root, None, 1);
        insert(&root, SECOND_GROUP + 40, 200);
        assert_eq!(index.len(), 81);
        let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
        assert_eq!(second.written_groups(), vec![1], "{build:?}");
        assert_eq!(streams(&second.written), 1, "{build:?}: the list stream");
        let (_, restored, _) = restored(&second.image, build);
        assert_eq!(content(&restored), content(&index), "{build:?}");
        let quantized = restored.as_quantized();
        assert_eq!(quantized.and_then(|q| q.code_length()), None, "{build:?}");
    }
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
    snapshot.written_as(&published(image_id(50))).unwrap();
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
    root.add_vector_index("Doc", "emb", Arc::clone(&index))
        .unwrap();
    let second = checkpoint(&root, Some((image_id(1), &first.image)), 2);
    let after = read_meta(&second.image).unwrap();
    assert!(second.reused.is_empty(), "{:?}", second.reused);
    assert_ne!(after.indexes[0].column, before.indexes[0].column);
    assert_eq!(after.next_column, before.next_column + 1);
    let restored = empty(Build::Plain, 6);
    read_vector_index(&second.image, &after.indexes[0], &restored, None).unwrap();
    assert_eq!(content(&restored), content(&index));
}

/// The rows of [`docs`] with the vectors of docs 1 to `set_docs` those of seeds 50 onwards,
/// in a store without an index.
fn docs_set(set_docs: u64) -> Arc<RowGroupStore> {
    let store = Arc::new(RowGroupStore::new());
    for i in 0..40 {
        insert(&store, 1 + i, if i < set_docs { 50 + i } else { i });
        insert(&store, SECOND_GROUP + i, 100 + i);
    }
    store
}

/// The image of a first checkpoint of [`docs`] while docs 1 to `set_docs` get new vectors.
fn window_image(set_docs: u64) -> Following<'static> {
    let (root, _) = docs(Build::Plain);
    checkpoint_with(&root, None, 1, || {
        for i in 0..set_docs {
            set(&root, 1 + i, 50 + i);
        }
    })
}

/// The ids of the eight docs nearest to `query` among the rows of [`docs_set`], by an exact
/// scan.
fn exact_ids(set_docs: u64, query: &[f32]) -> Vec<u64> {
    let rows: Vec<(NodeId, Vec<f32>)> = (0..40)
        .flat_map(|i| {
            let first = if i < set_docs { 50 + i } else { i };
            [(1 + i, first), (SECOND_GROUP + i, 100 + i)]
        })
        .map(|(id, seed)| {
            let Value::Vector(values) = vector(seed) else {
                unreachable!("a vector")
            };
            (NodeId::new(id), values.to_vec())
        })
        .collect();
    crate::index::vector::brute_force_knn(
        rows.iter().map(|(id, values)| (*id, values.as_slice())),
        query,
        8,
        DistanceMetric::Euclidean,
    )
    .into_iter()
    .map(|(id, _)| id.as_u64())
    .collect()
}

/// A build from the rows is cheaper than a restore past 2 listed nodes in 9 saved members.
#[test]
fn a_build_is_cheaper_past_two_listed_in_nine_members() {
    use crate::graph::rowgroup::index::vector::built_cheaper;
    assert!(!built_cheaper(0, 0));
    assert!(built_cheaper(1, 0));
    assert!(!built_cheaper(200, 900));
    assert!(built_cheaper(201, 900));
}

/// The restore takes an index whose section lists up to 2 in 9 of its members, and leaves
/// one that lists more to a build from the rows. Of two checkpoints whose windows set one
/// vector apart, the first lists just below the share and restores as an index whose links
/// lead to members, every member reachable, searches exact, the same at a second restore;
/// the second lists just above and leaves the store without the index.
#[test]
fn a_restore_lists_at_most_two_in_nine_members_and_a_build_takes_more() {
    let listed_of = |image: &Image| {
        let (meta, _, listed) = restored(image, Build::Plain);
        let members: u64 = meta.indexes[0].groups.iter().map(|(_, count)| count).sum();
        (u64::try_from(listed.len()).unwrap(), members)
    };
    let restores = |set_docs: u64, image: &Image| {
        let meta = read_meta(image).unwrap();
        docs_set(set_docs)
            .restore_vector_index(
                "Doc",
                "emb",
                Arc::new(empty(Build::Plain, 4)),
                image,
                &meta.indexes[0],
            )
            .unwrap()
    };
    let above = (1..=40)
        .find(|&set_docs| !restores(set_docs, &window_image(set_docs).image))
        .expect("a window past the share");
    let below = above - 1;
    assert!(below >= 1, "a window below the share lists some node");
    let (below_image, above_image) = (window_image(below), window_image(above));
    let ((below_listed, members), (above_listed, above_members)) =
        (listed_of(&below_image.image), listed_of(&above_image.image));
    assert_eq!(members, above_members);
    assert!(
        below_listed > 0 && below_listed * 9 <= members * 2 && above_listed * 9 > members * 2,
        "{below_listed} and {above_listed} listed of {members}"
    );

    let rows = docs_set(below);
    let index = restored_into(&rows, &below_image.image);
    let seeds = [3, 51, 106, 120];
    for (seed, found) in seeds.iter().zip(nearest(&rows, &seeds)) {
        let Value::Vector(query) = vector(*seed) else {
            unreachable!("a vector")
        };
        let ids: Vec<u64> = found.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, exact_ids(below, &query), "seed {seed}");
    }
    assert_eq!(
        content(&restored_into(&docs_set(below), &below_image.image)),
        content(&index),
        "the same image restores to the same index"
    );

    let rows = docs_set(above);
    assert!(!restores(above, &above_image.image));
    let meta = read_meta(&above_image.image).unwrap();
    assert!(
        !rows
            .restore_vector_index(
                "Doc",
                "emb",
                Arc::new(empty(Build::Plain, 4)),
                &above_image.image,
                &meta.indexes[0],
            )
            .unwrap()
    );
    assert!(rows.get_vector_index("Doc", "emb").is_none());
    assert_eq!(
        rows.account_mismatches(),
        Vec::<(String, usize, usize)>::new()
    );
}

/// A part of the rows on file while a restore runs is a bug: an open restores its indexes
/// before any part goes to the file (#713). The restore refuses with an internal error and
/// adds no index, so the open builds it from the rows, and that build answers as an index
/// built live. Doc 65,543's vector is set while the section is written, so it is listed, and
/// the label part of its group is on file: the removals read only versions and vectors, and
/// the restore meets the label when it takes the listed doc from the rows.
#[test]
fn a_restore_that_meets_a_part_on_file_refuses_and_the_build_answers() {
    use grafeo_common::storage::section::ChunkPlace;
    use grafeo_common::utils::error::Error;

    use crate::graph::rowgroup::residency::{ChunkRef, ChunkRefs, Installed};

    let (root, _) = docs(Build::Plain);
    let first = checkpoint(&root, None, 1);
    let second = checkpoint_with(&root, Some((image_id(1), &first.image)), 2, || {
        set(&root, SECOND_GROUP + 6, 106);
    });
    let (meta, _, listed) = restored(&second.image, Build::Plain);
    assert!(
        listed.contains(&NodeId::new(SECOND_GROUP + 6)),
        "{listed:?}"
    );

    let target = doc_rows(false, &[]);
    // A stand-in chunk: the restore never loads the part.
    let refs: ChunkRefs = smallvec::smallvec![ChunkRef {
        meta: ChunkMeta::meta(),
        place: ChunkPlace {
            offset: 4096,
            length: 8,
            crc: 1,
        },
    }];
    let label = target.inner.read().label_id("Doc").unwrap();
    let on_file = {
        let mut inner = target.inner.write();
        let part = inner
            .nodes
            .get_mut(&1)
            .unwrap()
            .labels
            .get_mut(&label)
            .unwrap();
        part.set_refs(refs.clone());
        part.evict().expect("the label part goes to the file")
    };
    let error = target
        .restore_vector_index(
            "Doc",
            "emb",
            Arc::new(empty(Build::Plain, 4)),
            &second.image,
            &meta.indexes[0],
        )
        .expect_err("the restore refuses");
    assert!(matches!(error, Error::Internal(_)), "{error}");
    assert!(target.inner.read().indexes.vector.is_empty(), "no index");

    {
        let mut inner = target.inner.write();
        let part = inner
            .nodes
            .get_mut(&1)
            .unwrap()
            .labels
            .get_mut(&label)
            .unwrap();
        assert!(matches!(part.install(&refs, on_file), Installed::Done));
    }
    target
        .add_vector_index("Doc", "emb", Arc::new(empty(Build::Plain, 4)))
        .unwrap();
    let seeds = [106, 3, 120];
    assert_eq!(
        nearest(&target, &seeds),
        nearest(&doc_rows(true, &[]), &seeds)
    );
}

/// A collect that takes a member out of a vector index mends its neighbours' links with their
/// vectors, in any group, and a collect never fetches (#713): while a group of the index holds
/// its versions on file, the row waits and the index keeps it. Once the part is back, the next
/// collect takes it out, and the index holds what a collect with every part in memory leaves.
#[test]
fn a_collected_member_waits_while_the_index_has_a_part_on_file() {
    use grafeo_common::storage::section::ChunkPlace;

    use crate::graph::rowgroup::residency::{ChunkRef, ChunkRefs, Installed};

    let deleted = NodeId::new(SECOND_GROUP + 3);
    let delete_and_collect = |root: &RowGroupStore| {
        root.collect(root.current_epoch());
        immediately(root, &DataOp::DeleteNode { id: deleted });
    };
    let (resident, resident_index) = docs(Build::Plain);
    delete_and_collect(&resident);
    resident.collect(resident.current_epoch());
    assert!(!resident_index.contains(deleted), "a collect takes it out");

    let (root, index) = docs(Build::Plain);
    delete_and_collect(&root);
    // A stand-in chunk: the collect never loads the part.
    let refs: ChunkRefs = smallvec::smallvec![ChunkRef {
        meta: ChunkMeta::meta(),
        place: ChunkPlace {
            offset: 4096,
            length: 8,
            crc: 1,
        },
    }];
    // Counted in `on_file` as an eviction counts it, and uncounted by the install as a load is.
    let versions = {
        let mut inner = root.inner.write();
        let part = &mut inner.nodes.get_mut(&0).unwrap().versions;
        part.set_refs(refs.clone());
        let versions = part
            .evict()
            .expect("the first group's versions go to the file");
        inner.on_file += 1;
        versions
    };
    root.collect(root.current_epoch());
    assert!(index.contains(deleted), "the row waits");

    let installed = {
        let mut inner = root.inner.write();
        inner.on_file -= 1;
        inner
            .nodes
            .get_mut(&0)
            .unwrap()
            .versions
            .install(&refs, versions)
    };
    assert_eq!(installed, Installed::Done);
    root.collect(root.current_epoch());
    assert!(
        !index.contains(deleted),
        "the row goes once the part is back"
    );
    assert_eq!(content(&index), content(&resident_index));
    let seeds = [3, 103, 120];
    assert_eq!(nearest(&root, &seeds), nearest(&resident, &seeds));
}

/// A reclamation whose first dead rows, more than a slice takes, wait for a part on file (their
/// removal from a vector index) ends, and takes out a dead row behind them: a row that waits
/// costs a slice nothing. Once the part is back, the next collect takes the rest.
#[test]
fn a_reclamation_ends_and_goes_past_rows_that_wait_for_a_part_on_file() {
    use grafeo_common::storage::section::ChunkPlace;

    use crate::graph::rowgroup::residency::{ChunkRef, ChunkRefs, Installed};
    use crate::graph::rowgroup::{ReclaimBudget, ReclaimCause};

    let (root, index) = docs(Build::Plain);
    // More docs than a slice takes, then a note behind them, all in the second group.
    let waiting: Vec<u64> = (0..4_097).map(|i| SECOND_GROUP + 40 + i).collect();
    for &id in &waiting {
        insert(&root, id, 200 + id % 1_000);
    }
    let note = SECOND_GROUP + 40 + 4_097;
    immediately(
        &root,
        &DataOp::CreateNode {
            id: NodeId::new(note),
            labels: labels(&["Note"]),
            properties: properties(&[("text", Value::from("Gilfoyle's server notes"))]),
        },
    );
    root.collect(root.current_epoch());
    for &id in waiting.iter().chain([&note]) {
        immediately(
            &root,
            &DataOp::DeleteNode {
                id: NodeId::new(id),
            },
        );
    }
    // A stand-in chunk: the collect never loads the part.
    let refs: ChunkRefs = smallvec::smallvec![ChunkRef {
        meta: ChunkMeta::meta(),
        place: ChunkPlace {
            offset: 4096,
            length: 8,
            crc: 1,
        },
    }];
    let versions = {
        let mut inner = root.inner.write();
        let part = &mut inner.nodes.get_mut(&0).unwrap().versions;
        part.set_refs(refs.clone());
        let versions = part
            .evict()
            .expect("the first group's versions go to the file");
        inner.on_file += 1;
        versions
    };
    root.collect(root.current_epoch());
    assert_eq!(
        root.waiting_rows(),
        (4_097, 0),
        "the docs wait, the note went"
    );
    assert!(waiting.iter().all(|&id| index.contains(NodeId::new(id))));
    root.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
    assert_eq!(
        root.waiting_rows(),
        (4_097, 0),
        "an explicit reclamation ends too"
    );

    let installed = {
        let mut inner = root.inner.write();
        inner.on_file -= 1;
        inner
            .nodes
            .get_mut(&0)
            .unwrap()
            .versions
            .install(&refs, versions)
    };
    assert_eq!(installed, Installed::Done);
    root.collect(root.current_epoch());
    assert_eq!(
        root.waiting_rows(),
        (0, 0),
        "every doc goes once the part is back"
    );
    assert!(waiting.iter().all(|&id| !index.contains(NodeId::new(id))));
}

/// Each piece and stream a restore fetches counts against the memory account
/// while it decodes (#711): with the fetched bytes held, the manager holds at
/// least their length more than before the restore, for the listed nodes,
/// the quantizer of a quantized build and the pieces of both row groups, and
/// nothing more once it ends.
#[cfg(feature = "testing-residency")]
#[test]
fn a_restore_counts_each_fetch_against_the_account_while_it_decodes() {
    use std::cell::RefCell;
    use std::rc::Rc;

    use grafeo_common::memory::buffer::BufferManager;
    use grafeo_common::testing::residency;

    for build in BUILDS {
        let (root, index) = docs(build);
        let image = checkpoint(&root, None, 1).image;
        let meta = read_meta(&image).unwrap();
        let manager = BufferManager::with_budget(64 << 20);
        let before = manager.allocated();
        // Each fetch's length and the account while it decodes.
        let seen = Rc::new(RefCell::new(Vec::new()));
        residency::while_restores_decode({
            let (seen, manager) = (Rc::clone(&seen), Arc::clone(&manager));
            move |length| seen.borrow_mut().push((length, manager.allocated()))
        });
        let restored = empty(build, 4);
        let result = read_vector_index(&image, &meta.indexes[0], &restored, Some(&manager));
        residency::disarm_while_restores_decode();
        result.unwrap();
        let seen = seen.take();
        // The listed nodes, the quantizer of a quantized build, and the pieces
        // (cut by bytes: at least one per row group).
        let streams = if matches!(build, Build::Plain) { 1 } else { 2 };
        assert!(seen.len() >= streams + 2, "{build:?}: {seen:?}");
        for (length, held) in seen {
            assert!(length > 0, "{build:?}: an empty fetch");
            assert!(
                held >= before + length,
                "{build:?}: {held} bytes held while a fetch of {length} decodes, from {before}"
            );
        }
        assert_eq!(
            manager.allocated(),
            before,
            "{build:?}: the grants outlive the restore"
        );
        assert_eq!(content(&restored), content(&index), "{build:?}");
    }
}
