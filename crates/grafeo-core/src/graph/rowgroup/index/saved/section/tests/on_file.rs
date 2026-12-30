//! A vector index whose saved form stays in the database file until its first use: what an open
//! and the writes before that use read of it, what the first use then holds, what a checkpoint,
//! a copy and `compact()` do with it meanwhile, and what a file that does not read leaves.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use grafeo_common::memory::buffer::BufferManager;
use grafeo_common::storage::section::ChunkPlace;
use grafeo_common::storage::{ChunkFetch, PublishedImage, SectionType};
use grafeo_common::utils::error::Error;
use parking_lot::Mutex;

use super::*;
use crate::graph::rowgroup::index::saved::tests::with_scalar_codes;
use crate::graph::rowgroup::index::saved::{holds_scalar_codes, read_listed};
use crate::graph::rowgroup::index::slots::{Kind, Step, assert_writes_get_turns, hooked};
use crate::graph::rowgroup::section::{
    LPG_SECTION_VERSION, RowGroupStoreSection, write_lpg_snapshot,
};
use crate::graph::rowgroup::{IndexNotice, IndexSearch};
use crate::index::vector::ScalarQuantizer;

/// What a section's chunks are and where each is.
type Placed = Vec<(ChunkMeta, ChunkPlace)>;

/// What runs before a read, once.
type BeforeRead = Box<dyn FnOnce() + Send>;

/// A database file in memory, which keeps the pages of its active image alone.
#[derive(Default)]
struct File {
    pages: Mutex<Pages>,
    /// How many chunks of saved vector indexes were read, the section's metadata aside.
    reads: AtomicUsize,
    /// What each of those reads fails with, from the one with this number on.
    fault: Mutex<Option<(usize, fn() -> Error)>>,
    /// Runs before the read with this number, with nothing locked.
    before_read: Mutex<Option<(usize, BeforeRead)>>,
    /// What the stores opened from it told the database of their indexes.
    notices: Mutex<Vec<String>>,
}

#[derive(Default)]
struct Pages {
    bytes: BTreeMap<u64, Bytes>,
    next: u64,
    /// The iteration of the active image; 0 without one.
    iteration: u64,
    lpg: Placed,
    vectors: Placed,
}

impl File {
    fn page(&self, place: ChunkPlace) -> Result<Bytes> {
        let pages = self.pages.lock();
        let page = pages.bytes.get(&place.offset).cloned();
        page.ok_or_else(|| Error::corruption("another image took its page").at(place.offset))
    }

    fn placed(&self, section: SectionType) -> Placed {
        let pages = self.pages.lock();
        match section {
            SectionType::LpgStore => pages.lpg.clone(),
            _ => pages.vectors.clone(),
        }
    }

    /// The section of the active image.
    fn section(self: &Arc<Self>, section: SectionType) -> Stored {
        let (metas, places) = self.placed(section).into_iter().unzip();
        Stored {
            file: Arc::clone(self),
            section,
            metas,
            places,
        }
    }

    fn reads(&self) -> usize {
        self.reads.load(Ordering::Relaxed)
    }

    /// Counts a read of a chunk of a saved vector index, which fails as a test says.
    fn read_index_chunk(&self) -> Result<()> {
        let number = self.reads.fetch_add(1, Ordering::Relaxed);
        let hook = self.before_read.lock().take_if(|(at, _)| *at == number);
        if let Some((_, hook)) = hook {
            hook();
        }
        match *self.fault.lock() {
            Some((from, error)) if number >= from => Err(error()),
            _ => Ok(()),
        }
    }

    /// Makes every read of a saved vector index fail from the one after the next `skipped` on.
    fn fail_after(&self, skipped: usize, fault: fn() -> Error) {
        *self.fault.lock() = Some((self.reads() + skipped, fault));
    }

    fn read_again(&self) {
        *self.fault.lock() = None;
    }

    /// Runs `hook` before the read after the next `skipped`.
    fn before_read(&self, skipped: usize, hook: impl FnOnce() + Send + 'static) {
        *self.before_read.lock() = Some((self.reads() + skipped, Box::new(hook)));
    }

    /// Overwrites chunk `at` of the active image's vector indexes.
    fn spoil(&self, at: usize) {
        let mut pages = self.pages.lock();
        let place = pages.vectors[at].1;
        let length = usize::try_from(place.length).expect("a small chunk");
        pages
            .bytes
            .insert(place.offset, Bytes::from(vec![0xff; length]));
    }

    fn notices(&self) -> Vec<String> {
        self.notices.lock().clone()
    }

    /// The rows the first saved index of the active image lists.
    fn listed(self: &Arc<Self>) -> Vec<NodeId> {
        let section = self.section(SectionType::VectorStore);
        let meta = read_meta(&section).unwrap();
        read_listed(&section, &meta.indexes[0], None).unwrap()
    }

    /// Where the chunks the first saved index is restored from are in the section of the active
    /// image: its pieces and its quantizer, not its list.
    fn graph_chunks(self: &Arc<Self>) -> Vec<usize> {
        let section = self.section(SectionType::VectorStore);
        let meta = read_meta(&section).unwrap();
        let chunks = section.metas.iter().enumerate();
        let own = chunks.filter(|(_, chunk)| meta.indexes[0].owns(chunk));
        own.map(|(at, _)| at).collect()
    }

    /// Makes the scalar indexes of the active image, those of `root` and its named graphs, what
    /// 0.6.4 wrote of them once their quantizers were fitted.
    fn write_scalar_codes(self: &Arc<Self>, root: &Arc<RowGroupStore>) {
        let section = self.section(SectionType::VectorStore);
        let meta = read_meta(&section).unwrap();
        for graph in graphs(root) {
            let latest = ReadView::latest();
            let vector = |id| match graph.node_property(id, "emb", latest).unwrap() {
                Some(Value::Vector(vector)) => vector,
                other => panic!("{other:?}"),
            };
            let ids = graph.nodes_by_label("Doc", latest).unwrap();
            let vectors: Vec<Arc<[f32]>> = ids.iter().map(|&id| vector(id)).collect();
            let quantizer =
                ScalarQuantizer::train(&vectors.iter().map(AsRef::as_ref).collect::<Vec<_>>());
            let mut own = meta.indexes.iter();
            let own = own
                .find(|index| index.graph_id == graph.graph_id())
                .unwrap();
            let mut pages = self.pages.lock();
            for (at, chunk) in section.metas.iter().enumerate() {
                if own.owns(chunk) {
                    let offset = section.places[at].offset;
                    let old = with_scalar_codes(chunk, &pages.bytes[&offset], &quantizer, vector);
                    pages.vectors[at].1.length = old.len() as u64;
                    pages.bytes.insert(offset, old);
                }
            }
        }
    }

    /// Whether each saved index of the active image has scalar codes.
    fn scalar_codes(self: &Arc<Self>) -> Vec<bool> {
        let section = self.section(SectionType::VectorStore);
        let meta = read_meta(&section).unwrap();
        let indexes = meta.indexes.iter();
        indexes
            .map(|index| holds_scalar_codes(&section, index).unwrap())
            .collect()
    }

    /// How many vector indexes the active image holds.
    fn saved_indexes(self: &Arc<Self>) -> usize {
        let section = self.section(SectionType::VectorStore);
        read_meta(&section).unwrap().indexes.len()
    }
}

impl ChunkFetch for File {
    fn fetch(&self, section: SectionType, _: &ChunkMeta, place: ChunkPlace) -> Result<Bytes> {
        if section == SectionType::VectorStore {
            self.read_index_chunk()?;
        }
        self.page(place)
    }

    fn in_file(&self, error: Error) -> Error {
        error.in_file(Path::new("pied-piper.grafeo"))
    }
}

/// A section of an image of a [`File`], as an open and the next checkpoint read it.
struct Stored {
    file: Arc<File>,
    section: SectionType,
    metas: Vec<ChunkMeta>,
    places: Vec<ChunkPlace>,
}

impl SectionSource for Stored {
    fn chunks(&self) -> &[ChunkMeta] {
        &self.metas
    }

    fn fetch(&self, index: usize) -> Result<Bytes> {
        if self.section == SectionType::VectorStore && self.metas[index].kind != ChunkKind::Meta {
            self.file.read_index_chunk()?;
        }
        self.file.page(self.places[index])
    }

    fn stored_length(&self, index: usize) -> Result<u64> {
        Ok(self.places[index].length)
    }

    fn section_version(&self) -> u8 {
        match self.section {
            SectionType::LpgStore => LPG_SECTION_VERSION,
            _ => VECTOR_INDEX_SECTION_VERSION,
        }
    }

    fn place(&self, index: usize) -> Option<ChunkPlace> {
        self.places.get(index).copied()
    }
}

/// A section of the next image of a [`File`], as its checkpoint writes it.
struct Next {
    file: Arc<File>,
    previous: Option<(ImageId, Stored)>,
    placed: Placed,
    written: Vec<ChunkMeta>,
    reused: Vec<ChunkMeta>,
}

impl Next {
    fn of(file: &Arc<File>, section: SectionType) -> Self {
        let iteration = file.pages.lock().iteration;
        Self {
            file: Arc::clone(file),
            previous: (iteration > 0).then(|| (image_id(iteration), file.section(section))),
            placed: Vec::new(),
            written: Vec::new(),
            reused: Vec::new(),
        }
    }

    /// The pieces written anew.
    fn pieces(&self) -> usize {
        let pieces = self.written.iter();
        pieces.filter(|meta| meta.kind == ChunkKind::Column).count()
    }
}

impl SectionSink for Next {
    fn write_chunk(&mut self, meta: ChunkMeta, bytes: &[u8]) -> Result<()> {
        let mut pages = self.file.pages.lock();
        let place = ChunkPlace {
            offset: pages.next,
            length: bytes.len() as u64,
            crc: 0,
        };
        pages.next += 1;
        pages
            .bytes
            .insert(place.offset, Bytes::copy_from_slice(bytes));
        self.placed.push((meta, place));
        self.written.push(meta);
        Ok(())
    }

    fn previous(&self) -> Option<(ImageId, &dyn SectionSource)> {
        self.previous
            .as_ref()
            .map(|(image, stored)| (*image, stored as &dyn SectionSource))
    }

    fn reuse_chunk(&mut self, index: usize) -> Result<()> {
        let (_, previous) = self.previous.as_ref().expect("an image before this one");
        self.placed
            .push((previous.metas[index], previous.places[index]));
        self.reused.push(previous.metas[index]);
        Ok(())
    }
}

/// Checkpoints `store` into `file`, which frees the pages the new image does not hold, and runs
/// `between` after the snapshot. Returns what it wrote of the vector indexes.
fn save_with(file: &Arc<File>, store: &Arc<RowGroupStore>, between: impl FnOnce()) -> Next {
    let snapshot = CheckpointSnapshot::take(store, store.latest_epoch(), None);
    write_image(file, snapshot, true, between)
}

fn save(file: &Arc<File>, store: &Arc<RowGroupStore>) -> Next {
    save_with(file, store, || {})
}

/// Writes `snapshot`, a checkpoint's or a copy's, as the next image of `file`, following the one
/// before when `follows`.
fn write_image(
    file: &Arc<File>,
    snapshot: CheckpointSnapshot,
    follows: bool,
    between: impl FnOnce(),
) -> Next {
    let snapshot = Arc::new(snapshot);
    between();
    let next = |section| {
        let mut next = Next::of(file, section);
        next.previous.take_if(|_| !follows);
        next
    };
    let mut lpg = next(SectionType::LpgStore);
    write_lpg_snapshot(&snapshot, ChunkCaps::DEFAULT, &mut lpg).unwrap();
    let mut vectors = next(SectionType::VectorStore);
    VectorIndexSection::from_snapshot(Arc::clone(&snapshot), record())
        .with_caps(CAPS)
        .write_to(&mut vectors)
        .unwrap();
    let image = {
        let mut pages = file.pages.lock();
        pages.iteration += 1;
        pages.lpg.clone_from(&lpg.placed);
        pages.vectors.clone_from(&vectors.placed);
        image_id(pages.iteration)
    };
    snapshot
        .written_as(&PublishedImage {
            image,
            chunks: &|section| file.placed(section),
        })
        .unwrap();
    let mut pages = file.pages.lock();
    let kept: Vec<u64> = [&lpg.placed, &vectors.placed]
        .into_iter()
        .flatten()
        .map(|(_, place)| place.offset)
        .collect();
    pages.bytes.retain(|offset, _| kept.contains(offset));
    drop(pages);
    vectors
}

/// Every graph of `root`, the default graph first.
fn graphs(root: &Arc<RowGroupStore>) -> Vec<Arc<RowGroupStore>> {
    let named = root.graph_names().into_iter();
    let named = named.map(|name| root.graph(&name).expect("a named graph"));
    std::iter::once(Arc::clone(root)).chain(named).collect()
}

/// Opens `file` as a database does, its vector indexes, each made by `empty`, declared with their
/// saved forms, or without when the list of one does not read, which is among the notices then.
fn open_with(file: &Arc<File>, empty: impl Fn() -> VectorIndexKind) -> Arc<RowGroupStore> {
    let store = Arc::new(RowGroupStore::new());
    RowGroupStoreSection::new(Arc::clone(&store))
        .read_from(&file.section(SectionType::LpgStore))
        .unwrap();
    store.attach_memory(BufferManager::with_budget(64 << 20));
    store.attach_files(Arc::clone(file) as Arc<dyn ChunkFetch>);
    store.attach_index_notice(Arc::new({
        let file = Arc::clone(file);
        move |notice: IndexNotice<'_>| {
            file.notices.lock().push(match notice {
                IndexNotice::Built => "built".to_string(),
                IndexNotice::Unusable { index, error } => format!("{index}: {error}"),
                IndexNotice::LeftOut { index, error } => format!("left out {index}: {error}"),
            });
        }
    }));
    let image = image_id(file.pages.lock().iteration);
    let vectors = file.section(SectionType::VectorStore);
    let meta = read_meta(&vectors).unwrap();
    for graph in graphs(&store) {
        graph.set_checkpoint_baseline(image);
        let own = meta.indexes.iter();
        for index in own.filter(|index| index.graph_id == graph.graph_id()) {
            match graph.declare_saved_vector_index("Doc", "emb", empty(), &vectors, index) {
                Ok(back) => assert!(back.is_none(), "the file holds it"),
                Err(error) => {
                    file.notices.lock().push(format!("at the open: {error}"));
                    graph.declare_vector_index("Doc", "emb", empty());
                }
            }
        }
    }
    store
}

fn open(file: &Arc<File>, build: Build) -> Arc<RowGroupStore> {
    open_with(file, || empty(build, 4))
}

/// [`docs`] in a file, and their index.
fn docs_file(build: Build) -> (Arc<File>, Arc<VectorIndexKind>) {
    let (root, index) = docs(build);
    let file = Arc::default();
    save(&file, &root);
    (file, index)
}

/// Whether the index of `store` waits for its first use.
fn waits(store: &RowGroupStore) -> bool {
    let inner = store.inner.read();
    inner.indexes.has_slot_on(Kind::Vector, Some("Doc"), "emb")
}

/// The first uses of an index begun, and those that failed.
fn builds(store: &RowGroupStore) -> [u64; 2] {
    [
        store.residency.index_builds.load(Ordering::Relaxed),
        store.residency.index_builds_failed.load(Ordering::Relaxed),
    ]
}

/// The docs a search for every one finds, ascending; `None` without an index.
fn searched(store: &RowGroupStore) -> Result<Option<Vec<NodeId>>> {
    let Value::Vector(query) = vector(3) else {
        unreachable!("a vector")
    };
    // A beam wider than the index, so the search goes wherever the links lead.
    let search = IndexSearch {
        k: 1000,
        ef: Some(1000),
        allowed: None,
    };
    let found = store.vector_index_search_at("Doc", "emb", &query, search, ReadView::latest())?;
    Ok(found.map(|found| {
        let mut ids: Vec<NodeId> = found.into_iter().map(|(id, _)| id).collect();
        ids.sort_unstable();
        ids
    }))
}

fn assert_accounted(store: &RowGroupStore, case: &str) {
    assert_eq!(
        store.account_mismatches(),
        Vec::<(String, usize, usize)>::new(),
        "{case}"
    );
    let walked = format!("{:?}", store.memory_breakdown().1);
    assert_eq!(
        format!("{:?}", store.counted_breakdown().1),
        walked,
        "{case}"
    );
}

/// Asserts that a search finds every doc the rows have a vector of, and that the index holds
/// those alone, each under its vector, every link leading to a member and every member reachable.
fn assert_holds_the_rows(store: &RowGroupStore, case: &str) {
    let latest = ReadView::latest();
    let mut rows = Vec::new();
    for id in store.nodes_by_label("Doc", latest).unwrap() {
        if let Some(Value::Vector(vector)) = store.node_property(id, "emb", latest).unwrap() {
            rows.push((id, vector));
        }
    }
    rows.sort_unstable_by_key(|(id, _)| *id);
    let ids: Vec<NodeId> = rows.iter().map(|(id, _)| *id).collect();
    let found = searched(store).unwrap_or_else(|error| panic!("{case}: {error}"));
    assert_eq!(found.expect("an index"), ids, "{case}: found");
    let index = store.get_vector_index("Doc", "emb").unwrap();
    assert_eq!(index.hnsw().member_ids(), ids, "{case}: members");
    for (id, vector) in &rows {
        assert!(
            index.hnsw().holds_vector(*id, vector),
            "{case}: {id:?} under another vector"
        );
    }
    assert_eq!(index.hnsw().first_broken_link(), None, "{case}");
    assert_eq!(index.hnsw().first_unreachable(), None, "{case}");
    assert_accounted(store, case);
}

/// An open reads the list of a saved vector index alone. The first search restores it as it was
/// saved, with no row entered, reading each other chunk once, and the next checkpoint reuses every
/// piece of it.
#[test]
fn the_first_search_restores_an_index_the_open_left_on_file() {
    for build in BUILDS {
        let (file, kept) = docs_file(build);
        let store = open(&file, build);
        assert!(store.has_vector_index_on("emb"), "{build:?}");
        assert_accounted(&store, "on file");
        assert_eq!((file.reads(), builds(&store)), (1, [0, 0]), "{build:?}");
        assert!(waits(&store));

        assert_holds_the_rows(&store, &format!("{build:?}"));
        let restored = store.get_vector_index("Doc", "emb").unwrap();
        assert_eq!(content(&restored), content(&kept), "{build:?}");
        let reads = file.reads();
        assert_eq!(reads, 1 + file.graph_chunks().len(), "{build:?}");
        searched(&store).unwrap();
        assert_eq!(file.reads(), reads, "{build:?}: read once");
        assert_eq!(builds(&store), [1, 0], "{build:?}");
        assert!(!waits(&store));
        assert_eq!(file.notices(), Vec::<String>::new(), "{build:?}");

        let next = save(&file, &store);
        assert_eq!(next.pieces(), 0, "{build:?}: every piece is reused");
        assert_holds_the_rows(&open(&file, build), &format!("{build:?}, the next image"));
    }
}

/// A form no reader can come back to is refused, and the caller has its index back: one of an
/// image in memory, and any in a store without a file.
#[test]
fn a_form_that_cannot_be_read_later_is_refused() {
    let (root, _) = docs(Build::Plain);
    let in_memory = checkpoint(&root, None, 1).image;
    let (file, _) = docs_file(Build::Plain);
    let on_file = file.section(SectionType::VectorStore);
    let with_file = RowGroupStore::new();
    with_file.attach_files(Arc::clone(&file) as Arc<dyn ChunkFetch>);
    let cases: [(RowGroupStore, &dyn SectionSource); 2] =
        [(with_file, &in_memory), (RowGroupStore::new(), &on_file)];
    for (store, source) in cases {
        let meta = read_meta(source).unwrap();
        let index = empty(Build::Plain, 4);
        let saved = &meta.indexes[0];
        let back = store.declare_saved_vector_index("Doc", "emb", index, source, saved);
        assert!(back.unwrap().is_some_and(|index| index.is_empty()));
        assert!(!store.has_vector_index_on("emb"));
        assert_accounted(&store, "refused");
    }
}

/// A write of any kind before the first use, rolled back or not, reads nothing of the index, and
/// the first use holds what the rows hold after it.
#[test]
fn the_writes_before_the_first_use_are_in_the_restored_index() {
    for build in BUILDS {
        let (file, kept) = docs_file(build);
        for (name, write) in write_paths(one_level_doc(&kept)) {
            let case = format!("{build:?}, {name}");
            let store = open(&file, build);
            let before = file.reads();
            write(&store);
            assert_eq!(file.reads(), before, "{case}: read by the write");
            assert!(waits(&store), "{case}");
            assert_accounted(&store, &case);

            assert_holds_the_rows(&store, &case);
            assert_eq!(builds(&store), [1, 0], "{case}");
            assert_eq!(file.notices(), Vec::<String>::new(), "{case}: restored");
        }
    }
}

/// A checkpoint before the first use reads nothing of a saved graph, so it succeeds while none of
/// it reads, and writes a new list alone, with the rows changed since; every piece stays where it
/// is. Once the file reads again the index is restored from that image, in the store that wrote
/// it, after another such checkpoint too, and in the next open.
#[test]
fn a_checkpoint_before_the_first_use_keeps_the_saved_graph() {
    for build in BUILDS {
        let (file, _) = docs_file(build);
        let store = open(&file, build);
        file.fail_after(0, || std::io::Error::other("the disk went away").into());
        for (round, doc) in [5, SECOND_GROUP + 5].into_iter().enumerate() {
            let case = format!("{build:?}, checkpoint {round}");
            set(&store, doc, 60 + doc % 7);
            let next = save(&file, &store);
            assert_eq!(file.reads(), 1, "{case}: the list at the open alone");
            let written: Vec<ChunkKind> = next.written.iter().map(|meta| meta.kind).collect();
            assert_eq!(written, [ChunkKind::Stream, ChunkKind::Meta], "{case}");
            assert_eq!(next.reused.len(), file.graph_chunks().len(), "{case}");
            assert!(waits(&store), "{case}");
            assert_accounted(&store, &case);
        }
        file.read_again();
        let changed = [5, SECOND_GROUP + 5].map(NodeId::new);
        assert_eq!(file.listed(), changed, "{build:?}");

        for (case, store) in [("itself", store), ("reopened", open(&file, build))] {
            let case = format!("{build:?}, {case}");
            assert_holds_the_rows(&store, &case);
            assert_eq!(builds(&store), [1, 0], "{case}");
        }
        assert_eq!(file.notices(), Vec::<String>::new(), "{build:?}");
    }
}

/// A doc whose row the new image does not hold is in its list, wherever the delete of it is when
/// the checkpoint takes its snapshot: made, collected, waiting for its reclamation, or collected
/// while the image is written. One deleted after the snapshot is a row of the image still.
#[test]
fn a_doc_deleted_before_the_first_use_is_listed() {
    type Moment<'a> = &'a dyn Fn(&RowGroupStore);
    let deleted = NodeId::new(7);
    let delete = |store: &RowGroupStore| immediately(store, &DataOp::DeleteNode { id: deleted });
    let collect = |store: &RowGroupStore| {
        store.collect(store.current_epoch());
    };
    let nothing: Moment<'_> = &|_| {};
    let both: Moment<'_> = &|store| {
        delete(store);
        collect(store);
    };
    let waiting: Moment<'_> = &|store| {
        store.set_reclaim_limit(usize::MAX);
        both(store);
        assert_eq!(store.waiting_rows().0, 1);
    };
    // What happens before the snapshot and after it, and whether the doc is listed.
    let cases: [(&str, Moment<'_>, Moment<'_>, bool); 5] = [
        ("deleted", &delete, nothing, true),
        ("collected", both, nothing, true),
        ("waiting", waiting, nothing, true),
        ("collected while it is written", &delete, &collect, true),
        ("deleted while it is written", nothing, &delete, false),
    ];
    for build in BUILDS {
        for (name, before, after, listed) in cases {
            let case = format!("{build:?}, {name}");
            let (file, _) = docs_file(build);
            let store = open(&file, build);
            before(&store);
            save_with(&file, &store, || after(&store));
            assert_eq!(file.listed().contains(&deleted), listed, "{case}");

            let reopened = open(&file, build);
            assert_holds_the_rows(&reopened, &case);
            let index = reopened.get_vector_index("Doc", "emb").unwrap();
            assert_eq!(index.contains(deleted), !listed, "{case}");
        }
    }
}

/// A copy into another file copies the chunks of a saved graph, under the columns the copy gives
/// it, with the rows changed since in its list, and leaves the index of the store where it is.
#[test]
fn a_copy_before_the_first_use_copies_the_saved_graph() {
    for build in BUILDS {
        // An index made again with more links has another column than the copy gives it.
        let (root, _) = docs(build);
        let file: Arc<File> = Arc::default();
        save(&file, &root);
        assert!(root.remove_vector_index("Doc", "emb"));
        let index = Arc::new(empty(build, 6));
        root.add_vector_index("Doc", "emb", index).unwrap();
        save(&file, &root);
        let column = |file: &Arc<File>| {
            let meta = read_meta(&file.section(SectionType::VectorStore)).unwrap();
            meta.indexes[0].column
        };
        assert_ne!(column(&file), 0);

        let store = open_with(&file, || empty(build, 6));
        set(&store, 5, 65);
        let copy: Arc<File> = Arc::default();
        let snapshot = CheckpointSnapshot::take_copy(&store, store.current_epoch(), None);
        let written = write_image(&copy, snapshot, true, || {});
        assert!(written.reused.is_empty(), "{build:?}");
        assert_eq!(column(&copy), 0, "{build:?}");
        assert_eq!(copy.listed(), [NodeId::new(5)], "{build:?}");

        let copied = open_with(&copy, || empty(build, 6));
        for (case, store) in [("the copy", copied), ("the store", store)] {
            let case = format!("{build:?}, {case}");
            assert_holds_the_rows(&store, &case);
            assert_eq!(builds(&store), [1, 0], "{case}");
        }
        assert_eq!(file.notices(), Vec::<String>::new(), "{build:?}");
        assert_eq!(copy.notices(), Vec::<String>::new(), "{build:?}");
    }
}

/// A copy of a saved graph that does not read, in any of its chunks, is without it, and the
/// database is told once, with the index, and the file when it is damaged; the first use in the
/// copy builds the index from its rows. The store still restores its own once the file reads again.
#[test]
fn a_copy_is_without_a_saved_graph_that_does_not_read() {
    let faults: [(fn() -> Error, &str); 2] = [
        (
            || std::io::Error::other("the disk went away").into(),
            "the disk went away",
        ),
        (
            || Error::corruption("a checksum differs"),
            "pied-piper.grafeo",
        ),
    ];
    for (build, (fault, names)) in BUILDS.into_iter().flat_map(|b| faults.map(|f| (b, f))) {
        let (file, _) = docs_file(build);
        for read in 0..file.graph_chunks().len() {
            let case = format!("{build:?}, read {read}: {}", fault());
            let store = open(&file, build);
            set(&store, 5, 65);
            file.fail_after(read, fault);
            let copy: Arc<File> = Arc::default();
            let snapshot = CheckpointSnapshot::take_copy(&store, store.current_epoch(), None);
            let written = write_image(&copy, snapshot, true, || {});
            file.read_again();
            let written: Vec<ChunkKind> = written.written.iter().map(|meta| meta.kind).collect();
            assert_eq!(written, [ChunkKind::Meta], "{case}");
            assert_eq!(copy.saved_indexes(), 0, "{case}");
            let notices = std::mem::take(&mut *file.notices.lock());
            assert_eq!(notices.len(), 1, "{case}: {notices:?}");
            for part in ["left out :Doc(emb)", names] {
                assert!(notices[0].contains(part), "{case}: {notices:?}");
            }

            assert!(waits(&store), "{case}");
            assert_holds_the_rows(&store, &case);
            assert_eq!(file.notices(), Vec::<String>::new(), "{case}: restored");
            let copied = open(&copy, build);
            copied.declare_vector_index("Doc", "emb", empty(build, 4));
            assert_holds_the_rows(&copied, &format!("{case}, the copy"));
            assert_eq!(copy.notices(), ["built"], "{case}");
        }
    }
}

/// An index whose list does not read at the open, for damage or another reason, is declared
/// without its saved graph, and its first use builds it from the rows. The file keeps the graph
/// until the next checkpoint, so an open once the list reads again restores it.
#[test]
fn an_index_whose_list_does_not_read_at_the_open_waits_without_its_graph() {
    let faults: [fn() -> Error; 2] = [
        || std::io::Error::other("the disk went away").into(),
        || Error::corruption("a checksum differs"),
    ];
    for build in BUILDS {
        for fault in faults {
            let case = format!("{build:?}, {}", fault());
            let (file, kept) = docs_file(build);
            file.fail_after(0, fault);
            let store = open(&file, build);
            file.read_again();
            assert!(waits(&store), "{case}");
            let notices = file.notices();
            assert!(
                matches!(&notices[..], [one] if one.starts_with("at the open")),
                "{case}: {notices:?}"
            );
            let reads = file.reads();
            assert_holds_the_rows(&store, &case);
            assert_eq!(file.reads(), reads, "{case}: no form to read");
            assert_eq!(file.notices()[1..], ["built"], "{case}");

            let reopened = open(&file, build);
            assert_holds_the_rows(&reopened, &case);
            let restored = reopened.get_vector_index("Doc", "emb").unwrap();
            assert_eq!(content(&restored), content(&kept), "{case}");
            assert_eq!(file.notices().len(), 2, "{case}: restored");
        }
    }
}

/// A saved graph that is damaged, in any of its chunks, as a read finds it or as its bytes
/// decode, is built from the rows in the same first use. The database is told once, with the
/// index and the file, and the next checkpoint writes the index anew.
#[test]
fn a_damaged_saved_graph_is_built_from_the_rows() {
    let damage = || Error::corruption("a checksum differs");
    for build in BUILDS {
        for (read, at) in docs_file(build).0.graph_chunks().into_iter().enumerate() {
            for decodes in [false, true] {
                let case = format!("{build:?}, chunk {at}, read: {decodes}");
                let (file, _) = docs_file(build);
                let chunk = file.section(SectionType::VectorStore).metas[at];
                // The centroids past the first chunk of a product quantizer decode to others, so
                // only the read's checksum tells of them.
                if decodes && chunk.kind == ChunkKind::Stream && chunk.row_start != 0 {
                    continue;
                }
                let store = open(&file, build);
                set(&store, 5, 65);
                if decodes {
                    file.spoil(at);
                } else {
                    file.fail_after(read, damage);
                }
                assert_holds_the_rows(&store, &case);
                assert_eq!(builds(&store), [1, 0], "{case}: one attempt");
                let notices = file.notices();
                assert_eq!(notices.len(), 2, "{case}: {notices:?}");
                for part in [":Doc(emb)", "pied-piper.grafeo"] {
                    assert!(notices[0].contains(part), "{case}: {notices:?}");
                }
                assert_eq!(notices[1], "built", "{case}");

                let next = save(&file, &store);
                assert!(next.pieces() > 0, "{case}: written anew");
                file.read_again();
                let reopened = open(&file, build);
                assert_holds_the_rows(&reopened, &case);
                assert_eq!(file.notices().len(), 2, "{case}: restored");
            }
        }
    }
}

/// A read that fails for a reason other than damage (the disk, a missing chunk) fails the search
/// with that error, and the saved graph stays for the next one, which restores it. Nothing is
/// built, and the database is told nothing.
#[test]
fn a_failed_read_fails_the_search_and_the_next_restores() {
    let faults: [fn() -> Error; 2] = [
        || std::io::Error::other("the disk went away").into(),
        || Error::Internal("no chunk names the piece".to_string()),
    ];
    for (build, fault) in BUILDS.into_iter().flat_map(|b| faults.map(|f| (b, f))) {
        let case = format!("{build:?}, {}", fault());
        let (file, kept) = docs_file(build);
        let chunks = file.graph_chunks().len();
        let store = open(&file, build);
        for at in 0..chunks {
            file.fail_after(at, fault);
            let error = searched(&store).expect_err("the read fails");
            assert_eq!(
                std::mem::discriminant(&error),
                std::mem::discriminant(&fault()),
                "{case}, {at}: {error}"
            );
            assert!(waits(&store), "{case}, {at}");
            assert_accounted(&store, &format!("{case}, {at}"));
        }
        file.read_again();
        assert_holds_the_rows(&store, &case);
        let restored = store.get_vector_index("Doc", "emb").unwrap();
        assert_eq!(content(&restored), content(&kept), "{case}");
        let failed = chunks as u64;
        assert_eq!(builds(&store), [failed + 1, failed], "{case}");
        assert_eq!(file.notices(), Vec::<String>::new(), "{case}");
    }
}

/// Checkpoints `store` into `file` without following the image there, so nothing of it is reused.
fn save_whole(file: &Arc<File>, store: &Arc<RowGroupStore>) -> Next {
    let snapshot = CheckpointSnapshot::take(store, store.latest_epoch(), None);
    write_image(file, snapshot, false, || {})
}

/// A checkpoint that has to copy a saved graph and cannot read it leaves the index out of its
/// image and tells the database; the first use builds it from the rows, and the next checkpoint
/// saves it.
#[test]
fn a_checkpoint_leaves_out_a_saved_graph_it_cannot_copy() {
    let (file, _) = docs_file(Build::Plain);
    let store = open(&file, Build::Plain);
    file.fail_after(0, || Error::corruption("a checksum differs"));
    save_whole(&file, &store);
    file.read_again();
    assert_eq!(file.saved_indexes(), 0);
    let notices = file.notices();
    assert_eq!(notices.len(), 1, "{notices:?}");
    assert!(notices[0].contains("left out :Doc(emb)"), "{notices:?}");
    assert_accounted(&store, "left out");

    let reads = file.reads();
    assert_holds_the_rows(&store, "left out");
    assert_eq!(file.reads(), reads, "no form to read");
    assert_eq!(file.notices()[1..], ["built"]);
    save(&file, &store);
    let reopened = open(&file, Build::Plain);
    assert_holds_the_rows(&reopened, "saved again");
    assert_eq!(file.notices().len(), 2, "restored");
}

/// A checkpoint that moves the chunks of a saved graph while the first use reads it gives it those
/// of its own image, and the read starts over; one that reuses them, as it does when it follows
/// the image, changes nothing. Either way the write before that checkpoint is in the index.
#[test]
fn a_restore_reads_again_what_a_checkpoint_moved() {
    type Save = fn(&Arc<File>, &Arc<RowGroupStore>) -> Next;
    let cases: [(Save, usize, u64); 4] = [
        (save_whole, 0, 1),
        (save_whole, 1, 1),
        (save, 0, 0),
        (save, 1, 0),
    ];
    for build in BUILDS {
        for (save, at, retries) in cases {
            let case = format!("{build:?}, before read {at}, {retries} retries");
            let (file, _) = docs_file(build);
            let store = open(&file, build);
            file.before_read(at, {
                let (file, store) = (Arc::clone(&file), Arc::clone(&store));
                move || {
                    set(&store, 5, 65);
                    save(&file, &store);
                }
            });
            searched(&store).unwrap();
            assert_holds_the_rows(&store, &case);
            let retried = store.residency.moved_retries.load(Ordering::Relaxed);
            assert_eq!(retried, retries, "{case}");
            assert_eq!(builds(&store), [1, 0], "{case}");
            assert_eq!(file.notices(), Vec::<String>::new(), "{case}");
        }
    }
}

/// Up to 2 changed docs in 9 the first use restores the saved graph; past that it builds the
/// index from the rows and reads no chunk of it, and a checkpoint before it saves no graph.
#[test]
fn a_saved_graph_most_of_whose_docs_changed_is_built_from_the_rows() {
    // Of 80 members.
    for (changed, restored) in [(17, true), (18, false)] {
        let case = format!("{changed} changed");
        let (file, _) = docs_file(Build::Plain);
        for saved_before in [false, true] {
            let store = open(&file, Build::Plain);
            for doc in 1..=changed {
                set(&store, doc, 50 + doc);
            }
            assert_accounted(&store, &case);
            if saved_before {
                save(&file, &store);
                assert_eq!(file.saved_indexes(), usize::from(restored), "{case}");
            }
            let reads = file.reads();
            file.notices.lock().clear();
            assert_holds_the_rows(&store, &case);
            assert_eq!(builds(&store), [1, 0], "{case}");
            assert_eq!(file.reads() > reads, restored, "{case}");
            assert_eq!(file.notices().is_empty(), restored, "{case}");
        }
    }
}

/// The docs the image lists count with those changed since: once both are past the share, or the
/// listed ones alone, the first use reads no chunk and builds the index from the rows.
#[test]
fn the_listed_docs_count_with_those_changed_since() {
    let change = |store: &RowGroupStore, docs: std::ops::RangeInclusive<u64>| {
        for doc in docs {
            set(store, doc, 50 + doc);
        }
    };
    let (ten, _) = docs_file(Build::Plain);
    let store = open(&ten, Build::Plain);
    change(&store, 1..=10);
    save(&ten, &store);
    assert_eq!(ten.listed().len(), 10);
    let store = open(&ten, Build::Plain);
    change(&store, 11..=20);

    // Changed while the image was written.
    let (root, _) = docs(Build::Plain);
    let many: Arc<File> = Arc::default();
    save_with(&many, &root, || change(&root, 1..=18));
    assert!(many.listed().len() >= 18);
    let listed_alone = open(&many, Build::Plain);

    for (case, file, store) in [
        ("10 listed, 10 changed", ten, store),
        ("18 listed", many, listed_alone),
    ] {
        assert_accounted(&store, case);
        let reads = file.reads();
        assert_holds_the_rows(&store, case);
        assert_eq!(file.reads(), reads, "{case}");
        assert_eq!(file.notices(), ["built"], "{case}");
    }
}

/// Runs `beside` at step `at` of the first use of `store`'s index, with no lock held, and returns
/// what that use found.
fn searched_beside(
    store: &Arc<RowGroupStore>,
    at: usize,
    beside: impl FnOnce(&Arc<RowGroupStore>) + 'static,
) -> Option<Vec<NodeId>> {
    let ran = Rc::new(Cell::new(false));
    let (mut step, mut beside) = (0, Some(beside));
    let hook = {
        let (store, ran) = (Arc::clone(store), Rc::clone(&ran));
        move |one: Step| {
            if matches!(one, Step::Unlocked(_)) {
                if step == at
                    && let Some(beside) = beside.take()
                {
                    beside(&store);
                    ran.set(true);
                }
                step += 1;
            }
            Ok(())
        }
    };
    let found = hooked(hook, || searched(store)).unwrap();
    assert!(ran.get(), "the restore has a step {at}");
    found
}

/// A write of any kind between two holds of a restore, while the listed docs leave the index and
/// before they come back, is in the index the first use ends with.
#[test]
fn the_writes_beside_a_restore_are_in_its_index() {
    for build in BUILDS {
        let (file, kept) = docs_file(build);
        let raw = one_level_doc(&kept);
        for at in 0..2 {
            for (name, write) in write_paths(raw) {
                let case = format!("{build:?}, {name} at step {at}");
                let store = open(&file, build);
                // One to take out and enter again.
                set(&store, 5, 65);
                searched_beside(&store, at, move |store| write(store));
                assert_eq!(builds(&store), [1, 0], "{case}");
                assert_holds_the_rows(&store, &case);
                assert_eq!(builds(&store), [1, 0], "{case}");
            }
        }
        assert_eq!(file.notices(), Vec::<String>::new(), "{build:?}");
    }
}

/// A write that waits for a hold of a restore gets in before the next one.
#[test]
fn a_waiting_write_gets_its_turn_during_a_restore() {
    // 64 docs a hold: those changed leave the index in eight, and come back in eight.
    let (docs, changed) = (2_400, 512);
    let root = Arc::new(RowGroupStore::new());
    let index = Arc::new(empty(Build::Plain, 4));
    root.add_vector_index("Doc", "emb", index).unwrap();
    for doc in 1..=docs {
        insert(&root, doc, doc);
    }
    let file: Arc<File> = Arc::default();
    save(&file, &root);
    let store = open(&file, Build::Plain);
    for doc in 1..=changed {
        set(&store, doc, docs + doc);
    }
    assert_writes_get_turns(&store, "restore", || {
        assert!(searched(&store).unwrap().is_some());
    });
    assert_eq!(builds(&store), [1, 0]);
    assert_eq!(file.notices(), Vec::<String>::new(), "restored, not built");
    assert_accounted(&store, "restore");
}

/// A restore beside which so many docs change that a build costs less gives way to one, in the
/// same first use.
#[test]
fn a_restore_gives_way_to_a_build_when_enough_docs_change_beside_it() {
    for build in BUILDS {
        let (file, _) = docs_file(build);
        let store = open(&file, build);
        set(&store, 5, 65);
        searched_beside(&store, 0, |store| {
            for doc in 10..30 {
                set(store, doc, 50 + doc);
            }
        });
        assert_holds_the_rows(&store, &format!("{build:?}"));
        assert_eq!(builds(&store), [1, 0], "{build:?}");
        assert_eq!(file.notices(), ["built"], "{build:?}");
    }
}

/// A checkpoint between two holds of a restore writes the saved graph, not the index the restore
/// is at, and its image and the next one, which reuses its pieces, both open to the rows.
#[test]
fn a_checkpoint_beside_a_restore_writes_the_saved_graph() {
    for build in BUILDS {
        for at in 0..2 {
            let case = format!("{build:?}, at step {at}");
            let (file, _) = docs_file(build);
            let store = open(&file, build);
            set(&store, 5, 65);
            let pieces = Rc::new(Cell::new(usize::MAX));
            searched_beside(&store, at, {
                let (file, pieces) = (Arc::clone(&file), Rc::clone(&pieces));
                move |store| pieces.set(save(&file, store).pieces())
            });
            assert_eq!(pieces.get(), 0, "{case}");
            assert_eq!(file.listed(), [NodeId::new(5)], "{case}");
            assert_holds_the_rows(&store, &case);
            assert_holds_the_rows(&open(&file, build), &format!("{case}, its image"));

            let next = save(&file, &store);
            assert!(next.pieces() > 0, "{case}: the doc came back");
            assert_holds_the_rows(&open(&file, build), &format!("{case}, the next image"));
        }
    }
}

/// An index dropped between two holds of its restore is gone, with what the restore held.
#[test]
fn an_index_dropped_beside_its_restore_is_gone() {
    for at in 0..2 {
        let (file, _) = docs_file(Build::Plain);
        let store = open(&file, Build::Plain);
        set(&store, 5, 65);
        let found = searched_beside(&store, at, |store| {
            assert!(store.remove_vector_index("Doc", "emb"));
        });
        assert_eq!(found, None, "at step {at}");
        assert!(!store.has_vector_index_on("emb"));
        assert_accounted(&store, "dropped");
        assert_eq!(file.notices(), Vec::<String>::new());
    }
}

/// A drop of an index on file reads nothing of it, so one whose graph never reads can go, and the
/// next image does not hold it.
#[test]
fn a_drop_before_the_first_use_reads_nothing() {
    let (file, _) = docs_file(Build::Plain);
    let store = open(&file, Build::Plain);
    file.fail_after(0, || std::io::Error::other("the disk went away").into());
    searched(&store).expect_err("the read fails");
    let (reads, tried) = (file.reads(), builds(&store));
    set(&store, 5, 65);
    assert!(store.remove_vector_index("Doc", "emb"));
    assert!(!store.has_vector_index_on("emb"));
    assert_accounted(&store, "dropped");
    save(&file, &store);
    assert_eq!((file.reads(), file.saved_indexes()), (reads, 0));
    assert_eq!(searched(&store).unwrap(), None);
    assert_eq!(builds(&store), tried);
}

/// What `compact()` runs restores the indexes whose saved graph may hold something of a row that
/// is gone, changed before its image or since, so the next image holds nothing of it; one nothing
/// changed stays on file.
#[test]
fn a_compaction_restores_the_indexes_whose_docs_changed() {
    let deleted = NodeId::new(7);
    for build in BUILDS {
        for listed in [false, true] {
            let case = format!("{build:?}, listed by the image: {listed}");
            let (file, _) = docs_file(build);
            let mut store = open(&file, build);
            let reads = file.reads();
            store.load_changed_vector_indexes().unwrap();
            assert!(waits(&store), "{case}: unchanged");
            // Of a scalar index it reads the quantizer, to tell whether 0.6.4 wrote it.
            let quantizers = usize::from(matches!(build, Build::Scalar { .. }));
            assert_eq!(file.reads(), reads + quantizers, "{case}");

            immediately(&store, &DataOp::DeleteNode { id: deleted });
            store.collect(store.current_epoch());
            if listed {
                save(&file, &store);
                store = open(&file, build);
            }
            store.load_changed_vector_indexes().unwrap();
            assert!(!waits(&store), "{case}");
            assert_eq!(builds(&store), [1, 0], "{case}");
            save(&file, &store);
            assert_eq!(file.listed(), Vec::<NodeId>::new(), "{case}");
            let section = file.section(SectionType::VectorStore);
            let saved = empty(build, 4);
            let meta = read_meta(&section).unwrap();
            read_vector_index(&section, &meta.indexes[0], &saved, None).unwrap();
            assert!(!saved.contains(deleted), "{case}");
            assert_holds_the_rows(&store, &case);
        }
    }
}

/// What 0.6.4 learned from the vectors of a scalar index leaves the file at the first compaction,
/// of a named graph too, though no doc changed and nothing searched it. A checkpoint alone copies
/// it with the index, and a compaction that finds none reads the index no more.
#[test]
fn a_compaction_writes_a_scalar_index_of_0_6_4_without_its_codes() {
    let build = Build::Scalar { threshold: 10 };
    let (root, _) = docs(build);
    root.create_graph("hooli").unwrap();
    let hooli = root.graph("hooli").unwrap();
    hooli
        .add_vector_index("Doc", "emb", Arc::new(empty(build, 4)))
        .unwrap();
    for doc in 1..=30 {
        insert(&hooli, doc, 200 + doc);
    }
    let file: Arc<File> = Arc::default();
    save(&file, &root);
    assert_eq!(file.scalar_codes(), [false, false]);
    file.write_scalar_codes(&root);
    assert_eq!(file.scalar_codes(), [true, true]);

    let store = open(&file, build);
    save(&file, &store);
    assert_eq!(file.scalar_codes(), [true, true], "a checkpoint copies it");
    assert!(graphs(&store).iter().all(|graph| waits(graph)));

    store.load_changed_vector_indexes().unwrap();
    assert!(!graphs(&store).iter().any(|graph| waits(graph)));
    let next = save(&file, &store);
    assert!(next.pieces() > 0 && next.reused.is_empty());
    assert_eq!(file.scalar_codes(), [false, false]);

    let store = open(&file, build);
    store.load_changed_vector_indexes().unwrap();
    for graph in graphs(&store) {
        assert!(waits(&graph), "graph {}", graph.graph_id());
        assert_holds_the_rows(&graph, &format!("graph {}", graph.graph_id()));
    }
    assert_eq!(file.notices(), Vec::<String>::new());
}

/// The index of a named graph is restored from its own chunks, with the writes to that graph
/// alone, and a compaction restores it whatever the default graph's does.
#[test]
fn the_index_of_a_named_graph_is_restored_from_its_own_chunks() {
    for build in BUILDS {
        let (root, _) = docs(build);
        root.create_graph("hooli").unwrap();
        let hooli = root.graph("hooli").unwrap();
        hooli
            .add_vector_index("Doc", "emb", Arc::new(empty(build, 4)))
            .unwrap();
        for doc in 1..=30 {
            insert(&hooli, doc, 200 + doc);
        }
        let file: Arc<File> = Arc::default();
        save(&file, &root);

        let store = open(&file, build);
        let hooli = store.graph("hooli").unwrap();
        set(&hooli, 5, 265);
        save(&file, &store);
        assert!(waits(&store) && waits(&hooli), "{build:?}");
        store.load_changed_vector_indexes().unwrap();
        assert!(waits(&store) && !waits(&hooli), "{build:?}");
        for store in [store, open(&file, build)] {
            for graph in graphs(&store) {
                let case = format!("{build:?}, graph {}", graph.graph_id());
                assert_holds_the_rows(&graph, &case);
                assert_eq!(builds(&graph), [1, 0], "{case}");
            }
        }
        assert_eq!(file.notices(), Vec::<String>::new(), "{build:?}");
    }
}

/// Listed docs that lost the label leave the index although no doc of their row group has it any
/// more, so the group's parts, their vectors with them, stay on file while the docs around them
/// are linked again.
#[cfg(feature = "testing-residency")]
#[test]
fn listed_docs_without_the_label_leave_while_their_vectors_are_on_file() {
    let third_group = 2 * ROWS_PER_GROUP + 1;
    for build in BUILDS {
        let (root, _) = docs(build);
        for doc in 0..3 {
            insert(&root, third_group + doc, 70 + doc);
        }
        let file: Arc<File> = Arc::default();
        save(&file, &root);
        let store = open(&file, build);
        for doc in 0..3 {
            immediately(
                &store,
                &DataOp::RemoveNodeLabel {
                    id: NodeId::new(third_group + doc),
                    label: ArcStr::from("Doc"),
                },
            );
        }
        save(&file, &store);
        assert_eq!(file.listed().len(), 3, "{build:?}");

        let store = open(&file, build);
        assert!(store.drop_clean_parts() > 0);
        let found = searched(&store).unwrap().expect("an index");
        assert_eq!(found.len(), 80, "{build:?}");
        assert!(
            !store.inner.read().nodes[&2].versions.is_resident(),
            "{build:?}: the group was not read"
        );
        assert_holds_the_rows(&store, &format!("{build:?}"));
        assert_eq!(file.notices(), Vec::<String>::new(), "{build:?}");
    }
}
