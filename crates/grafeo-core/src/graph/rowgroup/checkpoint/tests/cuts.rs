//! Checkpoints of row groups whose rows came or went since the image they
//! follow, with chunks small enough that a row group holds many cuts (a cut is
//! the chunks of one run of rows, a chunk per column).
//!
//! The oracle is a copy of the store, which writes every chunk: after each
//! checkpoint the image, the copy and the store hold the same rows. Each case
//! runs on the node and the edge table, over every [`Layout`], in a store that
//! goes on, one read back and one whose parts are in the file.

use super::*;
use crate::graph::rowgroup::section::{MEASURED, batches};
use crate::graph::rowgroup::{ReclaimBudget, ReclaimCause};

/// How the rows lie, and the caps that cut them.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Layout {
    /// Rows without gaps, about 30 to a cut: many cuts in one vector.
    Dense,
    /// Every 50th row, about 35 to a cut: cuts across vectors.
    Sparse,
    /// One cut per row group.
    Whole,
    /// File row groups of 1,000 rows, one of them across two of the store's.
    Crossing,
}

const LAYOUTS: [Layout; 4] = [
    Layout::Dense,
    Layout::Sparse,
    Layout::Whole,
    Layout::Crossing,
];

impl Layout {
    fn caps(self) -> ChunkCaps {
        let (max_rows, max_bytes) = match self {
            Self::Dense => (65_536, 600),
            Self::Sparse => (65_536, 900),
            Self::Whole => return ChunkCaps::DEFAULT,
            Self::Crossing => (1_000, 600),
        };
        ChunkCaps {
            max_rows,
            max_bytes,
        }
    }

    /// The rows a case starts with, in two of the store's row groups: none
    /// before row 8, which a case creates late, and gaps between others.
    fn rows(self) -> Vec<u64> {
        if self == Self::Sparse {
            return (1..=200)
                .map(|row| row * 50)
                .chain((0..60).map(|row| 65_536 + 25 + row * 50))
                .collect();
        }
        (8..120)
            .chain(2_040..2_056)
            .chain(4_090..4_102)
            .chain(65_520..65_536)
            .chain(65_540..65_570)
            .collect()
    }
}

/// What the next writes go to after a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Next {
    /// The same store.
    Same,
    /// A store read back whole.
    Read,
    /// A store opened with its parts in the file.
    OnFile,
}

/// A store and the image its last checkpoint wrote.
struct Followed {
    /// Whether the case writes edges, or nodes.
    edges: bool,
    layout: Layout,
    /// The caps of the next checkpoint: the layout's, unless a case sets others.
    caps: ChunkCaps,
    next: Next,
    root: Arc<RowGroupStore>,
    /// Whether the case writes the named graph.
    named: bool,
    image: Written,
    iteration: u64,
    transactions: u64,
    /// The rows an open transaction deletes or sets, which no other write takes.
    open_rows: Vec<u64>,
    /// How many checkpoints reused cuts of a table's row group beside others
    /// written anew.
    partly_reused: usize,
}

/// The ends of the edges, in a row group no case writes nodes to.
const ENDS: [u64; 2] = [200_000, 200_001];

/// Creates row `id` of a table with `values`.
fn create_with(edges: bool, id: u64, label: &str, values: &[(&str, Value)]) -> DataOp {
    let properties = properties(values);
    if edges {
        DataOp::CreateEdge {
            id: EdgeId::new(id),
            src: NodeId::new(ENDS[0]),
            dst: NodeId::new(ENDS[1]),
            edge_type: ArcStr::from(label),
            properties,
        }
    } else {
        DataOp::CreateNode {
            id: NodeId::new(id),
            labels: labels(&["Person", label]),
            properties,
        }
    }
}

/// Creates row `id` of a table with values that follow from its id, one key
/// on every third row alone.
fn create(edges: bool, id: u64) -> DataOp {
    let name = ["Vincent", "Jules", "Mia", "Butch"][usize::try_from(id % 4).unwrap()];
    let mut values = vec![
        ("name", Value::from(format!("{name} {id}"))),
        ("age", Value::Int64(i64::try_from(id).unwrap())),
    ];
    if id.is_multiple_of(3) {
        values.push(("city", Value::from("Amsterdam")));
    }
    create_with(
        edges,
        id,
        if id.is_multiple_of(2) {
            "Traveller"
        } else {
            "Employee"
        },
        &values,
    )
}

fn delete(edges: bool, id: u64) -> DataOp {
    if edges {
        DataOp::DeleteEdge {
            id: EdgeId::new(id),
        }
    } else {
        DataOp::DeleteNode {
            id: NodeId::new(id),
        }
    }
}

fn set(edges: bool, id: u64, key: &str, value: Value) -> DataOp {
    let key = PropertyKey::new(key);
    if edges {
        DataOp::SetEdgeProperty {
            id: EdgeId::new(id),
            key,
            value,
        }
    } else {
        DataOp::SetNodeProperty {
            id: NodeId::new(id),
            key,
            value,
        }
    }
}

fn remove(edges: bool, id: u64, key: &str) -> DataOp {
    let key = PropertyKey::new(key);
    if edges {
        DataOp::RemoveEdgeProperty {
            id: EdgeId::new(id),
            key,
        }
    } else {
        DataOp::RemoveNodeProperty {
            id: NodeId::new(id),
            key,
        }
    }
}

/// The committed rows of `root` and its named graphs.
fn everything(root: &RowGroupStore) -> Vec<(String, crate::graph::conformance::Image)> {
    let mut graphs = vec![(String::new(), committed(root))];
    for name in root.graph_names() {
        let graph = root.graph(&name).unwrap();
        graphs.push((name, committed(&*graph)));
    }
    graphs.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, image) in &graphs {
        assert_eq!(image.problems, Vec::<String>::new(), "graph {name:?}");
    }
    graphs
}

/// A copy of `root`, with every chunk written.
fn copied(root: &Arc<RowGroupStore>, caps: ChunkCaps) -> Written {
    let snapshot = CheckpointSnapshot::take_copy(root, root.current_epoch(), None);
    let mut sink = Following {
        previous: None,
        image: Written::default(),
        written: Vec::new(),
        reused: 0,
    };
    write_lpg_snapshot(&snapshot, caps, &mut sink).unwrap();
    snapshot.written_as(&published(image_id(0))).unwrap();
    sink.image
}

/// The cuts of the node or the edge table in `metas`: first row, and the row
/// after the last.
fn cuts_of(metas: &[ChunkMeta], edges: bool) -> Vec<(u64, u64)> {
    let mut cuts: Vec<(u64, u64)> = metas
        .iter()
        .filter(|meta| {
            meta.kind == ChunkKind::Column
                && meta.namespace
                    == if edges {
                        ChunkNamespace::EdgeStructure
                    } else {
                        ChunkNamespace::NodeStructure
                    }
        })
        .map(|meta| (meta.row_start, meta.row_start + u64::from(meta.row_count)))
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

impl Followed {
    /// A store with the rows of `layout`, checkpointed.
    fn new(edges: bool, layout: Layout, next: Next, named: bool) -> Self {
        let root = Arc::new(RowGroupStore::new());
        if named {
            people(&*root).unwrap();
            root.create_graph("pulp").unwrap();
        }
        let mut followed = Self {
            edges,
            layout,
            caps: layout.caps(),
            next,
            root,
            named,
            image: Written::default(),
            iteration: 1,
            transactions: 100,
            open_rows: Vec::new(),
            partly_reused: 0,
        };
        let ends = ENDS.map(|id| create(false, id));
        let rows = layout.rows().into_iter().map(|id| create(edges, id));
        followed.write(ends.into_iter().chain(rows));
        followed.image = checkpoint_with(&followed.root, None, 1, layout.caps(), None).image;
        followed
    }

    /// The graph the case writes.
    fn graph(&self) -> Arc<RowGroupStore> {
        if self.named {
            self.root.graph("pulp").unwrap()
        } else {
            Arc::clone(&self.root)
        }
    }

    /// Begins a transaction on `graph`.
    fn begin<'s>(&mut self, graph: &'s RowGroupStore) -> Tx<'s, RowGroupStore> {
        self.transactions += 1;
        Tx::begin(graph, self.transactions)
    }

    /// Commits `tx`, which wrote the case's graph.
    fn commit(&self, tx: Tx<'_, RowGroupStore>) {
        let epoch = tx.commit().unwrap();
        self.root.sync_epoch(epoch);
    }

    /// Commits `ops` in one transaction.
    fn write(&mut self, ops: impl IntoIterator<Item = DataOp>) {
        let graph = self.graph();
        let mut tx = self.begin(&graph);
        for op in ops {
            tx.change(op).unwrap();
        }
        self.commit(tx);
    }

    /// Creates the rows `ids` but for those the layout holds: in the sparse
    /// one, the new rows then lie between others.
    fn create(&mut self, ids: impl IntoIterator<Item = u64>) {
        let edges = self.edges;
        let held = self.rows();
        let new: Vec<u64> = ids.into_iter().filter(|id| !held.contains(id)).collect();
        assert_ne!(new, Vec::<u64>::new(), "every row is there");
        self.write(new.into_iter().map(|id| create(edges, id)));
    }

    fn delete(&mut self, ids: impl IntoIterator<Item = u64>) {
        let edges = self.edges;
        self.write(ids.into_iter().map(|id| delete(edges, id)));
    }

    /// The ids of the committed rows of the case's table, without the ends.
    fn rows(&self) -> Vec<u64> {
        let seen = committed(&*self.graph());
        if self.edges {
            seen.edges.keys().copied().collect()
        } else {
            seen.nodes
                .keys()
                .copied()
                .filter(|id| !ENDS.contains(id))
                .collect()
        }
    }

    /// The cuts of the case's table in the last image, without the ends'.
    fn cuts(&self) -> Vec<(u64, u64)> {
        let graph = self.graph().graph_id();
        let metas: Vec<ChunkMeta> = self
            .image
            .metas
            .iter()
            .filter(|meta| meta.graph_id == graph && meta.row_start < ENDS[0])
            .copied()
            .collect();
        cuts_of(&metas, self.edges)
    }

    /// The rows of the first, a middle and the last cut.
    fn rows_of_three_cuts(&self) -> [Vec<u64>; 3] {
        let (rows, cuts) = (self.rows(), self.cuts());
        [0, cuts.len() / 2, cuts.len() - 1].map(|cut| {
            let (start, end) = cuts[cut];
            rows.iter()
                .copied()
                .filter(|id| (start..end).contains(id))
                .collect()
        })
    }

    /// Checkpoints after the last image, checks the new one, and goes on as
    /// `next` says. Returns the chunks of rows it wrote.
    fn check(&mut self, what: &str) -> Vec<ChunkMeta> {
        self.check_around(what, || {}, || {})
    }

    /// [`check`](Self::check) of a checkpoint around whose steps the store
    /// changes, see [`checkpoint_around`]: the image holds the rows before
    /// `after_snapshot`.
    fn check_around(
        &mut self,
        what: &str,
        after_snapshot: impl FnOnce(),
        before_publish: impl FnOnce(),
    ) -> Vec<ChunkMeta> {
        let caps = self.caps;
        let what = format!(
            "{what}, edges {}, {:?}, {:?}, image {}",
            self.edges,
            self.layout,
            self.next,
            self.iteration + 1
        );
        let copy = copied(&self.root, caps);
        let next_ids = (self.root.next_node_id(), self.root.next_edge_id());
        let next = checkpoint_around(
            &self.root,
            Some((image_id(self.iteration), &self.image)),
            self.iteration + 1,
            caps,
            None,
            after_snapshot,
            before_publish,
        );
        let written = data(&next);
        self.image = next.image;
        self.iteration += 1;
        self.partly_reused += usize::from([false, true].into_iter().any(|edges| {
            let written = cuts_of(&written, edges);
            let held = cuts_of(&self.image.metas, edges);
            let group = |cut: &(u64, u64)| cut.0 / u64::from(caps.max_rows);
            held.iter()
                .filter(|cut| !written.contains(cut))
                .any(|cut| written.iter().any(|new| group(new) == group(cut)))
        }));

        let want = everything(&loaded(&copy));
        let read = loaded(&self.image);
        assert_eq!(everything(&read), want, "{what}");
        assert_eq!(
            (read.next_node_id(), read.next_edge_id()),
            next_ids,
            "{what}"
        );
        let lazy = opened(RowGroupStore::new(), &self.image, caps, None);
        assert_eq!(everything(&lazy), want, "{what}, opened");
        assert_eq!(lazy.account_mismatches(), [], "{what}, opened");
        self.no_cut_overlaps(&what);
        written
    }

    /// Every cut comes after the one before it.
    fn no_cut_overlaps(&self, what: &str) {
        for pair in self.cuts().windows(2) {
            assert!(pair[0].1 <= pair[1].0, "{what}: {pair:?}");
        }
    }

    /// The store the next writes go to: `next`'s, from the last image, whose
    /// rows are the store's. No write is open.
    fn go_on(&mut self) {
        let store = match self.next {
            Next::Same => return,
            Next::Read => loaded(&self.image),
            Next::OnFile => opened(RowGroupStore::new(), &self.image, self.caps, None),
        };
        store.set_checkpoint_baseline(image_id(self.iteration));
        for name in store.graph_names() {
            store
                .graph(&name)
                .unwrap()
                .set_checkpoint_baseline(image_id(self.iteration));
        }
        self.root = Arc::new(store);
    }

    /// [`check`](Self::check), the store's rows compared with the copy's
    /// too, then [`go_on`](Self::go_on).
    fn checked(&mut self, what: &str) -> Vec<ChunkMeta> {
        let written = self.check(what);
        let read = everything(&loaded(&self.image));
        assert_eq!(read, everything(&self.root), "{what}: the store's rows");
        self.go_on();
        written
    }
}

/// Runs `case` on both tables, over every layout and way to go on.
fn each(case: impl Fn(&mut Followed)) {
    for edges in [false, true] {
        for layout in LAYOUTS {
            for next in [Next::Same, Next::Read, Next::OnFile] {
                let mut followed = Followed::new(edges, layout, next, false);
                followed.go_on();
                case(&mut followed);
            }
        }
    }
}

/// One row appended, then five at a time.
#[test]
fn rows_appended_a_few_at_a_time_read_back() {
    each(|followed| {
        followed.create([65_800]);
        followed.checked("one row");
        for step in 0..40_u64 {
            let start = 66_000 + step * 5;
            followed.create(start..start + 5);
            followed.checked("five rows");
        }
    });
}

/// Rows appended across a cut, a vector and the end of a row group, and in
/// several row groups at once.
#[test]
fn rows_appended_across_the_bounds_read_back() {
    each(|followed| {
        for (what, ids) in [
            ("across a vector", 67_570..67_600_u64),
            ("across a file row group", 67_980..68_020),
            ("across a row group", 131_060..131_090),
            ("more than a cut", 131_200..131_300),
        ] {
            followed.create(ids);
            followed.checked(what);
        }
        followed.create([67_000, 131_400, 190_000]);
        followed.checked("three row groups");
    });
}

/// The first, a middle and the last row of a cut deleted, in the first, a
/// middle and the last cut.
#[test]
fn a_row_deleted_anywhere_in_a_cut_reads_back() {
    each(|followed| {
        for place in ["first", "middle", "last"] {
            for cut in 0..3 {
                let rows = &followed.rows_of_three_cuts()[cut];
                let row = match place {
                    "first" => rows[0],
                    "middle" => rows[rows.len() / 2],
                    _ => rows[rows.len() - 1],
                };
                followed.delete([row]);
                followed.checked(&format!("the {place} row of cut {cut}"));
            }
        }
    });
}

/// The last row of a cut deleted where that row is the first its mark stands
/// for: the next cut starts one row on, so the mark is all the cut has of it.
#[test]
fn a_last_row_alone_under_its_mark_deleted_reads_back() {
    let row = 10 * MARKED;
    for edges in [false, true] {
        for next in [Next::Same, Next::Read, Next::OnFile] {
            // Where the cuts lie follows from the first row of the run.
            let found = (row - 60..row).any(|start| {
                let mut followed = Followed::new(edges, Layout::Dense, next, false);
                followed.go_on();
                followed.create(start..row + 60);
                followed.checked("a run across a mark's first row");
                let cut = followed.cuts().iter().any(|cut| cut.0 == row + 1);
                if cut {
                    followed.delete([row]);
                    followed.checked("the last row of a cut, alone under its mark");
                }
                cut
            });
            assert!(found, "no cut starts at {}", row + 1);
        }
    }
}

/// Values and a label set on old rows beside a created one: in its cut, in the
/// cut before it but under the same mark, and further away. Set before the
/// create and after it, in its transaction and in one of their own.
#[test]
fn rows_set_beside_a_new_one_read_back() {
    for edges in [false, true] {
        for next in [Next::Same, Next::Read, Next::OnFile] {
            let mut followed = Followed::new(edges, Layout::Dense, next, false);
            followed.go_on();
            // The rows from 8 to 119 are there, and one mark stands for 64 to 127.
            for (round, (set_first, at_once)) in
                [(false, false), (false, true), (true, false), (true, true)]
                    .into_iter()
                    .enumerate()
            {
                let new = 120 + round as u64;
                let cuts = followed.cuts();
                let last = cuts.iter().find(|cut| (cut.0..cut.1).contains(&(new - 1)));
                let before = last.unwrap().0 - 1;
                assert_eq!(before / MARKED, new / MARKED, "{cuts:?}");
                let far = 8 + round as u64;
                assert_ne!(far / MARKED, new / MARKED);
                let value = Value::Int64(900 + new.cast_signed());
                let mut sets = Vec::new();
                for row in [new - 1, before, far] {
                    sets.push(set(edges, row, "age", value.clone()));
                    // A key the cuts lack.
                    sets.push(set(edges, row, &format!("note {round}"), value.clone()));
                    if !edges {
                        sets.push(DataOp::AddNodeLabel {
                            id: NodeId::new(row),
                            label: ArcStr::from(format!("Guest {round}")),
                        });
                    }
                }
                let created = vec![create(edges, new)];
                let [first, second] = if set_first {
                    [sets, created]
                } else {
                    [created, sets]
                };
                if at_once {
                    followed.write(first.into_iter().chain(second));
                } else {
                    followed.write(first);
                    followed.write(second);
                }
                followed.checked(&format!("set first {set_first}, at once {at_once}"));
            }
        }
    }
}

/// Values and a label set while a checkpoint runs, on a row its snapshot holds
/// as new and on one created since: they are in the next image, and in the rows
/// read back once the parts left memory.
#[cfg(feature = "testing-residency")]
#[test]
fn rows_created_and_set_during_a_checkpoint_read_back_from_the_file() {
    for edges in [false, true] {
        for layout in LAYOUTS {
            let mut followed = Followed::new(edges, layout, Next::OnFile, false);
            followed.go_on();
            followed.create([66_300]);
            let root = Arc::clone(&followed.root);
            let write = |new: u64, transaction: u64| {
                let mut tx = Tx::begin(&*root, transaction);
                tx.change(create(edges, new)).unwrap();
                tx.commit().unwrap();
                let mut tx = Tx::begin(&*root, transaction + 1);
                for row in [66_300, new] {
                    let value = Value::from(format!("Mia {transaction}"));
                    tx.change(set(edges, row, "name", value.clone())).unwrap();
                    tx.change(set(edges, row, "note", value)).unwrap();
                    if !edges {
                        let label = format!("Guest {transaction}");
                        tx.change(DataOp::AddNodeLabel {
                            id: NodeId::new(row),
                            label: ArcStr::from(label),
                        })
                        .unwrap();
                    }
                }
                tx.commit().unwrap();
            };
            followed.check_around("while it runs", || write(66_301, 90), || write(66_302, 94));
            for what in ["after it", "after the next"] {
                let rows = everything(&root);
                root.collect(root.current_epoch());
                let dropped = root.drop_clean_parts();
                assert_eq!(everything(&root), rows, "{what}, {layout:?}, edges {edges}");
                // Chunks of 1,000 rows do not lie in the store's row groups.
                if what == "after the next" && layout != Layout::Crossing {
                    assert!(dropped > 0, "{layout:?}, edges {edges}");
                }
                followed.check(what);
            }
        }
    }
}

/// The columns and labels of a row group whose rows changed after the snapshot
/// name none of the image's chunks once it is written: they hold its rows
/// before the change. That holds for a row created, for one deleted, and for a
/// value set beside a created row, whose key no mark names. Those of a row
/// group that did not change name theirs, and a value set alone takes away its
/// column's only.
#[cfg(feature = "testing-residency")]
#[test]
fn no_column_or_label_of_a_group_whose_rows_changed_after_the_snapshot_names_a_chunk() {
    const UNCHANGED: u64 = 0;
    const CREATED: u64 = 1;
    const DELETED: u64 = 2;
    const SET_BESIDE_A_NEW_ROW: u64 = 4;
    const SET: u64 = 5;
    let row = |group: u64, row: u64| group * ROWS_PER_GROUP + row;
    for edges in [false, true] {
        let new = |id: u64| {
            let values = [("name", Value::from("Mia")), ("age", Value::Int64(40))];
            create_with(edges, id, "Traveller", &values)
        };
        let root = Arc::new(RowGroupStore::new());
        let commit = |transaction: u64, ops: Vec<DataOp>| {
            let mut tx = Tx::begin(&*root, transaction);
            for op in ops {
                tx.change(op).unwrap();
            }
            tx.commit().unwrap();
        };
        let groups = [UNCHANGED, CREATED, DELETED, SET_BESIDE_A_NEW_ROW, SET];
        let rows = groups
            .iter()
            .flat_map(|group| [row(*group, 8), row(*group, 9)]);
        let ends = ENDS.map(|id| create(false, id));
        commit(90, ends.into_iter().chain(rows.map(new)).collect());
        let first = checkpoint(&root, None, 1);
        root.attach_files(first.image.files());
        let caps = ChunkCaps::DEFAULT;
        let previous = Some((image_id(1), &first.image));
        checkpoint_around(
            &root,
            previous,
            2,
            caps,
            None,
            || {
                let beside = row(SET_BESIDE_A_NEW_ROW, 10);
                commit(
                    91,
                    vec![
                        new(row(CREATED, 10)),
                        delete(edges, row(DELETED, 8)),
                        new(beside),
                    ],
                );
                let age = |group| set(edges, row(group, 8), "age", Value::Int64(41));
                commit(92, vec![age(SET_BESIDE_A_NEW_ROW), age(SET)]);
                // A column with an older value for a reader names no chunk
                // for that alone: none is left.
                root.collect(root.current_epoch());
            },
            || {},
        );
        let table = if edges { "edges" } else { "nodes" };
        let named = |group: u64| -> Vec<String> {
            let parts = root.part_refs().into_iter();
            let mut named: Vec<String> = parts
                .filter(|refs| (refs.table, refs.group) == (table, group))
                .map(|refs| refs.part)
                .filter(|part| part.starts_with("column") || part.starts_with("label"))
                .collect();
            named.sort_unstable();
            named
        };
        let labels: &[&str] = if edges { &[] } else { &["label 0", "label 1"] };
        assert_eq!(
            named(UNCHANGED),
            [&["column 0 chunk 0", "column 1 chunk 0"][..], labels].concat(),
            "{table}, unchanged"
        );
        assert_eq!(
            named(SET),
            [&["column 0 chunk 0"][..], labels].concat(),
            "{table}, a value set"
        );
        for group in [CREATED, DELETED, SET_BESIDE_A_NEW_ROW] {
            assert_eq!(named(group), Vec::<String>::new(), "{table}, group {group}");
        }
    }
}

/// Every row of a cut deleted, then of a row group, then of the table, and
/// rows created again after each.
#[test]
fn a_cut_or_a_row_group_emptied_and_filled_again_reads_back() {
    each(|followed| {
        for cut in 0..3 {
            // Two whole row groups are two cuts.
            if followed.cuts().is_empty() {
                break;
            }
            let rows = followed.rows_of_three_cuts()[cut].clone();
            followed.delete(rows);
            followed.checked(&format!("cut {cut} emptied"));
        }
        followed.create([2, 1_999, 65_537, 66_001]);
        followed.checked("rows again");
        let first: Vec<u64> = followed
            .rows()
            .into_iter()
            .filter(|id| *id < 65_536)
            .collect();
        followed.delete(first);
        followed.checked("a row group emptied");
        followed.create([3, 40_001]);
        followed.checked("rows in the emptied row group");
        let rows = followed.rows();
        followed.delete(rows);
        followed.checked("no rows");
        followed.checked("no rows, nothing changed");
        followed.create([5, 65_539, 70_000]);
        followed.checked("rows in an empty table");
    });
}

/// Rows whose ids were given out before the image's and which commit after
/// it: before the first cut, inside one, and between two.
#[test]
fn an_early_id_committed_late_reads_back() {
    each(|followed| {
        let cuts = followed.cuts();
        let between = cuts
            .windows(2)
            .filter(|pair| pair[0].1 < pair[1].0)
            .map(|pair| pair[0].1 + (pair[1].0 - pair[0].1) / 2);
        let mut ids: Vec<u64> = between.collect();
        ids.extend([2, 7, 2_039, 3_001, 65_538]);
        ids.sort_unstable();
        ids.dedup();
        for id in ids {
            let graph = followed.graph();
            let mut late = followed.begin(&graph);
            late.change(create(followed.edges, id)).unwrap();
            let row = followed.rows()[0];
            followed.write([set(followed.edges, row, "age", Value::Int64(19))]);
            followed.check(&format!("row {id} still open"));
            followed.commit(late);
            followed.checked(&format!("row {id} committed late"));
        }
    });
}

/// New rows with a key and a label (a type) the image does not hold, and
/// values over the byte cap in new rows and in a row beside them.
#[test]
fn new_keys_labels_and_large_values_read_back() {
    let bio = |id: u64| Value::from("Zed ".repeat(400) + &id.to_string());
    each(|followed| {
        let edges = followed.edges;
        followed.write([create_with(
            edges,
            66_000,
            "City",
            &[("country", Value::from("Netherlands"))],
        )]);
        followed.checked("a new key and label");
        let [first, middle, _] = followed.rows_of_three_cuts();
        followed.write([
            create_with(edges, 3_002, "Person", &[("bio", bio(3_002))]),
            set(edges, middle[0], "bio", bio(middle[0])),
            set(edges, first[1], "bio", bio(first[1])),
        ]);
        followed.checked("values over the cap");
        followed.write([
            create_with(edges, 3_001, "Person", &[("bio", bio(3_001))]),
            create(edges, 66_001),
        ]);
        followed.checked("one more beside them");
        followed.write([
            remove(edges, first[1], "bio"),
            delete(edges, 3_002),
            set(edges, first[0], "country", Value::from("France")),
        ]);
        followed.checked("the large values gone");
        // A row without a value or, for a node, a label.
        followed.write([if edges {
            create_with(true, 66_002, "KNOWS", &[])
        } else {
            DataOp::CreateNode {
                id: NodeId::new(66_002),
                labels: labels(&[]),
                properties: properties(&[]),
            }
        }]);
        followed.checked("a bare row");
    });
}

/// Rows created and deleted in one transaction with values and labels set
/// and removed, in the same cut and in others, also so that a cut keeps no
/// value of a column.
#[test]
fn rows_and_values_changed_together_read_back() {
    each(|followed| {
        let edges = followed.edges;
        // The same rows in every round, each round's own among them.
        let [first, middle, _] = followed.rows_of_three_cuts();
        let last = followed.rows().split_off(followed.rows().len() - 6);
        for round in 0..3_i64 {
            let of_round = usize::try_from(round).unwrap();
            let mut ops = vec![
                delete(edges, first[of_round]),
                set(edges, first[3 + of_round], "age", Value::Int64(-round)),
                set(edges, last[of_round], "name", Value::from("Django")),
                create(edges, 66_100 + round.unsigned_abs()),
            ];
            ops.extend(
                middle
                    .iter()
                    .filter(|id| id.is_multiple_of(3))
                    .map(|id| match round {
                        1 => set(edges, *id, "city", Value::from("Berlin")),
                        _ => remove(edges, *id, "city"),
                    }),
            );
            if !edges {
                ops.push(DataOp::AddNodeLabel {
                    id: NodeId::new(first[6 + of_round]),
                    label: ArcStr::from("Actor"),
                });
                ops.push(DataOp::RemoveNodeLabel {
                    id: NodeId::new(last[3 + of_round]),
                    label: ArcStr::from("Person"),
                });
            }
            followed.write(ops);
            followed.checked(&format!("round {round}"));
            if followed.layout == Layout::Whole {
                break;
            }
        }
    });
}

/// Rows created and deleted again before the checkpoint, in one transaction
/// or two, and rows rolled back, leave nothing.
#[test]
fn rows_that_never_stayed_leave_nothing() {
    each(|followed| {
        let edges = followed.edges;
        let row = followed.rows()[4];
        let graph = followed.graph();
        let mut tx = followed.begin(&graph);
        for id in [4, 66_000] {
            tx.change(create(edges, id)).unwrap();
        }
        tx.change(delete(edges, row)).unwrap();
        tx.roll_back().unwrap();
        let written = followed.check("rolled back");
        // But for the file row group across two of the store's, which has no
        // marks of its own and is written at every checkpoint.
        let max_rows = u64::from(followed.caps.max_rows);
        let of = |row: u64| row / max_rows;
        let others = written
            .iter()
            .filter(|meta| of(65_535) != of(65_536) || of(meta.row_start) != of(65_536));
        assert_eq!(others.count(), 0, "a rollback writes nothing: {written:?}");

        followed.create([66_001]);
        followed.delete([66_001]);
        followed.checked("created, then deleted");
        followed.write([create(edges, 66_002), delete(edges, 66_002)]);
        followed.checked("created and deleted at once");
        followed.create([66_003]);
        followed.checked("one that stays");
    });
}

/// What is written between the snapshot and the publication is in the next
/// image and not in this one; the rows a collect and a reclamation take out
/// meanwhile are in neither.
#[test]
fn writes_and_reclamations_during_a_checkpoint_read_back() {
    each(|followed| {
        let edges = followed.edges;
        for reclaims in [false, true] {
            // The middle cut may be the last one too: its other end.
            let [first, middle, mut last] = followed.rows_of_three_cuts();
            last.reverse();
            followed.delete([first[0], middle[1]]);
            let graph = followed.graph();
            graph.set_reclaim_limit(usize::MAX);
            let horizon = graph.current_epoch();
            let reclaim = || {
                if reclaims {
                    graph.collect(horizon);
                    graph.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
                }
            };
            let new = 66_220 + 10 * u64::from(reclaims);
            let write = |ops: Vec<DataOp>, id: u64| {
                let mut tx = Tx::begin(&*graph, id);
                for op in ops {
                    tx.change(op).unwrap();
                }
                tx.commit().unwrap();
            };
            followed.check_around(
                "while it runs",
                || {
                    reclaim();
                    write(
                        vec![
                            create(edges, new),
                            delete(edges, last[0]),
                            set(edges, first[1], "age", Value::Int64(88)),
                        ],
                        90,
                    );
                },
                || {
                    write(vec![create(edges, new + 1), delete(edges, last[1])], 91);
                    reclaim();
                },
            );
            followed.checked("the next");
            followed.checked("the one after, nothing changed");
        }
    });
}

/// After a checkpoint that failed, or was given up, every chunk is written
/// again, and the one after follows that image.
#[test]
fn a_checkpoint_after_a_failed_one_reads_back() {
    each(|followed| {
        let [first, middle, _] = followed.rows_of_three_cuts();
        followed.delete([first[0]]);
        followed.create([66_000]);
        drop(CheckpointSnapshot::take(
            &followed.root,
            followed.root.current_epoch(),
            None,
        ));
        followed.delete([middle[0]]);
        followed.check("after the failure");
        followed.create([66_001]);
        followed.checked("after a good one");
    });
}

/// A named graph's rows, and those of the graph beside it, which the case
/// leaves alone.
#[test]
fn the_rows_of_a_named_graph_read_back() {
    for edges in [false, true] {
        for layout in LAYOUTS {
            for next in [Next::Same, Next::Read, Next::OnFile] {
                let mut followed = Followed::new(edges, layout, next, true);
                followed.go_on();
                let [first, middle, _] = followed.rows_of_three_cuts();
                followed.write([
                    delete(edges, first[0]),
                    set(edges, middle[0], "age", Value::Int64(3)),
                    create(edges, 66_000),
                ]);
                followed.checked("a named graph");
                followed.create([3, 66_001]);
                followed.checked("a named graph again");
            }
        }
    }
}

/// History turned on after an image without it, then off: rows that come
/// and go read back at every epoch the image answers.
#[test]
fn rows_changed_with_history_on_and_off_read_back() {
    for edges in [false, true] {
        for layout in LAYOUTS {
            let mut followed = Followed::new(edges, layout, Next::Same, false);
            let caps = layout.caps();
            let mut from = None;
            for step in 0..8_u64 {
                match step {
                    2 => {
                        followed.root.set_keeps_history(true);
                        from = Some(followed.root.current_epoch());
                    }
                    6 => {
                        followed.root.set_keeps_history(false);
                        from = None;
                    }
                    _ => {}
                }
                let [first, middle, _] = followed.rows_of_three_cuts();
                let rows = followed.rows();
                followed.write([
                    delete(edges, first[0]),
                    delete(edges, rows[rows.len() - 2]),
                    set(edges, middle[middle.len() / 2], "age", Value::Int64(19)),
                    create(edges, 66_000 + step),
                ]);
                let iteration = followed.iteration;
                let next = checkpoint_with(
                    &followed.root,
                    Some((image_id(iteration), &followed.image)),
                    iteration + 1,
                    caps,
                    from,
                );
                followed.image = next.image;
                followed.iteration += 1;
                let what = format!("edges {edges}, {layout:?}, step {step}");
                let read = loaded(&followed.image);
                let at = followed.root.current_epoch();
                for epoch in from.unwrap_or(at).as_u64()..=at.as_u64() {
                    let reader = Reader::At(EpochId::new(epoch));
                    assert_eq!(
                        image(&read, reader),
                        image(&*followed.root, reader),
                        "{what}, epoch {epoch}"
                    );
                }
            }
        }
    }
}

/// Seeded rows that come and go, values, labels, transactions that stay open
/// across checkpoints, rollbacks, failed checkpoints, collects and reopens:
/// every image holds the rows of a copy of the store.
///
/// `GRAFEO_ROW_CUT_SEEDS=2000` sweeps more seeds.
#[test]
fn seeded_rows_that_come_and_go_read_back() {
    let seeds = std::env::var("GRAFEO_ROW_CUT_SEEDS")
        .ok()
        .and_then(|seeds| seeds.parse().ok())
        .unwrap_or(48);
    let mut partly_reused = 0;
    for seed in 1..=seeds {
        let mut rng = Rng::new(seed);
        let layout = LAYOUTS[usize::try_from(seed % 4).unwrap()];
        let mut followed = Followed::new(rng.below(2) == 0, layout, Next::Same, false);
        for round in 0..12_u64 {
            let what = format!("seed {seed}, round {round}");
            let graph = followed.graph();
            // Ids given out before the rounds' writes, committed after some.
            let early = graph.reserve_node_ids(3).unwrap();
            let early_edges = graph.reserve_edge_ids(2).unwrap();
            let late = (rng.below(2) == 0).then(|| {
                let mut tx = followed.begin(&graph);
                for id in early.clone() {
                    tx.change(create(false, id)).unwrap();
                }
                for id in early_edges.clone() {
                    tx.change(DataOp::CreateEdge {
                        id: EdgeId::new(id),
                        src: NodeId::new(early.start),
                        dst: NodeId::new(early.start + 1),
                        edge_type: ArcStr::from("KNOWS"),
                        properties: properties(&[]),
                    })
                    .unwrap();
                }
                // Rows of the image, one deleted and one set.
                let rows = committed(&*graph);
                let linked: std::collections::BTreeSet<u64> = rows
                    .edges
                    .values()
                    .flat_map(|edge| [edge.0, edge.1])
                    .collect();
                let mut free: Vec<u64> = followed.rows();
                free.retain(|id| followed.edges || !linked.contains(id));
                if free.len() > 1 {
                    let at = rng.below(free.len() - 1);
                    let (gone, set_row) = (free[at], free[at + 1]);
                    tx.change(delete(followed.edges, gone)).unwrap();
                    tx.apply(set(followed.edges, set_row, "city", Value::from("Prague")))
                        .unwrap();
                    followed.open_rows = vec![gone, set_row];
                }
                tx
            });
            for _ in 0..=rng.below(3) {
                random_rows(&mut followed, &graph, &mut rng);
                if rng.below(4) == 0 && late.is_none() {
                    graph.collect(graph.current_epoch());
                    graph.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
                }
                if rng.below(6) == 0 {
                    drop(CheckpointSnapshot::take(
                        &followed.root,
                        followed.root.current_epoch(),
                        None,
                    ));
                }
                followed.check(&what);
            }
            followed.open_rows.clear();
            if let Some(tx) = late {
                if rng.below(4) == 0 {
                    tx.roll_back().unwrap();
                } else {
                    followed.commit(tx);
                }
            }
            followed.next = [Next::Same, Next::Read, Next::OnFile][rng.below(3)];
            followed.checked(&what);
        }
        partly_reused += followed.partly_reused;
    }
    // Three layouts of four have several cuts in a row group.
    assert!(
        partly_reused as u64 >= seeds * 4,
        "{partly_reused} checkpoints of {seeds} seeds reused cuts beside new ones"
    );
}

/// One transaction of a random kind, over the rows committed now.
fn random_rows(followed: &mut Followed, graph: &RowGroupStore, rng: &mut Rng) {
    let edges = followed.edges;
    let mut rows = followed.rows();
    rows.retain(|id| !followed.open_rows.contains(id));
    let mut tx = followed.begin(graph);
    match rng.below(8) {
        // Appended, a few or more than a cut, now and then far away.
        0..=2 => {
            if rng.below(10) == 0 {
                graph.reserve_node_ids(30_000).unwrap();
                graph.reserve_edge_ids(30_000).unwrap();
            }
            let count = [1, 5, 40][rng.below(3)];
            let ids = if edges {
                graph.reserve_edge_ids(count)
            } else {
                graph.reserve_node_ids(count)
            };
            let ids = ids.unwrap();
            let first = ids.start;
            for id in ids {
                tx.change(create(edges, id)).unwrap();
            }
            // Values set on a new row and on an old one near it.
            if rng.below(2) == 0 {
                let beside = rows.iter().rev().find(|id| **id < first);
                for id in beside.copied().into_iter().chain([first]) {
                    let value = Value::Int64(rng.int(880));
                    tx.apply(set(edges, id, "age", value)).unwrap();
                }
            }
        }
        // A run of rows deleted, an edge table's or one of nodes without edges.
        3 | 4 if !rows.is_empty() => {
            let from = rng.below(rows.len());
            let count = [1, 3, 40][rng.below(3)];
            let ends: std::collections::BTreeSet<u64> = tx
                .view()
                .edges
                .values()
                .flat_map(|edge| [edge.0, edge.1])
                .collect();
            for id in rows.iter().skip(from).take(count) {
                if edges || !ends.contains(id) {
                    tx.change(delete(edges, *id)).unwrap();
                }
            }
        }
        // Values set in a run of rows.
        5 if !rows.is_empty() => {
            let from = rng.below(rows.len());
            let key = ["name", "age", "city", "bio"][rng.below(4)];
            for id in rows.iter().skip(from).take(1 + rng.below(6)) {
                let value = match key {
                    "age" => Value::Int64(rng.int(88)),
                    "bio" => Value::from("Shosanna ".repeat(rng.below(200))),
                    _ => Value::from(["Hans", "Beatrix", "Django"][rng.below(3)]),
                };
                tx.apply(set(edges, *id, key, value)).unwrap();
            }
        }
        6 if !rows.is_empty() => {
            let id = rows[rng.below(rows.len())];
            tx.apply(remove(edges, id, "city")).unwrap();
        }
        // The store's own workload, in both tables: it can delete the edge
        // table's ends, so a case of edges leaves it out, as it could write the
        // rows of the open transaction.
        _ if !edges && followed.open_rows.is_empty() => {
            for _ in 0..=rng.below(3) {
                random_write(&mut tx, rng).unwrap();
            }
        }
        _ => {}
    }
    if rng.below(6) == 0 {
        tx.roll_back().unwrap();
    } else {
        followed.commit(tx);
    }
}

/// A row of the image deleted and another set in a transaction that stays open
/// over a checkpoint: once it commits both are changed, once it rolls back
/// neither is.
#[test]
fn a_delete_left_open_over_a_checkpoint_reads_back() {
    for commits in [true, false] {
        each(|followed| {
            let edges = followed.edges;
            let [first, middle, last] = followed.rows_of_three_cuts();
            let graph = followed.graph();
            let mut tx = followed.begin(&graph);
            for id in [first[0], middle[1], last[2]] {
                tx.change(delete(edges, id)).unwrap();
            }
            tx.change(set(edges, first[1], "age", Value::Int64(88)))
                .unwrap();
            followed.check("nothing committed");
            followed.write([set(edges, middle[0], "age", Value::Int64(3))]);
            followed.check("another write committed");
            followed.create([66_000]);
            followed.check("a row beside the open delete");
            if commits {
                followed.commit(tx);
            } else {
                tx.roll_back().unwrap();
            }
            followed.checked(if commits { "committed" } else { "rolled back" });
            assert_eq!(followed.rows().contains(&first[0]), !commits);
            followed.create([66_001]);
            followed.checked("the one after");
        });
    }
}

/// Nodes deleted together with their edges, among them one every other node
/// has an edge to: the rows of both tables and the lists of the nodes that
/// stay read back.
#[test]
fn nodes_deleted_with_their_edges_read_back() {
    for layout in LAYOUTS {
        for next in [Next::Same, Next::Read, Next::OnFile] {
            let mut followed = Followed::new(false, layout, next, false);
            let rows = followed.rows();
            let hub = rows[rows.len() / 2];
            let knows = |id: u64, src: u64, dst: u64| DataOp::CreateEdge {
                id: EdgeId::new(id),
                src: NodeId::new(src),
                dst: NodeId::new(dst),
                edge_type: ArcStr::from("KNOWS"),
                properties: properties(&[("since", Value::Int64(1988))]),
            };
            // Edge ids 50 apart, so the edges too have many cuts and vectors.
            let chain = rows
                .windows(2)
                .enumerate()
                .map(|(at, pair)| knows(at as u64 * 100, pair[0], pair[1]));
            let to_hub = rows
                .iter()
                .enumerate()
                .map(|(at, id)| knows(at as u64 * 100 + 50, *id, hub));
            followed.write(chain.chain(to_hub));
            followed.checked("the edges");
            let detach = |followed: &mut Followed, ids: &[u64]| {
                let graph = followed.graph();
                let mut tx = followed.begin(&graph);
                for id in ids {
                    tx.detach_delete(NodeId::new(*id)).unwrap();
                }
                followed.commit(tx);
            };
            let [first, _, last] = followed.rows_of_three_cuts();
            detach(&mut followed, &[first[0], last[1]]);
            followed.checked("a node of two cuts");
            let gone: Vec<u64> = first[1..].iter().copied().take(20).collect();
            detach(&mut followed, &gone);
            followed.checked("the nodes of a cut");
            detach(&mut followed, &[hub]);
            followed.checked("the node all others know");
            let node = followed.rows()[3];
            followed.write([
                create(false, 66_000),
                knows(60_000, 66_000, node),
                knows(60_001, node, 66_000),
            ]);
            followed.checked("a new node with edges");
        }
    }
}

/// A checkpoint with a larger or a smaller byte cap than the image it follows
/// was cut with.
#[test]
fn an_image_cut_with_another_byte_cap_reads_back() {
    each(|followed| {
        let edges = followed.edges;
        for (step, max_bytes) in [300, 5_000, 1 << 20, 400].into_iter().enumerate() {
            let [first, _, last] = followed.rows_of_three_cuts();
            followed.write([
                delete(edges, first[0]),
                set(edges, last[1], "age", Value::Int64(19)),
                create(edges, 66_000 + step as u64),
            ]);
            followed.caps.max_bytes = max_bytes;
            followed.checked(&format!("{max_bytes} bytes"));
            followed.create([66_100 + step as u64]);
            followed.checked(&format!("{max_bytes} bytes again"));
        }
    });
}

/// The id of a row that was reclaimed created again, at once or after a
/// checkpoint: the image holds the new row alone.
#[test]
fn an_id_created_again_after_its_reclamation_reads_back() {
    each(|followed| {
        for between in [false, true] {
            let [first, middle, _] = followed.rows_of_three_cuts();
            let ids = [first[0], middle[1]];
            followed.delete(ids);
            if between {
                followed.check("deleted");
            }
            let graph = followed.graph();
            graph.set_reclaim_limit(usize::MAX);
            graph.collect(graph.current_epoch());
            graph.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
            let edges = followed.edges;
            let again = |id: u64| create_with(edges, id, "City", &[("name", Value::from("Paris"))]);
            // A column that stays compressed parks the row, whose id is not free yet.
            let mut tx = followed.begin(&graph);
            for id in ids {
                match tx.apply(again(id)) {
                    Ok(_) | Err(crate::graph::apply::ApplyError::Exists(_)) => {}
                    Err(error) => panic!("row {id}: {error:?}"),
                }
            }
            followed.commit(tx);
            followed.checked("created again");
            followed.create([66_000 + u64::from(between)]);
            followed.checked("the one after");
        }
    });
}

// ── What a checkpoint writes ───────────────────────────────────────────

/// How many rows a mark of created and deleted rows stands for.
const MARKED: u64 = 64;

/// Asserts that `written` lies in the territories of `before`'s cuts that
/// share a mark with a row of `rows`, or of one beside them on each side,
/// which the new cuts may take in: a cut's territory runs from its
/// first row to the next cut's, the first one's from its row group's start,
/// the last one's to its end.
fn assert_near(written: &[ChunkMeta], before: &[(u64, u64)], rows: &[u64], what: &str) {
    let max = ROWS_PER_GROUP;
    let all: Vec<(u64, u64)> = before
        .iter()
        .enumerate()
        .map(|(at, (start, _))| {
            let group = start / max;
            let first = at == 0 || before[at - 1].0 / max != group;
            let from = if first { group * max } else { *start };
            let to = before
                .get(at + 1)
                .filter(|next| next.0 / max == group)
                .map_or((group + 1) * max, |next| next.0);
            (from, to)
        })
        .collect();
    let near = |(from, to): &(u64, u64)| {
        rows.iter().any(|row| {
            let marked = row / MARKED * MARKED;
            marked < *to && *from < marked + MARKED
        })
    };
    // A neighbour on each side may join them.
    let territories: Vec<(u64, u64)> = (0..all.len())
        .filter(|at| {
            let group = all[*at].0 / max;
            (at.saturating_sub(1)..(at + 2).min(all.len()))
                .any(|beside| all[beside].0 / max == group && near(&all[beside]))
        })
        .map(|at| all[at])
        .collect();
    for meta in written.iter().filter(|meta| {
        // The lists of a row group are written whole.
        meta.kind == ChunkKind::Column
    }) {
        let (start, end) = (meta.row_start, meta.row_start + u64::from(meta.row_count));
        assert!(
            territories
                .iter()
                .any(|(from, to)| (*from..*to).contains(&start))
                && territories.iter().any(|(_, to)| end <= *to),
            "{what}: {meta:?} is outside {territories:?}"
        );
    }
}

/// Runs `case` on both tables, over the layouts with several cuts in a row
/// group and every way to go on.
fn each_cut(case: impl Fn(&mut Followed)) {
    for edges in [false, true] {
        for layout in [Layout::Dense, Layout::Sparse] {
            for next in [Next::Same, Next::Read, Next::OnFile] {
                let mut followed = Followed::new(edges, layout, next, false);
                followed.go_on();
                case(&mut followed);
            }
        }
    }
}

/// Rows appended five at a time continue the last cut: a checkpoint writes at
/// most two cuts beyond those that share their mark, and the row group has
/// at most twice the cuts of a copy, and one.
#[test]
fn appended_rows_write_the_last_cut_alone() {
    each_cut(|followed| {
        for step in 0..40_u64 {
            let ids: Vec<u64> = (0..5).map(|row| 70_000 + step * 5 + row).collect();
            let before = followed.cuts();
            followed.create(ids.clone());
            let written = followed.checked("five rows");
            assert_near(&written, &before, &ids, &format!("step {step}"));
            let copy = copied(&followed.root, followed.layout.caps());
            let needed = cuts_of(&copy.metas, followed.edges).len();
            let held = followed.cuts().len();
            assert!(held <= 2 * needed + 1, "{held} cuts, a copy has {needed}");
        }
    });
}

/// A deleted row writes the cuts that share its mark alone, an emptied territory
/// nothing, and a row committed late the territory it lies in.
#[test]
fn a_row_that_comes_or_goes_writes_its_territory_alone() {
    each_cut(|followed| {
        for cut in 0..3 {
            let rows = followed.rows_of_three_cuts()[cut].clone();
            let before = followed.cuts();
            followed.delete([rows[1]]);
            let written = followed.checked("a row deleted");
            assert_ne!(cuts_of(&written, followed.edges), Vec::new());
            assert_near(&written, &before, &rows[1..2], "a row deleted");
        }
        for id in [3, 3_001, 65_537] {
            let before = followed.cuts();
            followed.create([id]);
            let written = followed.checked("an early id");
            assert_near(&written, &before, &[id], "an early id");
        }
        // Every row the marks of the last cut's rows stand for.
        let (start, end) = *followed.cuts().last().unwrap();
        let marked = start / MARKED * MARKED..end.div_ceil(MARKED) * MARKED;
        let gone: Vec<u64> = followed
            .rows()
            .into_iter()
            .filter(|id| marked.contains(id))
            .collect();
        let before = followed.cuts();
        followed.delete(gone.clone());
        let written = followed.checked("the last marks' rows emptied");
        assert_near(&written, &before, &gone, "the last marks' rows emptied");
    });
}

/// After most rows were deleted, a few at a time and all over the table, the
/// cuts left have joined: at most twice those of a copy, and one, in each of
/// the two row groups.
#[test]
fn cuts_emptied_by_deletes_join() {
    each_cut(|followed| {
        let mut rng = Rng::new(19);
        let cuts = followed.cuts().len();
        while followed.rows().len() > 24 {
            let rows = followed.rows();
            let from = rng.below(rows.len());
            followed.delete(rows.iter().copied().skip(from).take(1 + rng.below(9)));
            followed.checked("a few rows deleted");
            let copy = copied(&followed.root, followed.caps);
            let needed = cuts_of(&copy.metas, followed.edges)
                .iter()
                .filter(|cut| cut.0 < ENDS[0])
                .count();
            let held = followed.cuts().len();
            assert!(held <= 2 * (needed + 1), "{held} cuts, a copy has {needed}");
        }
        assert!(followed.cuts().len() * 2 < cuts, "of {cuts} cuts");
    });
}

/// Two cuts without a mark in common, each left half empty by a checkpoint of its
/// own, join at the second.
#[test]
fn two_half_empty_neighbours_join() {
    for edges in [false, true] {
        let mut followed = Followed::new(edges, Layout::Sparse, Next::Same, false);
        // A cut and the one after it.
        let mark = |row: u64| row / MARKED;
        let rows = followed.rows();
        let of = |cut: (u64, u64)| -> Vec<u64> {
            rows.iter()
                .copied()
                .filter(|id| (cut.0..cut.1).contains(id))
                .collect()
        };
        let cuts = followed.cuts();
        let (a, b) = (of(cuts[1]), of(cuts[2]));
        let deleted = [a.len() * 3 / 4, b.len() / 4];
        // Each delete marks one of the two alone.
        assert_ne!(mark(a[deleted[0] - 1]), mark(b[0]), "{cuts:?}");
        assert_ne!(mark(b[deleted[1]]), mark(a[a.len() - 1]), "{cuts:?}");
        followed.delete(a[..deleted[0]].iter().copied());
        followed.checked("the first half empty");
        followed.delete(b[deleted[1]..].iter().copied());
        followed.checked("the second half empty");
        let left = [a[a.len() - 1], b[0]];
        let holds = followed
            .cuts()
            .iter()
            .filter(|cut| left.iter().any(|id| (cut.0..cut.1).contains(id)))
            .count();
        assert_eq!(holds, 1, "edges {edges}: {:?}", followed.cuts());
    }
}

/// Long texts removed leave small cuts, more of them the longer the texts
/// were. A new row at either end joins them all, and measures each row a few
/// times at most, however many cuts there are.
#[test]
fn many_small_cuts_join_without_a_measure_of_all_for_each() {
    for (edges, row, length) in [false, true].into_iter().flat_map(|edges| {
        [9_000, 12_000]
            .into_iter()
            .flat_map(move |row| [1_000, 4_000].map(|length| (edges, row, length)))
    }) {
        let what = format!("edges {edges}, row {row}, texts of {length}");
        let mut followed = Followed::new(edges, Layout::Dense, Next::Same, false);
        followed.caps.max_bytes = 40_000;
        let ids = 10_000..11_000_u64;
        let bio = [("bio", Value::from("x".repeat(length)))];
        followed.write(ids.clone().map(|id| create_with(edges, id, "Person", &bio)));
        followed.checked(&what);
        followed.write(ids.map(|id| remove(edges, id, "bio")));
        followed.checked(&what);
        let before = followed.cuts().len();
        assert!(before > length / 50, "{what}: {before} cuts");
        MEASURED.set(0);
        followed.write([create_with(edges, row, "Person", &[])]);
        followed.checked(&what);
        let (measured, rows) = (MEASURED.get(), followed.rows().len());
        assert!(followed.cuts().len() <= 6, "{what}: {:?}", followed.cuts());
        assert!(measured <= 5 * rows, "{what}: {measured} of {rows} rows");
    }
}

/// A neighbour whose stored bytes alone pass the cap with the new cut is not
/// read.
#[test]
fn a_full_neighbour_is_not_read() {
    // No codec makes these smaller, so a full cut's stored bytes are near the cap.
    let text = |id: u64| {
        let mut rng = Rng::new(id + 1);
        let text: String = (0..64)
            .map(|_| char::from(b'!' + u8::try_from(rng.below(90)).unwrap()))
            .collect();
        Value::from(text)
    };
    for edges in [false, true] {
        let mut followed = Followed::new(edges, Layout::Dense, Next::OnFile, false);
        // 40 rows to a cut of 4 KB, every 100th id.
        followed.caps.max_bytes = 4_096;
        let ids = (700..1_100_u64).map(|row| row * 100);
        followed.write(ids.map(|id| create_with(edges, id, "Person", &[("bio", text(id))])));
        followed.checked("full cuts");
        // A new row reads only the columns it has a value of; a deleted one
        // would bring all of its row group's before the checkpoint.
        let row = 90_001;
        let cuts = followed.cuts();
        followed.write([create(edges, row)]);
        let from = followed.image.file.fetched.lock().len();
        let next = checkpoint_with(
            &followed.root,
            Some((image_id(followed.iteration), &followed.image)),
            followed.iteration + 1,
            followed.caps,
            None,
        );
        let read: std::collections::BTreeSet<u64> = next.image.file.fetched.lock()[from..]
            .iter()
            .filter(|meta| {
                matches!(
                    meta.namespace,
                    ChunkNamespace::NodeProperties | ChunkNamespace::EdgeProperties
                )
            })
            .map(|meta| meta.row_start)
            .collect();
        let marked = row / MARKED * MARKED;
        let near: std::collections::BTreeSet<u64> = cuts
            .iter()
            .zip(cuts.iter().skip(1).map(|next| next.0).chain([u64::MAX]))
            .filter(|(cut, to)| cut.0 < marked + MARKED && marked < *to)
            .map(|(cut, _)| cut.0)
            .collect();
        assert_eq!(read, near, "edges {edges}: only the cuts written anew");
    }
}

/// A checkpoint after a new row in a row group in the file reads the chunks of
/// the cuts it writes again and of one on each side, and no other cut's values.
#[test]
fn a_new_row_reads_its_own_cuts_from_the_file() {
    for edges in [false, true] {
        let mut followed = Followed::new(edges, Layout::Dense, Next::OnFile, false);
        followed.go_on();
        let before = followed.cuts();
        let row = 5_000;
        followed.write([create_with(edges, row, "Person", &[])]);
        let caps = followed.layout.caps();
        let from = followed.image.file.fetched.lock().len();
        let next = checkpoint_with(
            &followed.root,
            Some((image_id(followed.iteration), &followed.image)),
            followed.iteration + 1,
            caps,
            None,
        );
        let file = Arc::clone(&next.image.file);
        let read: Vec<ChunkMeta> = file.fetched.lock()[from..]
            .iter()
            .filter(|meta| {
                matches!(
                    meta.namespace,
                    ChunkNamespace::NodeProperties | ChunkNamespace::EdgeProperties
                )
            })
            .copied()
            .collect();
        assert_ne!(read, Vec::new(), "edges {edges}: the rows beside it");
        let near: Vec<usize> = (0..before.len())
            .filter(|at| {
                let marked = row / MARKED * MARKED;
                let to = before.get(at + 1).map_or(u64::MAX, |next| next.0);
                before[*at].0 < marked + MARKED && marked < to
            })
            .collect();
        // One beside them on each side, which may join them.
        let first = near[0].saturating_sub(1);
        let last = (near[near.len() - 1] + 1).min(before.len() - 1);
        let near = &before[first..=last];
        for meta in read {
            assert!(
                near.iter().any(|(start, _)| *start == meta.row_start),
                "edges {edges}: {meta:?} is read for {near:?}"
            );
        }
    }
}

/// A group whose every cut has a row that came or went is gathered in batches,
/// and written as when all its rows are gathered at once.
#[test]
fn a_group_of_which_no_cut_is_kept_is_written_the_same_in_batches() {
    for edges in [false, true] {
        for next in [Next::Same, Next::OnFile] {
            let written = |batch: (usize, usize)| {
                let mut followed = Followed::new(edges, Layout::Dense, next, false);
                followed.go_on();
                let rows = followed.rows();
                let cuts = followed.cuts().into_iter();
                followed.delete(cuts.filter_map(|(start, end)| {
                    rows.iter().copied().find(|id| (start..end).contains(id))
                }));
                followed.create([65_800]);
                // Without those of the copy the check writes first.
                let mut copied = 0;
                let (_, batches) = batches::with(batch, || {
                    followed.check_around("every cut", || copied = batches::so_far(), || {})
                });
                let Written { metas, bytes, .. } = followed.image;
                (metas, bytes, batches - copied)
            };
            let whole = written(batches::AT_ONCE);
            assert!(whole.2 >= 2, "{} groups written whole", whole.2);
            for batch in batches::BATCHES {
                let found = written(batch);
                assert!(
                    (&found.0, &found.1) == (&whole.0, &whole.1),
                    "batches of {batch:?} write other chunks"
                );
                assert!(batch.0 != 1 || found.2 > 100, "{} batches", found.2);
            }
        }
    }
}
