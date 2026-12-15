//! Named graphs: the row-group stores a root store holds by name, as
//! `LpgStore` holds them (P1).
//!
//! The root store is the default graph, id 0; each named graph is a store of
//! its own with the id it was created with. Ids only grow, so a dropped
//! graph's id is never given again, and a graph created again under a
//! dropped name is a new store with a new id. A dropped graph's store
//! refuses every write through its [`GraphBackend`],
//! so a writer that resolved it before the drop changes nothing a commit
//! would log for it.
//!
//! A section holds the root and its named graphs together:
//! [`RowGroupStore::write_section`] writes them in id order with the next
//! graph id, [`RowGroupStore::read_section`] restores them with their ids.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use grafeo_common::memory::arena::AllocError;
use grafeo_common::storage::{ChunkCaps, SectionSink, SectionSource};
use grafeo_common::types::EpochId;
use grafeo_common::utils::error::{Error, Result};
use grafeo_common::utils::hash::{FxHashMap, FxHashSet};
use parking_lot::RwLock;

use super::RowGroupStore;
use super::section::{
    DamagedStreams, GraphToWrite, LeftOut, LoadedGraph, Values, read_lpg_section_into,
    read_lpg_section_lazily, write_lpg_section_with_history,
};
use crate::graph::apply::ApplyError;

/// A store's place among the graphs: the named graphs it holds (a root's),
/// its own graph id, the next id, and whether it was dropped.
#[derive(Debug)]
pub(super) struct Graphs {
    /// The named graphs by name, in a hash map as `LpgStore`'s: its seed is
    /// its own, so the names list in no promised order.
    pub(super) named: RwLock<FxHashMap<String, Arc<RowGroupStore>>>,
    /// This graph's id in the file: 0 for the default graph, the id it was
    /// created with for a named graph. Atomic only so a load can give a
    /// graph an earlier step of the same open created the id the file holds.
    id: AtomicU32,
    /// The id the next named graph created in this store gets (1 for a new
    /// store); it only grows.
    next_id: AtomicU32,
    /// Whether this store is a named graph that was dropped.
    dropped: AtomicBool,
}

impl Default for Graphs {
    fn default() -> Self {
        Self {
            named: RwLock::new(FxHashMap::default()),
            id: AtomicU32::new(0),
            next_id: AtomicU32::new(1),
            dropped: AtomicBool::new(false),
        }
    }
}

impl Graphs {
    /// Takes the next graph id. The caller holds `named` for writing, so ids
    /// are given out one at a time.
    fn take_id(&self) -> std::result::Result<u32, AllocError> {
        let id = self.next_id.load(Ordering::Acquire);
        let next = id
            .checked_add(1)
            .ok_or(AllocError::IdsExhausted { what: "graph" })?;
        self.next_id.store(next, Ordering::Release);
        Ok(id)
    }

    /// A new store for a named graph of `root`, with the next graph id,
    /// keeping history and backward edges as the root does. A named graph
    /// creates none: what walks the graphs (the collect, the reclamation,
    /// the section) goes one level deep.
    fn new_graph(
        &self,
        root: &RowGroupStore,
    ) -> std::result::Result<Arc<RowGroupStore>, AllocError> {
        if self.id.load(Ordering::Acquire) != 0 {
            return Err(AllocError::NestedGraph);
        }
        let mut store = RowGroupStore::with_backward_edges(root.keeps_backward_edges());
        store.ledger = root.shared_ledger();
        store.graphs.id.store(self.take_id()?, Ordering::Release);
        store.set_keeps_history(root.keeps_history());
        if let Some(manager) = root.memory_manager() {
            store.attach_memory(Arc::clone(manager));
        }
        if let Some(generation) = root.planning_generation() {
            store.attach_planning_generation(Arc::clone(generation));
        }
        #[cfg(feature = "vector-index")]
        if let Some(notice) = root.index_notice() {
            store.attach_index_notice(Arc::clone(notice));
        }
        if let Some(files) = root.files() {
            store.attach_files(Arc::clone(files));
        }
        if let Some(spill) = root.kept_on_disk() {
            store.keep_vector_columns_on_disk(Arc::clone(spill));
        }
        Ok(Arc::new(store))
    }
}

impl RowGroupStore {
    /// Returns a named graph by name, or `None` if it does not exist.
    #[must_use]
    pub fn graph(&self, name: &str) -> Option<Arc<RowGroupStore>> {
        self.graphs.named.read().get(name).cloned()
    }

    /// Returns a named graph, creating it if it does not exist.
    ///
    /// # Errors
    ///
    /// Returns [`AllocError::IdsExhausted`] once every graph id was given
    /// out, and [`AllocError::NestedGraph`] on a named graph.
    pub fn graph_or_create(
        &self,
        name: &str,
    ) -> std::result::Result<Arc<RowGroupStore>, AllocError> {
        if let Some(graph) = self.graph(name) {
            return Ok(graph);
        }
        let mut named = self.graphs.named.write();
        // Created meanwhile, between the two locks.
        if let Some(graph) = named.get(name) {
            return Ok(Arc::clone(graph));
        }
        let graph = self.graphs.new_graph(self)?;
        named.insert(name.to_string(), Arc::clone(&graph));
        Ok(graph)
    }

    /// A new graph that no name reaches yet, for a transaction that creates one: it
    /// writes there, and [`install_graph`](Self::install_graph) names it at the commit.
    ///
    /// # Errors
    ///
    /// Returns [`AllocError::IdsExhausted`] once every graph id was given
    /// out, and [`AllocError::NestedGraph`] on a named graph.
    pub fn new_unnamed_graph(&self) -> std::result::Result<Arc<RowGroupStore>, AllocError> {
        // The lock of the names makes taking the next id one step.
        let _named = self.graphs.named.write();
        self.graphs.new_graph(self)
    }

    /// Gives `graph`, from [`new_unnamed_graph`](Self::new_unnamed_graph), the name
    /// `name`. Returns `false` if a graph has it already.
    pub fn install_graph(&self, name: &str, graph: Arc<RowGroupStore>) -> bool {
        let mut named = self.graphs.named.write();
        if named.contains_key(name) {
            return false;
        }
        named.insert(name.to_string(), graph);
        true
    }

    /// Creates a named graph. Returns `true` on success, `false` if it
    /// already exists.
    ///
    /// # Errors
    ///
    /// Returns [`AllocError::IdsExhausted`] once every graph id was given
    /// out, and [`AllocError::NestedGraph`] on a named graph.
    pub fn create_graph(&self, name: &str) -> std::result::Result<bool, AllocError> {
        let mut named = self.graphs.named.write();
        if named.contains_key(name) {
            return Ok(false);
        }
        let graph = self.graphs.new_graph(self)?;
        named.insert(name.to_string(), graph);
        Ok(true)
    }

    /// Drops a named graph. Returns `false` if it did not exist. Its id is
    /// not given out again: a graph created later under the same name gets
    /// a new one.
    ///
    /// The dropped graph's store refuses every write through its
    /// [`GraphBackend`](crate::graph::GraphBackend) from now on (see
    /// [`is_dropped`](Self::is_dropped)).
    pub fn drop_graph(&self, name: &str) -> bool {
        let removed = self.graphs.named.write().remove(name);
        if let Some(graph) = &removed {
            // Under its lock: a collect or a reclamation of it ran before, and
            // moved the ledger, or sees it dropped and leaves the ledger alone.
            let inner = graph.inner.write();
            graph.graphs.dropped.store(true, Ordering::Release);
            graph.leave_ledger(&inner);
        }
        removed.is_some()
    }

    /// Whether this store is a named graph that was dropped (see
    /// [`drop_graph`](Self::drop_graph)).
    #[must_use]
    pub fn is_dropped(&self) -> bool {
        self.graphs.dropped.load(Ordering::Acquire)
    }

    /// The latest epoch a write was stamped at in this store or any of its
    /// named graphs: each graph keeps its own epoch, and a raw write to a
    /// named graph moves only that graph's.
    #[must_use]
    pub fn latest_epoch(&self) -> EpochId {
        self.graphs
            .named
            .read()
            .values()
            .map(|graph| graph.current_epoch())
            .fold(self.current_epoch(), EpochId::max)
    }

    /// Whether a write put a point into the store or one of its named
    /// graphs, or the store was marked as one that may hold points
    /// ([`mark_points`](Self::mark_points)); it stays so.
    #[must_use]
    pub fn holds_points(&self) -> bool {
        self.points.load(Ordering::Acquire)
            || self
                .graphs
                .named
                .read()
                .values()
                .any(|graph| graph.holds_points())
    }

    /// Marks the store as one that may hold points: a store loaded from an
    /// image whose values may use the point tag.
    pub fn mark_points(&self) {
        self.points.store(true, Ordering::Release);
    }

    /// Returns all named graph names, in no promised order (as `LpgStore`).
    #[must_use]
    pub fn graph_names(&self) -> Vec<String> {
        self.graphs.named.read().keys().cloned().collect()
    }

    /// The named graphs that list a vector, the ones a collect has work in
    /// (see [`gc_versions`](Self::gc_versions)).
    pub(super) fn listing_graphs(&self) -> Vec<Arc<RowGroupStore>> {
        self.graphs
            .named
            .read()
            .values()
            .filter(|graph| graph.has_listed())
            .cloned()
            .collect()
    }

    /// Its named graphs with a waiting row (`reclaim`).
    pub(super) fn graphs_with_waiting(&self) -> Vec<Arc<RowGroupStore>> {
        self.graphs
            .named
            .read()
            .values()
            .filter(|graph| graph.has_waiting())
            .cloned()
            .collect()
    }

    /// Returns the number of named graphs.
    #[must_use]
    pub fn graph_count(&self) -> usize {
        self.graphs.named.read().len()
    }

    /// This graph's id: 0 for the default graph, the id it was created with
    /// for a named graph.
    #[must_use]
    pub(crate) fn graph_id(&self) -> u32 {
        self.graphs.id.load(Ordering::Acquire)
    }

    /// The id the next named graph created in this store gets.
    #[must_use]
    pub(crate) fn next_graph_id(&self) -> u32 {
        self.graphs.next_id.load(Ordering::Acquire)
    }

    /// Restores the named graphs `graphs` (`(id, name)`, each id from 1 and
    /// below `next_graph_id`, each id and name once) with their ids, as a
    /// load does, and makes `next_graph_id` the next graph id at least.
    /// Returns the graphs' stores, in the order of `graphs`.
    ///
    /// A graph this store holds already was created in this process (an
    /// earlier step of the open creates some, as the catalog does for a
    /// schema's graphs), so its id was never written: a listed one takes its
    /// id from `graphs`, and one not listed moves to an id at or above
    /// `next_graph_id`, so no two graphs share an id.
    ///
    /// # Errors
    ///
    /// Returns what is wrong when an id is 0 or not below `next_graph_id`,
    /// or when every graph id is given out; nothing changed then.
    pub(crate) fn restore_graphs(
        &self,
        graphs: &[(u32, &str)],
        next_graph_id: u32,
    ) -> std::result::Result<Vec<Arc<RowGroupStore>>, String> {
        let mut named = self.graphs.named.write();
        if let Some((id, name)) = graphs
            .iter()
            .find(|(id, _)| *id == 0 || *id >= next_graph_id)
        {
            return Err(format!(
                "graph {name:?} has id {id}, where named graphs have ids from 1 below \
                 {next_graph_id}"
            ));
        }
        let listed: FxHashSet<&str> = graphs.iter().map(|(_, name)| *name).collect();
        let unlisted = named
            .keys()
            .filter(|name| !listed.contains(name.as_str()))
            .count();
        let next = self.next_graph_id().max(next_graph_id);
        if u32::try_from(unlisted)
            .ok()
            .and_then(|count| next.checked_add(count))
            .is_none()
        {
            return Err(AllocError::IdsExhausted { what: "graph" }.to_string());
        }
        self.graphs.next_id.store(next, Ordering::Release);
        for (name, graph) in named.iter() {
            if !listed.contains(name.as_str()) {
                let id = self.graphs.take_id().map_err(|error| error.to_string())?;
                graph.graphs.id.store(id, Ordering::Release);
            }
        }
        let backward_edges = self.keeps_backward_edges();
        let mut restored = Vec::with_capacity(graphs.len());
        for &(id, name) in graphs {
            let graph = Arc::clone(named.entry(name.to_string()).or_insert_with(|| {
                let mut graph = RowGroupStore::with_backward_edges(backward_edges);
                graph.ledger = self.shared_ledger();
                if let Some(manager) = self.memory_manager() {
                    graph.attach_memory(Arc::clone(manager));
                }
                if let Some(generation) = self.planning_generation() {
                    graph.attach_planning_generation(Arc::clone(generation));
                }
                #[cfg(feature = "vector-index")]
                if let Some(notice) = self.index_notice() {
                    graph.attach_index_notice(Arc::clone(notice));
                }
                if let Some(files) = self.files() {
                    graph.attach_files(Arc::clone(files));
                }
                if let Some(spill) = self.kept_on_disk() {
                    graph.keep_vector_columns_on_disk(Arc::clone(spill));
                }
                Arc::new(graph)
            }));
            graph.graphs.id.store(id, Ordering::Release);
            graph.set_keeps_history(self.keeps_history());
            restored.push(graph);
        }
        Ok(restored)
    }

    /// Refuses every write once the graph is dropped: a writer that resolved
    /// the graph before would log its write under the graph's name, and
    /// replay would create the graph again for it.
    pub(super) fn refuse_if_dropped(&self) -> std::result::Result<(), ApplyError> {
        if self.is_dropped() {
            return Err(ApplyError::Refused(
                "the graph was dropped: it takes no more writes".to_string(),
            ));
        }
        Ok(())
    }

    /// Writes the `LPG_STORE` section (version 5) of this store and its
    /// named graphs at the latest epoch any of them was stamped or moved at
    /// (see [`write_section_at`](Self::write_section_at)).
    ///
    /// # Errors
    ///
    /// As [`write_lpg_section`](super::section::write_lpg_section).
    pub fn write_section(&self, caps: ChunkCaps, sink: &mut dyn SectionSink) -> Result<()> {
        let epoch = self
            .graph_names()
            .iter()
            .filter_map(|name| self.graph(name))
            .map(|graph| graph.current_epoch())
            .fold(self.current_epoch(), std::cmp::max);
        self.write_section_at(epoch, caps, sink)
    }

    /// Writes the `LPG_STORE` section (version 5) of this store and its
    /// named graphs: the default graph (id 0) first, then the named graphs
    /// by id, each graph's committed state at `epoch` (the rows, values and
    /// labels a reader at `epoch` sees: nothing of a transaction still
    /// open, nothing committed later), and the next graph id. A graph
    /// dropped while the names are read is left out.
    ///
    /// `epoch` is at or after the horizon the graphs were last collected at;
    /// a checkpoint passes the epoch it records, which every commit it holds
    /// is stamped at or before.
    ///
    /// # Errors
    ///
    /// As [`write_lpg_section`](super::section::write_lpg_section).
    pub fn write_section_at(
        &self,
        epoch: EpochId,
        caps: ChunkCaps,
        sink: &mut dyn SectionSink,
    ) -> Result<()> {
        self.write_section_with_history(epoch, None, caps, sink)
    }

    /// Writes the `LPG_STORE` section as
    /// [`write_section_at`](Self::write_section_at) does, and with
    /// `history_from` (an epoch H before `epoch`, at or after the horizon
    /// the graphs were last collected at) each graph's history from H: what
    /// a reader at any epoch from H to `epoch` reads (see
    /// [`write_lpg_section_with_history`]). A checkpoint of a database that
    /// keeps history passes the start of its retention window.
    ///
    /// # Errors
    ///
    /// As [`write_lpg_section_with_history`].
    pub fn write_section_with_history(
        &self,
        epoch: EpochId,
        history_from: Option<EpochId>,
        caps: ChunkCaps,
        sink: &mut dyn SectionSink,
    ) -> Result<()> {
        let mut named: Vec<(String, Arc<RowGroupStore>)> = self
            .graphs
            .named
            .read()
            .iter()
            .map(|(name, graph)| (name.clone(), Arc::clone(graph)))
            .collect();
        named.sort_unstable_by_key(|(_, graph)| graph.graph_id());
        let graphs: Vec<GraphToWrite<'_>> = std::iter::once(GraphToWrite {
            id: 0,
            name: "",
            store: self,
        })
        .chain(named.iter().map(|(name, graph)| GraphToWrite {
            id: graph.graph_id(),
            name: name.as_str(),
            store: graph,
        }))
        .collect();
        // Read after the graphs: above every graph id written.
        write_lpg_section_with_history(
            &graphs,
            self.next_graph_id(),
            epoch,
            history_from,
            caps,
            sink,
        )
    }

    /// Reads an `LPG_STORE` section of version 4 or 5 into this store, a root:
    /// the default graph's data into the store itself, each named graph's
    /// into the store of its name (one created before the load is kept,
    /// see `restore_graphs`), with the file's ids
    /// and next graph id. What a graph held before is replaced; a graph
    /// the section does not name keeps its data. The graphs keep the
    /// adjacency this store keeps, whatever the section holds (see
    /// [`read_lpg_section_with_backward_edges`](super::section::read_lpg_section_with_backward_edges)).
    ///
    /// # Errors
    ///
    /// As [`read_lpg_section_with_backward_edges`](super::section::read_lpg_section_with_backward_edges), and
    /// [`Error::Corruption`] for a default graph with a name or a name two
    /// graphs share. Nothing changed then.
    pub fn read_section(&self, source: &dyn SectionSource) -> Result<()> {
        self.read_section_from(source, None).map(|_| ())
    }

    /// Reads a section as [`read_section`](Self::read_section) does, one
    /// whose history starts at `history_from`, and returns what it left out
    /// of the graphs, and the graphs whose counts or bounds of values are
    /// damaged, read whole all the same.
    ///
    /// # Errors
    ///
    /// As [`read_section`](Self::read_section).
    pub(super) fn read_section_from(
        &self,
        source: &dyn SectionSource,
        history_from: Option<EpochId>,
    ) -> Result<(LeftOut, Vec<DamagedStreams>)> {
        let backward_edges = self.keeps_backward_edges();
        // Only a store with a file reads a part back from it.
        let lazily = match self.files() {
            Some(_) => read_lpg_section_lazily(source, backward_edges, history_from)?,
            None => None,
        };
        let (next_graph_id, loaded) = match lazily {
            Some(read) => read,
            None => {
                let values = Values::Kept(self.memory_manager());
                read_lpg_section_into(source, backward_edges, values, history_from)?
            }
        };
        let mut left_out = LeftOut::default();
        let mut damaged = Vec::new();
        let mut default: Option<RowGroupStore> = None;
        let mut named: Vec<LoadedGraph> = Vec::with_capacity(loaded.len());
        let mut names: FxHashSet<String> = FxHashSet::default();
        for mut graph in loaded {
            left_out += graph.left_out;
            if let Some(error) = graph.damaged_streams.take() {
                let graph = graph.name.clone();
                damaged.push(DamagedStreams { graph, error });
            }
            if graph.id == 0 {
                if !graph.name.is_empty() {
                    return Err(Error::corruption(format!(
                        "LPG metadata chunk: graph 0, the default graph, is named {:?}",
                        graph.name
                    )));
                }
                default = Some(graph.store);
            } else if !names.insert(graph.name.clone()) {
                return Err(Error::corruption(format!(
                    "LPG metadata chunk: two graphs are named {:?}",
                    graph.name
                )));
            } else {
                named.push(graph);
            }
        }
        let listed: Vec<(u32, &str)> = named
            .iter()
            .map(|graph| (graph.id, graph.name.as_str()))
            .collect();
        let targets = self
            .restore_graphs(&listed, next_graph_id)
            .map_err(|error| Error::corruption(format!("LPG section: {error}")))?;
        if let Some(store) = default {
            self.install(store);
        }
        for (target, graph) in targets.iter().zip(named) {
            target.install(graph.store);
        }
        #[cfg(feature = "testing-residency")]
        self.check_reload_mode(source, history_from);
        Ok((left_out, damaged))
    }

    /// Replaces this store's data with `loaded`'s: its rows, dictionaries
    /// and counts, and its indexes, which a loaded store has none of (the
    /// loader builds them from the rows, as the catalog defines them); the
    /// next ids and the epoch move to the loaded ones when those are later.
    /// The named graphs and the graph id stay.
    fn install(&self, loaded: RowGroupStore) {
        let listed = loaded.has_listed();
        let mut inner = loaded.inner.into_inner();
        // The load counted what it loaded by one walk (its rows bypass
        // `apply`); the account takes its grants from this store's manager,
        // as the load's cold chunks did.
        if let Some(manager) = self.memory_manager() {
            inner.account.attach(Arc::clone(manager));
        }
        let mut current = self.inner.write();
        // The replaced waiting rows leave the shared ledger, as in `clear`.
        if !self.is_dropped() {
            self.leave_ledger(&current);
        }
        self.has_waiting.store(false, Ordering::Release);
        *current = inner;
        self.note_declared(&current.indexes);
        drop(current);
        if listed {
            // The history it loaded: the next collect has work.
            self.note_listed();
        }
        self.next_node_id
            .fetch_max(loaded.next_node_id.into_inner(), Ordering::AcqRel);
        self.next_edge_id
            .fetch_max(loaded.next_edge_id.into_inner(), Ordering::AcqRel);
        self.epoch
            .fetch_max(loaded.epoch.into_inner(), Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use grafeo_common::types::ReadView;
    use std::sync::Arc;

    use grafeo_common::storage::{
        ChunkCaps, ImageSource, MemoryImage, SectionSink, SectionSource, SectionType,
    };
    use grafeo_common::types::{EpochId, Value};
    use grafeo_common::utils::error::Error;

    use crate::graph::apply::GraphBackend;
    use crate::graph::conformance::{Tx, committed, people};
    use crate::graph::rowgroup::RowGroupStore;
    use crate::graph::rowgroup::section::{GraphToWrite, LPG_SECTION_VERSION, write_lpg_section};
    use crate::graph::traits::GraphStore;

    /// An image holding one LPG section, written by `write`.
    fn image(write: impl FnOnce(&mut dyn SectionSink)) -> MemoryImage {
        let mut image = MemoryImage::new();
        image
            .begin_section(SectionType::LpgStore, LPG_SECTION_VERSION)
            .unwrap();
        write(&mut image);
        image
    }

    fn source(image: &MemoryImage) -> Box<dyn SectionSource + '_> {
        image.section_source(SectionType::LpgStore).unwrap()
    }

    /// A root with people, trips (Vincent visited Paris), an empty archive,
    /// and a gap where travel was: its id is not given again.
    fn travels() -> RowGroupStore {
        let root = RowGroupStore::new();
        people(&root).unwrap();
        root.create_graph("trips").unwrap();
        root.create_graph("travel").unwrap();
        root.create_graph("archive").unwrap();
        let trips = root.graph("trips").unwrap();
        let mut tx = Tx::begin(&*trips, 10);
        let vincent = tx
            .create_node(&["Person"], &[("name", Value::from("Vincent"))])
            .unwrap();
        let paris = tx
            .create_node(&["City"], &[("name", Value::from("Paris"))])
            .unwrap();
        tx.create_edge(vincent, paris, "VISITED", &[("since", Value::Int64(1994))])
            .unwrap();
        tx.commit().unwrap();
        let travel = root.graph("travel").unwrap();
        let mut tx = Tx::begin(&*travel, 11);
        tx.create_node(&["Person"], &[]).unwrap();
        tx.commit().unwrap();
        assert!(root.drop_graph("travel"));
        root
    }

    fn paris() -> Value {
        Value::Point(grafeo_common::types::Point::wgs84(2.3522, 48.8566).unwrap())
    }

    /// A store notes, for good, a point any write puts into it or into one of
    /// its named graphs: what gives its image the points revision. A store
    /// loaded from such an image is marked as one.
    #[test]
    fn a_store_notes_every_point_written_into_it_and_its_named_graphs() {
        use grafeo_common::change::DataOp;
        use grafeo_common::types::NodeId;

        use crate::graph::apply::Writer;

        let root = travels();
        assert!(!root.holds_points(), "no point written");
        let trips = root.graph("trips").unwrap();
        let mut tx = Tx::begin(&*trips, 12);
        tx.create_node(&["City"], &[("at", paris())]).unwrap();
        tx.commit().unwrap();
        assert!(trips.holds_points(), "a transaction's create");
        assert!(root.holds_points(), "through a named graph");
        assert!(!root.graph("archive").unwrap().holds_points());

        let raw = RowGroupStore::new();
        let node = raw.create_node(&["City"]);
        raw.set_node_property(node, "name", Value::from("Paris"));
        assert!(!raw.holds_points());
        raw.set_node_property(node, "at", Value::List(vec![paris()].into()));
        assert!(raw.holds_points(), "a raw write, inside a list");

        let chunked = RowGroupStore::new();
        let ids = chunked.reserve_node_ids(2).unwrap();
        let ops: Vec<DataOp> = ids
            .map(|id| DataOp::CreateNode {
                id: NodeId::new(id),
                labels: std::iter::once("City".into()).collect(),
                properties: vec![("at".into(), paris())],
            })
            .collect();
        chunked
            .apply_chunk(
                &ops,
                Writer::Immediate {
                    epoch: EpochId::new(1),
                    before_images: false,
                },
            )
            .unwrap();
        assert!(chunked.holds_points(), "a chunk of creates");

        let loaded = RowGroupStore::new();
        loaded.mark_points();
        assert!(loaded.holds_points(), "marked");
    }

    /// Checks that `loaded` holds what `store` had committed, and its ids.
    fn assert_same(loaded: &RowGroupStore, store: &RowGroupStore, what: &str) {
        let (found, expected) = (committed(loaded), committed(store));
        found.consistent(what).unwrap();
        assert_eq!(
            (&found.nodes, &found.edges),
            (&expected.nodes, &expected.edges),
            "{what}"
        );
        assert_eq!(
            loaded.all_labels().unwrap(),
            store.all_labels().unwrap(),
            "{what}: labels"
        );
        assert_eq!(
            loaded.node_count(ReadView::latest()).unwrap(),
            store.node_count(ReadView::latest()).unwrap(),
            "{what}: count"
        );
        assert_eq!(loaded.graph_id(), store.graph_id(), "{what}: the graph id");
        let next = |store: &RowGroupStore| {
            (
                store.reserve_node_ids(1).unwrap().start,
                store.reserve_edge_ids(1).unwrap().start,
            )
        };
        assert_eq!(next(loaded), next(store), "{what}: the next ids");
    }

    /// A section read over a root and a named graph whose deleted rows wait
    /// replaces their data: what those rows held leaves the shared ledger.
    #[test]
    fn a_reread_section_takes_the_replaced_waiting_rows_off_the_ledger() {
        use crate::graph::rowgroup::{ReclaimBudget, ReclaimCause};

        let root = RowGroupStore::new();
        root.set_reclaim_limit(usize::MAX);
        let trips = root.graph_or_create("trips").unwrap();
        for store in [&root, &*trips] {
            let people = people(store).unwrap();
            let mut tx = Tx::begin(store, 10);
            tx.delete_edge(people.gus_mia).unwrap();
            tx.delete_node(people.mia).unwrap();
            let deleted = tx.commit().unwrap();
            store.collect(deleted);
        }
        assert_eq!(root.reclaimable().rows, 4, "a node and an edge each");

        let written = image(|sink| root.write_section(ChunkCaps::DEFAULT, sink).unwrap());
        root.read_section(&*source(&written)).unwrap();
        let reread = root.graph("trips").unwrap();
        assert!(Arc::ptr_eq(&reread, &trips), "the graph is reused");
        assert_eq!(root.reclaimable().rows, 0, "{:?}", root.reclaimable());
        assert_eq!(root.reclaimable().bytes, 0);
        // Nothing waits, and nothing drifts.
        root.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
        assert_eq!(root.reclaimable().rows, 0);
    }

    /// A named graph creates no graph of its own, by any of the three calls:
    /// the collect, the reclamation and the section go one level deep.
    #[test]
    fn a_named_graph_creates_no_graph_of_its_own() {
        use grafeo_common::memory::arena::AllocError;

        let root = RowGroupStore::new();
        let trips = root.graph_or_create("trips").unwrap();
        assert!(matches!(
            trips.graph_or_create("legs"),
            Err(AllocError::NestedGraph)
        ));
        assert!(matches!(
            trips.create_graph("legs"),
            Err(AllocError::NestedGraph)
        ));
        assert!(matches!(
            trips.new_unnamed_graph(),
            Err(AllocError::NestedGraph)
        ));
        assert!(trips.graph("legs").is_none());
        assert!(root.graph_or_create("legs").is_ok(), "the root still does");
    }

    /// A root and its named graphs round trip through one section: the
    /// names, ids, data and next ids of each, and the next graph id past a
    /// dropped graph's; the loaded root writes the same section again.
    #[test]
    fn a_root_with_named_graphs_round_trips() {
        let root = travels();
        let written = image(|sink| root.write_section(ChunkCaps::DEFAULT, sink).unwrap());
        let loaded = RowGroupStore::new();
        loaded.read_section(&*source(&written)).unwrap();

        let again = image(|sink| loaded.write_section(ChunkCaps::DEFAULT, sink).unwrap());
        let (first, second) = (source(&written), source(&again));
        assert_eq!(first.chunks(), second.chunks(), "the same chunks again");
        for index in 0..first.chunks().len() {
            assert_eq!(first.fetch(index).unwrap(), second.fetch(index).unwrap());
        }

        let mut names = loaded.graph_names();
        names.sort();
        assert_eq!(names, ["archive", "trips"]);
        assert_eq!(loaded.next_graph_id(), 4, "past travel's id");
        assert_same(&loaded, &root, "the root");
        for name in ["trips", "archive"] {
            let graph = loaded.graph(name).unwrap();
            assert!(!graph.is_dropped());
            assert_same(&graph, &root.graph(name).unwrap(), name);
        }
        assert_eq!(
            loaded
                .graph("trips")
                .unwrap()
                .node_count(ReadView::latest())
                .unwrap(),
            2
        );
        loaded.create_graph("travel").unwrap();
        assert_eq!(
            loaded.graph("travel").unwrap().graph_id(),
            4,
            "travel created again gets a new id"
        );
        assert_eq!(
            loaded
                .graph("travel")
                .unwrap()
                .node_count(ReadView::latest())
                .unwrap(),
            0
        );
    }

    /// A checkpoint during open writes in the root and in a named graph
    /// writes each graph's committed state: no value, label, row or edge an
    /// open transaction wrote, and every one it deleted or changed as it was
    /// committed.
    #[test]
    fn open_writes_in_named_graphs_are_not_in_the_section() {
        use grafeo_common::types::{EdgeId, NodeId};

        let root = travels();
        let trips = root.graph("trips").unwrap();
        let (root_before, trips_before) = (committed(&root), committed(&*trips));
        let (vincent, paris, visit) = (NodeId::new(0), NodeId::new(1), EdgeId::new(0));
        assert_eq!(
            trips
                .node(vincent, ReadView::latest())
                .unwrap()
                .map(|node| node.labels.len()),
            Some(1),
            "Vincent of trips"
        );

        let mut in_trips = Tx::begin(&*trips, 20);
        in_trips
            .set_node(vincent, "name", Value::from("Vince"))
            .unwrap();
        in_trips.add_label(vincent, "Traveller").unwrap();
        in_trips.remove_label(paris, "City").unwrap();
        in_trips
            .set_edge(visit, "since", Value::Int64(2030))
            .unwrap();
        let berlin = in_trips
            .create_node(&["City"], &[("name", Value::from("Berlin"))])
            .unwrap();
        in_trips
            .create_edge(vincent, berlin, "VISITED", &[])
            .unwrap();
        let mut in_root = Tx::begin(&root, 21);
        in_root
            .set_node(NodeId::new(0), "age", Value::Int64(88))
            .unwrap();
        in_root.delete_edge(EdgeId::new(1)).unwrap();

        let written = image(|sink| root.write_section(ChunkCaps::DEFAULT, sink).unwrap());
        let loaded = RowGroupStore::new();
        loaded.read_section(&*source(&written)).unwrap();
        let loaded_trips = loaded.graph("trips").unwrap();
        for (graph, before, what) in [
            (&loaded, root_before, "the root"),
            (&*loaded_trips, trips_before, "trips"),
        ] {
            let found = committed(graph);
            found.consistent(what).unwrap();
            assert_eq!(
                (&found.nodes, &found.edges),
                (&before.nodes, &before.edges),
                "{what}"
            );
        }
    }

    /// A load into a root that holds graphs already (an earlier step of the
    /// open creates some) loads into the store a name holds, which keeps its
    /// handles, gives it the file's id, and moves a graph the file does not
    /// name past the file's ids, with its data.
    #[test]
    fn a_load_keeps_the_graphs_created_before_it() {
        let root = travels();
        let written = image(|sink| root.write_section(ChunkCaps::DEFAULT, sink).unwrap());
        let loaded = RowGroupStore::new();
        loaded.create_graph("archive").unwrap();
        loaded.create_graph("scratch").unwrap();
        let archive = loaded.graph("archive").unwrap();
        let scratch = loaded.graph("scratch").unwrap();
        let mut tx = Tx::begin(&*scratch, 3);
        tx.create_node(&["Person"], &[("name", Value::from("Mia"))])
            .unwrap();
        tx.commit().unwrap();
        assert_eq!((archive.graph_id(), scratch.graph_id()), (1, 2));

        loaded.read_section(&*source(&written)).unwrap();
        assert!(Arc::ptr_eq(&archive, &loaded.graph("archive").unwrap()));
        assert_eq!(
            (
                loaded.graph("trips").unwrap().graph_id(),
                archive.graph_id(),
                scratch.graph_id(),
                loaded.next_graph_id()
            ),
            (1, 3, 4, 5),
            "the file's ids, and the unlisted graph past them"
        );
        assert_eq!(
            scratch.node_count(ReadView::latest()).unwrap(),
            1,
            "a graph the file does not name keeps its data"
        );
        assert_same(
            &loaded.graph("trips").unwrap(),
            &root.graph("trips").unwrap(),
            "trips",
        );
    }

    /// A section whose default graph has a name, or whose named graphs
    /// share a name, is refused as corruption, and the root is unchanged.
    #[test]
    fn graphs_a_writer_does_not_write_are_refused() {
        let (alix, gus) = (RowGroupStore::new(), RowGroupStore::new());
        people(&alix).unwrap();
        for graphs in [
            vec![GraphToWrite {
                id: 0,
                name: "trips",
                store: &alix,
            }],
            vec![
                GraphToWrite {
                    id: 0,
                    name: "",
                    store: &alix,
                },
                GraphToWrite {
                    id: 1,
                    name: "trips",
                    store: &gus,
                },
                GraphToWrite {
                    id: 2,
                    name: "trips",
                    store: &gus,
                },
            ],
        ] {
            let written = image(|sink| {
                write_lpg_section(&graphs, 3, EpochId::new(1), ChunkCaps::DEFAULT, sink).unwrap();
            });
            let root = RowGroupStore::new();
            root.create_graph("travel").unwrap();
            let refused = root.read_section(&*source(&written)).unwrap_err();
            assert!(matches!(refused, Error::Corruption(_)), "{refused:?}");
            assert_eq!(
                (
                    root.node_count(ReadView::latest()).unwrap(),
                    root.graph_names(),
                    root.next_graph_id()
                ),
                (0, vec!["travel".to_string()], 2),
                "nothing changed"
            );
        }
    }

    /// Several callers make graphs at once: each graph its own id, as a checkpoint refuses two of
    /// one id. The id's load and store are one step only under the lock of the names.
    #[test]
    fn concurrent_new_graphs_get_their_own_ids() {
        let store = Arc::new(RowGroupStore::new());
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let store = Arc::clone(&store);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    (0..2_000)
                        .map(|_| store.new_unnamed_graph().unwrap().graph_id())
                        .collect::<Vec<u32>>()
                })
            })
            .collect();
        let mut ids: Vec<u32> = handles
            .into_iter()
            .flat_map(|handle| handle.join().unwrap())
            .collect();
        let all = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), all, "{} ids given out twice", all - ids.len());
    }
}
