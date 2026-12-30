//! Indexes a store holds by their definition only (#713): an open declares the indexes its file
//! lists, reads no row for them, and the first use of each builds it.
//!
//! A slot is an index declared and not built yet. It stays until the index holds every row, so an
//! index in the maps is ready exactly when no slot names it; until then a lookup reads as if the
//! index were not there, and a listing or a drop finds it. The build fills the index in holds of
//! the upgradable lock: a property index one node row group per hold, a text or vector index at
//! most [`Kind::rows_per_hold`] rows of one. Reads go on beside it, and writes between two holds.
//! From the start the writes keep the index as any other, and a fill enters again what they
//! entered, which changes nothing.
//!
//! A text or vector index is in its map from its declaration, empty, with the options its build
//! follows: the writes skip it until the build begins. A vector index whose saved form is in the
//! database file is restored from that instead of built from the rows (`on_file`).
//!
//! A build that fails leaves the slot, and the next use tries again, once per statement. A lookup
//! then goes on without the index and the statement warns of it; a check of uniqueness, which
//! would read every row for each value, fails with the build's error
//! ([`RowGroupStore::require_index`]), and so does a text or vector search, which nothing else
//! answers.

use std::any::Any;
use std::fmt;
use std::ops::RangeInclusive;
use std::sync::Arc;
#[cfg(any(feature = "text-index", feature = "vector-index"))]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use grafeo_common::memory::buffer::{BufferManager, MemoryGrant, MemoryRegion};
use grafeo_common::types::{PropertyKey, ReadView};
#[cfg(feature = "vector-index")]
use grafeo_common::utils::error::Error;
use grafeo_common::utils::error::Result;
use grafeo_common::utils::warning::{QueryWarning, Warning};
use parking_lot::Mutex;

#[cfg(any(feature = "text-index", feature = "vector-index"))]
use super::super::ROWS_PER_GROUP;
use super::super::account::Line;
#[cfg(debug_assertions)]
use super::super::lock::guards_held;
use super::super::residency::{Missing, ResidencyCounters};
use super::super::section::SavedCounts;
use super::super::{Inner, RowGroupStore, Touched};
#[cfg(feature = "vector-index")]
use super::EVERY_GROUP;
use super::Indexes;
#[cfg(any(feature = "text-index", feature = "vector-index"))]
use super::key::{SearchKey, SearchKeyRef, search_key};
use crate::execution::warnings;
use crate::graph::traits::GraphStore;

/// About the heap bytes a property index takes per node it holds: its value, the node's id and the
/// map's slot. What a build reserves before it reads the first row.
pub const PROPERTY_INDEX_BYTES_PER_NODE: usize = 64;

/// The kinds of index a store declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Property,
    #[cfg(feature = "text-index")]
    Text,
    #[cfg(feature = "vector-index")]
    Vector,
}

impl Kind {
    /// Where [`Indexes::counted_bytes`] counts it, and its line of the account.
    fn counted(self) -> (usize, Line) {
        match self {
            Self::Property => (0, Line::PropertyIndexes),
            #[cfg(feature = "text-index")]
            Self::Text => (1, Line::TextIndexes),
            #[cfg(feature = "vector-index")]
            Self::Vector => (2, Line::VectorIndexes),
        }
    }

    /// The node groups whose parts the fill of `group` reads: a vector is measured against members
    /// anywhere in the index.
    fn parts(self, group: u64) -> RangeInclusive<u64> {
        match self {
            #[cfg(feature = "vector-index")]
            Self::Vector => EVERY_GROUP,
            #[cfg(feature = "text-index")]
            Self::Text => group..=group,
            Self::Property => group..=group,
        }
    }

    /// How many rows a hold of the lock enters at most. The writes wait for a hold, and a text or a
    /// vector takes far longer to enter than a property value: a hold of either is to be no longer
    /// than one of a property index, which takes a row group.
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    pub(super) fn rows_per_hold(self) -> usize {
        match self {
            Self::Property => usize::MAX,
            #[cfg(feature = "text-index")]
            Self::Text => 1024,
            #[cfg(feature = "vector-index")]
            Self::Vector => 64,
        }
    }
}

/// An index declared and not built yet.
#[derive(Debug, Clone)]
pub(super) struct Slot {
    /// A number no other slot of the process has: what a statement told of a failed build.
    id: u64,
    kind: Kind,
    /// The label it is on; `None` for a property index on every label.
    label: Option<String>,
    property: PropertyKey,
    /// The distinct values the file counted, of a property index: what the planner reads until the
    /// index is built.
    pub(super) distinct: Option<u64>,
    /// What a text or vector index would hold after its first use, once it was counted
    /// ([`RowGroupStore::count_waiting_indexes`]).
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    members: Arc<OnceLock<usize>>,
    /// Held while a thread builds it: the others that need it wait, and find it built.
    building: Arc<Mutex<()>>,
}

impl Slot {
    pub(super) fn new(kind: Kind, label: Option<&str>, property: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            kind,
            label: label.map(ToString::to_string),
            property: PropertyKey::new(property),
            distinct: None,
            #[cfg(any(feature = "text-index", feature = "vector-index"))]
            members: Arc::default(),
            building: Arc::new(Mutex::new(())),
        }
    }

    /// Whether it is the slot of the `kind` of index on `property` of `label` (`None`: of every
    /// label).
    fn is_on(&self, kind: Kind, label: Option<&str>, property: &str) -> bool {
        self.kind == kind && self.label.as_deref() == label && self.property.as_str() == property
    }

    /// Its key in the map of its kind, a text or vector index.
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    pub(super) fn search_key(&self) -> SearchKeyRef<'_> {
        search_key(
            self.label.as_deref().unwrap_or_default(),
            self.property.as_str(),
        )
    }
}

/// The index as a statement's warning names it.
impl fmt::Display for Slot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(label) = &self.label {
            write!(f, ":{label}")?;
        }
        write!(f, "({})", self.property.as_str())
    }
}

/// What a store tells the database that holds it about a vector index
/// ([`RowGroupStore::attach_index_notice`]).
#[cfg(feature = "vector-index")]
#[derive(Debug)]
pub enum IndexNotice<'a> {
    /// A first use built one from the rows. No write did, so nothing else tells that a checkpoint
    /// has it to save.
    Built,
    /// The saved form of one cannot be used: its next use builds it from the rows.
    Unusable {
        /// The index, by its label and property.
        index: String,
        /// Why, naming the file.
        error: &'a Error,
    },
    /// The saved form of one does not read to be copied into an image, a copy's or a checkpoint's
    /// that cannot reuse it: the image is without it, and an open of that builds the index.
    LeftOut {
        /// The index, by its label and property.
        index: String,
        /// Why, naming the file it was to be read from.
        error: &'a Error,
    },
}

/// What a store calls with each [`IndexNotice`].
#[cfg(feature = "vector-index")]
pub type OnIndexNotice = Arc<dyn Fn(IndexNotice<'_>) + Send + Sync>;

/// The [`OnIndexNotice`] of a store, once it has one.
#[cfg(feature = "vector-index")]
#[derive(Default)]
pub(in super::super) struct AttachedNotice(OnceLock<OnIndexNotice>);

#[cfg(feature = "vector-index")]
impl fmt::Debug for AttachedNotice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("AttachedNotice")
            .field(&self.0.get().is_some())
            .finish()
    }
}

impl Indexes {
    /// Whether the `kind` of index on `property` of `label` waits for its first use, or is being
    /// built.
    pub(super) fn has_slot_on(&self, kind: Kind, label: Option<&str>, property: &str) -> bool {
        self.slot_on(kind, label, property).is_some()
    }

    fn slot_on(&self, kind: Kind, label: Option<&str>, property: &str) -> Option<&Slot> {
        self.declared
            .iter()
            .find(|slot| slot.is_on(kind, label, property))
    }

    /// Takes the slot of the `kind` of index on `property` of `label` out, if it has one: the
    /// index was dropped, or a ready one took its place.
    pub(super) fn drop_slot(&mut self, kind: Kind, label: Option<&str>, property: &str) {
        self.declared
            .retain(|slot| !slot.is_on(kind, label, property));
    }

    /// Whether the property index on `property` of `label` (`None`: of every label) waits for its
    /// first use, or is being built.
    pub(super) fn is_declared(&self, label: Option<&str>, property: &str) -> bool {
        self.has_slot_on(Kind::Property, label, property)
    }

    /// Whether the store has the property index on `property` of `label`, built or declared.
    pub(super) fn holds(&self, label: Option<&str>, property: &str) -> bool {
        self.is_declared(label, property)
            || match label {
                None => self.property.contains_key(property),
                Some(label) => self
                    .on_label
                    .get(property)
                    .is_some_and(|on_label| on_label.iter().any(|entry| entry.label == label)),
            }
    }

    /// The slot of the index a lookup of `property` among nodes with each of `labels` would read,
    /// were every index built; `None` when that index is built, or there is none.
    pub(super) fn declared_for(&self, labels: &[&str], property: &str) -> Option<&Slot> {
        if self.declared.is_empty() {
            return None;
        }
        let on = labels
            .iter()
            .map(|label| Some(*label))
            .chain(std::iter::once(None))
            .find(|label| self.holds(*label, property))?;
        self.slot_on(Kind::Property, on, property)
    }

    /// Whether `slot` is there still.
    pub(super) fn has_slot(&self, slot: &Slot) -> bool {
        self.declared.iter().any(|held| held.id == slot.id)
    }

    /// Whether the index a lookup of `property` among nodes with each of `labels` would read waits
    /// for its first use.
    pub(super) fn waits(&self, labels: &[&str], property: &str) -> bool {
        self.declared_for(labels, property).is_some()
    }

    /// The property indexes declared, as `(label, property)`.
    pub(super) fn declared(&self) -> impl Iterator<Item = (Option<&str>, &PropertyKey)> {
        self.declared
            .iter()
            .filter(|slot| slot.kind == Kind::Property)
            .map(|slot| (slot.label.as_deref(), &slot.property))
    }

    /// Keeps the distinct values `saved`, a file's counts, gives each property index for the
    /// index's declaration.
    pub(in super::super) fn set_saved_distinct(&mut self, saved: &SavedCounts) {
        let every_label = saved.property_indexes.iter();
        let on_label = saved.label_indexes.iter();
        self.saved_distinct = every_label
            .map(|(key, distinct)| ((None, *key), *distinct))
            .chain(on_label.map(|((label, key), distinct)| ((Some(*label), *key), *distinct)))
            .collect();
    }

    /// The distinct values of each property index, by its label (`None`: every label) and key:
    /// what it holds, or what the file counted of one that waits for its first use.
    pub(in super::super) fn distinct_values(
        &self,
    ) -> impl Iterator<Item = (Option<&str>, &PropertyKey, u64)> {
        let every_label = self.property.iter().map(|(key, index)| (None, key, index));
        let on_label = self.on_label.iter().flat_map(|(key, on_label)| {
            let of_key = on_label.iter();
            of_key.map(move |entry| (Some(entry.label.as_str()), key, &entry.index))
        });
        let built = every_label
            .chain(on_label)
            // One being built holds a part of the rows.
            .filter(|(label, key, _)| !self.is_declared(*label, key.as_str()))
            .map(|(label, key, index)| (label, key, index.len() as u64));
        let waiting = self
            .declared
            .iter()
            .filter_map(|slot| Some((slot.label.as_deref(), &slot.property, slot.distinct?)));
        built.chain(waiting)
    }

    /// What the text or vector index on `on` was counted to hold, 0 before that; `None` when it does
    /// not wait for its first use.
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    pub(super) fn members_counted(&self, kind: Kind, on: &SearchKey) -> Option<usize> {
        let slot = self.slot_on(kind, Some(&on.label), &on.property)?;
        Some(slot.members.get().copied().unwrap_or(0))
    }

    /// About the heap bytes the index of `slot` takes per node; `None` when it is gone.
    fn bytes_per_node(&self, slot: &Slot) -> Option<usize> {
        match slot.kind {
            Kind::Property => Some(PROPERTY_INDEX_BYTES_PER_NODE),
            #[cfg(feature = "text-index")]
            Kind::Text => self
                .text
                .contains_key(&slot.search_key())
                .then_some(super::TEXT_INDEX_BYTES_PER_NODE),
            #[cfg(feature = "vector-index")]
            Kind::Vector => Some(self.vector.get(&slot.search_key())?.bytes_per_node()),
        }
    }

    /// Lets the writes enter nodes in the index of `slot` from now on: an index without an entry,
    /// in the maps.
    fn begin_build(&mut self, slot: &Slot) {
        match slot.kind {
            Kind::Property => self.put_empty(slot.label.as_deref(), slot.property.as_str()),
            #[cfg(feature = "text-index")]
            Kind::Text => {
                if let Some(entry) = self.text.get_mut(&slot.search_key()) {
                    entry.waits = false;
                }
            }
            #[cfg(feature = "vector-index")]
            Kind::Vector => {
                if let Some(entry) = self.vector.get_mut(&slot.search_key()) {
                    entry.waits = false;
                }
            }
        }
    }

    /// Takes `slot` out, whose index holds every row now. Returns the saved form the index had, to
    /// be dropped outside the lock.
    fn end_build(&mut self, slot: &Slot) -> Option<Box<dyn Any>> {
        self.declared.retain(|held| held.id != slot.id);
        match slot.kind {
            Kind::Property => None,
            #[cfg(feature = "text-index")]
            Kind::Text => None,
            #[cfg(feature = "vector-index")]
            Kind::Vector => {
                let form = self.vector.get_mut(&slot.search_key())?.saved.take()?;
                Some(Box::new(form))
            }
        }
    }

    /// Leaves the index of `slot` as its declaration did. Returns what the build entered, to be
    /// dropped outside the lock.
    pub(super) fn undo_build(&mut self, slot: &Slot) -> Option<Box<dyn Any>> {
        match slot.kind {
            Kind::Property => {
                let taken = self.take_out(slot.label.as_deref(), slot.property.as_str())?;
                Some(Box::new(taken))
            }
            #[cfg(feature = "text-index")]
            Kind::Text => Some(Box::new(self.text.get_mut(&slot.search_key())?.reset())),
            #[cfg(feature = "vector-index")]
            Kind::Vector => Some(Box::new(self.vector.get_mut(&slot.search_key())?.reset())),
        }
    }
}

impl Inner {
    /// Enters rows of node group `group` from row `from` on in the index of `slot`, the row group
    /// or a hold's worth of it. Returns the row to go on from, `None` at the end of the group.
    fn fill_from(
        &self,
        slot: &Slot,
        group: u64,
        from: usize,
    ) -> std::result::Result<Option<usize>, Missing> {
        match slot.kind {
            Kind::Property => {
                debug_assert_eq!(from, 0, "a property index takes the row group at once");
                self.fill_index(slot.label.as_deref(), slot.property.as_str(), group..=group)?;
                Ok(None)
            }
            #[cfg(feature = "text-index")]
            Kind::Text => match self.indexes.text.get(&slot.search_key()) {
                Some(entry) => self.each_labelled(slot, group, from, |raw| {
                    self.sync_text_entry(raw, entry, false, None)
                }),
                None => Ok(None),
            },
            #[cfg(feature = "vector-index")]
            Kind::Vector => match self.indexes.vector.get(&slot.search_key()) {
                Some(entry) => self.each_labelled(slot, group, from, |raw| {
                    self.sync_vector_entry(raw, entry, false)
                }),
                None => Ok(None),
            },
        }
    }

    /// Runs `enter` for the next nodes of node group `number`, a hold's worth of them
    /// ([`Kind::rows_per_hold`]) from row `from` on, that have the label of `slot` now. Returns the
    /// row to go on from, `None` at the end of the group.
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    fn each_labelled(
        &self,
        slot: &Slot,
        number: u64,
        from: usize,
        mut enter: impl FnMut(u64) -> std::result::Result<(), Missing>,
    ) -> std::result::Result<Option<usize>, Missing> {
        // A property no node has ever held enters nothing, and `missing_for_index` loads no part
        // for it.
        if self.keys.get_id(slot.property.as_str()).is_none() {
            return Ok(None);
        }
        let label = slot.label.as_deref().and_then(|label| self.label_id(label));
        let (Some(label), Some(group)) = (label, self.node_group(number)) else {
            return Ok(None);
        };
        let Some(labelled) = group.label(label)? else {
            return Ok(None);
        };
        let mut rows = labelled.rows().skip_while(|row| *row < from);
        for row in rows.by_ref().take(slot.kind.rows_per_hold()) {
            enter(number * ROWS_PER_GROUP + row as u64)?;
        }
        Ok(rows.next())
    }
}

impl RowGroupStore {
    /// Counts what each text and vector index that waits for its first use would hold after it, in
    /// this store and its named graphs, for [`counted_breakdown`](Self::counted_breakdown). Each is
    /// counted once and still waits; later writes leave the number as it is. One whose rows do not
    /// read is counted again at the next call: the query that reads them gives the error.
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    pub fn count_waiting_indexes(&self) {
        let declared = self.inner.read().indexes.declared.clone();
        for slot in declared {
            let _uncounted = self.count_waiting(&slot);
        }
        let graphs = self.graph_names();
        for graph in graphs.iter().filter_map(|name| self.graph(name)) {
            graph.count_waiting_indexes();
        }
    }

    /// Counts the text or vector index of `slot`: from its saved form when no row of that changed,
    /// else from the rows, a hold's worth of them at a time.
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    fn count_waiting(&self, slot: &Slot) -> Result<()> {
        if slot.kind == Kind::Property || slot.members.get().is_some() {
            return Ok(());
        }
        let mut held = 0;
        let groups: Vec<u64> = self.inner.read().nodes.keys().copied().collect();
        #[cfg(feature = "vector-index")]
        if slot.kind == Kind::Vector
            && let Some(entry) = self.inner.read().indexes.vector.get(&slot.search_key())
            && let Some(form) = &entry.saved
            && let Some(saved) = form.members()
        {
            slot.members.get_or_init(|| saved);
            return Ok(());
        }
        for group in groups {
            let mut next = Some(0);
            while let Some(from) = next {
                (held, next) = self.read_with(|inner| {
                    let mut held = held;
                    let next = inner.each_labelled(slot, group, from, |raw| {
                        held += usize::from(match slot.kind {
                            Kind::Property => false,
                            #[cfg(feature = "text-index")]
                            Kind::Text => inner.takes_text(raw, slot.search_key())?,
                            #[cfg(feature = "vector-index")]
                            Kind::Vector => inner.takes_vector(raw, slot.search_key())?,
                        });
                        Ok(())
                    })?;
                    Ok((held, next))
                })?;
            }
        }
        slot.members.get_or_init(|| held);
        Ok(())
    }

    /// Holds an index on `property` of the nodes with `label` (`None`: of every node) by its
    /// definition, without reading a row: its first use builds it. An index on them already, built
    /// or declared, is kept.
    pub fn declare_index(&self, label: Option<&str>, property: &str) {
        let mut inner = self.inner.write();
        if !inner.indexes.holds(label, property) {
            let mut slot = Slot::new(Kind::Property, label, property);
            let on = label.map(|label| inner.label_id(label));
            // The file counted none on a label or a key without an id.
            if let (Some(key), None | Some(Some(_))) = (inner.keys.get_id(property), on) {
                let saved = &mut inner.indexes.saved_distinct;
                slot.distinct = saved.remove(&(on.flatten(), key));
            }
            inner.indexes.declared.push(slot);
            self.note_declared(&inner.indexes);
        }
    }

    /// Notes whether an index of `indexes`, its own under the write lock, is declared.
    pub(in super::super) fn note_declared(&self, indexes: &Indexes) {
        let property = indexes.declared().next().is_some();
        self.has_declared.store(property, Ordering::Relaxed);
        #[cfg(any(feature = "text-index", feature = "vector-index"))]
        self.has_declared_search.store(
            indexes
                .declared
                .iter()
                .any(|slot| slot.kind != Kind::Property),
            Ordering::Relaxed,
        );
    }

    /// Whether the index a lookup of `property` among nodes with each of `labels` reads waits for
    /// its first use (see `GraphStore::index_waits`).
    #[must_use]
    pub fn index_waits(&self, labels: &[&str], property: &str) -> bool {
        self.has_declared.load(Ordering::Relaxed)
            && self.inner.read().indexes.waits(labels, property)
    }

    /// The property indexes that wait for their first use, each by its label (`None`: every label)
    /// and its property: for a caller that keeps others out while it writes, which must not build
    /// one meanwhile. One load when none waits.
    #[must_use]
    pub fn waiting_indexes(&self) -> Vec<(Option<String>, PropertyKey)> {
        if !self.has_declared.load(Ordering::Relaxed) {
            return Vec::new();
        }
        let inner = self.inner.read();
        inner
            .indexes
            .declared()
            .map(|(label, property)| (label.map(ToString::to_string), property.clone()))
            .collect()
    }

    /// Calls `notice` with each [`IndexNotice`] of this store or a named graph of it, without a
    /// lock of the store. A store keeps the first it gets.
    #[cfg(feature = "vector-index")]
    pub fn attach_index_notice(&self, notice: OnIndexNotice) {
        if self.index_notice.0.set(Arc::clone(&notice)).is_err() {
            return;
        }
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                graph.attach_index_notice(Arc::clone(&notice));
            }
        }
    }

    /// What [`attach_index_notice`](Self::attach_index_notice) gave it, for a named graph made for
    /// this store.
    #[cfg(feature = "vector-index")]
    pub(in super::super) fn index_notice(&self) -> Option<&OnIndexNotice> {
        self.index_notice.0.get()
    }

    /// Gives `notice` to who asked for it.
    #[cfg(feature = "vector-index")]
    pub(super) fn notify(&self, notice: IndexNotice<'_>) {
        if let Some(attached) = self.index_notice() {
            attached(notice);
        }
    }

    /// Builds the index a lookup of `property` among nodes with each of `labels` is about to read,
    /// if it waits for its first use. One load when no index waits. A build that fails leaves the
    /// lookup to read without the index, and the statement warns of it once and tries no more.
    #[inline]
    pub(in super::super) fn use_index(&self, labels: &[&str], property: &str) {
        if self.has_declared.load(Ordering::Relaxed) {
            self.build_for_lookup(labels, property);
        }
    }

    /// [`use_index`](Self::use_index) while some index waits.
    #[cold]
    #[inline(never)]
    fn build_for_lookup(&self, labels: &[&str], property: &str) {
        let Some(slot) = self.declared_slot(|indexes| indexes.declared_for(labels, property))
        else {
            return;
        };
        let warnings = warnings::current();
        let has_told = || {
            warnings
                .as_ref()
                .is_some_and(|warnings| warnings.has_told(slot.id))
        };
        // Asked first without the wait, for a lookup per row of a statement whose build failed.
        if has_told() {
            return;
        }
        let _building = slot.building.lock();
        // Another thread of the statement may have tried meanwhile.
        if has_told() {
            return;
        }
        if let Err(error) = self.build_declared(&slot)
            && let Some(warnings) = &warnings
        {
            warnings.tell(
                slot.id,
                QueryWarning::with_message(
                    Warning::IndexNotBuilt,
                    format!(
                        "the index on {slot} could not be built ({error}): the statement read \
                         without it, and its next use tries again"
                    ),
                ),
            );
        }
    }

    /// Builds the index a lookup of `property` among nodes with each of `labels` reads, if it
    /// waits for its first use, for a caller that cannot do without it.
    ///
    /// # Errors
    ///
    /// The build's error: the memory limit's refusal (`GRAFEO-S001`), or that of reading a part
    /// from the database file. The index stays declared.
    pub fn require_index(&self, labels: &[&str], property: &str) -> Result<()> {
        if !self.has_declared.load(Ordering::Relaxed) {
            return Ok(());
        }
        self.build_for_need(|indexes| indexes.declared_for(labels, property))
    }

    /// Builds the text or vector index of `kind` on `label` and `property`, if it waits for its
    /// first use: a search has nothing to read without it. One load when none waits.
    ///
    /// # Errors
    ///
    /// The error of reading a part from the database file, or the memory limit's refusal when the
    /// parts the build reads do not stay in memory. The index stays declared.
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    #[inline]
    pub(super) fn require_search(&self, kind: Kind, label: &str, property: &str) -> Result<()> {
        if !self.has_declared_search.load(Ordering::Relaxed) {
            return Ok(());
        }
        self.build_for_need(|indexes| indexes.slot_on(kind, Some(label), property))
    }

    /// Builds the index of the slot `find` gives, for a caller that cannot do without it.
    #[cold]
    #[inline(never)]
    fn build_for_need(&self, find: impl for<'i> Fn(&'i Indexes) -> Option<&'i Slot>) -> Result<()> {
        let Some(slot) = self.declared_slot(find) else {
            return Ok(());
        };
        let _building = slot.building.lock();
        self.build_declared(&slot)
    }

    /// A copy of the slot `find` gives, for a build outside the lock.
    fn declared_slot(
        &self,
        find: impl for<'i> Fn(&'i Indexes) -> Option<&'i Slot>,
    ) -> Option<Slot> {
        // A build waits for the thread that runs one, which takes this lock for writing.
        #[cfg(debug_assertions)]
        assert_eq!(
            guards_held(),
            0,
            "a thread that holds a store's lock needs an index built"
        );
        find(&self.inner.read().indexes).cloned()
    }

    /// Builds the index of `slot`, whose `building` the caller holds: nothing when another thread
    /// built or dropped it meanwhile.
    ///
    /// # Errors
    ///
    /// As [`require_index`](Self::require_index).
    fn build_declared(&self, slot: &Slot) -> Result<()> {
        if !self.inner.read().indexes.has_slot(slot) {
            return Ok(());
        }
        ResidencyCounters::add(&self.residency.index_builds, 1);
        let filled = self.fill_declared(slot);
        let mut inner = self.inner.write();
        // Dropped or replaced meanwhile: the store has what took its place.
        let kept = inner.indexes.has_slot(slot);
        let mut taken = None;
        if kept {
            taken = inner.counting(Touched::none(), |inner| match &filled {
                Ok(_) => inner.indexes.end_build(slot),
                // What it entered goes, and the definition stays for the next use.
                Err(_) => inner.indexes.undo_build(slot),
            });
            inner.settle();
            self.note_declared(&inner.indexes);
        }
        drop(inner);
        drop(taken);
        match &filled {
            Ok(from_rows) if kept && *from_rows => self.note_built(slot.kind),
            Ok(_) => {}
            Err(_) => ResidencyCounters::add(&self.residency.index_builds_failed, 1),
        }
        filled.map(|_| ())
    }

    /// Tells the parts of the database that go by it of a first-use build of `kind` from the rows.
    fn note_built(&self, kind: Kind) {
        match kind {
            // The plans made while it waited did not count on it.
            Kind::Property => self.note_plan_statistics(true),
            #[cfg(feature = "text-index")]
            Kind::Text => {}
            #[cfg(feature = "vector-index")]
            Kind::Vector => self.notify(IndexNotice::Built),
        }
    }

    /// Restores the index of `slot` from its saved form, or puts it in the store and enters every
    /// row in it, a hold of the upgradable lock at a time (see the module documentation); stops
    /// when the index is dropped meanwhile. Returns whether it entered every row.
    fn fill_declared(&self, slot: &Slot) -> Result<bool> {
        #[cfg(feature = "vector-index")]
        if slot.kind == Kind::Vector && self.restore_declared(slot)? {
            return Ok(false);
        }
        let mut room = self.room_for_index(slot)?;
        let groups: Vec<u64> = {
            let mut inner = self.inner.write();
            if !inner.indexes.has_slot(slot) {
                return Ok(false);
            }
            inner.counting(Touched::none(), |inner| inner.indexes.begin_build(slot));
            inner.settle();
            // A group a write adds from here on is in the index by the write.
            inner.nodes.keys().copied().collect()
        };
        for group in groups {
            let mut next = Some(0);
            while let Some(from) = next {
                let parts = slot.kind.parts(group);
                let filled = self.in_hold(slot, parts, &mut room, |inner| {
                    let next = inner
                        .fill_from(slot, group, from)
                        .map_err(Missing::unexpected)?;
                    #[cfg(test)]
                    build_step(Step::Filled(group))?;
                    Ok(next)
                })?;
                let Some(filled) = filled else {
                    return Ok(false);
                };
                next = filled;
            }
        }
        Ok(true)
    }

    /// Runs `change`, which changes the index of `slot` alone, in one hold of the upgradable lock
    /// with every part in memory that index reads of the node groups `groups`, and counts what the
    /// index then holds, out of `room`. `None` when the index was dropped meanwhile.
    ///
    /// # Errors
    ///
    /// As [`lock_index_parts`](Self::lock_index_parts), or the error of `change`.
    pub(super) fn in_hold<T>(
        &self,
        slot: &Slot,
        groups: RangeInclusive<u64>,
        room: &mut Option<MemoryGrant>,
        change: impl FnOnce(&Inner) -> Result<T>,
    ) -> Result<Option<T>> {
        let (label, property) = (slot.label.as_deref(), slot.property.as_str());
        let (at, line) = slot.kind.counted();
        let mut inner = self.lock_index_parts(label, property, groups)?;
        if !inner.indexes.has_slot(slot) {
            return Ok(None);
        }
        // Counted on its own: the writes' bracket closes first.
        inner.close_bracket();
        let before = inner.indexes.counted_bytes()[at];
        let inner = inner.step_down();
        let changed = change(&inner);
        let mut inner = inner.upgrade();
        // Also what it entered before it failed: the abort takes the index out as counted.
        let after = inner.indexes.counted_bytes()[at];
        inner.account.moved_line(line, before, after);
        // The store's own grant covers what the index holds now.
        if let Some(room) = room {
            room.shrink(after.saturating_sub(before).min(room.size()));
        }
        inner.settle();
        // A write that waits goes first: the next hold asks for the lock at once.
        inner.unlock_fair();
        changed.map(Some)
    }

    /// A grant of about what the index of `slot` takes, asked for before the first row is read;
    /// `None` without a buffer manager, or when the index is gone. A text or vector index is
    /// built whatever the limit: the search that needs it has no other way to its answer.
    ///
    /// # Errors
    ///
    /// The memory limit's refusal of a property index, after the buffer manager made what room it
    /// could.
    fn room_for_index(&self, slot: &Slot) -> Result<Option<MemoryGrant>> {
        let Some(manager) = self.memory_manager() else {
            return Ok(None);
        };
        let Some(per_node) = self.inner.read().indexes.bytes_per_node(slot) else {
            return Ok(None);
        };
        let nodes = match &slot.label {
            Some(label) => self.nodes_by_label_count(label, ReadView::latest())?,
            None => self.nodes_counted(),
        };
        let bytes = nodes.saturating_mul(per_node);
        Ok(Some(room_of(slot.kind, manager, bytes)?))
    }
}

/// A grant of `bytes` from `manager` for a build of `kind` (see
/// [`RowGroupStore::room_for_index`]).
pub(super) fn room_of(
    kind: Kind,
    manager: &Arc<BufferManager>,
    bytes: usize,
) -> Result<MemoryGrant> {
    match manager.reserve(bytes, MemoryRegion::IndexBuffers) {
        Ok(room) => Ok(room),
        Err(refusal) if kind == Kind::Property => Err(refusal.into()),
        Err(_) => Ok(manager.reserve_forced(bytes, MemoryRegion::IndexBuffers)),
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(super) use tests::{Step, build_step};
#[cfg(all(test, feature = "vector-index"))]
pub(super) use tests::{assert_writes_get_turns, hooked};
