//! The row-group store's indexes (#412 S7, H1d): a property index per key or
//! per label and key, and text and vector indexes per label and key, each
//! graph's its own, kept by the writes as they apply (decision Q4 A).
//!
//! A property index holds an entry for each value of its key some reader
//! at the horizon or later may see: a write adds the value it writes and
//! keeps the one it replaced while a version holds it, so the index holds
//! old and pending values side by side. An entry goes once no version holds
//! its value: at the write that replaces a value nothing keeps (replay, a
//! transaction's second write), at undo, and at `collect`, which takes out
//! what only versions committed by the horizon held and what a delete
//! committed by then took out of every view. A lookup at a view reads each
//! candidate's value at the view, as a scan does, so it finds what the
//! scan finds; a lookup without a view lists every candidate that exists,
//! for a reader to check at its view, as a label scan without one does.
//!
//! An index on a label also holds what a reader may need: a node while its
//! newest labels or a kept version has the label, under every value of the key
//! it holds in any version, so a reader that had it at its view finds it. A
//! write of a value while no version has the label enters nothing, as no reader
//! sees the two together, and a label added enters every version's value. An
//! entry goes when no version has the label: at once for an undone add, and at
//! `collect` for a label removed. A reader checks the label at its view, as it
//! checks the value.
//!
//! A text or vector index holds one document or vector per node, so it holds
//! the newest state: the text or vector of each node with the label, in
//! place, deleted nodes until `collect` takes them out (`text`, `vector`). A
//! search at a view takes the index's answer for the nodes every reader sees
//! alike and reads the nodes whose value or labels a chain holds (what
//! changed since the horizon) at the view, scoring them itself: membership
//! is exact, and a BM25 score is computed with the statistics of now
//! (decision Q5 A).
//!
//! An open declares the indexes its file lists and builds each at its first
//! use (`slots`), or restores it then, a vector index whose saved form is in
//! the file (`on_file`).

#[cfg(any(feature = "text-index", feature = "vector-index"))]
mod key;
#[cfg(feature = "vector-index")]
mod on_file;
mod property;
#[cfg(feature = "vector-index")]
pub mod saved;
mod slots;
#[cfg(feature = "text-index")]
mod text;
#[cfg(feature = "vector-index")]
mod vector;

#[cfg(feature = "text-index")]
pub(super) use text::TextLimit;
#[cfg(feature = "vector-index")]
pub(super) use vector::TakenVectorIndex;

pub use self::slots::PROPERTY_INDEX_BYTES_PER_NODE;
#[cfg(feature = "text-index")]
pub use self::text::TEXT_INDEX_BYTES_PER_NODE;
#[cfg(feature = "vector-index")]
pub use self::vector::vector_index_bytes_per_node;

#[cfg(feature = "vector-index")]
pub(super) use self::slots::AttachedNotice;
#[cfg(feature = "vector-index")]
pub use self::slots::{IndexNotice, OnIndexNotice};

use std::fmt;
use std::ops::RangeInclusive;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use grafeo_common::types::{HashableValue, NodeId, PropertyKey, Value};
use grafeo_common::utils::error::LimitBound;
use grafeo_common::utils::hash::FxHashMap;
use parking_lot::RwLockWriteGuard;
use smallvec::SmallVec;

pub(super) use self::property::MaybeEqual;
use self::property::PropertyIndex;
use super::lock::Held;
use super::residency::Missing;
use super::{
    Inner, NodeGroup, PENDING, READ_RELOADS, ROWS_PER_GROUP, Read, RowGroupStore, Touched,
};
use crate::execution::operators::value_utils::holds_vector;
use crate::graph::property_filter::is_other_form;

/// The property index on one label of a key.
#[derive(Debug)]
struct LabelIndex {
    label: String,
    index: PropertyIndex,
    /// The label's id, once it has one: ids are permanent, so a write need not look the name up.
    id: OnceLock<u32>,
    /// How many labels the store had when the name last had no id: until there are more it has
    /// none yet.
    missed_at: AtomicUsize,
}

impl LabelIndex {
    fn new(label: &str) -> Self {
        Self {
            label: label.to_string(),
            index: PropertyIndex::default(),
            id: OnceLock::new(),
            missed_at: AtomicUsize::new(usize::MAX),
        }
    }
}

/// Every node row group, for a build at once.
const EVERY_GROUP: RangeInclusive<u64> = 0..=u64::MAX;

/// A store's indexes.
#[derive(Default)]
pub(super) struct Indexes {
    /// The indexes declared and not built yet (`slots`). A property index being built is in the
    /// maps below as well, so that the writes keep it, and a text or vector index from its
    /// declaration on; nothing reads one until its slot goes.
    declared: Vec<slots::Slot>,
    /// The distinct values the file counted of each property index, by label and key id, until
    /// the index is declared.
    saved_distinct: FxHashMap<(Option<u32>, u32), u64>,
    /// The property indexes on every label, by key.
    property: FxHashMap<PropertyKey, PropertyIndex>,
    /// The property indexes on one label, by key, then in the order they were made. By label
    /// name, so an index on a label no node has yet gives the label no id.
    on_label: FxHashMap<PropertyKey, Vec<LabelIndex>>,
    /// The text indexes, by label and property.
    #[cfg(feature = "text-index")]
    text: FxHashMap<key::SearchKey, text::TextEntry>,
    /// The vector indexes, by label and property.
    #[cfg(feature = "vector-index")]
    vector: FxHashMap<key::SearchKey, vector::VectorEntry>,
}

impl fmt::Debug for Indexes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = f.debug_struct("Indexes");
        debug.field("declared", &self.declared);
        debug.field("property", &self.property.keys().collect::<Vec<_>>());
        debug.field("on_label", &self.on_label.keys().collect::<Vec<_>>());
        #[cfg(feature = "text-index")]
        debug.field("text", &self.text.keys().collect::<Vec<_>>());
        #[cfg(feature = "vector-index")]
        debug.field("vector", &self.vector.keys().collect::<Vec<_>>());
        debug.finish()
    }
}

impl Indexes {
    /// The labels an index on key `key` is scoped to (a property index on one
    /// label, a text or a vector index): a write of the key reads the row's
    /// label part of each.
    pub(super) fn labels_indexing(&self, key: &str) -> SmallVec<[&str; 4]> {
        self.on_label
            .get(key)
            .into_iter()
            .flatten()
            .map(|index| index.label.as_str())
            .chain(
                self.text_searches()
                    .chain(self.vector_searches())
                    .filter(|&(_, property)| property == key)
                    .map(|(label, _)| label),
            )
            .collect()
    }

    /// The keys an index on label `label` covers: a write of the label reads
    /// the row's columns of each.
    pub(super) fn keys_indexed_on(&self, label: &str) -> SmallVec<[&str; 4]> {
        self.on_label
            .iter()
            .filter(|(_, indexes)| indexes.iter().any(|index| index.label == label))
            .map(|(key, _)| key.as_str())
            .chain(
                self.text_searches()
                    .chain(self.vector_searches())
                    .filter(|&(on, _)| on == label)
                    .map(|(_, property)| property),
            )
            .collect()
    }

    /// The labels of the vector indexes on key `key`.
    pub(super) fn vector_labels(&self, key: &str) -> SmallVec<[&str; 4]> {
        self.vector_searches()
            .filter(|&(_, property)| property == key)
            .map(|(label, _)| label)
            .collect()
    }

    /// The keys of the vector indexes on label `label`.
    pub(super) fn vector_keys(&self, label: &str) -> SmallVec<[&str; 4]> {
        self.vector_searches()
            .filter(|&(on, _)| on == label)
            .map(|(_, property)| property)
            .collect()
    }

    /// Whether a vector index is on `label`.`key`.
    pub(super) fn has_vector(&self, label: &str, key: &str) -> bool {
        self.vector_searches().any(|search| search == (label, key))
    }

    /// The text indexes the writes keep: every one but those that wait for their first use.
    #[cfg(feature = "text-index")]
    fn kept_text(&self) -> impl Iterator<Item = &text::TextEntry> + '_ {
        self.text.values().filter(|entry| !entry.waits)
    }

    /// The vector indexes the writes keep (see [`kept_text`](Self::kept_text)).
    #[cfg(feature = "vector-index")]
    fn kept_vectors(&self) -> impl Iterator<Item = &vector::VectorEntry> + '_ {
        self.vector.values().filter(|entry| !entry.waits)
    }

    /// The labels and keys of the text indexes the writes keep.
    #[cfg(feature = "text-index")]
    fn text_searches(&self) -> impl Iterator<Item = (&str, &str)> + '_ {
        self.kept_text().map(text::TextEntry::on)
    }

    /// No text index without the feature.
    #[cfg(not(feature = "text-index"))]
    fn text_searches(&self) -> impl Iterator<Item = (&str, &str)> + '_ {
        std::iter::empty()
    }

    /// The labels and keys of the vector indexes the writes keep.
    #[cfg(feature = "vector-index")]
    fn vector_searches(&self) -> impl Iterator<Item = (&str, &str)> + '_ {
        self.kept_vectors().map(vector::VectorEntry::on)
    }

    /// No vector index without the feature.
    #[cfg(not(feature = "vector-index"))]
    fn vector_searches(&self) -> impl Iterator<Item = (&str, &str)> + '_ {
        std::iter::empty()
    }

    /// Whether the store has no index, or only ones that wait for their first use without a saved
    /// form: a write then does no index work.
    pub(super) fn is_empty(&self) -> bool {
        self.property.is_empty() && self.on_label.is_empty() && !self.searches()
    }

    /// The index a lookup of `property` reads whose results all have each of `labels`: the
    /// first of them with an index on the key, in the order given, else the key's own. With no
    /// label, only the key's: an index on a label holds no other label's nodes. One that waits
    /// for its first use, or is being built, serves nothing yet.
    fn serving(&self, labels: &[&str], property: &str) -> Option<&PropertyIndex> {
        self.on_label
            .get(property)
            .and_then(|on_label| {
                labels.iter().find_map(|label| {
                    on_label
                        .iter()
                        .find(|entry| entry.label == *label)
                        .filter(|_| !self.is_declared(Some(*label), property))
                        .map(|entry| &entry.index)
                })
            })
            .or_else(|| {
                self.property
                    .get(property)
                    .filter(|_| !self.is_declared(None, property))
            })
    }

    /// Puts an index without an entry on `property` of `label` (`None`: of every label) in the
    /// maps, where none is.
    fn put_empty(&mut self, label: Option<&str>, property: &str) {
        let key = PropertyKey::new(property);
        match label {
            None => {
                self.property.insert(key, PropertyIndex::default());
            }
            Some(label) => self
                .on_label
                .entry(key)
                .or_default()
                .push(LabelIndex::new(label)),
        }
    }

    /// Takes the index on `property` of `label` (`None`: of every label) out of the maps, where it
    /// was: to be dropped outside the lock, since freeing every entry of a large one takes long.
    fn take_out(&mut self, label: Option<&str>, property: &str) -> Option<PropertyIndex> {
        let Some(label) = label else {
            return self.property.remove(property);
        };
        let on_label = self.on_label.get_mut(property)?;
        let at = on_label.iter().position(|entry| entry.label == label)?;
        let taken = on_label.remove(at).index;
        if on_label.is_empty() {
            self.on_label.remove(property);
        }
        Some(taken)
    }

    /// The heap bytes of its property indexes (on every label and on one), its text indexes
    /// and its vector indexes, as the writes keep each index's count: a load per index.
    pub(super) fn counted_bytes(&self) -> [usize; 3] {
        self.bytes(true)
    }

    /// [`counted_bytes`](Self::counted_bytes) by a walk of every index: the oracle.
    pub(super) fn walk_bytes(&self) -> [usize; 3] {
        self.bytes(false)
    }

    /// The heap bytes of its property, text and vector indexes, as their counts (`counted`)
    /// or their walks give them.
    fn bytes(&self, counted: bool) -> [usize; 3] {
        let of = |index: &PropertyIndex| {
            if counted {
                index.counted_bytes()
            } else {
                index.walk_bytes()
            }
        };
        let mut bytes = [0; 3];
        bytes[0] = self.property.values().map(of).sum::<usize>()
            + self
                .on_label
                .values()
                .flatten()
                .map(|entry| of(&entry.index))
                .sum::<usize>();
        #[cfg(feature = "text-index")]
        {
            bytes[1] = self
                .text
                .values()
                .map(|entry| {
                    if counted {
                        entry.counted_bytes()
                    } else {
                        entry.walk_bytes()
                    }
                })
                .sum();
        }
        #[cfg(feature = "vector-index")]
        {
            bytes[2] = self
                .vector
                .values()
                .map(|entry| {
                    if counted {
                        entry.counted_bytes()
                    } else {
                        entry.walk_bytes()
                    }
                })
                .sum();
        }
        bytes
    }

    /// Whether the writes keep a text or a vector index, or note the rows they change for one.
    fn searches(&self) -> bool {
        // Each test reads its map only when it has entries: a store with no
        // search index answers from the lengths, on every write.
        [
            #[cfg(feature = "text-index")]
            (!self.text.is_empty() && self.kept_text().next().is_some()),
            #[cfg(feature = "vector-index")]
            (!self.vector.is_empty()
                && self
                    .vector
                    .values()
                    .any(|entry| !entry.waits || entry.saved.is_some())),
        ]
        .contains(&true)
    }
}

/// How a search through a text or vector index of the store picks its
/// results: the best `k`, with the beam width `ef` of a vector index (the
/// index's own when `None`; a text search has none), among the nodes of
/// `allowed` only when given (the nodes an engine's property filters
/// leave).
#[cfg(any(feature = "text-index", feature = "vector-index"))]
#[derive(Debug, Clone, Copy)]
pub struct IndexSearch<'a> {
    /// How many results, at most.
    pub k: usize,
    /// The beam width of a vector index search.
    pub ef: Option<usize>,
    /// The nodes to search among; `None` searches every node.
    pub allowed: Option<&'a std::collections::HashSet<NodeId>>,
}

/// Whether `value` is the value `wanted` holds, as the property index tells
/// values apart.
fn same(value: &Value, wanted: &HashableValue) -> bool {
    HashableValue::new(value.clone()) == *wanted
}

/// Keeps the candidates `keep` accepts, in order and in place, as `retain`
/// does: a lookup allocates no second list. Stops at the first part on file.
fn retain_found(
    candidates: &mut Vec<NodeId>,
    mut keep: impl FnMut(NodeId) -> Result<bool, Missing>,
) -> Result<(), Missing> {
    let mut kept = 0;
    for at in 0..candidates.len() {
        let id = candidates[at];
        if keep(id)? {
            candidates[kept] = id;
            kept += 1;
        }
    }
    candidates.truncate(kept);
    Ok(())
}

impl Inner {
    /// Whether a version of row `row`'s value of key `key`, the newest or
    /// one a chain keeps, holds `value`.
    fn holds(
        group: &NodeGroup,
        row: usize,
        key: u32,
        value: &HashableValue,
    ) -> std::result::Result<bool, Missing> {
        Ok(group
            .columns
            .get(key, row)?
            .is_some_and(|newest| same(&newest, value))
            || group
                .columns
                .kept(key, row)
                .any(|(_, kept)| kept.as_ref().is_some_and(|kept| same(kept, value))))
    }

    /// Brings the indexes in line with a write of node `raw`'s value of key
    /// `key`, also an undo, which replaced `replaced` (`None`: no value):
    /// the property index of the key gets the newest value and loses the
    /// replaced one when no version holds it any more, the text and vector
    /// indexes on the key take the newest value.
    pub(super) fn index_value(
        &self,
        raw: u64,
        key: u32,
        replaced: Option<&Value>,
    ) -> Result<(), Missing> {
        let (Some(name), Some((group, row))) = (self.keys.get_name(key), self.node(raw)?) else {
            return Ok(());
        };
        let id = NodeId::new(raw);
        if let Some(index) = self.indexes.property.get(name.as_str()) {
            if let Some(newest) = group.columns.get(key, row)? {
                index.insert(HashableValue::new(newest), id);
            }
            if let Some(replaced) = replaced {
                let replaced = HashableValue::new(replaced.clone());
                if !Self::holds(group, row, key, &replaced)? {
                    index.remove(&replaced, id);
                }
            }
        }
        if let Some(on_label) = self.indexes.on_label.get(name.as_str()) {
            for entry in on_label {
                // No version with the label: no reader sees the two together, and the node
                // has no entry to take out.
                if !self.has_newest_label(group, row, entry)?
                    && !self.had_label(group, row, entry, |_| true)
                {
                    continue;
                }
                if let Some(newest) = group.columns.get(key, row)? {
                    entry.index.insert(HashableValue::new(newest), id);
                }
                if let Some(replaced) = replaced {
                    let replaced = HashableValue::new(replaced.clone());
                    if !Self::holds(group, row, key, &replaced)? {
                        entry.index.remove(&replaced, id);
                    }
                }
            }
        }
        #[cfg(any(feature = "text-index", feature = "vector-index"))]
        if self.indexes.searches() {
            self.sync_searches(raw, Some(name.as_str()), None, true)?;
        }
        Ok(())
    }

    /// The id of the label of `entry`, `None` while no node has had it.
    fn id_of_label(&self, entry: &LabelIndex) -> Option<u32> {
        if let Some(id) = entry.id.get() {
            return Some(*id);
        }
        let names = self.labels.len();
        if entry.missed_at.load(Ordering::Relaxed) == names {
            return None;
        }
        match self.label_id(&entry.label) {
            Some(id) => Some(*entry.id.get_or_init(|| id)),
            None => {
                entry.missed_at.store(names, Ordering::Relaxed);
                None
            }
        }
    }

    /// Whether row `row`'s newest labels have the label of `entry`.
    fn has_newest_label(
        &self,
        group: &NodeGroup,
        row: usize,
        entry: &LabelIndex,
    ) -> Result<bool, Missing> {
        let Some(id) = self.id_of_label(entry) else {
            return Ok(false);
        };
        Ok(group.label(id)?.is_some_and(|rows| rows.get(row)))
    }

    /// Whether a version a chain keeps of row `row`'s labels has the label of `entry`, among
    /// those `past` lets through by the stamp of who wrote over them.
    fn had_label(
        &self,
        group: &NodeGroup,
        row: usize,
        entry: &LabelIndex,
        past: impl Fn(u64) -> bool,
    ) -> bool {
        !group.label_updates.is_empty()
            && self.id_of_label(entry).is_some_and(|id| {
                group
                    .label_updates
                    .kept_stamped(row)
                    .any(|(stamp, kept)| past(stamp) && kept.binary_search(&id).is_ok())
            })
    }

    /// The values of key `name` row `row` holds, the newest and every one a chain keeps.
    fn every_value(
        group: &NodeGroup,
        row: usize,
        key: u32,
    ) -> std::result::Result<impl Iterator<Item = Value> + '_, Missing> {
        let kept = group
            .columns
            .kept(key, row)
            .filter_map(|(_, kept)| kept.clone());
        Ok(group.columns.get(key, row)?.into_iter().chain(kept))
    }

    /// Brings the indexes on labels in line with node `raw`'s labels: of `label` (`None`: any).
    /// A node with the label enters with every version's value, and one no version has the
    /// label of leaves. One a chain keeps the label of stays, for the readers that see it,
    /// until `collect`.
    fn sync_label_indexes(&self, raw: u64, label: Option<&str>) -> Result<(), Missing> {
        let Some((group, row)) = self.node(raw)? else {
            return Ok(());
        };
        let id = NodeId::new(raw);
        for (name, on_label) in &self.indexes.on_label {
            let Some(key) = self.keys.get_id(name.as_str()) else {
                continue;
            };
            for entry in on_label {
                if label.is_some_and(|label| label != entry.label) {
                    continue;
                }
                if self.has_newest_label(group, row, entry)? {
                    for value in Self::every_value(group, row, key)? {
                        entry.index.insert(HashableValue::new(value), id);
                    }
                } else if !self.had_label(group, row, entry, |_| true) {
                    for value in Self::every_value(group, row, key)? {
                        entry.index.remove(&HashableValue::new(value), id);
                    }
                }
            }
        }
        Ok(())
    }

    /// Brings the indexes in line with a change of node `raw`'s labels, a
    /// write of label `label` (`None`: any, an undo): for the text and vector
    /// indexes an index of a label the node has now holds it, one of a label
    /// it lost does not; for the property indexes on a label, see
    /// [`sync_label_indexes`](Self::sync_label_indexes).
    pub(super) fn index_labels(&self, raw: u64, label: Option<&str>) -> Result<(), Missing> {
        if !self.indexes.on_label.is_empty() {
            self.sync_label_indexes(raw, label)?;
        }
        #[cfg(any(feature = "text-index", feature = "vector-index"))]
        if self.indexes.searches() {
            self.sync_searches(raw, None, label, false)?;
        }
        Ok(())
    }

    /// Indexes node `raw`, which a write just created, with its values and
    /// labels.
    pub(super) fn index_created(&self, raw: u64) -> Result<(), Missing> {
        let Some((group, row)) = self.node(raw)? else {
            return Ok(());
        };
        let id = NodeId::new(raw);
        for (name, index) in &self.indexes.property {
            if let Some(value) = self
                .keys
                .get_id(name.as_str())
                .map(|key| group.columns.get(key, row))
                .transpose()?
                .flatten()
            {
                index.insert(HashableValue::new(value), id);
            }
        }
        for (name, on_label) in &self.indexes.on_label {
            // Read at the first entry whose label the node holds, so a node
            // that holds none reads no value.
            let mut value = None;
            for entry in on_label {
                if !self.has_newest_label(group, row, entry)? {
                    continue;
                }
                if value.is_none() {
                    value = self
                        .keys
                        .get_id(name.as_str())
                        .map(|key| group.columns.get(key, row))
                        .transpose()?
                        .flatten();
                }
                let Some(value) = &value else {
                    break; // no value of the key: nothing to index
                };
                entry.index.insert(HashableValue::new(value.clone()), id);
            }
        }
        #[cfg(any(feature = "text-index", feature = "vector-index"))]
        if self.indexes.searches() {
            self.sync_searches(raw, None, None, true)?;
        }
        Ok(())
    }

    /// Takes node `raw` out of every index: each value it holds or a chain
    /// kept of it, its document and its vector. For a create undone, before
    /// the row goes, and for a node no reader at the horizon sees.
    pub(super) fn unindex(&self, raw: u64) -> Result<(), Missing> {
        let Some((group, row)) = self.node(raw)? else {
            return Ok(());
        };
        // The removal from a vector index mends its neighbours' links with
        // their vectors, in any group: they load before anything changes.
        #[cfg(feature = "vector-index")]
        if let Some(missing) = self.vector_indexes_on_file(group, raw) {
            return Err(missing);
        }
        let id = NodeId::new(raw);
        for (name, index) in &self.indexes.property {
            let Some(key) = self.keys.get_id(name.as_str()) else {
                continue;
            };
            let kept = group
                .columns
                .kept(key, row)
                .filter_map(|(_, kept)| kept.clone());
            for value in group.columns.get(key, row)?.into_iter().chain(kept) {
                index.remove(&HashableValue::new(value), id);
            }
        }
        for (name, on_label) in &self.indexes.on_label {
            let Some(key) = self.keys.get_id(name.as_str()) else {
                continue;
            };
            for value in Self::every_value(group, row, key)? {
                let value = HashableValue::new(value);
                for entry in on_label {
                    entry.index.remove(&value, id);
                }
            }
        }
        #[cfg(feature = "text-index")]
        self.unindex_text(id);
        #[cfg(feature = "vector-index")]
        self.unindex_vectors(id);
        Ok(())
    }

    /// Takes node `raw`, dead at `row` of `group`, out of the property,
    /// on-label and vector indexes, reading its values without a thaw (a hot
    /// read, a point view, or its chunk alone). Its text entries went at the
    /// collect. The caller (`reclaim_slice`) took only nodes whose removal
    /// from a vector index needs no part on file
    /// ([`vector_removal_waits`](Self::vector_removal_waits)).
    pub(super) fn unindex_dead(
        &self,
        group: &NodeGroup,
        row: usize,
        raw: u64,
    ) -> Result<(), Missing> {
        if self.indexes.is_empty() {
            return Ok(());
        }
        let id = NodeId::new(raw);
        let values = |key: u32| -> Result<Vec<Value>, Missing> {
            let kept = group
                .columns
                .kept(key, row)
                .filter_map(|(_, kept)| kept.clone());
            Ok(group
                .columns
                .get(key, row)?
                .into_iter()
                .chain(kept)
                .collect())
        };
        for (name, index) in &self.indexes.property {
            let Some(key) = self.keys.get_id(name.as_str()) else {
                continue;
            };
            for value in values(key)? {
                index.remove(&HashableValue::new(value), id);
            }
        }
        for (name, on_label) in &self.indexes.on_label {
            let Some(key) = self.keys.get_id(name.as_str()) else {
                continue;
            };
            for value in values(key)? {
                let value = HashableValue::new(value);
                for entry in on_label {
                    entry.index.remove(&value, id);
                }
            }
        }
        #[cfg(feature = "vector-index")]
        self.unindex_vectors(id);
        Ok(())
    }

    /// Brings the text and vector indexes in line with node `raw`: those on
    /// key `key` (`None`: any) and of label `label` (`None`: any).
    /// `value_changed` makes an index that holds the node take
    /// its newest value again.
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    fn sync_searches(
        &self,
        raw: u64,
        key: Option<&str>,
        label: Option<&str>,
        value_changed: bool,
    ) -> Result<(), Missing> {
        #[cfg(feature = "text-index")]
        self.sync_text(raw, key, label, value_changed)?;
        #[cfg(feature = "vector-index")]
        self.sync_vectors(raw, key, label, value_changed)?;
        Ok(())
    }

    /// Takes the text of the nodes of `groups` that a delete committed by
    /// `horizon` took out of every later view out of the text indexes, before
    /// `collect` takes the rows out: a search then scores alike whenever the
    /// rows' reclamation runs (their other entries go with their data). A
    /// row is collected with every part of its group in memory: it waits for
    /// them.
    #[cfg(feature = "text-index")]
    pub(super) fn unindex_deleted_text(&self, horizon: u64, groups: &[u64]) {
        if self.indexes.kept_text().next().is_none() {
            return;
        }
        for (number, group) in groups
            .iter()
            .filter_map(|number| Some((number, self.node_group(*number)?)))
            .filter(|(_, group)| group.all_resident())
        {
            for row in group
                .versions
                .get()
                .into_iter()
                .flat_map(|versions| versions.deleted_by(horizon))
            {
                self.unindex_text(NodeId::new(number * ROWS_PER_GROUP + row as u64));
            }
        }
    }

    /// Takes out what no reader at `horizon` or later can find any more,
    /// before `collect` drops it from the rows: the entries of values only
    /// versions committed by the horizon held, and on an index on a label the
    /// entries of a node whose label only such versions held. It looks at the
    /// node row groups `groups` alone: the listed ones, which hold every stamp
    /// and chain (`collect`), or every one.
    ///
    /// It decides from the parts in memory (#713): the kept values and labels
    /// of any group whose indexed values and labels are. Returns the groups it
    /// could not finish for a part on file: their chains wait, so their
    /// entries go at a later collect.
    pub(super) fn unindex_collected(
        &self,
        horizon: u64,
        groups: &[u64],
    ) -> grafeo_common::utils::hash::FxHashSet<u64> {
        let mut waiting = grafeo_common::utils::hash::FxHashSet::default();
        if self.indexes.is_empty() {
            return waiting;
        }
        let keys: Vec<(u32, &PropertyIndex)> = self
            .indexes
            .property
            .iter()
            .filter_map(|(name, index)| Some((self.keys.get_id(name.as_str())?, index)))
            .chain(self.indexes.on_label.iter().flat_map(|(name, on_label)| {
                let key = self.keys.get_id(name.as_str());
                on_label
                    .iter()
                    .filter_map(move |entry| Some((key?, &entry.index)))
            }))
            .collect();
        for (&number, group) in groups
            .iter()
            .filter_map(|number| Some((number, self.node_group(*number)?)))
        {
            if self.unindex_group(group, number, horizon, &keys).is_err() {
                waiting.insert(number);
            }
        }
        waiting
    }

    /// [`unindex_collected`](Self::unindex_collected) of one node row group.
    fn unindex_group(
        &self,
        group: &NodeGroup,
        number: u64,
        horizon: u64,
        keys: &[(u32, &PropertyIndex)],
    ) -> Result<(), Missing> {
        let base = number * ROWS_PER_GROUP;
        for (key, index) in keys {
            let Some(rows) = group.columns.chained_rows(*key) else {
                continue;
            };
            for row in rows.rows() {
                let (mut dropped, mut kept) = (Vec::new(), Vec::new());
                for (stamp, value) in group.columns.kept(*key, row) {
                    let Some(value) = value else {
                        continue;
                    };
                    let value = HashableValue::new(value.clone());
                    if stamp & PENDING == 0 && stamp <= horizon {
                        dropped.push(value);
                    } else {
                        kept.push(value);
                    }
                }
                let newest = group.columns.get(*key, row)?.map(HashableValue::new);
                let id = NodeId::new(base + row as u64);
                for value in dropped {
                    if newest.as_ref() != Some(&value) && !kept.contains(&value) {
                        index.remove(&value, id);
                    }
                }
            }
        }
        self.unindex_labels_collected(group, base, horizon)?;
        Ok(())
    }

    /// Takes out of the indexes on labels the nodes of `group`, whose rows start at `base`, whose
    /// label only versions committed by the horizon held.
    fn unindex_labels_collected(
        &self,
        group: &NodeGroup,
        base: u64,
        horizon: u64,
    ) -> Result<(), Missing> {
        if self.indexes.on_label.is_empty() {
            return Ok(());
        }
        let Some(rows) = group.label_updates.rows() else {
            return Ok(());
        };
        let past_the_horizon = |stamp: u64| stamp & PENDING != 0 || stamp > horizon;
        for row in rows.rows() {
            let id = NodeId::new(base + row as u64);
            for (name, on_label) in &self.indexes.on_label {
                let Some(key) = self.keys.get_id(name.as_str()) else {
                    continue;
                };
                for entry in on_label {
                    // Only a version the collect drops can leave an entry behind: a row none
                    // of them gave the label is not in the index (`sync_label_indexes`).
                    if self.had_label(group, row, entry, |stamp| !past_the_horizon(stamp))
                        && !self.has_newest_label(group, row, entry)?
                        && !self.had_label(group, row, entry, past_the_horizon)
                    {
                        for value in Self::every_value(group, row, key)? {
                            entry.index.remove(&HashableValue::new(value), id);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether the index that serves `labels` on `property` holds at most `limit` candidates
    /// for a lookup of `value`; `false` without one.
    pub(super) fn property_candidates_within(
        &self,
        labels: &[&str],
        property: &str,
        value: &Value,
        limit: usize,
    ) -> bool {
        self.indexes
            .serving(labels, property)
            .is_some_and(|index| index.candidates_within(value, limit))
    }

    /// The nodes `read` sees whose `property` is `value` in either form, with
    /// lists or with the vectors they equal, through the index on the key: the
    /// candidates the index holds for each, read again at the view. `None`
    /// without an index on the key.
    pub(super) fn indexed_equal_at(
        &self,
        property: &str,
        value: &Value,
        read: Read,
    ) -> std::result::Result<Option<Vec<NodeId>>, Missing> {
        let Some(index) = self.indexes.serving(&[], property) else {
            return Ok(None);
        };
        let mut wanted = vec![HashableValue::new(value.clone())];
        if index.held_vector() {
            wanted.extend(value.stored_with_vectors().map(HashableValue::new));
        }
        let mut found: Vec<NodeId> = wanted.iter().flat_map(|value| index.nodes(value)).collect();
        let has_vector = holds_vector(value);
        // A list in a list or a map has more forms than one: any of its lists may be a vector.
        let nested = || value.list_as_vector().is_none() && value.lists_as_vectors().is_some();
        if has_vector || index.held_vector() && nested() {
            found.extend(index.nodes_maybe_equal(value));
        }
        retain_found(&mut found, |id| {
            Ok(self
                .node_value_at(id.as_u64(), property, read)?
                .is_some_and(|seen| {
                    wanted.iter().any(|value| same(&seen, value))
                        || is_other_form(&seen, value, has_vector)
                }))
        })?;
        found.sort_unstable();
        // A node may be filed under two of them, in two versions.
        found.dedup();
        Ok(Some(found))
    }

    /// The nodes `read` sees that meet every equality of `conditions`,
    /// starting from the indexed condition with the fewest candidates, by
    /// the indexes that serve `labels`. `None` when no condition's key has one.
    pub(super) fn indexed_matching_at(
        &self,
        labels: &[&str],
        conditions: &[(&str, Value)],
        read: Read,
    ) -> std::result::Result<Option<Vec<NodeId>>, Missing> {
        let Some(mut found) = conditions
            .iter()
            .filter_map(|(key, value)| {
                let index = self.indexes.serving(labels, key)?;
                Some(index.nodes(&HashableValue::new(value.clone())))
            })
            .min_by_key(Vec::len)
        else {
            return Ok(None);
        };
        retain_found(&mut found, |id| {
            for (key, value) in conditions {
                if self.node_value_at(id.as_u64(), key, read)?.as_ref() != Some(value) {
                    return Ok(false);
                }
            }
            Ok(true)
        })?;
        found.sort_unstable();
        Ok(Some(found))
    }

    /// The nodes whose `property` may be equal to `key` under `=`, through
    /// the property's index, in any version: every candidate whose row
    /// exists, ascending, for a reader to check at its view. `None` without
    /// an index on `property`.
    pub(super) fn maybe_equal(
        &self,
        property: &str,
        key: &Value,
    ) -> Result<Option<Vec<NodeId>>, Missing> {
        let Some(index) = self.indexes.serving(&[], property) else {
            return Ok(None);
        };
        let mut found = index.nodes_maybe_equal(key);
        retain_found(&mut found, |id| Ok(self.node(id.as_u64())?.is_some()))?;
        Ok(Some(found))
    }

    /// The kinds the index a lookup of `property` among nodes with each of `labels` reads has
    /// held (see [`maybe_equal_at`](Self::maybe_equal_at)); `None` without one.
    pub(super) fn index_kinds(
        &self,
        labels: &[&str],
        property: &str,
    ) -> Option<crate::execution::operators::value_utils::ValueKinds> {
        self.indexes
            .serving(labels, property)
            .map(PropertyIndex::kinds)
    }

    /// [`maybe_equal`](Self::maybe_equal) at `read`: the candidates whose
    /// value as `read` sees it the index that serves `labels` finds for `key`,
    /// ascending. `None` without one.
    pub(super) fn maybe_equal_at(
        &self,
        labels: &[&str],
        property: &str,
        key: &Value,
        read: Read,
    ) -> std::result::Result<Option<Vec<NodeId>>, Missing> {
        let Some(index) = self.indexes.serving(labels, property) else {
            return Ok(None);
        };
        let Some(test) = MaybeEqual::new(key) else {
            return Ok(Some(Vec::new())); // NULL equals nothing
        };
        let mut found = index.nodes_maybe_equal(key);
        retain_found(&mut found, |id| {
            Ok(self
                .node_value_at(id.as_u64(), property, read)?
                .is_some_and(|seen| test.finds(&seen)))
        })?;
        Ok(Some(found))
    }

    /// The nodes whose value of key `key` (`None`: no key, so none) or
    /// labels a chain holds, by raw id: those a reader may see another text
    /// or vector of than the index holds. Only the listed row groups can
    /// hold a chain (`collect`).
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    fn changed_rows(&self, key: Option<u32>) -> grafeo_common::utils::hash::FxHashSet<u64> {
        let mut changed = grafeo_common::utils::hash::FxHashSet::default();
        for (number, group) in self.listed_node_groups() {
            let base = number * ROWS_PER_GROUP;
            let values = key.and_then(|key| group.columns.chained_rows(key));
            for rows in values.iter().chain(group.label_updates.rows().as_ref()) {
                changed.extend(rows.rows().map(|row| base + row as u64));
            }
        }
        changed
    }

    /// Whether a chain holds node row `row`'s value of key `key` or its
    /// labels (see [`changed_rows`](Self::changed_rows)).
    #[cfg(feature = "text-index")]
    fn changed(group: &NodeGroup, row: usize, key: Option<u32>) -> bool {
        key.is_some_and(|key| group.columns.kept(key, row).next().is_some())
            || group.label_updates.kept(row).next().is_some()
    }

    /// The rows of node group `group` whose state some readers may tell
    /// apart: rows of vectors that hold stamps, and rows a chain of key `key`
    /// or of the labels holds, ascending.
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    fn unsettled_rows(
        group: &NodeGroup,
        key: Option<u32>,
    ) -> Result<Vec<usize>, super::residency::Missing> {
        let mut rows: Vec<usize> = group.versions()?.stamped_rows().collect();
        let values = key.and_then(|key| group.columns.chained_rows(key));
        for chained in values.iter().chain(group.label_updates.rows().as_ref()) {
            rows.extend(chained.rows());
        }
        rows.sort_unstable();
        rows.dedup();
        Ok(rows)
    }
}

impl RowGroupStore {
    /// Creates an index on a node property, for lookups by value (see
    /// `LpgStore::create_property_index`): it holds every value of the key
    /// any node has in any version, and the writes keep it from then on. An
    /// index on the property already is kept.
    ///
    /// # Errors
    ///
    /// As [`load_index_parts`](Self::load_index_parts): no index is created.
    pub fn create_property_index(&self, property: &str) -> grafeo_common::utils::error::Result<()> {
        self.create_index(None, property)
    }

    /// Creates an index on node property `property` of label `label`: it holds what the
    /// module documentation says, and the writes keep it from then on. An index on them
    /// already is kept. No write of a label gives `label` an id here, so it stays out of the
    /// store's listings until a node has it.
    ///
    /// # Errors
    ///
    /// As [`load_index_parts`](Self::load_index_parts): no index is created.
    pub fn create_label_index(
        &self,
        label: &str,
        property: &str,
    ) -> grafeo_common::utils::error::Result<()> {
        self.create_index(Some(label), property)
    }

    /// Creates the index on `property` of `label` (`None`: of every label) with every entry it
    /// is to hold, unless the store has it, built or declared.
    fn create_index(
        &self,
        label: Option<&str>,
        property: &str,
    ) -> grafeo_common::utils::error::Result<()> {
        if self.inner.read().indexes.holds(label, property) {
            return Ok(());
        }
        self.with_index_parts(label, property, EVERY_GROUP, |inner| {
            // Made by another meanwhile.
            if inner.indexes.holds(label, property) {
                return Ok(());
            }
            inner.indexes.put_empty(label, property);
            let filled = inner.fill_index(label, property, EVERY_GROUP);
            if filled.is_err() {
                inner.indexes.take_out(label, property);
            }
            filled
        })
    }

    /// Loads the parts the creation of an index on `property` of the nodes with `label`
    /// (`None`: of every node) reads, of any kind of index (#713). The creation loads them
    /// itself; a caller that logs the index first loads them ahead of that, so a part that
    /// cannot be read refuses the index before anything records it.
    ///
    /// # Errors
    ///
    /// The error of reading a part from the database file.
    pub fn load_index_parts(
        &self,
        label: Option<&str>,
        property: &str,
    ) -> grafeo_common::utils::error::Result<()> {
        self.load_parts_of(label, property, EVERY_GROUP)
    }

    /// [`load_index_parts`](Self::load_index_parts) of the node groups `groups`.
    fn load_parts_of(
        &self,
        label: Option<&str>,
        property: &str,
        groups: RangeInclusive<u64>,
    ) -> grafeo_common::utils::error::Result<()> {
        // Each try goes on from the group it loaded for: the ones before are in memory.
        let (mut from, to) = groups.into_inner();
        self.read_with(
            |inner| match inner.missing_for_index(label, property, from..=to) {
                Some(missing) => {
                    from = missing.group();
                    Err(missing)
                }
                None => Ok(()),
            },
        )
    }

    /// Runs `change`, which enters the nodes with `label` (`None`: every node) of the node groups
    /// `groups` in an index on `property`, under the write lock with every part it reads in
    /// memory: the parts load before it, outside the lock.
    fn with_index_parts<T>(
        &self,
        label: Option<&str>,
        property: &str,
        groups: RangeInclusive<u64>,
        change: impl FnOnce(&mut Inner) -> Result<T, Missing>,
    ) -> grafeo_common::utils::error::Result<T> {
        let mut inner = self.lock_index_parts(label, property, groups)?;
        let changed = inner.counting(Touched::none(), change);
        inner.settle();
        changed.map_err(Missing::unexpected)
    }

    /// The write lock with every part in memory that an index on `property` reads of the nodes
    /// with `label` (`None`: of every node) in the node groups `groups`.
    ///
    /// # Errors
    ///
    /// The error of reading a part from the database file, or the memory limit's refusal when the
    /// parts leave memory again after each of [`READ_RELOADS`] loads: the limit has no room for
    /// them. It asks for what the part that left takes in the file.
    fn lock_index_parts(
        &self,
        label: Option<&str>,
        property: &str,
        groups: RangeInclusive<u64>,
    ) -> grafeo_common::utils::error::Result<Held<RwLockWriteGuard<'_, Inner>>> {
        let mut left = 0;
        for _ in 0..READ_RELOADS {
            self.load_parts_of(label, property, groups.clone())?;
            #[cfg(test)]
            slots::build_step(slots::Step::Unlocked(*groups.start()))?;
            let inner = self.inner.write();
            // An eviction may have taken a part again before the lock.
            let Some(missing) = inner.missing_for_index(label, property, groups.clone()) else {
                return Ok(inner);
            };
            left = inner.stored_bytes(missing);
        }
        Err(match self.memory_manager() {
            Some(manager) => manager.refusal(LimitBound::MemoryLimit, left).into(),
            None => grafeo_common::utils::error::Error::Internal(format!(
                "an index's parts left memory again after each of {READ_RELOADS} loads"
            )),
        })
    }

    /// Drops the index on node property `property` of label `label`. Returns `true` if it
    /// existed and was removed.
    pub fn drop_label_index(&self, label: &str, property: &str) -> bool {
        self.drop_index(Some(label), property)
    }

    /// Drops the index on `property` of `label` (`None`: of every label), built or declared;
    /// whether it was there. A build of it that another thread runs stops at its next row group.
    fn drop_index(&self, label: Option<&str>, property: &str) -> bool {
        let mut inner = self.inner.write();
        let held = inner.indexes.holds(label, property);
        inner
            .indexes
            .drop_slot(slots::Kind::Property, label, property);
        self.note_declared(&inner.indexes);
        let taken = inner.counting(Touched::none(), |inner| {
            inner.indexes.take_out(label, property)
        });
        inner.settle();
        drop(inner);
        drop(taken);
        held
    }
}

impl Inner {
    /// Enters the nodes with `label` (`None`: every node) of the node groups `groups` in the index
    /// on `property` of it in the maps, under every value any version of them has. What a write
    /// entered already stays as it is.
    fn fill_index(
        &self,
        label: Option<&str>,
        property: &str,
        groups: RangeInclusive<u64>,
    ) -> Result<(), Missing> {
        let Some(key) = self.keys.get_id(property) else {
            return Ok(());
        };
        let groups = self.nodes.range(groups);
        let enter = |index: &PropertyIndex,
                     number: u64,
                     group: &NodeGroup,
                     row: usize|
         -> Result<(), Missing> {
            let node = NodeId::new(number * ROWS_PER_GROUP + row as u64);
            for value in Self::every_value(group, row, key)? {
                index.insert(HashableValue::new(value), node);
            }
            Ok(())
        };
        let Some(label) = label else {
            let Some(index) = self.indexes.property.get(property) else {
                return Ok(());
            };
            for (&number, group) in groups {
                for (row, _) in group.versions()?.rows() {
                    enter(index, number, group, row)?;
                }
            }
            return Ok(());
        };
        let Some(entry) = self
            .indexes
            .on_label
            .get(property)
            .and_then(|on_label| on_label.iter().find(|entry| entry.label == label))
        else {
            return Ok(());
        };
        let Some(id) = self.id_of_label(entry) else {
            return Ok(());
        };
        for (&number, group) in groups {
            let newest = group.label(id)?;
            let chained = group.label_updates.rows();
            let rows = newest.iter().flat_map(|rows| rows.rows()).chain(
                chained.iter().flat_map(|rows| rows.rows()).filter(|row| {
                    !newest.is_some_and(|rows| rows.get(*row))
                        && self.had_label(group, *row, entry, |_| true)
                }),
            );
            for row in rows {
                enter(&entry.index, number, group, row)?;
            }
        }
        Ok(())
    }
}

impl RowGroupStore {
    /// The indexes on labels, as `(label, property)`, sorted.
    #[must_use]
    pub fn label_index_entries(&self) -> Vec<(String, String)> {
        let inner = self.inner.read();
        let declared = inner
            .indexes
            .declared()
            .filter_map(|(label, property)| Some((label?.to_string(), property.to_string())));
        let mut entries: Vec<(String, String)> = inner
            .indexes
            .on_label
            .iter()
            .flat_map(|(name, on_label)| {
                on_label
                    .iter()
                    .map(|entry| (entry.label.clone(), name.to_string()))
            })
            .chain(declared)
            .collect();
        entries.sort();
        // One being built is declared as well.
        entries.dedup();
        entries
    }

    /// Drops the index on a node property that covers every label. Returns `true` if the
    /// index existed and was removed.
    pub fn drop_property_index(&self, property: &str) -> bool {
        self.drop_index(None, property)
    }

    /// Returns `true` if the property has an index, on every label or on one.
    #[must_use]
    pub fn has_property_index(&self, property: &str) -> bool {
        let inner = self.inner.read();
        inner.indexes.property.contains_key(property)
            || inner.indexes.on_label.contains_key(property)
            || inner
                .indexes
                .declared()
                .any(|(_, declared)| declared.as_str() == property)
    }

    /// How many distinct values the index that serves `labels` on `property` holds: old and
    /// pending values count until undo or `collect` takes them out. While the index waits for its
    /// first use: what the file's last checkpoint counted, `None` when it counted none.
    #[must_use]
    pub fn indexed_distinct_values(&self, labels: &[&str], property: &str) -> Option<u64> {
        let inner = self.inner.read();
        if let Some(slot) = inner.indexes.declared_for(labels, property) {
            return slot.distinct;
        }
        let index = inner.indexes.serving(labels, property)?;
        u64::try_from(index.len()).ok()
    }

    /// Whether `label` has an index of its own on `property`.
    #[must_use]
    pub fn has_label_index(&self, label: &str, property: &str) -> bool {
        self.inner.read().indexes.holds(Some(label), property)
    }

    /// Whether a lookup of `property` whose results all have each of `labels` has an index to
    /// read, if only once its first use built it (see `GraphStore::index_serves`).
    #[must_use]
    pub fn index_serves(&self, labels: &[&str], property: &str) -> bool {
        let inner = self.inner.read();
        inner.indexes.holds(None, property)
            || labels
                .iter()
                .any(|label| inner.indexes.holds(Some(*label), property))
    }

    /// Returns the keys of the property indexes that cover every label.
    #[must_use]
    pub fn property_index_keys(&self) -> Vec<String> {
        let inner = self.inner.read();
        let declared = inner
            .indexes
            .declared()
            .filter(|(label, _)| label.is_none())
            .map(|(_, property)| property);
        let mut keys: Vec<String> = inner
            .indexes
            .property
            .keys()
            .chain(declared)
            .map(ToString::to_string)
            .collect();
        keys.sort();
        // One being built is declared as well.
        keys.dedup();
        keys
    }

    /// The entries of the index on `property` that may be equal to `key`
    /// under `=` (see
    /// [`GraphStore::find_nodes_maybe_equal`](crate::graph::traits::GraphStore::find_nodes_maybe_equal)),
    /// in any version: every node `=` finds equal at any view, and maybe
    /// others, for a filter to decide at its view. `None` when the property
    /// has no index, or one that waits for its first use, which this is not.
    /// What the index holds, for its tests and diagnostics; a reader looks up
    /// at its view.
    ///
    /// # Errors
    ///
    /// Fails when a part a candidate's row needs is on file.
    pub fn property_index_entries(
        &self,
        property: &str,
        key: &Value,
    ) -> grafeo_common::utils::error::Result<Option<Vec<NodeId>>> {
        self.read_with(|inner| inner.maybe_equal(property, key))
    }

    /// The nodes the index that serves a lookup of `property` among nodes
    /// with `label` holds for `key`, as it holds them (no row read again),
    /// sorted; `None` without one. For tests of what `collect` leaves in it.
    #[cfg(feature = "testing-residency")]
    #[must_use]
    pub fn label_index_holds(
        &self,
        label: &str,
        property: &str,
        key: &Value,
    ) -> Option<Vec<NodeId>> {
        let inner = self.inner.read();
        let index = inner.indexes.serving(&[label], property)?;
        let mut held: Vec<NodeId> = index.nodes_maybe_equal(key).into_iter().collect();
        held.sort_unstable();
        held.dedup();
        Some(held)
    }

    /// How many distinct values the index on `property` holds, `None`
    /// without one: old and pending values count until undo or `collect`
    /// takes them out.
    #[cfg(test)]
    pub(crate) fn property_index_len(&self, property: &str) -> Option<usize> {
        self.inner
            .read()
            .indexes
            .property
            .get(property)
            .map(PropertyIndex::len)
    }
}

#[cfg(test)]
mod tests;
