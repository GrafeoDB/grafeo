//! The row-group store's text indexes: a BM25 index per label and key that
//! holds the newest text of each node with the label, and the searches at a
//! view (see the parent module).

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use grafeo_common::types::{ArcStr, NodeId, PropertyKey, ReadView, Value};
use parking_lot::RwLock;

use super::super::residency::{Missing, ReadError};
use super::super::{Inner, ROWS_PER_GROUP, Read, RowGroupStore, Touched};
use super::key::{SearchKey, SearchKeyRef, search_key};
use super::slots::{Kind, Slot};
use super::{EVERY_GROUP, IndexSearch};
use crate::index::text::{InvertedIndex, TextIndexOptions};

/// About the heap bytes a text index takes per node it holds: its postings, its terms' share and
/// the document's length. What a build reserves before it reads the first row.
pub const TEXT_INDEX_BYTES_PER_NODE: usize = 256;

/// A text index of the store, with the label and key it indexes.
pub(super) struct TextEntry {
    label: ArcStr,
    property: PropertyKey,
    index: Arc<RwLock<InvertedIndex>>,
    /// The index's heap bytes as the store's writes last left them (see
    /// [`InvertedIndex::counted_bytes`]), read without its lock.
    counted: AtomicUsize,
    /// Whether it waits for its first use (`slots`): it is empty, and the
    /// writes leave it so. One being built takes them, and has its slot still.
    pub(super) waits: bool,
}

impl TextEntry {
    /// `index` on `label` and `property`, which the writes keep.
    fn new(label: &str, property: &str, index: Arc<RwLock<InvertedIndex>>) -> Self {
        let counted = index.read().counted_bytes();
        Self {
            label: ArcStr::from(label),
            property: PropertyKey::new(property),
            index,
            counted: AtomicUsize::new(counted),
            waits: false,
        }
    }

    /// The label and key it indexes.
    pub(super) fn on(&self) -> (&str, &str) {
        (self.label.as_str(), self.property.as_str())
    }

    /// Makes it wait for its first use again, empty. Returns the index it had.
    pub(super) fn reset(&mut self) -> Arc<RwLock<InvertedIndex>> {
        let empty = InvertedIndex::with_options(self.index.read().options().clone());
        self.counted = AtomicUsize::new(empty.counted_bytes());
        self.waits = true;
        std::mem::replace(&mut self.index, Arc::new(RwLock::new(empty)))
    }

    /// The index's heap bytes as the writes keep them: one load.
    pub(super) fn counted_bytes(&self) -> usize {
        self.counted.load(Ordering::Relaxed)
    }

    /// The index's heap bytes by a walk of its terms: the oracle.
    pub(super) fn walk_bytes(&self) -> usize {
        self.index.read().heap_memory_bytes()
    }

    /// Notes what `index`, this entry's under its write lock, holds now.
    fn note(&self, index: &InvertedIndex) {
        self.counted.store(index.counted_bytes(), Ordering::Relaxed);
    }

    /// Takes the nodes `ids`, which are in order, out in one walk. Without one
    /// to take it waits for no reader, such as a checkpoint that writes the
    /// index.
    fn remove_all(&self, ids: &[NodeId]) {
        let holds_any = || {
            let index = self.index.read();
            ids.iter().any(|id| index.contains(*id))
        };
        if ids.is_empty() || !holds_any() {
            return;
        }
        let mut index = self.index.write();
        if index.remove_all(ids) {
            self.note(&index);
        }
    }
}

/// Which documents a text search returns, best first.
#[derive(Debug, Clone, Copy)]
pub(in crate::graph::rowgroup) enum TextLimit {
    /// The best `k`.
    Top(usize),
    /// Every one scoring at least this.
    AtLeast(f64),
}

impl Inner {
    /// The text an index of `entry`'s label and key holds for node `raw`:
    /// the node's newest value of the key, when it is a string and the node
    /// has the label now.
    fn newest_text(&self, raw: u64, entry: &TextEntry) -> Result<Option<ArcStr>, Missing> {
        let Some((group, row)) = self.node(raw)? else {
            return Ok(None);
        };
        let Some(label) = self.label_id(&entry.label) else {
            return Ok(None);
        };
        if !group.label(label)?.is_some_and(|rows| rows.get(row)) {
            return Ok(None);
        }
        self.property_text(raw, entry)
    }

    /// The newest value of `entry`'s key of node `raw`, whatever its labels,
    /// when it is a string.
    fn property_text(&self, raw: u64, entry: &TextEntry) -> Result<Option<ArcStr>, Missing> {
        let Some((group, row)) = self.node(raw)? else {
            return Ok(None);
        };
        let Some(key) = self.keys.get_id(entry.property.as_str()) else {
            return Ok(None);
        };
        Ok(match group.columns.get(key, row)? {
            Some(Value::String(text)) => Some(text),
            _ => None,
        })
    }

    /// Whether the text index on `on` holds node `raw`, by its newest state.
    pub(super) fn takes_text(&self, raw: u64, on: SearchKeyRef<'_>) -> Result<bool, Missing> {
        let entry = self.indexes.text.get(&on);
        let text = entry.map(|on| self.newest_text(raw, on)).transpose()?;
        Ok((text.flatten().zip(entry)).is_some_and(|(text, on)| on.index.read().takes(&text)))
    }

    /// Brings `entry`'s index in line with node `raw`'s newest state: it
    /// holds the node's text, taken again when `value_changed` (from
    /// `replaced`, if from a value) or when it lacks it, or it does not hold
    /// the node.
    pub(super) fn sync_text_entry(
        &self,
        raw: u64,
        entry: &TextEntry,
        value_changed: bool,
        replaced: Option<&Value>,
    ) -> Result<(), Missing> {
        let id = NodeId::new(raw);
        let text = self.newest_text(raw, entry)?;
        // Writes of the store hold its lock: no one adds the node after this
        // test but the engine, which the change below undoes as the newest
        // state wants.
        let held = entry.index.read().contains(id);
        if !held && text.is_none() || held && text.is_some() && !value_changed {
            return Ok(());
        }
        // The text the index holds, by which it finds the document. A write
        // that replaced none can meet only what an earlier node of the id
        // left, whose text no one knows: the newest is as good as any.
        let old = match replaced {
            Some(Value::String(replaced)) => Some(replaced.clone()),
            _ if text.is_some() => text.clone(),
            _ => self.property_text(raw, entry)?,
        };
        let mut index = entry.index.write();
        let entered = index.replace(id, old.as_deref(), text.as_deref());
        debug_assert!(
            entered.is_ok() || !index.contains(id),
            "a document the index cannot count is not indexed"
        );
        entry.note(&index);
        Ok(())
    }

    /// Brings the text indexes the writes keep on key `key` (`None`: any) and
    /// of label `label` (`None`: any) in line with node `raw` (see
    /// [`sync_text_entry`](Self::sync_text_entry)).
    pub(in crate::graph::rowgroup) fn sync_text(
        &self,
        raw: u64,
        key: Option<&str>,
        label: Option<&str>,
        value_changed: bool,
        replaced: Option<&Value>,
    ) -> Result<(), Missing> {
        for entry in self.indexes.kept_text() {
            if key.is_some_and(|key| key != entry.property.as_str())
                || label.is_some_and(|label| label != entry.label.as_str())
            {
                continue;
            }
            self.sync_text_entry(raw, entry, value_changed, replaced)?;
        }
        Ok(())
    }

    /// Takes node `raw`, whose row is there still, out of every text index.
    pub(in crate::graph::rowgroup) fn unindex_text(&self, raw: u64) -> Result<(), Missing> {
        let id = NodeId::new(raw);
        for entry in self.indexes.kept_text() {
            let held = entry.index.read().contains(id);
            if held {
                let old = self.property_text(raw, entry)?;
                let mut index = entry.index.write();
                let _removed = index.replace(id, old.as_deref(), None);
                entry.note(&index);
            }
        }
        Ok(())
    }

    /// Takes the nodes `ids`, which are in order, out of every text index.
    pub(in crate::graph::rowgroup) fn unindex_texts(&self, ids: &[NodeId]) {
        for entry in self.indexes.kept_text() {
            entry.remove_all(ids);
        }
    }

    /// Brings a text index the store takes in line with the newest state of
    /// the nodes whose versions readers may tell apart: an index built from
    /// what a reader at the current epoch sees lacks what open transactions
    /// wrote and the nodes deleted since an older reader's epoch.
    fn reconcile_text(&self, entry: &TextEntry) -> Result<(), Missing> {
        let key = self.keys.get_id(entry.property.as_str());
        // The nodes with another text before: the index may hold any of them.
        let mut changed = Vec::new();
        // Only the listed row groups hold stamps or chains (`collect`).
        for (number, group) in self.listed_node_groups() {
            let base = number * ROWS_PER_GROUP;
            for row in Self::unsettled_rows(group, key)? {
                let raw = base + row as u64;
                if key.is_some_and(|key| group.columns.kept(key, row).next().is_some()) {
                    changed.push(NodeId::new(raw));
                } else {
                    self.sync_text_entry(raw, entry, false, None)?;
                }
            }
        }
        changed.sort_unstable();
        entry.remove_all(&changed);
        for id in changed {
            self.sync_text_entry(id.as_u64(), entry, false, None)?;
        }
        Ok(())
    }

    /// Node `raw`'s text of key `key` as `read` sees the node, when the
    /// node has label id `label` at the view.
    fn text_at(
        &self,
        raw: u64,
        label: u32,
        key: Option<u32>,
        read: Read,
    ) -> Result<Option<ArcStr>, Missing> {
        let Some((group, row)) = self.node(raw)? else {
            return Ok(None);
        };
        if !group.version(row)?.visible(read)
            || !group
                .has_label_at(row, label, read)
                .ok_or_else(|| group.label_missing(label))?
        {
            return Ok(None);
        }
        let Some(key) = key else {
            return Ok(None);
        };
        Ok(match group.columns.get_at(key, row, read)? {
            Some(Value::String(text)) => Some(text),
            _ => None,
        })
    }

    /// The documents of the text index on `label` and `property` that
    /// `read` sees holding a term of `query`, best first, among the nodes of
    /// `allowed` only when given: the index's scores for the nodes every
    /// reader sees alike, the text at the view scored with the index's
    /// statistics of now for the nodes whose value or labels a chain holds.
    /// Empty without the index.
    pub(in crate::graph::rowgroup) fn text_search_at(
        &self,
        label: &str,
        property: &str,
        query: &str,
        limit: TextLimit,
        allowed: Option<&HashSet<NodeId>>,
        read: Read,
    ) -> Result<Vec<(NodeId, f64)>, ReadError> {
        let Some(entry) = self.indexes.text.get(&search_key(label, property)) else {
            return Ok(Vec::new());
        };
        // The running query's deadline, a unit of work per posting and per changed row.
        let mut ticker = crate::execution::deadline::Ticker::new();
        let timeout = |_| {
            grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::timeout(),
            )
        };
        let key = self.keys.get_id(property);
        let changed = self.changed_rows(key);
        let index = entry.index.read();
        // The first part on file a visibility test met: the search's answer is then dropped.
        let met = std::cell::Cell::new(None);
        let mut scores = index
            .scores_until(
                query,
                |id| {
                    allowed.is_none_or(|allowed| allowed.contains(&id))
                        && !changed.contains(&id.as_u64())
                        && self
                            .node_visible(id.as_u64(), read)
                            .unwrap_or_else(|missing| {
                                met.set(Some(missing));
                                false
                            })
                },
                &mut ticker,
            )
            .map_err(timeout)?;
        if let Some(missing) = met.take() {
            return Err(missing.into());
        }
        if let Some(label) = self.label_id(label) {
            for raw in changed {
                ticker.tick().map_err(timeout)?;
                if allowed.is_some_and(|allowed| !allowed.contains(&NodeId::new(raw))) {
                    continue;
                }
                if let Some(text) = self.text_at(raw, label, key, read)?
                    && let Some(score) = index.score_text(&text, query)
                {
                    scores.insert(NodeId::new(raw), score);
                }
            }
        }
        Ok(match limit {
            TextLimit::Top(k) => InvertedIndex::top(scores, k),
            TextLimit::AtLeast(threshold) => {
                scores.retain(|_, score| *score >= threshold);
                let count = scores.len();
                InvertedIndex::top(scores, count)
            }
        })
    }

    /// The BM25 score of node `raw`'s text against `query` as `read` sees
    /// the node, through the text index on `label` and `property`: the
    /// index's score of its document where every reader sees the node
    /// alike, its text at the view scored with the statistics of now where
    /// a chain holds its value or labels, 0 for a node the view does not see
    /// with the label and a text. `None` without the index.
    pub(in crate::graph::rowgroup) fn score_text_at(
        &self,
        raw: u64,
        label: &str,
        property: &str,
        query: &str,
        read: Read,
    ) -> Result<Option<f64>, Missing> {
        let Some(entry) = self.indexes.text.get(&search_key(label, property)) else {
            return Ok(None);
        };
        let index = entry.index.read();
        let key = self.keys.get_id(property);
        let Some((group, row)) = self.node(raw)? else {
            return Ok(Some(0.0));
        };
        if !Self::changed(group, row, key) {
            let seen = group.version(row)?.visible(read);
            return Ok(Some(if seen {
                index.score_document(NodeId::new(raw), query)
            } else {
                0.0
            }));
        }
        let text = match self.label_id(label) {
            Some(label) => self.text_at(raw, label, key, read)?,
            None => None,
        };
        Ok(Some(
            text.and_then(|text| index.score_text(&text, query))
                .unwrap_or(0.0),
        ))
    }

    /// Whether the store has a text index on `label` and `property`, built or
    /// declared.
    pub(in crate::graph::rowgroup) fn has_text_index(&self, label: &str, property: &str) -> bool {
        self.indexes.text.contains_key(&search_key(label, property))
    }
}

impl RowGroupStore {
    /// Holds a text index for a label and a property by its definition, whose
    /// settings are `options`, without reading a row: its first use builds it
    /// (#713). One on the pair already, built or declared, is kept.
    pub fn declare_text_index(&self, label: &str, property: &str, options: TextIndexOptions) {
        let mut inner = self.inner.write();
        if inner.has_text_index(label, property) {
            return;
        }
        let index = Arc::new(RwLock::new(InvertedIndex::with_options(options)));
        let mut entry = TextEntry::new(label, property, index);
        entry.waits = true;
        inner.counting(Touched::none(), |inner| {
            let indexes = &mut inner.indexes;
            indexes.text.insert(SearchKey::new(label, property), entry);
            let slot = Slot::new(Kind::Text, Some(label), property);
            indexes.declared.push(slot);
        });
        inner.settle();
        self.note_declared(&inner.indexes);
    }

    /// Builds the text index on `label` and `property`, if it waits for its
    /// first use, for a search that is about to read it.
    ///
    /// # Errors
    ///
    /// As [`require_search`](Self::require_search).
    #[inline]
    pub(in crate::graph::rowgroup) fn require_text_index(
        &self,
        label: &str,
        property: &str,
    ) -> grafeo_common::utils::error::Result<()> {
        self.require_search(Kind::Text, label, property)
    }

    /// Stores a text index for a label and a property, in place of one on
    /// the same pair (see `LpgStore::add_text_index`). The store keeps it
    /// from then on: the writes give it each node's newest text. It first
    /// brings the index in line with the newest state of the nodes whose
    /// versions readers may tell apart (an index built from what a reader at
    /// the current epoch sees lacks open transactions' writes).
    ///
    /// # Errors
    ///
    /// As [`load_index_parts`](Self::load_index_parts): the store takes no index, and keeps
    /// one on the pair.
    pub fn add_text_index(
        &self,
        label: &str,
        property: &str,
        index: Arc<RwLock<InvertedIndex>>,
    ) -> grafeo_common::utils::error::Result<()> {
        // Outside the store's lock: what it reconciles below is a few rows.
        index.write().shrink_to_fit();
        self.with_index_parts(Some(label), property, EVERY_GROUP, |inner| {
            let entry = TextEntry::new(label, property, index);
            inner.reconcile_text(&entry)?;
            let indexes = &mut inner.indexes;
            indexes.text.insert(SearchKey::new(label, property), entry);
            indexes.drop_slot(Kind::Text, Some(label), property);
            self.note_declared(indexes);
            Ok(())
        })
    }

    /// The best `search.k` documents of the text index on `label` and
    /// `property` for `query` that `view` sees, best first (equal scores by
    /// ascending node id), among `search`'s allowed nodes only when given:
    /// the database's `text_search`. Scores use the index's statistics of
    /// now (decision Q5 A). `None` without the index. The first search after
    /// an open builds it (#713).
    ///
    /// The store's lock is held for the search, and the index's lock only
    /// inside it, in the order the writes take them.
    ///
    /// # Errors
    ///
    /// The timeout of a search past the running query's deadline, or the
    /// error of building the index.
    pub fn text_index_search_at(
        &self,
        label: &str,
        property: &str,
        query: &str,
        search: IndexSearch<'_>,
        view: ReadView,
    ) -> grafeo_common::utils::error::Result<Option<Vec<(NodeId, f64)>>> {
        self.require_text_index(label, property)?;
        self.read_or_fail(|inner| {
            if !inner.has_text_index(label, property) {
                return Ok(None);
            }
            inner
                .text_search_at(
                    label,
                    property,
                    query,
                    TextLimit::Top(search.k),
                    search.allowed,
                    Read::view(view),
                )
                .map(Some)
        })
    }

    /// Retrieves the text index for a label and a property, built now if it
    /// waits for its first use. `None` without the index, or when that build
    /// fails (a search gives the error).
    ///
    /// The handle is for reads (searches, lengths, statistics). Write through the store, which
    /// counts what the index holds: an insert or a removal made through the handle leaves the
    /// store's memory account stale.
    #[must_use]
    pub fn get_text_index(
        &self,
        label: &str,
        property: &str,
    ) -> Option<Arc<RwLock<InvertedIndex>>> {
        self.require_text_index(label, property).ok()?;
        self.inner
            .read()
            .indexes
            .text
            .get(&search_key(label, property))
            .map(|entry| Arc::clone(&entry.index))
    }

    /// The settings of the text index on `label` and `property`, built or
    /// declared.
    #[must_use]
    pub fn text_index_options(&self, label: &str, property: &str) -> Option<TextIndexOptions> {
        let inner = self.inner.read();
        let entry = inner.indexes.text.get(&search_key(label, property))?;
        let options = entry.index.read().options().clone();
        Some(options)
    }

    /// Removes the text index for a label and a property, built or declared.
    /// Returns `true` if the index existed and was removed.
    pub fn remove_text_index(&self, label: &str, property: &str) -> bool {
        let mut inner = self.inner.write();
        inner.indexes.drop_slot(Kind::Text, Some(label), property);
        self.note_declared(&inner.indexes);
        let removed = inner.counting(Touched::none(), |inner| {
            inner
                .indexes
                .text
                .remove(&search_key(label, property))
                .is_some()
        });
        inner.settle();
        removed
    }

    /// The text indexes of this store: label, property, heap bytes and
    /// documents. The bytes are as the account counts them (`counted`), without
    /// a walk, or by one.
    pub(in crate::graph::rowgroup) fn text_index_figures(
        &self,
        counted: bool,
    ) -> Vec<(String, String, usize, usize)> {
        let inner = self.inner.read();
        let indexes = &inner.indexes;
        let figures = indexes.text.iter().map(|(key, entry)| {
            let waiting = indexes.members_counted(Kind::Text, key);
            (
                key.label.clone(),
                key.property.clone(),
                if counted {
                    entry.counted_bytes()
                } else {
                    entry.walk_bytes()
                },
                waiting.unwrap_or_else(|| entry.index.read().len()),
            )
        });
        figures.collect()
    }

    /// Returns all text indexes as `(label, property, index)`: one that waits
    /// for its first use is empty.
    #[must_use]
    pub fn text_index_entries(&self) -> Vec<(String, String, Arc<RwLock<InvertedIndex>>)> {
        self.inner
            .read()
            .indexes
            .text
            .iter()
            .map(|(key, entry)| {
                (
                    key.label.clone(),
                    key.property.clone(),
                    Arc::clone(&entry.index),
                )
            })
            .collect()
    }
}
