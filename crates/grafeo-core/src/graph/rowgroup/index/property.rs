//! The index on one node property: the nodes that hold each value, by the
//! value's [`IndexKey`].
//!
//! `=` reads numbers by value: an integer, a float and a decimal of the same
//! value are equal, a list equals the vector of its numbers, and lists and maps
//! compare element by element. Two values of different kinds are never equal:
//! a string is not the number it spells. Numbers compare exactly (IEEE for
//! floats: `-0.0 = 0.0`, NaN equals nothing). A lookup by `=` probes the forms
//! a key names (the key, and for a number its integer, its float and its
//! decimal); a list, a map or a vector has one key with every value equal to it.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use dashmap::DashMap;
use dashmap::mapref::entry::Entry;
use grafeo_common::types::{Decimal, NodeId, Value};
use grafeo_common::utils::hash::FxHashSet;

use super::value_key::IndexKey;
use crate::execution::operators::value_utils::{ValueKinds, holds_null};

/// The index of one node property.
#[derive(Debug, Default)]
pub(crate) struct PropertyIndex {
    /// The nodes that hold each value.
    values: DashMap<IndexKey, FxHashSet<NodeId>>,
    /// The kinds of every value it has held (see [`ValueKinds`]): one `OR` per insert, never
    /// cleared, so it errs toward a read of the values themselves after a delete. Built again with
    /// the index when a database opens, as the index is.
    kinds: AtomicU32,
    /// The heap bytes the index holds by [`entry_bytes`], kept as its entries change (see
    /// [`counted_bytes`](Self::counted_bytes)).
    counted: AtomicUsize,
}

/// The bytes an entry takes besides its value's payload and its set of ids: its value and set,
/// and a word of the map's own.
const ENTRY_BYTES: usize = std::mem::size_of::<IndexKey>()
    + std::mem::size_of::<FxHashSet<NodeId>>()
    + std::mem::size_of::<usize>();

/// The heap bytes of the entry of a value of `size` bytes with the ids `nodes`: the one formula of
/// the index's size, which its walk and its count both read. A set is measured by its table's
/// allocation, not its capacity: an erase that leaves a tombstone lowers the capacity and a later
/// insert into it raises it again, while the allocation stays. `DashMap::capacity` is not read: it
/// locks every shard.
fn entry_bytes(size: usize, nodes: &FxHashSet<NodeId>) -> usize {
    ENTRY_BYTES + size + nodes.allocation_size()
}

impl PropertyIndex {
    /// The heap bytes the index holds, as its entries' changes left them: one load.
    pub(crate) fn counted_bytes(&self) -> usize {
        self.counted.load(Ordering::Relaxed)
    }

    /// The heap bytes the index holds, by a walk of every entry: the oracle of
    /// [`counted_bytes`](Self::counted_bytes).
    pub(crate) fn walk_bytes(&self) -> usize {
        self.values
            .iter()
            .map(|entry| entry_bytes(entry.key().size(), entry.value()))
            .sum()
    }

    /// Adds `bytes` to the count, takes `freed` off.
    fn count(&self, bytes: usize, freed: usize) {
        if bytes == freed {
            return;
        }
        // A count never below its parts: saturating, so a drift cannot wrap into a huge figure.
        let _ = self
            .counted
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |counted| {
                debug_assert!(counted + bytes >= freed, "a property index count drifted");
                Some((counted + bytes).saturating_sub(freed))
            });
    }

    /// Adds `node` under `key`. The entry keeps the smallest value written under it: a list of
    /// numbers takes ten times the room of the vector it equals.
    pub(super) fn insert(&self, key: IndexKey, node: NodeId) {
        self.kinds
            .fetch_or(ValueKinds::of(key.value()).bits(), Ordering::Relaxed);
        let size = key.size();
        let (bytes, freed) = match self.values.entry(key) {
            Entry::Occupied(mut entry) => {
                let held = entry.key().size();
                let nodes = entry.get_mut();
                let before = entry_bytes(held, nodes);
                nodes.insert(node);
                let after = entry_bytes(held.min(size), nodes);
                if size < held {
                    let nodes = std::mem::take(nodes);
                    entry.replace_entry(nodes);
                }
                (after, before)
            }
            Entry::Vacant(entry) => {
                let mut nodes = FxHashSet::default();
                nodes.insert(node);
                let bytes = entry_bytes(size, &nodes);
                entry.insert(nodes);
                (bytes, 0)
            }
        };
        self.count(bytes, freed);
    }

    /// Removes `node` from `key`, dropping the key when no node holds a value of it.
    pub(super) fn remove(&self, key: &IndexKey, node: NodeId) {
        // An erase keeps the set's table: nothing to count until the entry goes.
        if let Some(mut nodes) = self.values.get_mut(key) {
            nodes.remove(&node);
        }
        // Checked again under the shard lock: between releasing the bucket and
        // removing it, another writer may have added a node to it.
        if let Some((key, nodes)) = self.values.remove_if(key, |_, nodes| nodes.is_empty()) {
            self.count(0, entry_bytes(key.size(), &nodes));
        }
    }

    /// The kinds of every value it has held, deleted ones too.
    pub(crate) fn kinds(&self) -> ValueKinds {
        ValueKinds::from_bits(self.kinds.load(Ordering::Relaxed))
    }

    /// The nodes that hold a value of `key`.
    pub(super) fn nodes(&self, key: &IndexKey) -> Vec<NodeId> {
        self.values
            .get(key)
            .map_or_default(|nodes| nodes.iter().copied().collect())
    }

    /// The nodes whose value `=` may find equal to `key`: every one it finds
    /// equal, and maybe others, for a filter to decide.
    pub(crate) fn nodes_maybe_equal(&self, key: &Value) -> Vec<NodeId> {
        if holds_null(key) {
            return Vec::new(); // `=` finds nothing equal to a null
        }
        let mut found = FxHashSet::default();
        for probe in probes(key) {
            if let Some(nodes) = self.values.get(&probe) {
                found.extend(nodes.iter().copied());
            }
        }
        let mut found: Vec<NodeId> = found.into_iter().collect();
        found.sort_unstable();
        found
    }

    /// Whether [`nodes_maybe_equal`](Self::nodes_maybe_equal) finds at most
    /// `limit` nodes for `key`, stopping once it is sure: a node under two
    /// values counts twice, so it may answer no for a key just within the limit.
    pub(crate) fn candidates_within(&self, key: &Value, limit: usize) -> bool {
        if holds_null(key) {
            return true; // `=` finds nothing equal to a null
        }
        let probes = probes(key);
        let mut count = 0;
        probes.iter().enumerate().all(|(index, probe)| {
            if !probes[..index].contains(probe) {
                count += self.values.get(probe).map_or(0, |nodes| nodes.len());
            }
            count <= limit
        })
    }

    /// How many distinct values the index holds; lists that share a key count as one.
    pub(crate) fn len(&self) -> usize {
        self.values.len()
    }

    /// The nodes of every key.
    #[cfg(test)]
    pub(super) fn entries(&self) -> std::collections::HashMap<IndexKey, FxHashSet<NodeId>> {
        self.values
            .iter()
            .map(|entry| (entry.key().clone(), entry.value().clone()))
            .collect()
    }
}

/// Which values a lookup of one key by `=` finds through an index: a node
/// [`PropertyIndex::nodes_maybe_equal`] returns for the key holds one of
/// them. A lookup that reads a candidate's value again (at a reader's view)
/// keeps the candidate when this finds the value, so it keeps what the index
/// would find for the value the reader sees.
#[derive(Debug)]
pub(crate) struct MaybeEqual {
    probes: Vec<IndexKey>,
}

impl MaybeEqual {
    /// The values found for `key`; `None` for a key `=` finds nothing equal
    /// to (it is or holds a null).
    pub(crate) fn new(key: &Value) -> Option<Self> {
        (!holds_null(key)).then(|| Self {
            probes: probes(key),
        })
    }

    /// Adds the integers and the bits of the floats a lookup of `key`, an
    /// integer or a float, finds: what [`integers`](Self::integers) and
    /// [`floats`](Self::floats) of its own lookup list, without the decimals
    /// a lookup of a column of other values needs. A long `IN` over a column
    /// of numbers builds none of those.
    pub(crate) fn number_forms(key: &Value, integers: &mut Vec<i64>, floats: &mut Vec<u64>) {
        let float_forms = |float: f64, integers: &mut Vec<i64>, floats: &mut Vec<u64>| {
            if float.is_nan() {
                return;
            }
            if float == 0.0 {
                floats.push(0.0_f64.to_bits());
                floats.push((-0.0_f64).to_bits());
            } else {
                floats.push(float.to_bits());
            }
            integers.extend(whole_integer(float));
        };
        match key {
            Value::Int64(integer) => {
                integers.push(*integer);
                if let Some(float) = exact_float(*integer) {
                    float_forms(float, integers, floats);
                }
            }
            Value::Float64(float) => {
                floats.push(float.to_bits());
                float_forms(*float, integers, floats);
            }
            _ => {}
        }
    }

    /// The integers it finds: an integer is found if and only if it is one of
    /// these.
    pub(crate) fn integers(&self) -> impl Iterator<Item = i64> + '_ {
        self.probes
            .iter()
            .filter_map(|probe| probe.value().as_int64())
    }

    /// The floats it finds: a float of the same bits as one of these, and no
    /// other.
    pub(crate) fn floats(&self) -> impl Iterator<Item = f64> + '_ {
        self.probes
            .iter()
            .filter_map(|probe| probe.value().as_float64())
    }

    /// Whether the lookup finds `value`: it has the key of a probe.
    pub(crate) fn finds(&self, value: &Value) -> bool {
        self.probes.iter().any(|probe| probe.is_of(value))
    }
}

/// The values a key is looked up as: the key itself; for an integer, its
/// decimal and, when a float has exactly its value, that float's forms; for a
/// float, its decimal and its forms (see [`push_float_forms`]); for a decimal,
/// its float's forms and, when whole, its integer. A string is looked up as
/// itself: it equals no number.
fn probes(key: &Value) -> Vec<IndexKey> {
    let mut probes = vec![IndexKey::new(key.clone())];
    // A decimal equals an integer of its value and a float whose shortest
    // text is its value (see `Value::compare_decimal`); a decimal probe
    // finds a stored decimal at any scale.
    match key {
        Value::Int64(i) => push_integer_forms(&mut probes, *i),
        Value::Float64(f) => {
            if let Ok(d) = Decimal::from_f64(*f) {
                probes.push(IndexKey::new(Value::Decimal(d)));
            }
            push_float_forms(&mut probes, *f);
        }
        Value::Decimal(d) => {
            push_float_forms(&mut probes, d.to_f64());
            if d.floor() == *d
                && let Some(integer) = d.trunc_to_i64()
            {
                push_integer_forms(&mut probes, integer);
            }
        }
        _ => {}
    }
    probes
}

/// The forms of an integer: itself and its decimal, and the forms of the
/// float of exactly its value, if there is one.
fn push_integer_forms(probes: &mut Vec<IndexKey>, integer: i64) {
    probes.push(IndexKey::new(Value::Int64(integer)));
    probes.push(IndexKey::new(Value::Decimal(Decimal::from_i64(integer))));
    if let Some(float) = exact_float(integer) {
        push_float_forms(probes, float);
    }
}

/// The float of exactly the value of `integer`, if there is one.
fn exact_float(integer: i64) -> Option<f64> {
    #[allow(
        clippy::cast_precision_loss,
        reason = "the float is kept only when it is exactly the integer"
    )]
    let float = integer as f64;
    crate::execution::operators::value_utils::int_equals_float(integer, float).then_some(float)
}

/// The integer of a whole float in the `i64` range.
fn whole_integer(float: f64) -> Option<i64> {
    // 2^63 as f64 is exact; every integral float in [-2^63, 2^63) fits i64.
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    if float.fract() == 0.0 && (-LIMIT..LIMIT).contains(&float) {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "float is integral and within [-2^63, 2^63), checked above, so the cast is exact"
        )]
        let integer = float as i64;
        return Some(integer);
    }
    None
}

/// The forms of a float `=` may find equal: the float (both zeros for a
/// zero), and for a whole float in the `i64` range its integer. NaN equals
/// nothing, so it has no forms.
fn push_float_forms(probes: &mut Vec<IndexKey>, float: f64) {
    if float.is_nan() {
        return;
    }
    if float == 0.0 {
        probes.push(IndexKey::new(Value::Float64(0.0)));
        probes.push(IndexKey::new(Value::Float64(-0.0)));
    } else {
        probes.push(IndexKey::new(Value::Float64(float)));
    }
    if let Some(integer) = whole_integer(float) {
        probes.push(IndexKey::new(Value::Int64(integer)));
    }
}

impl Clone for PropertyIndex {
    fn clone(&self) -> Self {
        Self {
            values: self.values.clone(),
            kinds: AtomicU32::new(self.kinds.load(Ordering::Relaxed)),
            // A clone of a set keeps its capacity: the same bytes.
            counted: AtomicUsize::new(self.counted_bytes()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(values: &[Value]) -> PropertyIndex {
        let index = PropertyIndex::default();
        for (n, value) in values.iter().enumerate() {
            index.insert(IndexKey::new(value.clone()), NodeId::new(n as u64));
        }
        index
    }

    /// Ids taken out of a set and put back, and values that come and go, leave the index's count
    /// equal to its walk after every step: a set's erase leaves a tombstone, which lowers its
    /// capacity but not its table.
    #[test]
    fn the_count_follows_ids_that_come_and_go() {
        let index = PropertyIndex::default();
        let counted = |index: &PropertyIndex, what: &str| {
            assert_eq!(index.counted_bytes(), index.walk_bytes(), "{what}");
        };
        let shared = IndexKey::new(Value::from("Amsterdam"));
        for id in 0..40 {
            index.insert(shared.clone(), NodeId::new(id));
        }
        counted(&index, "forty ids under one value");
        for round in 0..5_u64 {
            for id in (0..40).filter(|id| id % 3 == round % 3) {
                index.remove(&shared, NodeId::new(id));
            }
            counted(&index, &format!("round {round}: removed"));
            for id in (0..40).filter(|id| id % 3 == round % 3) {
                index.insert(shared.clone(), NodeId::new(id + 100 * round));
            }
            counted(&index, &format!("round {round}: put back"));
        }
        let list = |n: u64| {
            IndexKey::new(Value::List(
                vec![Value::Int64(i64::try_from(n).unwrap())].into(),
            ))
        };
        for n in 0..20 {
            index.insert(list(n), NodeId::new(1_000 + n));
        }
        counted(&index, "lists");
        for n in (0..20).step_by(2) {
            index.remove(&list(n), NodeId::new(1_000 + n));
        }
        counted(&index, "half the lists gone");
        for n in 0..20 {
            index.remove(&list(n), NodeId::new(1_000 + n));
        }
        counted(&index, "every list gone");
        let numbers = Value::List(vec![Value::Float64(0.5); 40].into());
        let vector = numbers.list_as_vector().unwrap();
        index.insert(IndexKey::new(numbers.clone()), NodeId::new(0));
        index.insert(IndexKey::new(vector.clone()), NodeId::new(1));
        counted(&index, "a list and the vector it equals, one entry");
        assert_eq!(index.len(), 2, "with Amsterdam");
        index.remove(&IndexKey::new(vector), NodeId::new(0));
        counted(&index, "the list's node gone by the vector's key");
        index.remove(&IndexKey::new(numbers), NodeId::new(1));
        counted(&index, "and the vector's by the list's");
        assert_eq!(index.len(), 1);
    }

    /// Lists that a new vector index turns into vectors leave the index with their numbers: a list
    /// takes ten times the room of its vector.
    #[test]
    fn an_entry_keeps_the_smallest_value_written_under_it() {
        let numbers = Value::List(vec![Value::Float64(0.5); 768].into());
        let vector = numbers.list_as_vector().unwrap();
        for (small, large) in [
            (vector.clone(), numbers.clone()),
            (in_a_map(vector), in_a_map(numbers)),
        ] {
            let alone = index(std::slice::from_ref(&small)).walk_bytes();
            for values in [
                vec![small.clone(), large.clone()],
                vec![large.clone(), small.clone()],
                vec![large.clone(), small.clone(), large.clone()],
            ] {
                let index = PropertyIndex::default();
                for value in &values {
                    index.insert(IndexKey::new(value.clone()), NodeId::new(0));
                }
                assert_eq!(index.walk_bytes(), alone, "{} values", values.len());
                assert_eq!(index.counted_bytes(), alone, "{} values", values.len());
                index.insert(IndexKey::new(small.clone()), NodeId::new(1));
                let held = index.walk_bytes();
                for form in [&large, &small] {
                    let mut nodes = index.nodes(&IndexKey::new(form.clone()));
                    nodes.sort_unstable();
                    assert_eq!(nodes, [NodeId::new(0), NodeId::new(1)], "{form:?}");
                    assert_eq!(found(&index, form.clone()), [0, 1], "{form:?}");
                }
                // A lookup and a removal by the larger form leave the smaller one in place.
                index.remove(&IndexKey::new(large.clone()), NodeId::new(1));
                assert_eq!(found(&index, small.clone()), [0]);
                assert_eq!((index.walk_bytes(), index.counted_bytes()), (held, held));
                index.remove(&IndexKey::new(large.clone()), NodeId::new(0));
                assert_eq!((index.len(), index.counted_bytes()), (0, 0));
            }
        }
    }

    fn found(index: &PropertyIndex, key: Value) -> Vec<u64> {
        index
            .nodes_maybe_equal(&key)
            .into_iter()
            .map(|id| id.as_u64())
            .collect()
    }

    /// A number finds the numbers of its value, a string its own text: no string equals a number,
    /// whatever it spells.
    #[test]
    fn a_number_finds_numbers_and_a_string_its_text() {
        let index = index(&[
            Value::Int64(42),
            Value::Float64(42.0),
            Value::from("42"),
            Value::from("042"),
            Value::from("+42"),
            Value::from("42.0"),
            Value::from("abc"),
            Value::Int64(19),
        ]);
        assert_eq!(found(&index, Value::Int64(42)), vec![0, 1]);
        assert_eq!(found(&index, Value::Float64(42.0)), vec![0, 1]);
        assert_eq!(found(&index, Value::from("042")), vec![3]);
        assert_eq!(found(&index, Value::from("42")), vec![2]);
        assert_eq!(found(&index, Value::from("42.0")), vec![5]);
        assert_eq!(found(&index, Value::from("abc")), vec![6]);
        assert_eq!(found(&index, Value::Null), Vec::<u64>::new());
    }

    #[test]
    fn a_decimal_is_found_by_numbers_not_by_text() {
        let decimal = |text: &str| Value::Decimal(Decimal::parse(text).unwrap());
        let index = index(&[decimal("42.0"), decimal("0.3"), Value::from("abc")]);
        for key in ["42", "042", "+42", "42.00", "4.2e1", "0.30"] {
            assert_eq!(found(&index, Value::from(key)), Vec::<u64>::new(), "{key}");
        }
        assert_eq!(found(&index, Value::Int64(42)), vec![0]);
        assert_eq!(found(&index, Value::Float64(42.0)), vec![0]);
        assert_eq!(found(&index, decimal("0.30")), vec![1]);
        assert_eq!(found(&index, Value::from("abc")), vec![2]);
    }

    #[test]
    fn close_numbers_do_not_meet() {
        let index = index(&[
            Value::Float64(0.1 + 0.2),
            Value::Float64(0.3),
            Value::Int64(1),
            Value::Float64(0.999_999_999_999_999_9),
            Value::Int64(88),
        ]);
        // 0.1 + 0.2 is 0.30000000000000004, not 0.3.
        assert_eq!(found(&index, Value::Float64(0.3)), vec![1]);
        assert_eq!(found(&index, Value::Float64(0.1 + 0.2)), vec![0]);
        assert_eq!(found(&index, Value::Int64(1)), vec![2]);
        assert_eq!(found(&index, Value::Float64(1.0)), vec![2]);
    }

    #[test]
    fn zero_meets_negative_zero_and_nan_meets_nothing() {
        let index = index(&[
            Value::Float64(0.0),
            Value::Float64(-0.0),
            Value::Int64(0),
            Value::Float64(f64::NAN),
            Value::Float64(1e-300),
        ]);
        assert_eq!(found(&index, Value::Float64(0.0)), vec![0, 1, 2]);
        assert_eq!(found(&index, Value::Float64(-0.0)), vec![0, 1, 2]);
        assert_eq!(found(&index, Value::Int64(0)), vec![0, 1, 2]);
        assert_eq!(found(&index, Value::Float64(1e-300)), vec![4]);
        // The key itself is a probe, so the stored NaN is a candidate the
        // filter then refuses; no other number finds it.
        assert!(!found(&index, Value::Int64(0)).contains(&3));
    }

    #[test]
    fn large_integers_meet_only_a_float_of_exactly_their_value() {
        let above = (1_i64 << 53) + 1;
        let index = index(&[
            Value::Int64(above),
            Value::Float64(9_007_199_254_740_992.0),
            Value::Int64(1 << 53),
            Value::from(above.to_string()),
        ]);
        // 2^53 + 1 has no float of its value, and its text is no number.
        assert_eq!(found(&index, Value::Int64(above)), vec![0]);
        assert_eq!(found(&index, Value::from(above.to_string())), vec![3]);
        assert_eq!(
            found(&index, Value::Float64(9_007_199_254_740_992.0)),
            vec![1, 2]
        );
        assert_eq!(found(&index, Value::Int64(1 << 53)), vec![1, 2]);
    }

    #[test]
    fn small_integers_are_found_by_every_key_equal_to_them() {
        // A key finds only its own flag.
        let index = index(&[Value::Int64(0), Value::Int64(1), Value::Int64(1)]);
        assert_eq!(found(&index, Value::Int64(1)), vec![1, 2]);
        assert_eq!(found(&index, Value::Int64(0)), vec![0]);
        assert_eq!(found(&index, Value::Float64(1.0)), vec![1, 2]);
        assert_eq!(found(&index, Value::from("1")), Vec::<u64>::new());
        assert_eq!(
            found(&index, Value::Float64(0.999_999_999_999_999_9)),
            Vec::<u64>::new()
        );
        assert_eq!(found(&index, Value::Float64(1e-300)), Vec::<u64>::new());
    }

    #[test]
    fn a_removed_value_is_not_found() {
        let index = index(&[Value::from("042"), Value::from("42")]);
        assert_eq!(found(&index, Value::Int64(42)), Vec::<u64>::new());
        assert_eq!(found(&index, Value::from("042")), vec![0]);
        index.remove(&IndexKey::new(Value::from("042")), NodeId::new(0));
        assert_eq!(found(&index, Value::from("042")), Vec::<u64>::new());
        assert_eq!(found(&index, Value::from("42")), vec![1]);
    }

    fn numbers(items: &[f64]) -> Value {
        Value::List(items.iter().copied().map(Value::Float64).collect())
    }

    fn vector(items: &[f32]) -> Value {
        Value::Vector(items.into())
    }

    fn in_a_map(value: Value) -> Value {
        let entries = std::collections::BTreeMap::from([("a".into(), value)]);
        Value::Map(std::sync::Arc::new(entries))
    }

    /// Every value `=` finds equal to a key is found, a list for a vector and the other way round,
    /// at any depth: with the vector inserted before the lists, and after them.
    #[test]
    fn a_lookup_finds_every_value_equality_does() {
        use grafeo_common::types::TemporalComparison;

        use crate::execution::operators::value_utils::equals;
        let near = f64::from(0.1_f32);
        let mut values = vec![
            vector(&[0.1, 2.0]),
            numbers(&[0.1, 2.0]),
            numbers(&[near, 2.0]),
            Value::List(vec![Value::Float64(0.1), Value::Int64(2)].into()),
            numbers(&[0.1]),
            in_a_map(vector(&[0.1])),
            in_a_map(numbers(&[0.1])),
            in_a_map(numbers(&[near])),
            Value::List(vec![vector(&[0.1]), numbers(&[0.5])].into()),
            Value::List(vec![numbers(&[near]), vector(&[0.5])].into()),
            Value::List(vec![numbers(&[near]), numbers(&[0.5])].into()),
            Value::List(vec![Value::Null, vector(&[0.1])].into()),
        ];
        for _ in 0..2 {
            let index = index(&values);
            for key in &values {
                let found = found(&index, key.clone());
                for (n, value) in values.iter().enumerate() {
                    if equals(value, key, TemporalComparison::default()) == Some(true) {
                        assert!(found.contains(&(n as u64)), "{key:?} finds {value:?}");
                    }
                }
                assert!(index.candidates_within(key, found.len()), "{key:?}");
            }
            values.reverse();
        }
    }

    /// Lists whose numbers are the same in 32 bits, as timestamps in milliseconds close together
    /// are, share the key of the vector they equal: a lookup of one finds each, for a filter to
    /// decide, and a node taken out of one leaves the others.
    #[test]
    fn lists_of_large_numbers_share_the_key_of_their_vector() {
        let at =
            |n: i64| Value::List(vec![Value::Int64(1_766_500_000_000 + n), Value::Int64(7)].into());
        let index = index(&[at(0), at(1), at(2), at(10_000_000)]);
        assert_eq!(found(&index, at(1)), vec![0, 1, 2]);
        assert_eq!(found(&index, at(10_000_000)), vec![3]);
        assert_eq!(
            found(&index, vector(&[1_766_499_942_400.0, 7.0])),
            vec![0, 1, 2]
        );
        assert!(index.candidates_within(&at(0), 3));
        assert!(!index.candidates_within(&at(0), 2));
        index.remove(&IndexKey::new(at(1)), NodeId::new(1));
        assert_eq!(found(&index, at(1)), vec![0, 2]);
        assert_eq!(index.len(), 2);
    }

    /// `MaybeEqual` finds a value exactly when the index's lookup of the key
    /// returns a node holding it.
    #[test]
    fn maybe_equal_finds_what_the_lookup_returns() {
        let values = [
            Value::Int64(42),
            Value::Float64(42.0),
            Value::from("42"),
            Value::from("042"),
            Value::from("42.0"),
            Value::Decimal(Decimal::parse("42.00").unwrap()),
            Value::Float64(0.1 + 0.2),
            Value::Float64(0.3),
            Value::Int64(1),
            Value::from("abc"),
            Value::List(vec![Value::Int64(42)].into()),
            Value::Bool(true),
            numbers(&[0.1, 2.0]),
            numbers(&[f64::from(0.1_f32), 2.0]),
            vector(&[0.1, 2.0]),
            vector(&[42.0]),
            numbers(&[0.0]),
            vector(&[-0.0]),
            in_a_map(numbers(&[0.1, 2.0])),
            in_a_map(vector(&[0.1, 2.0])),
            Value::List(vec![vector(&[0.1]), numbers(&[0.5])].into()),
            Value::List(vec![numbers(&[0.1]), vector(&[0.5])].into()),
            Value::List(vec![Value::Null, vector(&[0.1])].into()),
        ];
        let index = index(&values);
        for key in values.iter().chain(&[Value::Null, Value::from("4.2e1")]) {
            let found = found(&index, key.clone());
            for (n, value) in values.iter().enumerate() {
                let finds = MaybeEqual::new(key).is_some_and(|test| test.finds(value));
                assert_eq!(finds, found.contains(&(n as u64)), "{key:?} and {value:?}");
            }
        }
    }

    /// A value two probes of a key reach counts once, or a key within the cap loses its seek and
    /// every edge is listed.
    #[test]
    fn a_value_counts_once_however_it_is_reached() {
        let values: Vec<Value> = std::iter::repeat_n(Value::Int64(42), 600).collect();
        let index = index(&values);
        assert_eq!(found(&index, Value::Int64(42)).len(), 600);
        assert!(index.candidates_within(&Value::Int64(42), 600), "the int");
        assert!(
            index.candidates_within(&Value::Float64(42.0), 600),
            "a float of it"
        );
        let strings: Vec<Value> = std::iter::repeat_n(Value::from("42"), 600).collect();
        let index = self::tests::index(&strings);
        assert_eq!(found(&index, Value::from("42")).len(), 600);
        // A number finds no string, whatever it spells (GA04).
        assert_eq!(found(&index, Value::Int64(42)), Vec::<u64>::new());
        assert!(
            index.candidates_within(&Value::Int64(42), 600),
            "a number, which finds none"
        );
        assert!(
            index.candidates_within(&Value::from("42"), 600),
            "the string"
        );
    }
}
