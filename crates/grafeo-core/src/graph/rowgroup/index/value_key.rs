//! The key of a value in a property index.

use std::hash::{Hash, Hasher};

use grafeo_common::types::{HashableValue, TemporalComparison, Value};

/// A value as a property index files it: lists, maps, paths and vectors that `=` finds equal have
/// one key, a list of numbers that of its vector. Every other value has a key of its own, a number
/// too: `=` does not carry over from one number to the next (a float can equal an integer and a
/// decimal that differ), so a lookup asks for each form of a number instead.
///
/// The key holds a value as it was written; an entry of an index keeps the smallest one until no
/// node holds a value of that key. Lists whose numbers are the same in 32 bits share a key, as
/// they equal the same vector, so a lookup compares what it finds.
#[derive(Debug, Clone)]
pub(super) struct IndexKey(Value);

impl IndexKey {
    pub(super) fn new(value: Value) -> Self {
        grafeo_common::work::count(grafeo_common::work::Work::ValueHash, 1);
        Self(value)
    }

    pub(super) fn value(&self) -> &Value {
        &self.0
    }

    /// The heap bytes of the value it holds.
    pub(super) fn size(&self) -> usize {
        self.0.estimated_size_bytes()
    }

    /// Whether `value` has this key.
    pub(super) fn is_of(&self, value: &Value) -> bool {
        if has_items(&self.0) {
            same_item(&self.0, value)
        } else {
            HashableValue::same(&self.0, value)
        }
    }
}

impl PartialEq for IndexKey {
    fn eq(&self, other: &Self) -> bool {
        self.is_of(&other.0)
    }
}

impl Eq for IndexKey {}

impl Hash for IndexKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if has_items(&self.0) {
            hash_item(&self.0, state);
        } else {
            HashableValue::hash_of(&self.0, state);
        }
    }
}

fn has_items(value: &Value) -> bool {
    matches!(
        value,
        Value::List(_) | Value::Map(_) | Value::Path { .. } | Value::Vector(_)
    )
}

/// The number of items of a vector, or of a list that equals one: each item is a number.
fn vector_len(value: &Value) -> Option<usize> {
    match value {
        Value::Vector(items) => Some(items.len()),
        Value::List(items) => items
            .iter()
            .all(|item| number_bits(item).is_some())
            .then_some(items.len()),
        _ => None,
    }
}

/// The bits of item `at` of such a vector or list, both zeros alike.
fn vector_item(value: &Value, at: usize) -> Option<u32> {
    let item = match value {
        Value::Vector(items) => items[at],
        Value::List(items) => items[at].as_vector_component()?,
        _ => return None,
    };
    Some(if item == 0.0 { 0 } else { item.to_bits() })
}

/// The bits of the `f64` a number is, which equal numbers share, both zeros alike.
fn number_bits(value: &Value) -> Option<u64> {
    let number = match value {
        Value::Float64(float) => *float,
        #[allow(
            clippy::cast_precision_loss,
            reason = "integers that round to one float share a key, and the lookup compares them"
        )]
        Value::Int64(integer) => *integer as f64,
        Value::Decimal(decimal) => decimal.to_f64(),
        _ => return None,
    };
    Some(if number == 0.0 { 0 } else { number.to_bits() })
}

/// Whether two values in a list, a map or a path, or two of those themselves, have one key.
fn same_item(a: &Value, b: &Value) -> bool {
    let all = |a: &[Value], b: &[Value]| {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_item(a, b))
    };
    if let Some(len) = vector_len(a) {
        return vector_len(b) == Some(len)
            && (0..len).all(|at| vector_item(a, at) == vector_item(b, at));
    }
    match (a, b) {
        (Value::List(a), Value::List(b)) => all(a, b),
        (Value::Map(a), Value::Map(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|((name, a), (other, b))| name == other && same_item(a, b))
        }
        (Value::Path { nodes, edges }, Value::Path { nodes: n, edges: e }) => {
            all(nodes, n) && all(edges, e)
        }
        _ => match (number_bits(a), number_bits(b)) {
            (None, None) => {
                let zoned = TemporalComparison::default();
                HashableValue::same(&zoned.normalize(a), &zoned.normalize(b))
            }
            (a, b) => a == b,
        },
    }
}

/// Hashes what [`same_item`] compares.
fn hash_item<H: Hasher>(value: &Value, state: &mut H) {
    let mut all = |items: &[Value]| {
        items.len().hash(state);
        for item in items {
            hash_item(item, state);
        }
    };
    if let Some(len) = vector_len(value) {
        len.hash(state);
        for at in 0..len {
            if let Some(bits) = vector_item(value, at) {
                bits.hash(state);
            }
        }
        return;
    }
    match value {
        Value::List(items) => all(items),
        Value::Map(map) => {
            for (name, item) in map.iter() {
                name.hash(state);
                hash_item(item, state);
            }
        }
        Value::Path { nodes, edges } => {
            all(nodes);
            all(edges);
        }
        _ => match number_bits(value) {
            Some(bits) => bits.hash(state),
            None => HashableValue::hash_of(&TemporalComparison::default().normalize(value), state),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashSet};
    use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
    use std::sync::Arc;

    use grafeo_common::types::{Date, Decimal, Duration, Time, Timestamp, ZonedDatetime};

    use super::*;
    use crate::execution::operators::HashKey;
    use crate::execution::operators::value_utils::{equals, holds_nan, holds_null};
    use crate::graph::rowgroup::index::MaybeEqual;

    fn list(items: Vec<Value>) -> Value {
        Value::List(items.into())
    }

    fn vector(items: &[f32]) -> Value {
        Value::Vector(items.into())
    }

    fn map(name: &str, value: Value) -> Value {
        Value::Map(Arc::new(BTreeMap::from([(name.into(), value)])))
    }

    fn decimal(text: &str) -> Value {
        Value::Decimal(Decimal::parse(text).unwrap())
    }

    /// Values that are no list, map or path: numbers of every kind that meet in 64 bits or only in
    /// 32, texts that spell them, and datetimes and times of one instant at two offsets.
    fn single() -> Vec<Value> {
        let time = |text| Value::Time(Time::parse(text).unwrap());
        let zoned = |text| Value::ZonedDatetime(ZonedDatetime::parse(text).unwrap());
        let mut values: Vec<Value> = [0, 1, 1 << 24, (1 << 24) + 1, 1 << 53, (1 << 53) + 1]
            .into_iter()
            .chain([1 << 60, (1 << 60) + 1, 1_152_921_504_606_847_000, i64::MIN])
            .map(Value::Int64)
            .collect();
        values.extend(
            [
                0.0,
                -0.0,
                1.0,
                0.1,
                f64::from(0.1_f32),
                16_777_216.0,
                16_777_217.0,
                9_007_199_254_740_992.0,
                1_152_921_504_606_846_976.0,
                1e-300,
                1e300,
                f64::INFINITY,
                f64::NAN,
                -f64::NAN,
            ]
            .map(Value::Float64),
        );
        values.extend(["0", "0.10", "1.00", "16777217", "1152921504606847000"].map(decimal));
        values.extend(["", "1", "1.0", "NaN"].map(Value::from));
        values.extend([
            Value::Null,
            Value::Bool(false),
            Value::Bool(true),
            Value::Date(Date::parse("2026-10-07").unwrap()),
            Value::Timestamp(Timestamp::from_micros(1_000_000)),
            zoned("1970-01-01T00:00:01Z"),
            zoned("1970-01-01T01:00:01+01:00"),
            time("13:00:00"),
            time("13:00:00Z"),
            time("14:00:00+01:00"),
            Value::Duration(Duration::new(0, 1, 0)),
            Value::Bytes(vec![1_u8, 2].into()),
        ]);
        values
    }

    /// Lists, vectors, maps and paths, of each of [`single`] and of one another.
    fn holders() -> Vec<Value> {
        let mut values = vec![
            list(vec![]),
            vector(&[]),
            list(vec![list(vec![])]),
            list(vec![vector(&[])]),
            map("a", list(vec![])),
            map("a", vector(&[])),
        ];
        let of_one = [0.0, -0.0, 1.0, 0.1, 16_777_216.0, f32::INFINITY, f32::NAN];
        let of_one = of_one.iter().map(|&item| vector(&[item]));
        for value in single().into_iter().chain(of_one) {
            if matches!(value, Value::Vector(_)) {
                values.push(value.clone());
            }
            let inner = list(vec![value.clone()]);
            values.extend([
                inner.clone(),
                list(vec![value.clone(), Value::Int64(7)]),
                list(vec![value.clone(), Value::from("7")]),
                list(vec![inner.clone(), Value::from("7")]),
                map("a", value.clone()),
                map("b", inner.clone()),
                Value::Path {
                    nodes: vec![value, inner].into(),
                    edges: vec![Value::Int64(7)].into(),
                },
            ]);
        }
        values
    }

    fn hash(key: &IndexKey) -> u64 {
        BuildHasherDefault::<DefaultHasher>::default().hash_one(key)
    }

    /// The law of the key, over every pair of a wide pool: the same value gives one key, one key
    /// gives one hash, values in a list, a map or a path that `=` finds equal give one key, and
    /// the keys part the values as the key of a join beside vectors does.
    #[test]
    fn values_that_compare_equal_share_a_key_and_its_hash() {
        let values: Vec<Value> = holders().into_iter().chain(single()).collect();
        let held = holders().len();
        let joined = |value: &Value| {
            HashKey::for_equality_beside_vectors_in(value, TemporalComparison::default())
        };
        let keys: Vec<IndexKey> = values.iter().cloned().map(IndexKey::new).collect();
        let first_of = |key: &IndexKey| keys.iter().position(|other| other == key);
        let firsts: Vec<_> = keys.iter().map(first_of).collect();
        let mut met = 0;
        for (i, a) in values.iter().enumerate() {
            for (j, b) in values.iter().enumerate() {
                let one = keys[i] == keys[j];
                assert_eq!(one, firsts[i] == firsts[j], "one class: {a:?}, {b:?}");
                assert_eq!(one, keys[i].is_of(b), "{a:?}, {b:?}");
                if one {
                    assert_eq!(hash(&keys[i]), hash(&keys[j]), "{a:?}, {b:?}");
                } else {
                    assert!(!HashableValue::same(a, b), "{a:?} is {b:?}");
                }
                let equal = equals(a, b, TemporalComparison::default()) == Some(true);
                if i < held && j < held {
                    assert!(one || !equal, "{a:?} = {b:?}");
                    met += usize::from(equal && !HashableValue::same(a, b));
                    let known = |value| !holds_null(value) && !holds_nan(value);
                    if known(a) && known(b) {
                        assert_eq!(one, joined(a) == joined(b), "a join of {a:?}, {b:?}");
                    }
                } else if i >= held && j >= held && equal {
                    // By itself a number is found by its forms, and a query asks for each form of
                    // a datetime and none of a time.
                    let mixed = TemporalComparison::is_mixed_pair(a, b);
                    let found = MaybeEqual::new(a).is_some_and(|key| key.finds(b));
                    assert!(found || mixed, "{a:?} = {b:?}");
                }
            }
        }
        assert!(met > 200, "pairs equal in two forms: {met}");
    }

    /// Only a list of numbers alone is read in 32 bits: beside a text, large numbers keep a key and
    /// a hash of their own each.
    #[test]
    fn large_numbers_beside_a_text_have_keys_of_their_own() {
        let at = |n: i64| Value::Int64(1_766_500_000_000 + n);
        let numbers: HashSet<_> = (0..1_000)
            .map(|n| IndexKey::new(list(vec![at(n)])))
            .collect();
        assert_eq!(numbers.len(), 1);
        let texts = |n| IndexKey::new(list(vec![Value::from("Amsterdam"), at(n)]));
        assert_eq!((0..1_000).map(texts).collect::<HashSet<_>>().len(), 1_000);
        let hashes: HashSet<u64> = (0..1_000).map(|n| hash(&texts(n))).collect();
        assert_eq!(hashes.len(), 1_000);
    }
}
