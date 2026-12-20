//! Hash partitioning for spillable aggregation.
//!
//! This module implements hash partitioning that allows aggregate state
//! to be partitioned and spilled to disk when memory pressure is high.
//!
//! # Design
//!
//! - Groups are assigned to partitions based on their key's hash
//! - In-memory partitions can be spilled to disk under memory pressure
//! - Cold (least recently accessed) partitions are spilled first
//! - When iterating results, spilled partitions are reloaded
//! - Each group keeps the position at which it was first inserted, also on
//!   disk, and draining gives the groups in that order: a `GROUP BY` without
//!   `ORDER BY` gives its groups in the order of their first rows, whether a
//!   partition stayed in memory or not

use super::file::SpillFile;
use super::manager::SpillManager;
use super::serializer::{deserialize_row, read_claimed_bytes, read_length, serialize_row};
use grafeo_common::types::Value;
use grafeo_common::utils::hash::FxHashMap;
use std::io::{Read, Write};
use std::sync::Arc;

/// Default number of partitions for hash partitioning.
pub const DEFAULT_NUM_PARTITIONS: usize = 256;

/// A serialized key for use as a HashMap key.
/// We serialize Value vectors to bytes since Value doesn't implement Hash/Eq.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SerializedKey(Vec<u8>);

impl SerializedKey {
    fn to_values(&self, num_columns: usize) -> std::io::Result<Vec<Value>> {
        deserialize_row(&mut self.0.as_slice(), num_columns)
    }
}

/// A partition is looked up by the key's bytes alone (see
/// [`PartitionedState::key_buffer`]): the derived `Hash` and `Eq` are those
/// of the bytes, as `Borrow` requires.
impl std::borrow::Borrow<[u8]> for SerializedKey {
    fn borrow(&self) -> &[u8] {
        &self.0
    }
}

/// Entry in a partition: the original key columns count, the position at
/// which the key was first inserted (across all partitions) and the value.
struct PartitionEntry<V> {
    num_key_columns: usize,
    first_seen: u64,
    value: V,
}

/// The groups of one partition.
type Partition<V> = FxHashMap<SerializedKey, PartitionEntry<V>>;

/// Partitioned accumulator state for spillable aggregation.
///
/// Manages aggregate state across multiple partitions, with the ability
/// to spill cold partitions to disk under memory pressure.
pub struct PartitionedState<V> {
    /// Spill manager for file creation.
    manager: Arc<SpillManager>,
    /// Number of partitions.
    num_partitions: usize,
    /// In-memory partitions (None = spilled to disk).
    partitions: Vec<Option<Partition<V>>>,
    /// Spill files for spilled partitions.
    spill_files: Vec<Option<SpillFile>>,
    /// Number of groups per partition (for spilled partitions too).
    partition_sizes: Vec<usize>,
    /// Access timestamps for LRU eviction.
    access_times: Vec<u64>,
    /// Global timestamp counter.
    timestamp: u64,
    /// The position the next new key gets (see [`PartitionEntry::first_seen`]).
    next_first_seen: u64,
    /// The bytes of the key being looked up: each call clears it, then writes
    /// its key into it (see [`serialize_key`](Self::serialize_key)), so a
    /// lookup allocates nothing once it has room for the longest key. A new
    /// group stores a copy of its exact size.
    key_buffer: Vec<u8>,
    /// Serializer for V values.
    value_serializer: Box<dyn Fn(&V, &mut dyn Write) -> std::io::Result<()> + Send + Sync>,
    /// Deserializer for V values.
    value_deserializer: Box<dyn Fn(&mut dyn Read) -> std::io::Result<V> + Send + Sync>,
}

impl<V: Clone + Send + Sync + 'static> PartitionedState<V> {
    /// Creates a new partitioned state with custom serialization.
    pub fn new<S, D>(
        manager: Arc<SpillManager>,
        num_partitions: usize,
        value_serializer: S,
        value_deserializer: D,
    ) -> Self
    where
        S: Fn(&V, &mut dyn Write) -> std::io::Result<()> + Send + Sync + 'static,
        D: Fn(&mut dyn Read) -> std::io::Result<V> + Send + Sync + 'static,
    {
        let mut partitions = Vec::with_capacity(num_partitions);
        let mut spill_files = Vec::with_capacity(num_partitions);
        for _ in 0..num_partitions {
            partitions.push(Some(Partition::default()));
            spill_files.push(None);
        }

        let partition_sizes = vec![0; num_partitions];
        let access_times = vec![0; num_partitions];

        Self {
            manager,
            num_partitions,
            partitions,
            spill_files,
            partition_sizes,
            access_times,
            timestamp: 0,
            next_first_seen: 0,
            key_buffer: Vec::new(),
            value_serializer: Box::new(value_serializer),
            value_deserializer: Box::new(value_deserializer),
        }
    }

    /// Returns the partition index for a key.
    #[must_use]
    pub fn partition_for(&self, key: &[Value]) -> usize {
        let hash = hash_key(key);
        // reason: on 64-bit targets u64 == usize; on 32-bit the modulo handles overflow
        #[allow(clippy::cast_possible_truncation)]
        {
            hash as usize % self.num_partitions
        }
    }

    /// Writes `key`'s bytes into the key buffer, in place of the last key's;
    /// fails for a value the spill format refuses (nested deeper than it
    /// writes, see [`serialize_row`]).
    fn serialize_key(&mut self, key: &[Value]) -> std::io::Result<()> {
        self.key_buffer.clear();
        serialize_row(key, &mut self.key_buffer).map(drop)
    }

    /// Updates access time for a partition.
    fn touch(&mut self, partition_idx: usize) {
        self.timestamp += 1;
        self.access_times[partition_idx] = self.timestamp;
    }

    /// Gets the in-memory partition, loading from disk if spilled.
    ///
    /// # Errors
    ///
    /// Returns an error if reading from disk fails. The partition stays
    /// spilled then, its file kept: a later access fails again instead of
    /// finding its groups gone.
    fn get_partition_mut(&mut self, partition_idx: usize) -> std::io::Result<&mut Partition<V>> {
        self.touch(partition_idx);

        // If partition is in memory, return it
        if self.partitions[partition_idx].is_some() {
            // Invariant: just checked is_some() above
            return Ok(self.partitions[partition_idx]
                .as_mut()
                .expect("partition is Some: checked on previous line"));
        }

        // Load from disk
        if let Some(spill_file) = self.spill_files[partition_idx].take() {
            let loaded = match self.load_partition(&spill_file, self.partition_sizes[partition_idx])
            {
                Ok(loaded) => loaded,
                Err(error) => {
                    self.spill_files[partition_idx] = Some(spill_file);
                    return Err(error);
                }
            };
            // Delete the spill file after loading
            let bytes = spill_file.bytes_written();
            let _ = spill_file.delete();
            self.manager.unregister_spilled_bytes(bytes);
            self.partitions[partition_idx] = Some(loaded);
        } else {
            // Neither in memory nor on disk - create empty partition
            self.partitions[partition_idx] = Some(Partition::default());
        }

        // Invariant: partition was either loaded from disk or created empty above
        Ok(self.partitions[partition_idx]
            .as_mut()
            .expect("partition is Some: set to Some in if/else branches above"))
    }

    /// Loads a partition of `groups` groups from a spill file. A file that
    /// holds another number of groups, or ends inside one, fails the load.
    fn load_partition(
        &self,
        spill_file: &SpillFile,
        groups: usize,
    ) -> std::io::Result<Partition<V>> {
        let mut reader = spill_file.reader()?;
        let mut adapter = SpillReaderAdapter(&mut reader);

        let num_entries = read_length(&mut adapter)?;
        if num_entries != groups as u64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("a spill file claims {num_entries} groups, its partition held {groups}"),
            ));
        }
        let mut partition = Partition::with_capacity_and_hasher(groups, Default::default());

        for _ in 0..groups {
            let key_len = read_length(&mut adapter)?;
            let serialized_key = SerializedKey(read_claimed_bytes(&mut adapter, key_len)?);

            let num_key_columns = usize::try_from(read_length(&mut adapter)?).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "a spill file's key column count exceeds usize",
                )
            })?;
            let first_seen = read_length(&mut adapter)?;

            // Read value
            let value = (self.value_deserializer)(&mut adapter)?;

            partition.insert(
                serialized_key,
                PartitionEntry {
                    num_key_columns,
                    first_seen,
                    value,
                },
            );
        }

        Ok(partition)
    }

    /// Returns whether a partition is in memory.
    #[must_use]
    pub fn is_in_memory(&self, partition_idx: usize) -> bool {
        self.partitions[partition_idx].is_some()
    }

    /// Returns the number of groups in a partition.
    #[must_use]
    pub fn partition_size(&self, partition_idx: usize) -> usize {
        self.partition_sizes[partition_idx]
    }

    /// Returns the total number of groups across all partitions.
    #[must_use]
    pub fn total_size(&self) -> usize {
        self.partition_sizes.iter().sum()
    }

    /// Returns the number of in-memory partitions.
    #[must_use]
    pub fn in_memory_count(&self) -> usize {
        self.partitions.iter().filter(|p| p.is_some()).count()
    }

    /// The values of the in-memory partitions.
    pub fn in_memory_values(&self) -> impl Iterator<Item = &V> {
        self.partitions
            .iter()
            .flatten()
            .flat_map(|partition| partition.values().map(|entry| &entry.value))
    }

    /// Returns the number of spilled partitions.
    #[must_use]
    pub fn spilled_count(&self) -> usize {
        self.spill_files.iter().filter(|f| f.is_some()).count()
    }

    /// Spills a specific partition to disk.
    ///
    /// # Errors
    ///
    /// Returns an error if writing to disk fails.
    pub fn spill_partition(&mut self, partition_idx: usize) -> std::io::Result<usize> {
        // Get partition data
        let Some(partition) = self.partitions[partition_idx].take() else {
            return Ok(0); // Already spilled
        };

        if partition.is_empty() {
            return Ok(0);
        }

        // Create spill file
        let mut spill_file = self
            .manager
            .create_file(super::SpillOwner::Aggregate, "partition")?;

        // Write partition data
        let mut buf = Vec::new();
        write_u64(&mut buf, partition.len() as u64)?;

        for (key, entry) in &partition {
            // Write key bytes
            write_u64(&mut buf, key.0.len() as u64)?;
            buf.extend_from_slice(&key.0);

            // Write number of key columns
            write_u64(&mut buf, entry.num_key_columns as u64)?;
            write_u64(&mut buf, entry.first_seen)?;

            // Write value
            (self.value_serializer)(&entry.value, &mut buf)?;
        }

        spill_file.write_all(&buf)?;
        spill_file.finish_write()?;

        let bytes_written = spill_file.bytes_written();
        self.manager.register_spilled_bytes(bytes_written);
        self.partition_sizes[partition_idx] = partition.len();
        self.spill_files[partition_idx] = Some(spill_file);

        // reason: bytes written is bounded by available disk space, fits usize
        #[allow(clippy::cast_possible_truncation)]
        Ok(bytes_written as usize)
    }

    /// Spills the largest in-memory partition.
    ///
    /// Returns the number of bytes spilled, or 0 if no partition to spill.
    ///
    /// # Errors
    ///
    /// Returns an error if writing to disk fails.
    pub fn spill_largest(&mut self) -> std::io::Result<usize> {
        // Find largest in-memory partition
        let largest_idx = self
            .partitions
            .iter()
            .enumerate()
            .filter_map(|(idx, p)| p.as_ref().map(|m| (idx, m.len())))
            .max_by_key(|(_, size)| *size)
            .map(|(idx, _)| idx);

        match largest_idx {
            Some(idx) => self.spill_partition(idx),
            None => Ok(0),
        }
    }

    /// Spills the least recently used in-memory partition.
    ///
    /// Returns the number of bytes spilled, or 0 if no partition to spill.
    ///
    /// # Errors
    ///
    /// Returns an error if writing to disk fails.
    pub fn spill_lru(&mut self) -> std::io::Result<usize> {
        // Find LRU in-memory partition
        let lru_idx = self
            .partitions
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_some())
            .min_by_key(|(idx, _)| self.access_times[*idx])
            .map(|(idx, _)| idx);

        match lru_idx {
            Some(idx) => self.spill_partition(idx),
            None => Ok(0),
        }
    }

    /// Inserts or updates a value for a key. An updated key keeps its
    /// first-seen position.
    ///
    /// # Errors
    ///
    /// Returns an error if loading from disk fails.
    ///
    /// # Panics
    ///
    /// Panics if the partition just loaded is not in memory (invariant violation).
    pub fn insert(&mut self, key: Vec<Value>, value: V) -> std::io::Result<Option<V>> {
        let partition_idx = self.partition_for(&key);
        let num_key_columns = key.len();
        self.serialize_key(&key)?;
        let first_seen = self.next_first_seen;
        self.get_partition_mut(partition_idx)?;
        let partition = self.partitions[partition_idx]
            .as_mut()
            .expect("partition is Some: loaded on the line above");

        if let Some(entry) = partition.get_mut(self.key_buffer.as_slice()) {
            return Ok(Some(std::mem::replace(&mut entry.value, value)));
        }
        partition.insert(
            SerializedKey(self.key_buffer.clone()),
            PartitionEntry {
                num_key_columns,
                first_seen,
                value,
            },
        );
        self.next_first_seen += 1;
        self.partition_sizes[partition_idx] += 1;
        Ok(None)
    }

    /// Gets a value for a key.
    ///
    /// # Errors
    ///
    /// Returns an error if loading from disk fails.
    ///
    /// # Panics
    ///
    /// Panics if the partition just loaded is not in memory (invariant violation).
    pub fn get(&mut self, key: &[Value]) -> std::io::Result<Option<&V>> {
        let partition_idx = self.partition_for(key);
        self.serialize_key(key)?;
        self.get_partition_mut(partition_idx)?;
        let partition = self.partitions[partition_idx]
            .as_ref()
            .expect("partition is Some: loaded on the line above");
        Ok(partition
            .get(self.key_buffer.as_slice())
            .map(|entry| &entry.value))
    }

    /// Gets a mutable value for a key, or inserts a default.
    ///
    /// # Errors
    ///
    /// Returns an error if loading from disk fails.
    ///
    /// # Panics
    ///
    /// Panics if the partition just loaded is not in memory, or the key just
    /// inserted cannot be found (invariant violation).
    pub fn get_or_insert_with<F>(&mut self, key: Vec<Value>, default: F) -> std::io::Result<&mut V>
    where
        F: FnOnce() -> V,
    {
        let partition_idx = self.partition_for(&key);
        let num_key_columns = key.len();
        self.serialize_key(&key)?;
        let first_seen = self.next_first_seen;
        self.get_partition_mut(partition_idx)?;
        let partition = self.partitions[partition_idx]
            .as_mut()
            .expect("partition is Some: loaded on the line above");

        if !partition.contains_key(self.key_buffer.as_slice()) {
            partition.insert(
                SerializedKey(self.key_buffer.clone()),
                PartitionEntry {
                    num_key_columns,
                    first_seen,
                    value: default(),
                },
            );
            self.next_first_seen += 1;
            self.partition_sizes[partition_idx] += 1;
        }

        // Invariant: key was either already present or inserted in the block above
        Ok(&mut partition
            .get_mut(self.key_buffer.as_slice())
            .expect("key exists: just inserted or already present in partition")
            .value)
    }

    /// Drains all entries from all partitions, in the order their keys were
    /// first inserted.
    ///
    /// Loads spilled partitions as needed.
    ///
    /// # Errors
    ///
    /// Returns an error if loading from disk fails.
    pub fn drain_all(&mut self) -> std::io::Result<Vec<(Vec<Value>, V)>> {
        let mut entries = Vec::with_capacity(self.total_size());

        for partition_idx in 0..self.num_partitions {
            let partition = self.get_partition_mut(partition_idx)?;
            for (serialized_key, entry) in partition.drain() {
                let key = serialized_key.to_values(entry.num_key_columns)?;
                entries.push((entry.first_seen, key, entry.value));
            }
            self.partition_sizes[partition_idx] = 0;
        }
        let result = in_first_seen_order(entries);

        // Clean up any remaining spill files
        for spill_file in &mut self.spill_files {
            if let Some(file) = spill_file.take() {
                let bytes = file.bytes_written();
                let _ = file.delete();
                self.manager.unregister_spilled_bytes(bytes);
            }
        }

        Ok(result)
    }

    /// Iterates over all entries without draining, in the order their keys
    /// were first inserted.
    ///
    /// Loads spilled partitions as needed.
    ///
    /// # Errors
    ///
    /// Returns an error if loading from disk fails.
    pub fn iter_all(&mut self) -> std::io::Result<Vec<(Vec<Value>, V)>> {
        let mut entries = Vec::with_capacity(self.total_size());

        for partition_idx in 0..self.num_partitions {
            let partition = self.get_partition_mut(partition_idx)?;
            for (serialized_key, entry) in partition.iter() {
                let key = serialized_key.to_values(entry.num_key_columns)?;
                entries.push((entry.first_seen, key, entry.value.clone()));
            }
        }

        Ok(in_first_seen_order(entries))
    }

    /// Cleans up all spill files.
    pub fn cleanup(&mut self) {
        for file in self.spill_files.iter_mut().flatten() {
            let bytes = file.bytes_written();
            self.manager.unregister_spilled_bytes(bytes);
        }

        self.spill_files.clear();
        self.partitions.clear();
        for _ in 0..self.num_partitions {
            self.spill_files.push(None);
            self.partitions.push(Some(Partition::default()));
        }
        self.partition_sizes = vec![0; self.num_partitions];
    }
}

impl<V> Drop for PartitionedState<V> {
    fn drop(&mut self) {
        // Unregister spilled bytes
        for file in self.spill_files.iter().flatten() {
            let bytes = file.bytes_written();
            self.manager.unregister_spilled_bytes(bytes);
        }
    }
}

/// The keys and values of `entries`, by their first-seen positions (which
/// are distinct).
fn in_first_seen_order<V>(mut entries: Vec<(u64, Vec<Value>, V)>) -> Vec<(Vec<Value>, V)> {
    entries.sort_unstable_by_key(|(first_seen, _, _)| *first_seen);
    entries
        .into_iter()
        .map(|(_, key, value)| (key, value))
        .collect()
}

/// Hashes a key (vector of values) to a u64.
fn hash_key(key: &[Value]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();

    for value in key {
        match value {
            Value::Null => 0u8.hash(&mut hasher),
            Value::Bool(b) => {
                1u8.hash(&mut hasher);
                b.hash(&mut hasher);
            }
            Value::Int64(n) => {
                2u8.hash(&mut hasher);
                n.hash(&mut hasher);
            }
            Value::Float64(f) => {
                3u8.hash(&mut hasher);
                f.to_bits().hash(&mut hasher);
            }
            Value::String(s) => {
                4u8.hash(&mut hasher);
                s.hash(&mut hasher);
            }
            Value::Bytes(b) => {
                5u8.hash(&mut hasher);
                b.hash(&mut hasher);
            }
            Value::Timestamp(t) => {
                6u8.hash(&mut hasher);
                t.hash(&mut hasher);
            }
            Value::Date(d) => {
                10u8.hash(&mut hasher);
                d.hash(&mut hasher);
            }
            Value::Time(t) => {
                11u8.hash(&mut hasher);
                t.hash(&mut hasher);
            }
            Value::Duration(d) => {
                12u8.hash(&mut hasher);
                d.hash(&mut hasher);
            }
            Value::ZonedDatetime(zdt) => {
                14u8.hash(&mut hasher);
                zdt.hash(&mut hasher);
            }
            Value::List(l) => {
                7u8.hash(&mut hasher);
                l.len().hash(&mut hasher);
            }
            Value::Map(m) => {
                8u8.hash(&mut hasher);
                m.len().hash(&mut hasher);
            }
            Value::Vector(v) => {
                9u8.hash(&mut hasher);
                v.len().hash(&mut hasher);
                // Hash first few elements for distribution
                for &f in v.iter().take(4) {
                    f.to_bits().hash(&mut hasher);
                }
            }
            Value::Path { nodes, edges } => {
                13u8.hash(&mut hasher);
                nodes.len().hash(&mut hasher);
                edges.len().hash(&mut hasher);
            }
            Value::GCounter(counts) => {
                15u8.hash(&mut hasher);
                counts.len().hash(&mut hasher);
            }
            Value::OnCounter { pos, neg } => {
                16u8.hash(&mut hasher);
                pos.len().hash(&mut hasher);
                neg.len().hash(&mut hasher);
            }
            Value::Decimal(decimal) => {
                17u8.hash(&mut hasher);
                decimal.hash(&mut hasher);
            }
            Value::RdfTerm(term) => {
                18u8.hash(&mut hasher);
                term.hash(&mut hasher);
            }
            Value::NodeRef(id) => {
                19u8.hash(&mut hasher);
                id.hash(&mut hasher);
            }
            Value::EdgeRef(id) => {
                20u8.hash(&mut hasher);
                id.hash(&mut hasher);
            }
            Value::Point(point) => {
                21u8.hash(&mut hasher);
                point.hash(&mut hasher);
            }
            _ => {
                255u8.hash(&mut hasher);
            }
        }
    }

    hasher.finish()
}

/// Helper to write u64 in little endian.
fn write_u64<W: Write>(writer: &mut W, value: u64) -> std::io::Result<()> {
    writer.write_all(&value.to_le_bytes())
}

/// Adapter to read from SpillFileReader through std::io::Read.
struct SpillReaderAdapter<'a>(&'a mut super::file::SpillFileReader);

impl Read for SpillReaderAdapter<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.0.read_exact(buf)?;
        Ok(buf.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    /// Creates a test manager. Returns (TempDir, manager). TempDir must be kept alive.
    fn create_manager() -> (TempDir, Arc<SpillManager>) {
        let temp_dir = TempDir::new().unwrap();
        let manager = Arc::new(SpillManager::new(temp_dir.path()).unwrap());
        (temp_dir, manager)
    }

    /// Simple i64 serializer for tests.
    #[allow(clippy::trivially_copy_pass_by_ref)] // Required by PartitionedState::new signature
    fn serialize_i64(value: &i64, w: &mut dyn Write) -> std::io::Result<()> {
        w.write_all(&value.to_le_bytes())
    }

    /// Simple i64 deserializer for tests.
    fn deserialize_i64(r: &mut dyn Read) -> std::io::Result<i64> {
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)?;
        Ok(i64::from_le_bytes(buf))
    }

    fn key(values: &[i64]) -> Vec<Value> {
        values.iter().map(|&v| Value::Int64(v)).collect()
    }

    #[test]
    fn test_partition_for() {
        let (_temp_dir, manager) = create_manager();
        let state: PartitionedState<i64> =
            PartitionedState::new(manager, 16, serialize_i64, deserialize_i64);

        // Same key should always go to same partition
        let k1 = key(&[1, 2, 3]);
        let p1 = state.partition_for(&k1);
        let p2 = state.partition_for(&k1);
        assert_eq!(p1, p2);

        // Partition should be in range
        assert!(p1 < 16);
    }

    #[test]
    fn test_insert_and_get() {
        let (_temp_dir, manager) = create_manager();
        let mut state: PartitionedState<i64> =
            PartitionedState::new(manager, 16, serialize_i64, deserialize_i64);

        // Insert some values
        state.insert(key(&[1]), 100).unwrap();
        state.insert(key(&[2]), 200).unwrap();
        state.insert(key(&[3]), 300).unwrap();

        assert_eq!(state.total_size(), 3);

        // Get values
        assert_eq!(state.get(&key(&[1])).unwrap(), Some(&100));
        assert_eq!(state.get(&key(&[2])).unwrap(), Some(&200));
        assert_eq!(state.get(&key(&[3])).unwrap(), Some(&300));
        assert_eq!(state.get(&key(&[4])).unwrap(), None);
    }

    #[test]
    fn test_get_or_insert_with() {
        let (_temp_dir, manager) = create_manager();
        let mut state: PartitionedState<i64> =
            PartitionedState::new(manager, 16, serialize_i64, deserialize_i64);

        // First access creates the entry
        let v1 = state.get_or_insert_with(key(&[1]), || 42).unwrap();
        assert_eq!(*v1, 42);

        // Second access returns existing value
        let v2 = state.get_or_insert_with(key(&[1]), || 100).unwrap();
        assert_eq!(*v2, 42);

        // Mutate via returned reference
        *state.get_or_insert_with(key(&[1]), || 0).unwrap() = 999;
        assert_eq!(state.get(&key(&[1])).unwrap(), Some(&999));
    }

    #[test]
    fn test_spill_and_reload() {
        let (_temp_dir, manager) = create_manager();
        let mut state: PartitionedState<i64> =
            PartitionedState::new(manager, 4, serialize_i64, deserialize_i64);

        // Insert values that go to different partitions
        for i in 0..20 {
            state.insert(key(&[i]), i * 10).unwrap();
        }

        let initial_total = state.total_size();
        assert!(initial_total > 0);

        // Spill the largest partition
        let bytes_spilled = state.spill_largest().unwrap();
        assert!(bytes_spilled > 0);
        assert!(state.spilled_count() > 0);

        // Values should still be accessible (reloads from disk)
        for i in 0..20 {
            let expected = i * 10;
            assert_eq!(state.get(&key(&[i])).unwrap(), Some(&expected));
        }
    }

    #[test]
    fn test_spill_lru() {
        let (_temp_dir, manager) = create_manager();
        let mut state: PartitionedState<i64> =
            PartitionedState::new(manager, 4, serialize_i64, deserialize_i64);

        // Insert values
        state.insert(key(&[1]), 10).unwrap();
        state.insert(key(&[2]), 20).unwrap();
        state.insert(key(&[3]), 30).unwrap();

        // Access key 3 to make it recently used
        state.get(&key(&[3])).unwrap();

        // Spill LRU - should not spill partition containing key 3
        state.spill_lru().unwrap();

        // Key 3 should still be in memory
        let partition_idx = state.partition_for(&key(&[3]));
        assert!(state.is_in_memory(partition_idx));
    }

    #[test]
    fn test_drain_all() {
        let (_temp_dir, manager) = create_manager();
        let mut state: PartitionedState<i64> =
            PartitionedState::new(manager, 4, serialize_i64, deserialize_i64);

        // Insert values
        for i in 0..10 {
            state.insert(key(&[i]), i * 10).unwrap();
        }

        // Spill some partitions
        state.spill_largest().unwrap();
        state.spill_largest().unwrap();

        // Drain all
        let entries = state.drain_all().unwrap();
        assert_eq!(entries.len(), 10);

        // Verify all entries are present
        let mut values: Vec<i64> = entries.iter().map(|(_, v)| *v).collect();
        values.sort_unstable();
        assert_eq!(values, vec![0, 10, 20, 30, 40, 50, 60, 70, 80, 90]);

        // State should be empty
        assert_eq!(state.total_size(), 0);
    }

    /// Draining and iterating give the keys in the order they were first
    /// inserted, across partitions, for a partition that went to disk and
    /// came back, one still on disk, and a key whose value was replaced.
    #[test]
    fn drain_and_iter_give_first_insertion_order() {
        let (_temp_dir, manager) = create_manager();
        let mut state: PartitionedState<i64> =
            PartitionedState::new(manager, 8, serialize_i64, deserialize_i64);
        let order: Vec<i64> = (0..200).map(|i| (i * 67) % 200).collect();
        for (round, &k) in order.iter().enumerate() {
            state.insert(key(&[k]), k).unwrap();
            if round % 25 == 0 {
                state.spill_largest().unwrap();
            }
        }
        // A replaced value keeps its key's place; a reloaded partition
        // keeps the places of its keys.
        state.insert(key(&[order[0]]), -1).unwrap();
        *state
            .get_or_insert_with(key(&[order[1]]), || unreachable!())
            .unwrap() = -2;
        state.spill_largest().unwrap();
        assert!(state.spilled_count() > 0);

        let mut want: Vec<i64> = order.clone();
        want[0] = -1;
        want[1] = -2;
        let values = |entries: Vec<(Vec<Value>, i64)>| -> Vec<i64> {
            entries.into_iter().map(|(_, value)| value).collect()
        };
        assert_eq!(values(state.iter_all().unwrap()), want);
        state.spill_largest().unwrap();
        assert_eq!(state.spilled_count(), 1);
        let drained = state.drain_all().unwrap();
        let keys: Vec<Vec<Value>> = drained.iter().map(|(k, _)| k.clone()).collect();
        assert_eq!(keys, order.iter().map(|&k| key(&[k])).collect::<Vec<_>>());
        assert_eq!(values(drained), want);
    }

    #[test]
    fn test_iter_all() {
        let (_temp_dir, manager) = create_manager();
        let mut state: PartitionedState<i64> =
            PartitionedState::new(manager, 4, serialize_i64, deserialize_i64);

        // Insert values
        for i in 0..5 {
            state.insert(key(&[i]), i * 10).unwrap();
        }

        // Iterate without draining
        let entries = state.iter_all().unwrap();
        assert_eq!(entries.len(), 5);

        // State should still have values
        assert_eq!(state.total_size(), 5);

        // Should be able to iterate again
        let entries2 = state.iter_all().unwrap();
        assert_eq!(entries2.len(), 5);
    }

    #[test]
    fn test_many_groups() {
        let (_temp_dir, manager) = create_manager();
        let mut state: PartitionedState<i64> =
            PartitionedState::new(manager, 16, serialize_i64, deserialize_i64);

        // Insert many groups
        for i in 0..1000 {
            state.insert(key(&[i]), i).unwrap();
        }

        assert_eq!(state.total_size(), 1000);

        // Spill multiple partitions
        for _ in 0..8 {
            state.spill_largest().unwrap();
        }

        assert!(state.spilled_count() >= 8);

        // All values should still be retrievable
        for i in 0..1000 {
            assert_eq!(state.get(&key(&[i])).unwrap(), Some(&i));
        }
    }

    #[test]
    fn test_cleanup() {
        let (_temp_dir, manager) = create_manager();
        let mut state: PartitionedState<i64> =
            PartitionedState::new(Arc::clone(&manager), 4, serialize_i64, deserialize_i64);

        // Insert and spill
        for i in 0..20 {
            state.insert(key(&[i]), i).unwrap();
        }
        state.spill_largest().unwrap();
        state.spill_largest().unwrap();

        let spilled_before = manager.spilled_bytes();
        assert!(spilled_before > 0);

        // Cleanup
        state.cleanup();

        assert_eq!(state.total_size(), 0);
        assert_eq!(state.spilled_count(), 0);
    }

    #[test]
    fn test_multi_column_key() {
        let (_temp_dir, manager) = create_manager();
        let mut state: PartitionedState<i64> =
            PartitionedState::new(manager, 8, serialize_i64, deserialize_i64);

        // Insert with multi-column keys
        state
            .insert(vec![Value::String("a".into()), Value::Int64(1)], 100)
            .unwrap();
        state
            .insert(vec![Value::String("a".into()), Value::Int64(2)], 200)
            .unwrap();
        state
            .insert(vec![Value::String("b".into()), Value::Int64(1)], 300)
            .unwrap();

        assert_eq!(state.total_size(), 3);

        // Retrieve by multi-column key
        assert_eq!(
            state
                .get(&[Value::String("a".into()), Value::Int64(1)])
                .unwrap(),
            Some(&100)
        );
        assert_eq!(
            state
                .get(&[Value::String("a".into()), Value::Int64(2)])
                .unwrap(),
            Some(&200)
        );
        assert_eq!(
            state
                .get(&[Value::String("b".into()), Value::Int64(1)])
                .unwrap(),
            Some(&300)
        );
    }

    #[test]
    fn test_update_existing() {
        let (_temp_dir, manager) = create_manager();
        let mut state: PartitionedState<i64> =
            PartitionedState::new(manager, 4, serialize_i64, deserialize_i64);

        // Insert
        state.insert(key(&[1]), 100).unwrap();
        assert_eq!(state.total_size(), 1);

        // Update
        let old = state.insert(key(&[1]), 200).unwrap();
        assert_eq!(old, Some(100));
        assert_eq!(state.total_size(), 1); // Size shouldn't increase

        // Verify update
        assert_eq!(state.get(&key(&[1])).unwrap(), Some(&200));
    }

    /// A state whose one group (key 7, value 70) is spilled, with the spill
    /// file's path and its bytes.
    fn spilled_seven(
        manager: Arc<SpillManager>,
    ) -> (PartitionedState<i64>, std::path::PathBuf, Vec<u8>) {
        let mut state = PartitionedState::new(manager, 4, serialize_i64, deserialize_i64);
        state.insert(key(&[7]), 70).unwrap();
        let partition = state.partition_for(&key(&[7]));
        state.spill_partition(partition).unwrap();
        let path = state.spill_files[partition]
            .as_ref()
            .unwrap()
            .path()
            .to_path_buf();
        let bytes = std::fs::read(&path).unwrap();
        (state, path, bytes)
    }

    /// A spill file whose group count differs from the partition's, or whose
    /// key length claims more than the file holds, fails the reload with an
    /// error: nothing is allocated by the claim, and nothing panics or aborts.
    #[test]
    fn a_damaged_count_fails_the_reload() {
        // (offset, claim): the group count (more, past the address space,
        // fewer, none), then the key's length (past the address space, past
        // what any allocation can get).
        for (at, claim) in [(0, 2), (0, u64::MAX), (0, 0), (8, u64::MAX), (8, 1 << 40)] {
            let (_temp_dir, manager) = create_manager();
            let (mut state, path, mut bytes) = spilled_seven(manager);
            bytes[at..at + 8].copy_from_slice(&claim.to_le_bytes());
            std::fs::write(&path, &bytes).unwrap();
            assert!(state.get(&key(&[7])).is_err(), "{claim} at byte {at}");
        }
    }

    /// A reload that fails keeps the partition's spill file and its bytes'
    /// registration: the next access fails again instead of finding the
    /// groups gone, and once the file is whole again its groups come back.
    #[test]
    fn a_failed_reload_keeps_the_spill_file() {
        let (_temp_dir, manager) = create_manager();
        let (mut state, path, bytes) = spilled_seven(Arc::clone(&manager));
        let spilled = manager.spilled_bytes();
        assert!(spilled > 0);
        std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(state.get(&key(&[7])).is_err());
        assert!(state.get(&key(&[7])).is_err(), "the group is not gone");
        assert!(path.exists());
        assert_eq!(manager.spilled_bytes(), spilled);
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(state.get(&key(&[7])).unwrap(), Some(&70));
        assert!(!path.exists());
        assert_eq!(manager.spilled_bytes(), 0);
    }

    #[test]
    fn hash_key_tells_rdf_terms_and_decimals_apart() {
        use grafeo_common::types::Decimal;
        use grafeo_common::types::rdf::Term;
        let term = |term: Term| hash_key(&[Value::RdfTerm(Arc::new(term))]);
        assert_eq!(
            term(Term::iri("http://example.org/a")),
            term(Term::iri("http://example.org/a"))
        );
        assert_ne!(
            term(Term::iri("http://example.org/a")),
            term(Term::iri("http://example.org/b"))
        );
        let decimal = |text: &str| hash_key(&[Value::Decimal(Decimal::parse(text).unwrap())]);
        assert_eq!(decimal("1.50"), decimal("1.5"));
        assert_ne!(decimal("1.5"), decimal("2.5"));
    }

    #[test]
    fn hash_key_tells_points_apart_and_agrees_with_equality() {
        use grafeo_common::types::{Crs, Point};
        let point = |point: Point| hash_key(&[Value::Point(point)]);
        let cartesian = |x: f64, y: f64| Point::cartesian(x, y).unwrap();
        assert_eq!(point(cartesian(-0.0, 1.0)), point(cartesian(0.0, 1.0)));
        assert_ne!(point(cartesian(0.0, 1.0)), point(cartesian(1.0, 0.0)));
        assert_ne!(
            point(cartesian(0.0, 1.0)),
            point(Point::wgs84(0.0, 1.0).unwrap())
        );
        assert_ne!(
            point(Point::new(Crs::Cartesian3d, 0.0, 1.0, Some(2.0)).unwrap()),
            point(Point::new(Crs::Cartesian3d, 0.0, 1.0, Some(3.0)).unwrap())
        );
    }

    /// A group key nested past what the spill format writes (see
    /// `serialize_value`) fails the insert and the lookups with an error, not a
    /// panic; a key at the bound groups and is found again.
    #[test]
    fn a_key_nested_past_the_depth_bound_fails_without_a_panic() {
        use grafeo_common::storage::MAX_VALUE_DEPTH;

        let nested = |depth: usize| {
            vec![(0..depth).fold(Value::Int64(7), |inner, _| {
                Value::List(Arc::from(vec![inner]))
            })]
        };
        let (_temp_dir, manager) = create_manager();
        let mut state = PartitionedState::new(manager, 4, serialize_i64, deserialize_i64);
        let too_deep = nested(MAX_VALUE_DEPTH + 1);
        assert!(state.insert(too_deep.clone(), 1).is_err());
        assert!(state.get(&too_deep).is_err());
        assert!(state.get_or_insert_with(too_deep, || 1).is_err());
        assert_eq!(state.total_size(), 0);
        let at_bound = nested(MAX_VALUE_DEPTH);
        state.insert(at_bound.clone(), 70).unwrap();
        assert_eq!(state.get(&at_bound).unwrap(), Some(&70));
    }

    fn text(values: &[&str]) -> Vec<Value> {
        values.iter().map(|&v| Value::String(v.into())).collect()
    }

    /// A key shorter than every key before it finds its group through `get`,
    /// `get_or_insert_with` and `insert`: the longer keys leave nothing
    /// behind in its bytes.
    #[test]
    fn a_shorter_key_after_longer_ones_finds_its_group() {
        let (_temp_dir, manager) = create_manager();
        let mut state = PartitionedState::new(manager, 4, serialize_i64, deserialize_i64);
        let gus = text(&["Gus"]);
        let longer = |width: usize| text(&[&format!("Vincent {:0>width$}", 7)]);
        state.insert(gus.clone(), 1).unwrap();
        state.insert(longer(40), 2).unwrap();
        assert_eq!(state.get(&gus).unwrap(), Some(&1));
        assert_eq!(state.get(&longer(80)).unwrap(), None);
        assert_eq!(*state.get_or_insert_with(gus.clone(), || 99).unwrap(), 1);
        assert_eq!(state.get(&longer(120)).unwrap(), None);
        assert_eq!(state.insert(gus.clone(), 3).unwrap(), Some(1));
        assert_eq!(state.total_size(), 2);
    }

    /// A key the spill format refuses leaves nothing behind for the next
    /// key: after each refusal, the group stored before it is found again
    /// through `get`, `get_or_insert_with` and `insert`.
    #[test]
    fn a_refused_key_leaves_nothing_for_the_next_key() {
        use grafeo_common::storage::MAX_VALUE_DEPTH;

        let too_deep = vec![(0..=MAX_VALUE_DEPTH).fold(Value::Int64(7), |inner, _| {
            Value::List(Arc::from(vec![inner]))
        })];
        let (_temp_dir, manager) = create_manager();
        let mut state = PartitionedState::new(manager, 4, serialize_i64, deserialize_i64);
        let mia = text(&["Mia"]);
        state.insert(mia.clone(), 1).unwrap();
        assert!(state.get(&too_deep).is_err());
        assert_eq!(state.get(&mia).unwrap(), Some(&1));
        assert!(state.get_or_insert_with(too_deep.clone(), || 2).is_err());
        assert_eq!(*state.get_or_insert_with(mia.clone(), || 99).unwrap(), 1);
        assert!(state.insert(too_deep, 2).is_err());
        assert_eq!(state.insert(mia, 3).unwrap(), Some(1));
        assert_eq!(state.total_size(), 1);
    }

    /// A stored key holds its bytes and no spare room, whether its group
    /// came through `get_or_insert_with` or `insert`, also after a longer key.
    #[test]
    fn stored_keys_are_exact_in_size() {
        let (_temp_dir, manager) = create_manager();
        let mut state = PartitionedState::new(manager, 4, serialize_i64, deserialize_i64);
        state
            .get_or_insert_with(text(&[&"Málaga ".repeat(20)]), || 1)
            .unwrap();
        state.get_or_insert_with(text(&["Gus"]), || 2).unwrap();
        state.insert(text(&[&"Zürich ".repeat(20)]), 3).unwrap();
        state.insert(text(&["Mia"]), 4).unwrap();
        state.insert(key(&[42]), 5).unwrap();
        let sizes: Vec<(usize, usize)> = state
            .partitions
            .iter()
            .flatten()
            .flat_map(Partition::keys)
            .map(|key| (key.0.len(), key.0.capacity()))
            .collect();
        assert_eq!(sizes.len(), 5);
        assert!(
            sizes.iter().all(|(len, capacity)| len == capacity),
            "{sizes:?}"
        );
    }

    /// Groups of keys of many lengths are found again after every partition
    /// went to disk, through `get_or_insert_with` (no new group), `get` and
    /// `insert`.
    #[test]
    fn spilled_partitions_find_the_same_groups_after_the_reload() {
        let (_temp_dir, manager) = create_manager();
        let mut state = PartitionedState::new(manager, 4, serialize_i64, deserialize_i64);
        let city = |i: i64| {
            let name = ["Amsterdam", "Kraków", "", "Göteborg"][usize::try_from(i % 4).unwrap()];
            text(&[&format!(
                "{name} {}",
                "x".repeat(usize::try_from(i).unwrap())
            )])
        };
        let spill_all = |state: &mut PartitionedState<i64>| {
            for partition in 0..4 {
                state.spill_partition(partition).unwrap();
            }
            assert_eq!(state.in_memory_count(), 0);
        };
        for i in 0..40 {
            *state.get_or_insert_with(city(i), || 0).unwrap() += i;
        }
        spill_all(&mut state);
        for i in 0..40 {
            assert_eq!(*state.get_or_insert_with(city(i), || -1).unwrap(), i);
        }
        assert_eq!(state.total_size(), 40);
        spill_all(&mut state);
        for i in (0..40).rev() {
            assert_eq!(state.get(&city(i)).unwrap(), Some(&i));
        }
        spill_all(&mut state);
        for i in 0..40 {
            assert_eq!(state.insert(city(i), i + 1).unwrap(), Some(i));
        }
        assert_eq!(state.total_size(), 40);
    }
}
