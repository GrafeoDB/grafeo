//! Push-based aggregate operator (pipeline breaker).

use crate::execution::chunk::{ColumnTypes, DataChunk};
use crate::execution::operators::OperatorError;
use crate::execution::operators::accumulator::{AggregateExpr, AggregateState, RowKey, operand};
use crate::execution::operators::aggregate::GrowingStates;
use crate::execution::pipeline::{ChunkSizeHint, PushOperator, Sink};
#[cfg(feature = "spill")]
use crate::execution::spill::{PartitionedState, SpillManager};
use crate::execution::vector::ValueVector;
use grafeo_common::types::TemporalComparison;
use grafeo_common::types::Value;
/// The groups of an aggregate, in the order their first rows came: a
/// `GROUP BY` without `ORDER BY` gives the same order on every run (a hash
/// map's order changes with its random seed). Partitioned groups, which can
/// spill, keep this order too (see `PartitionedState::drain_all`).
type Groups = indexmap::IndexMap<RowKey, GroupState, grafeo_common::utils::hash::FxBuildHasher>;
#[cfg(feature = "spill")]
use spill_codec::{deserialize_group_state, serialize_group_state};
#[cfg(feature = "spill")]
use std::sync::Arc;

/// Updates a single accumulator from a data chunk row, handling bivariate
/// functions and `COUNT(*)`. The accumulator skips a null operand.
fn update_accumulator(
    acc: &mut AggregateState,
    expr: &AggregateExpr,
    chunk: &DataChunk,
    row: usize,
) {
    // Bivariate set functions (COVAR, CORR, REGR_*) need two column values
    if expr.column2.is_some() {
        let y_val = expr.column.and_then(|col| operand(chunk, col, row));
        let x_val = expr.column2.and_then(|col| operand(chunk, col, row));
        acc.update_bivariate(y_val, x_val);
        return;
    }

    if let Some(col) = expr.column {
        acc.update_operand(expr, operand(chunk, col, row));
    } else {
        // COUNT(*)
        acc.update_under(None, expr.temporal);
    }
}

/// The output columns: the group keys in their input columns' types (a node
/// or edge stays one, see `ColumnTypes`), then one per aggregate.
fn output_columns(
    group_by: &[usize],
    aggregates: usize,
    input_types: &ColumnTypes,
) -> Vec<ValueVector> {
    group_by
        .iter()
        .map(|&column| match input_types.types().get(column) {
            Some(column_type) => ValueVector::with_capacity(column_type.clone(), 0),
            None => ValueVector::new(),
        })
        .chain((0..aggregates).map(|_| ValueVector::new()))
        .collect()
}

/// Group state with key values and accumulators.
#[derive(Clone)]
struct GroupState {
    key_values: Vec<Value>,
    accumulators: Vec<AggregateState>,
}

/// Push-based aggregate operator.
///
/// This is a pipeline breaker that accumulates all input, groups by key,
/// and produces aggregated output in the finalize phase.
pub struct AggregatePushOperator {
    /// Columns to group by.
    group_by: Vec<usize>,
    /// Aggregate expressions.
    aggregates: Vec<AggregateExpr>,
    /// Group states by their key: keys whose values are the same values
    /// (`3` and `3.0`) are one key, see [`RowKey`].
    groups: Groups,
    /// Global accumulator (for no GROUP BY).
    global_state: Option<Vec<AggregateState>>,
    /// The column types of the input chunks.
    input_types: ColumnTypes,
    /// How the keys read a local datetime against a zoned one (see
    /// [`TemporalComparison::normalize`]); `TypesApart` reads every value
    /// as itself.
    temporal: TemporalComparison,
    /// What its groups hold under the statement's memory, captured at
    /// construction (see [`capture`](crate::execution::memory::capture)); it
    /// counts nothing outside a budgeted statement. It cannot spill: past the
    /// query memory limit or the memory limit it fails with `GRAFEO-S001`.
    memory: crate::execution::memory::OperatorMemory,
    /// What the groups' DISTINCT sets and collected values hold.
    growing: GrowingStates,
    /// What the groups' key values hold on the heap, counted as groups come.
    keys_heap: usize,
}

impl AggregatePushOperator {
    /// The operator with `temporal` as the reading of its group keys and of
    /// its aggregates' DISTINCT, MIN and MAX (the statement's `=`).
    #[must_use]
    pub fn with_temporal(mut self, temporal: TemporalComparison) -> Self {
        self.temporal = temporal;
        for aggregate in &mut self.aggregates {
            aggregate.temporal = temporal;
        }
        self
    }

    /// Create a new aggregate operator.
    pub fn new(group_by: Vec<usize>, aggregates: Vec<AggregateExpr>) -> Self {
        let global_state = if group_by.is_empty() {
            Some(aggregates.iter().map(AggregateState::for_expr).collect())
        } else {
            None
        };

        let growing = GrowingStates::of(&aggregates);
        Self {
            group_by,
            aggregates,
            groups: Groups::default(),
            global_state,
            input_types: ColumnTypes::default(),
            temporal: TemporalComparison::TypesApart,
            memory: crate::execution::memory::capture(),
            growing,
            keys_heap: 0,
        }
    }

    /// Create a simple global aggregate (no GROUP BY).
    pub fn global(aggregates: Vec<AggregateExpr>) -> Self {
        Self::new(Vec::new(), aggregates)
    }
}

impl PushOperator for AggregatePushOperator {
    fn push(&mut self, chunk: DataChunk, _sink: &mut dyn Sink) -> Result<bool, OperatorError> {
        if chunk.is_empty() {
            return Ok(true);
        }
        self.input_types.add(&chunk);
        // The key columns that hold heap memory, picked once per chunk.
        let heap = crate::execution::memory::HeapColumns::counted(
            &self.memory,
            &chunk,
            Some(self.group_by.as_slice()),
        );
        let mut new_keys_heap: usize = 0;

        for row in chunk.selected_indices() {
            if self.group_by.is_empty() {
                // Global aggregation
                if let Some(ref mut accumulators) = self.global_state {
                    for (acc, expr) in accumulators.iter_mut().zip(&self.aggregates) {
                        update_accumulator(acc, expr, &chunk, row);
                    }
                }
            } else {
                // Group by aggregation: a new group keeps the key values of
                // its first row.
                let group_by = &self.group_by;
                let aggregates = &self.aggregates;
                let state = self
                    .groups
                    .entry(RowKey::from_row(&chunk, row, group_by, self.temporal))
                    .or_insert_with(|| {
                        if !heap.is_empty() {
                            new_keys_heap = new_keys_heap.saturating_add(heap.row_bytes(row));
                        }
                        GroupState {
                            key_values: RowKey::values_of(&chunk, row, group_by),
                            accumulators: aggregates.iter().map(AggregateState::for_expr).collect(),
                        }
                    });

                for (acc, expr) in state.accumulators.iter_mut().zip(&self.aggregates) {
                    update_accumulator(acc, expr, &chunk, row);
                }
            }
        }

        // The groups' table, their keys' heap and their growing states,
        // against the statement's memory: a chunk at a time, a compare within
        // the grant.
        self.keys_heap = self.keys_heap.saturating_add(new_keys_heap);
        let groups = &self.groups;
        let global = self.global_state.as_deref().unwrap_or_default();
        let growing = self
            .growing
            .after(chunk.row_count(), groups.len().max(1), || {
                Box::new(
                    groups
                        .values()
                        .flat_map(|group| group.accumulators.iter())
                        .chain(global.iter()),
                )
            });
        let per_group = std::mem::size_of::<(RowKey, GroupState)>()
            + self.group_by.len() * std::mem::size_of::<Value>()
            + self.aggregates.len() * 64;
        self.memory.set(
            self.groups
                .capacity()
                .saturating_mul(per_group)
                .saturating_add(growing)
                .saturating_add(self.keys_heap),
        )?;

        Ok(true)
    }

    fn finalize(&mut self, sink: &mut dyn Sink) -> Result<(), OperatorError> {
        let mut columns = output_columns(&self.group_by, self.aggregates.len(), &self.input_types);

        if self.group_by.is_empty() {
            // Global aggregation - single row output
            if let Some(ref accumulators) = self.global_state {
                for (i, acc) in accumulators.iter().enumerate() {
                    columns[i].push(acc.finalize()?);
                }
            }
        } else {
            // Group by - one row per group
            for state in self.groups.values() {
                // Output group key columns
                for (i, val) in state.key_values.iter().enumerate() {
                    columns[i].push(val.clone());
                }

                // Output aggregate results
                for (i, acc) in state.accumulators.iter().enumerate() {
                    columns[self.group_by.len() + i].push(acc.finalize()?);
                }
                grafeo_common::work::count(
                    grafeo_common::work::Work::ColumnCopied,
                    (state.key_values.len() + state.accumulators.len()) as u64,
                );
            }
        }

        if !columns.is_empty() && !columns[0].is_empty() {
            grafeo_common::work::count(grafeo_common::work::Work::ChunkBuilt, 1);
            grafeo_common::work::count(
                grafeo_common::work::Work::RowBuilt,
                columns[0].len() as u64,
            );
            let chunk = DataChunk::new(columns);
            sink.consume(chunk)?;
        }

        Ok(())
    }

    fn preferred_chunk_size(&self) -> ChunkSizeHint {
        ChunkSizeHint::Default
    }

    fn name(&self) -> &'static str {
        "AggregatePush"
    }
}

/// Default spill threshold for aggregates (number of groups).
#[cfg(feature = "spill")]
pub const DEFAULT_AGGREGATE_SPILL_THRESHOLD: usize = 50_000;

/// Minimum number of groups before memory-pressure spilling can trigger.
///
/// Prevents "noisy neighbor" scenarios where a tiny aggregate buffer gets
/// spilled because unrelated subsystems consumed memory.
#[cfg(feature = "spill")]
const AGGREGATE_MIN_BUFFER_GROUPS: usize = 500;

#[cfg(feature = "spill")]
mod spill_codec;

/// Push-based aggregate operator with spilling support.
///
/// Uses partitioned hash table that can spill cold partitions to disk
/// when memory pressure is high.
///
/// Two spill modes are supported:
///
/// 1. **Memory-aware** (when constructed with `with_memory_context`): registers
///    as a `MemoryConsumer` with the `BufferManager` and spills when system
///    pressure is High/Critical or when eviction is explicitly requested.
///
/// 2. **Row-count fallback** (when constructed with `new` or `with_spilling`):
///    spills when `groups.len() >= spill_threshold` (default 50K groups).
#[cfg(feature = "spill")]
pub struct SpillableAggregatePushOperator {
    /// Columns to group by.
    group_by: Vec<usize>,
    /// Aggregate expressions.
    aggregates: Vec<AggregateExpr>,
    /// Spill manager (None = no spilling, used by row-count fallback mode).
    spill_manager: Option<Arc<SpillManager>>,
    /// Partitioned groups (used when spilling is enabled).
    partitioned_groups: Option<PartitionedState<GroupState>>,
    /// Non-partitioned groups (used when spilling is disabled).
    groups: Groups,
    /// Global accumulator (for no GROUP BY).
    global_state: Option<Vec<AggregateState>>,
    /// Spill threshold (number of groups, used by fallback mode).
    spill_threshold: usize,
    /// Whether we've switched to partitioned mode.
    using_partitioned: bool,
    /// What it spilled, for `PROFILE`.
    spilled: super::spill_state::Spilled,
    /// Memory context for pressure-aware spilling.
    memory_ctx: Option<crate::execution::memory::OperatorMemoryContext>,
    /// Shared state with the registered MemoryConsumer adapter.
    spill_state: Option<std::sync::Arc<super::spill_state::OperatorSpillState>>,
    /// Running total of estimated group memory in bytes (incremental tracking).
    estimated_bytes: usize,
    /// The grant of the groups' bytes, grown per chunk against the statement's
    /// memory (its query memory limit and the memory limit).
    grant: crate::execution::memory::OperatorGrant,
    /// Its memory consumer's registration, unregistered when it drops (the
    /// aggregate ended or failed): only its own consumer.
    registration: Option<crate::execution::memory::ConsumerRegistration>,
    /// What the in-memory groups' DISTINCT sets and collected values hold.
    growing: GrowingStates,
    /// What the groups' key values hold on the heap, counted as groups come
    /// (spilled ones too, see `groups_counted`).
    keys_heap: usize,
    /// The column types of the input chunks.
    input_types: ColumnTypes,
    /// How the keys read a local datetime against a zoned one (see
    /// [`TemporalComparison::normalize`]); `TypesApart` reads every value
    /// as itself.
    temporal: TemporalComparison,
}

#[cfg(feature = "spill")]
impl SpillableAggregatePushOperator {
    /// The operator with `temporal` as the reading of its group keys and of
    /// its aggregates' DISTINCT, MIN and MAX (the statement's `=`).
    #[must_use]
    pub fn with_temporal(mut self, temporal: TemporalComparison) -> Self {
        self.temporal = temporal;
        for aggregate in &mut self.aggregates {
            aggregate.temporal = temporal;
        }
        self
    }

    /// Create a new spillable aggregate operator (row-count fallback mode).
    pub fn new(group_by: Vec<usize>, aggregates: Vec<AggregateExpr>) -> Self {
        let global_state = if group_by.is_empty() {
            Some(aggregates.iter().map(AggregateState::for_expr).collect())
        } else {
            None
        };

        Self {
            group_by,
            // Evaluated before `aggregates` moves into the operator.
            growing: GrowingStates::of(&aggregates),
            aggregates,
            spill_manager: None,
            partitioned_groups: None,
            groups: Groups::default(),
            global_state,
            spill_threshold: DEFAULT_AGGREGATE_SPILL_THRESHOLD,
            using_partitioned: false,
            spilled: super::spill_state::Spilled::default(),
            memory_ctx: None,
            grant: crate::execution::memory::OperatorGrant::default(),
            registration: None,
            spill_state: None,
            estimated_bytes: 0,
            keys_heap: 0,
            input_types: ColumnTypes::default(),
            temporal: TemporalComparison::TypesApart,
        }
    }

    /// Create a spillable aggregate operator with spilling enabled (row-count mode).
    pub fn with_spilling(
        group_by: Vec<usize>,
        aggregates: Vec<AggregateExpr>,
        manager: Arc<SpillManager>,
        threshold: usize,
    ) -> Self {
        let global_state = if group_by.is_empty() {
            Some(aggregates.iter().map(AggregateState::for_expr).collect())
        } else {
            None
        };

        let partitioned = PartitionedState::new(
            Arc::clone(&manager),
            256, // Number of partitions
            serialize_group_state,
            deserialize_group_state,
        );

        Self {
            group_by,
            // Evaluated before `aggregates` moves into the operator.
            growing: GrowingStates::of(&aggregates),
            aggregates,
            spill_manager: Some(manager),
            partitioned_groups: Some(partitioned),
            groups: Groups::default(),
            global_state,
            spill_threshold: threshold,
            using_partitioned: true,
            spilled: super::spill_state::Spilled::default(),
            memory_ctx: None,
            grant: crate::execution::memory::OperatorGrant::default(),
            registration: None,
            spill_state: None,
            estimated_bytes: 0,
            keys_heap: 0,
            input_types: ColumnTypes::default(),
            temporal: TemporalComparison::TypesApart,
        }
    }

    /// Create a spillable aggregate operator with memory-aware spilling.
    ///
    /// Registers as a `MemoryConsumer` with the `BufferManager` and spills
    /// based on system memory pressure rather than group count thresholds.
    pub fn with_memory_context(
        group_by: Vec<usize>,
        aggregates: Vec<AggregateExpr>,
        ctx: crate::execution::memory::OperatorMemoryContext,
    ) -> Self {
        use super::spill_state::{OperatorConsumerAdapter, OperatorSpillState};

        let global_state = if group_by.is_empty() {
            Some(aggregates.iter().map(AggregateState::for_expr).collect())
        } else {
            None
        };

        // A name of its own: one aggregate's end unregisters only its own
        // consumer.
        let state = std::sync::Arc::new(OperatorSpillState::new(
            crate::execution::memory::OperatorMemoryContext::consumer_name(
                "SpillableAggregatePush",
            ),
        ));
        let adapter =
            std::sync::Arc::new(OperatorConsumerAdapter::new(std::sync::Arc::clone(&state)));
        let registration = ctx.register_consumer(adapter);

        // Pre-create partitioned state using the spill manager from memory context
        // (None: this open has no spill path, so the aggregate cannot spill).
        let partitioned = ctx.spill_manager().map(|manager| {
            PartitionedState::new(
                std::sync::Arc::clone(manager),
                256,
                serialize_group_state,
                deserialize_group_state,
            )
        });
        let using_partitioned = partitioned.is_some();

        Self {
            group_by,
            // Evaluated before `aggregates` moves into the operator.
            growing: GrowingStates::of(&aggregates),
            aggregates,
            spill_manager: None,
            partitioned_groups: partitioned,
            groups: Groups::default(),
            global_state,
            spill_threshold: DEFAULT_AGGREGATE_SPILL_THRESHOLD,
            using_partitioned,
            spilled: super::spill_state::Spilled::default(),
            memory_ctx: Some(ctx),
            grant: crate::execution::memory::OperatorGrant::default(),
            registration: Some(registration),
            spill_state: Some(state),
            estimated_bytes: 0,
            keys_heap: 0,
            input_types: ColumnTypes::default(),
            temporal: TemporalComparison::TypesApart,
        }
    }

    /// Create a simple global aggregate (no GROUP BY).
    pub fn global(aggregates: Vec<AggregateExpr>) -> Self {
        Self::new(Vec::new(), aggregates)
    }

    /// Sets the spill threshold (row-count fallback mode).
    pub fn with_threshold(mut self, threshold: usize) -> Self {
        self.spill_threshold = threshold;
        self
    }

    /// Checks whether spilling should occur and performs it if needed.
    fn maybe_spill(&mut self) -> Result<(), OperatorError> {
        if self.global_state.is_some() {
            // Global aggregation doesn't need spilling
            return Ok(());
        }

        if self.spill_state.is_some() {
            // Memory-aware mode
            self.maybe_spill_memory_aware()
        } else {
            // Row-count fallback mode
            self.maybe_spill_row_count()
        }
    }

    /// Memory-aware spill decision: check eviction flag and system pressure.
    fn maybe_spill_memory_aware(&mut self) -> Result<(), OperatorError> {
        let should_spill = if let Some(ref state) = self.spill_state {
            let eviction = state.take_eviction_request().is_some();
            let pressure = self.memory_ctx.as_ref().map_or(false, |c| c.should_spill());

            // Determine current group count for minimum buffer guard
            let group_count = if let Some(ref partitioned) = self.partitioned_groups {
                partitioned.total_size()
            } else {
                self.groups.len()
            };
            let above_minimum = group_count >= AGGREGATE_MIN_BUFFER_GROUPS;

            (eviction || pressure) && above_minimum
        } else {
            false
        };

        if should_spill && let Some(ref mut partitioned) = self.partitioned_groups {
            let bytes = partitioned
                .spill_largest()
                .map_err(crate::execution::spill::spill_error)?;
            self.spilled.add(bytes);
            // The grant stays: the estimate counts the spilled groups too
            // (see `groups_counted`), so the next chunk would take it again.
        }

        Ok(())
    }

    /// Row-count fallback spill decision.
    fn maybe_spill_row_count(&mut self) -> Result<(), OperatorError> {
        // If using partitioned state, check if we need to spill
        if let Some(ref mut partitioned) = self.partitioned_groups {
            if partitioned.total_size() >= self.spill_threshold {
                let bytes = partitioned
                    .spill_largest()
                    .map_err(crate::execution::spill::spill_error)?;
                self.spilled.add(bytes);
            }
        } else if self.groups.len() >= self.spill_threshold {
            // Not using partitioned state yet, but reached threshold
            // If spilling is configured, switch to partitioned mode
            if let Some(ref manager) = self.spill_manager {
                let mut partitioned = PartitionedState::new(
                    Arc::clone(manager),
                    256,
                    serialize_group_state,
                    deserialize_group_state,
                );

                // Move existing groups to partitioned state, filed under
                // their keys' representatives (see `push`)
                for (key, state) in self.groups.drain(..) {
                    partitioned
                        .insert(key.representatives(), state)
                        .map_err(crate::execution::spill::spill_error)?;
                }

                self.partitioned_groups = Some(partitioned);
                self.using_partitioned = true;
            }
        }

        Ok(())
    }

    /// Unregisters this operator's consumer and gives back its grant.
    fn unregister_consumer(&mut self) {
        self.registration = None;
        if let Some(ctx) = &self.memory_ctx {
            ctx.release(&mut self.grant);
        }
    }

    /// The groups it counts: all of them, a spilled partition's too. A
    /// spilled partition is loaded whole again by the next row whose key
    /// falls in it, so spilling does not bound what the groups hold; counting
    /// them all refuses at the first chunk past the bound instead of spilling
    /// and reloading partitions until the deadline.
    fn groups_counted(&self) -> usize {
        if self.using_partitioned {
            self.partitioned_groups
                .as_ref()
                .map_or(0, PartitionedState::total_size)
        } else {
            self.groups.len()
        }
    }

    /// The estimate of what the groups hold: key values and accumulators per
    /// group (see [`groups_counted`](Self::groups_counted)), and what the
    /// in-memory groups' growing states hold (read after `rows` more rows
    /// when a read is due).
    fn estimate_group_bytes(&mut self, rows: usize) -> usize {
        let key_size = self.group_by.len() * std::mem::size_of::<Value>();
        let acc_size = self.aggregates.len() * 64; // rough accumulator size
        let groups = self.groups_counted();
        let partitioned = self
            .partitioned_groups
            .as_ref()
            .filter(|_| self.using_partitioned);
        let in_memory = self.groups.values();
        let global = self.global_state.as_deref().unwrap_or_default();
        let states = || -> Box<dyn Iterator<Item = &AggregateState> + '_> {
            match partitioned {
                Some(partitioned) => Box::new(
                    partitioned
                        .in_memory_values()
                        .flat_map(|group| group.accumulators.iter())
                        .chain(global.iter()),
                ),
                None => Box::new(
                    in_memory
                        .flat_map(|group| group.accumulators.iter())
                        .chain(global.iter()),
                ),
            }
        };
        let growing = self.growing.after(rows, groups.max(1), states);
        (groups * (key_size + acc_size + 48))
            .saturating_add(growing)
            .saturating_add(self.keys_heap)
    }

    /// Grows the groups' grant to the estimate. A refusal stands: the
    /// estimate counts spilled groups too (see
    /// [`groups_counted`](Self::groups_counted)), so a spill would not bring
    /// it under the bound.
    fn grow_grant(&mut self) -> Result<(), OperatorError> {
        match &self.memory_ctx {
            Some(ctx) => ctx
                .grow(&mut self.grant, self.estimated_bytes)
                .map_err(OperatorError::from),
            None => Ok(()),
        }
    }
}

#[cfg(feature = "spill")]
impl PushOperator for SpillableAggregatePushOperator {
    fn push(&mut self, chunk: DataChunk, _sink: &mut dyn Sink) -> Result<bool, OperatorError> {
        if chunk.is_empty() {
            return Ok(true);
        }
        self.input_types.add(&chunk);
        // The key columns that hold heap memory, picked once per chunk (none
        // without a statement's memory to count against).
        let heap = if self.memory_ctx.is_some() {
            crate::execution::memory::HeapColumns::of(&chunk, Some(self.group_by.as_slice()))
        } else {
            crate::execution::memory::HeapColumns::none()
        };
        let mut new_keys_heap: usize = 0;

        for row in chunk.selected_indices() {
            if self.group_by.is_empty() {
                // Global aggregation - same as non-spillable
                if let Some(ref mut accumulators) = self.global_state {
                    for (acc, expr) in accumulators.iter_mut().zip(&self.aggregates) {
                        update_accumulator(acc, expr, &chunk, row);
                    }
                }
            } else if self.using_partitioned {
                // Use partitioned state
                if let Some(ref mut partitioned) = self.partitioned_groups {
                    // A partition files a group under the representatives of
                    // its key values, which are equal (and serialize to the
                    // same bytes) for the same values, `3` and `3.0` too; the
                    // group keeps the key values of its first row.
                    let group_by = &self.group_by;
                    let aggregates = &self.aggregates;
                    let key =
                        RowKey::from_row(&chunk, row, group_by, self.temporal).representatives();
                    let state = partitioned
                        .get_or_insert_with(key, || {
                            if !heap.is_empty() {
                                new_keys_heap = new_keys_heap.saturating_add(heap.row_bytes(row));
                            }
                            GroupState {
                                key_values: RowKey::values_of(&chunk, row, group_by),
                                accumulators: aggregates
                                    .iter()
                                    .map(AggregateState::for_expr)
                                    .collect(),
                            }
                        })
                        .map_err(crate::execution::spill::spill_error)?;

                    for (acc, expr) in state.accumulators.iter_mut().zip(&self.aggregates) {
                        update_accumulator(acc, expr, &chunk, row);
                    }
                }
            } else {
                // Use regular hash map
                let group_by = &self.group_by;
                let aggregates = &self.aggregates;
                let state = self
                    .groups
                    .entry(RowKey::from_row(&chunk, row, group_by, self.temporal))
                    .or_insert_with(|| {
                        if !heap.is_empty() {
                            new_keys_heap = new_keys_heap.saturating_add(heap.row_bytes(row));
                        }
                        GroupState {
                            key_values: RowKey::values_of(&chunk, row, group_by),
                            accumulators: aggregates.iter().map(AggregateState::for_expr).collect(),
                        }
                    });

                for (acc, expr) in state.accumulators.iter_mut().zip(&self.aggregates) {
                    update_accumulator(acc, expr, &chunk, row);
                }
            }
        }

        self.keys_heap = self.keys_heap.saturating_add(new_keys_heap);
        // Update memory consumer usage estimate: each group has key values
        // and accumulators.
        if self.spill_state.is_some() {
            self.estimated_bytes = self.estimate_group_bytes(chunk.row_count());
            if let Some(ref spill_state) = self.spill_state {
                spill_state.set_usage(self.estimated_bytes);
            }
        }

        // The statement's memory bounds the groups: grow the grant per chunk
        // (a compare within it). Past the query memory limit or the memory
        // limit it refuses at once, naming the bound: spilled groups count
        // too (see `groups_counted`).
        if self.memory_ctx.is_some() && self.estimated_bytes > self.grant.size() {
            self.grow_grant()?;
        }

        // Check if we need to spill
        self.maybe_spill()?;

        Ok(true)
    }

    fn finalize(&mut self, sink: &mut dyn Sink) -> Result<(), OperatorError> {
        let mut columns = output_columns(&self.group_by, self.aggregates.len(), &self.input_types);

        if self.group_by.is_empty() {
            // Global aggregation - single row output
            if let Some(ref accumulators) = self.global_state {
                for (i, acc) in accumulators.iter().enumerate() {
                    columns[i].push(acc.finalize()?);
                }
            }
        } else if self.using_partitioned {
            // Drain partitioned state
            if let Some(ref mut partitioned) = self.partitioned_groups {
                let groups = partitioned
                    .drain_all()
                    .map_err(crate::execution::spill::spill_error)?;

                for (_key, state) in groups {
                    // Output group key columns
                    for (i, val) in state.key_values.iter().enumerate() {
                        columns[i].push(val.clone());
                    }

                    // Output aggregate results
                    for (i, acc) in state.accumulators.iter().enumerate() {
                        columns[self.group_by.len() + i].push(acc.finalize()?);
                    }
                }
            }
        } else {
            // Group by using regular hash map - one row per group
            for state in self.groups.values() {
                // Output group key columns
                for (i, val) in state.key_values.iter().enumerate() {
                    columns[i].push(val.clone());
                }

                // Output aggregate results
                for (i, acc) in state.accumulators.iter().enumerate() {
                    columns[self.group_by.len() + i].push(acc.finalize()?);
                }
                grafeo_common::work::count(
                    grafeo_common::work::Work::ColumnCopied,
                    (state.key_values.len() + state.accumulators.len()) as u64,
                );
            }
        }

        // Unregister consumer before emitting results
        self.unregister_consumer();

        if !columns.is_empty() && !columns[0].is_empty() {
            grafeo_common::work::count(grafeo_common::work::Work::ChunkBuilt, 1);
            grafeo_common::work::count(
                grafeo_common::work::Work::RowBuilt,
                columns[0].len() as u64,
            );
            let chunk = DataChunk::new(columns);
            sink.consume(chunk)?;
        }

        Ok(())
    }

    fn preferred_chunk_size(&self) -> ChunkSizeHint {
        ChunkSizeHint::Default
    }

    fn name(&self) -> &'static str {
        "SpillableAggregatePush"
    }

    fn profile_note(&self) -> Option<String> {
        self.spilled.note("partition")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::operators::accumulator::AggregateFunction;
    use crate::execution::sink::CollectorSink;

    fn create_test_chunk(values: &[i64]) -> DataChunk {
        let v: Vec<Value> = values.iter().map(|&i| Value::Int64(i)).collect();
        let vector = ValueVector::from_values(&v);
        DataChunk::new(vec![vector])
    }

    fn create_two_column_chunk(col1: &[i64], col2: &[i64]) -> DataChunk {
        let v1: Vec<Value> = col1.iter().map(|&i| Value::Int64(i)).collect();
        let v2: Vec<Value> = col2.iter().map(|&i| Value::Int64(i)).collect();
        DataChunk::new(vec![
            ValueVector::from_values(&v1),
            ValueVector::from_values(&v2),
        ])
    }

    /// A node group key keeps its column type.
    #[test]
    fn group_keys_keep_their_column_types() {
        use crate::execution::chunk::DataChunkBuilder;
        use grafeo_common::types::{LogicalType, NodeId};

        let mut builder = DataChunkBuilder::new(&[LogicalType::Node]);
        for node in [101, 101, 102] {
            builder
                .column_mut(0)
                .unwrap()
                .push_node_id(NodeId::new(node));
            builder.advance_row();
        }
        let mut agg = AggregatePushOperator::new(vec![0], vec![AggregateExpr::count_star()]);
        let mut sink = CollectorSink::new();
        agg.push(builder.finish(), &mut sink).unwrap();
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(chunks.len(), 1);
        let chunk = &chunks[0];
        assert_eq!(chunk.column_types()[0], LogicalType::Node);
        let mut groups: Vec<(u64, Option<Value>)> = chunk
            .selected_indices()
            .map(|row| {
                (
                    chunk.column(0).unwrap().get_node_id(row).unwrap().as_u64(),
                    chunk.column(1).unwrap().get_value(row),
                )
            })
            .collect();
        groups.sort_by_key(|(node, _)| *node);
        assert_eq!(
            groups,
            [(101, Some(Value::Int64(2))), (102, Some(Value::Int64(1)))]
        );
    }

    /// Grouping keys that are the same value: `3` and `3.0`, `-0.0` and
    /// `0.0`, two NaN with different bits, a path and its copy.
    fn equivalent_keys() -> Vec<DataChunk> {
        let path = |middle: i64| Value::Path {
            nodes: vec![Value::Int64(1), Value::Int64(middle)].into(),
            edges: vec![Value::Int64(10 + middle)].into(),
        };
        [
            Value::Int64(3),
            Value::Float64(3.0),
            Value::Float64(-0.0),
            Value::Float64(0.0),
            Value::Float64(f64::NAN),
            Value::Float64(f64::from_bits(f64::NAN.to_bits() | 1)),
            path(2),
            path(2),
            path(3),
        ]
        .into_iter()
        .map(|key| DataChunk::new(vec![ValueVector::from_values(&[key])]))
        .collect()
    }

    /// The `(key, count)` rows of an aggregate's output, sorted by count.
    fn key_counts(chunks: &[DataChunk]) -> Vec<(Value, i64)> {
        let mut rows: Vec<(Value, i64)> = chunks
            .iter()
            .flat_map(|chunk| {
                chunk.selected_indices().map(|row| {
                    let Some(Value::Int64(count)) = chunk.column(1).unwrap().get_value(row) else {
                        panic!("a count")
                    };
                    (chunk.column(0).unwrap().get_value(row).unwrap(), count)
                })
            })
            .collect();
        rows.sort_by_key(|(key, count)| (*count, format!("{key:?}")));
        rows
    }

    /// Checks the groups of [`equivalent_keys`]: four groups of two (each
    /// keeping the value of its first row) and one of one.
    fn assert_equivalent_key_groups(rows: &[(Value, i64)]) {
        assert_eq!(rows.len(), 5, "{rows:?}");
        assert_eq!(rows[0].1, 1, "{rows:?}");
        assert!(rows[1..].iter().all(|(_, count)| *count == 2), "{rows:?}");
        let keys: Vec<&Value> = rows.iter().map(|(key, _)| key).collect();
        assert!(keys.contains(&&Value::Int64(3)), "{rows:?}");
        assert!(
            keys.iter()
                .any(|key| matches!(key, Value::Float64(z) if z.is_sign_negative() && *z == 0.0)),
            "{rows:?}"
        );
        assert!(
            keys.iter()
                .any(|key| matches!(key, Value::Float64(n) if n.is_nan())),
            "{rows:?}"
        );
    }

    /// Keys that are the same value are one group (they were two whenever
    /// their types or bits differed), which keeps the value of its first row.
    #[test]
    fn group_keys_are_equivalent_values() {
        let mut agg = AggregatePushOperator::new(vec![0], vec![AggregateExpr::count_star()]);
        let mut sink = CollectorSink::new();
        for chunk in equivalent_keys() {
            agg.push(chunk, &mut sink).unwrap();
        }
        agg.finalize(&mut sink).unwrap();
        assert_equivalent_key_groups(&key_counts(&sink.into_chunks()));
    }

    /// A spilling aggregate files its groups under the representatives of
    /// their keys, so the same values meet in one group across spills too.
    #[test]
    #[cfg(feature = "spill")]
    fn spilled_group_keys_are_equivalent_values() {
        let temp_dir = tempfile::TempDir::new().unwrap();
        let manager = Arc::new(SpillManager::new(temp_dir.path()).unwrap());
        for threshold in [1, 3, 1000] {
            let mut agg = SpillableAggregatePushOperator::with_spilling(
                vec![0],
                vec![AggregateExpr::count_star()],
                Arc::clone(&manager),
                threshold,
            );
            let mut sink = CollectorSink::new();
            for chunk in equivalent_keys() {
                agg.push(chunk, &mut sink).unwrap();
            }
            agg.finalize(&mut sink).unwrap();
            assert_equivalent_key_groups(&key_counts(&sink.into_chunks()));
        }
    }

    /// A DISTINCT identity survives a spill: two paths of one length stay
    /// two values after the reload (identities were text, the same for both).
    #[test]
    #[cfg(feature = "spill")]
    fn spilled_distinct_identities_keep_paths_apart() {
        let path = |middle: i64| Value::Path {
            nodes: vec![Value::Int64(1), Value::Int64(middle)].into(),
            edges: vec![Value::Int64(10 + middle)].into(),
        };
        let mut count = AggregateState::new(AggregateFunction::Count, true, None, None);
        count.update(Some(path(2)));
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![count],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let mut restored = deserialize_group_state(&mut &buf[..]).unwrap();
        restored.accumulators[0].update(Some(path(3)));
        restored.accumulators[0].update(Some(path(2)));
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Int64(2)
        );
    }

    #[test]
    fn test_global_count() {
        let mut agg = AggregatePushOperator::global(vec![AggregateExpr::count_star()]);
        let mut sink = CollectorSink::new();

        agg.push(create_test_chunk(&[1, 2, 3, 4, 5]), &mut sink)
            .unwrap();
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(chunks.len(), 1);
        assert_eq!(
            chunks[0].column(0).unwrap().get_value(0),
            Some(Value::Int64(5))
        );
    }

    #[test]
    fn test_global_sum() {
        let mut agg = AggregatePushOperator::global(vec![AggregateExpr::sum(0)]);
        let mut sink = CollectorSink::new();

        agg.push(create_test_chunk(&[1, 2, 3, 4, 5]), &mut sink)
            .unwrap();
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        // AggregateState preserves integer type for SUM of integers
        assert_eq!(
            chunks[0].column(0).unwrap().get_value(0),
            Some(Value::Int64(15))
        );
    }

    #[test]
    fn test_global_min_max() {
        let mut agg =
            AggregatePushOperator::global(vec![AggregateExpr::min(0), AggregateExpr::max(0)]);
        let mut sink = CollectorSink::new();

        agg.push(create_test_chunk(&[3, 1, 4, 1, 5, 9, 2, 6]), &mut sink)
            .unwrap();
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(
            chunks[0].column(0).unwrap().get_value(0),
            Some(Value::Int64(1))
        );
        assert_eq!(
            chunks[0].column(1).unwrap().get_value(0),
            Some(Value::Int64(9))
        );
    }

    #[test]
    fn test_group_by_sum() {
        // Group by column 0, sum column 1
        let mut agg = AggregatePushOperator::new(vec![0], vec![AggregateExpr::sum(1)]);
        let mut sink = CollectorSink::new();

        // Group 1: 10, 20 (sum=30), Group 2: 30, 40 (sum=70)
        agg.push(
            create_two_column_chunk(&[1, 1, 2, 2], &[10, 20, 30, 40]),
            &mut sink,
        )
        .unwrap();
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(chunks[0].len(), 2); // 2 groups
    }

    #[test]
    #[cfg(feature = "spill")]
    fn test_spillable_aggregate_no_spill() {
        // When threshold is not reached, should work like normal aggregate
        let mut agg = SpillableAggregatePushOperator::new(vec![0], vec![AggregateExpr::sum(1)])
            .with_threshold(100);
        let mut sink = CollectorSink::new();

        agg.push(
            create_two_column_chunk(&[1, 1, 2, 2], &[10, 20, 30, 40]),
            &mut sink,
        )
        .unwrap();
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(chunks[0].len(), 2); // 2 groups
    }

    #[test]
    #[cfg(feature = "spill")]
    fn test_spillable_aggregate_with_spilling() {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().unwrap();
        let manager = Arc::new(SpillManager::new(temp_dir.path()).unwrap());

        // Set very low threshold to force spilling
        let mut agg = SpillableAggregatePushOperator::with_spilling(
            vec![0],
            vec![AggregateExpr::sum(1)],
            manager,
            3, // Spill after 3 groups
        );
        let mut sink = CollectorSink::new();

        // Create 10 different groups
        for i in 0..10 {
            let chunk = create_two_column_chunk(&[i], &[i * 10]);
            agg.push(chunk, &mut sink).unwrap();
        }
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 10); // 10 groups

        // Verify sums are correct (AggregateState preserves Int64 for integer sums)
        let mut sums: Vec<i64> = Vec::new();
        for i in 0..chunks[0].len() {
            if let Some(Value::Int64(sum)) = chunks[0].column(1).unwrap().get_value(i) {
                sums.push(sum);
            }
        }
        sums.sort_unstable();
        assert_eq!(sums, vec![0, 10, 20, 30, 40, 50, 60, 70, 80, 90]);
    }

    #[test]
    #[cfg(feature = "spill")]
    fn test_spillable_aggregate_global() {
        // Global aggregation shouldn't be affected by spilling
        let mut agg = SpillableAggregatePushOperator::global(vec![AggregateExpr::count_star()]);
        let mut sink = CollectorSink::new();

        agg.push(create_test_chunk(&[1, 2, 3, 4, 5]), &mut sink)
            .unwrap();
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(chunks.len(), 1);
        assert_eq!(
            chunks[0].column(0).unwrap().get_value(0),
            Some(Value::Int64(5))
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn test_spillable_aggregate_many_groups() {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().unwrap();
        let manager = Arc::new(SpillManager::new(temp_dir.path()).unwrap());

        let mut agg = SpillableAggregatePushOperator::with_spilling(
            vec![0],
            vec![AggregateExpr::count_star()],
            manager,
            10, // Very low threshold
        );
        let mut sink = CollectorSink::new();

        // Create 100 different groups
        for i in 0..100 {
            let chunk = create_test_chunk(&[i]);
            agg.push(chunk, &mut sink).unwrap();
        }
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 100); // 100 groups

        // Each group should have count = 1
        for i in 0..100 {
            if let Some(Value::Int64(count)) = chunks[0].column(1).unwrap().get_value(i) {
                assert_eq!(count, 1);
            }
        }
    }

    /// Spillable groups keep the order of their first rows.
    #[cfg(feature = "spill")]
    mod first_row_order {
        use super::*;

        /// The keys `(i * 37) % 500` for `i` in `0..rows`: each of the 500 keys
        /// first at `i < 500`, in an order that is not sorted.
        fn first_seen_keys(rows: i64) -> Vec<i64> {
            (0..rows).map(|i| (i * 37) % 500).collect()
        }

        /// Pushes `keys` in chunks of 50 rows.
        fn push_keys(agg: &mut SpillableAggregatePushOperator, keys: &[i64]) {
            let mut sink = CollectorSink::new();
            for chunk in keys.chunks(50) {
                agg.push(create_test_chunk(chunk), &mut sink).unwrap();
            }
        }

        /// Finalizes `agg` and returns its groups with their counts, in output
        /// order.
        fn grouped_counts(agg: &mut SpillableAggregatePushOperator) -> Vec<(i64, i64)> {
            let mut sink = CollectorSink::new();
            agg.finalize(&mut sink).unwrap();
            let chunks = sink.into_chunks();
            assert_eq!(chunks.len(), 1);
            let chunk = &chunks[0];
            (0..chunk.len())
                .map(|row| {
                    let value = |column| chunk.column(column).unwrap().get_value(row);
                    match (value(0), value(1)) {
                        (Some(Value::Int64(key)), Some(Value::Int64(count))) => (key, count),
                        other => panic!("row {row}: {other:?}"),
                    }
                })
                .collect()
        }

        /// Partitioned groups come out in the order their first rows came,
        /// whether a partition stayed in memory, went to disk and came back, or
        /// was still on disk at the end.
        #[test]
        fn partitioned_groups_come_out_in_first_row_order() {
            use tempfile::TempDir;

            let keys = first_seen_keys(2000);
            let want: Vec<(i64, i64)> = keys[..500].iter().map(|&key| (key, 4)).collect();
            for threshold in [usize::MAX, 100] {
                let temp_dir = TempDir::new().unwrap();
                let manager = Arc::new(SpillManager::new(temp_dir.path()).unwrap());
                let mut agg = SpillableAggregatePushOperator::with_spilling(
                    vec![0],
                    vec![AggregateExpr::count_star()],
                    Arc::clone(&manager),
                    threshold,
                );
                push_keys(&mut agg, &keys);
                assert_eq!(
                    manager.active_file_count() > 0,
                    threshold == 100,
                    "threshold {threshold}: partitions on disk at the end"
                );
                assert_eq!(grouped_counts(&mut agg), want, "threshold {threshold}");
            }
        }

        /// Groups that move from the map to partitions at the row-count
        /// threshold keep their first-row order.
        #[test]
        fn groups_moved_to_partitions_keep_first_row_order() {
            use tempfile::TempDir;

            let temp_dir = TempDir::new().unwrap();
            let manager = Arc::new(SpillManager::new(temp_dir.path()).unwrap());
            let mut agg =
                SpillableAggregatePushOperator::new(vec![0], vec![AggregateExpr::count_star()])
                    .with_threshold(120);
            agg.spill_manager = Some(manager);
            let keys = first_seen_keys(1500);
            let want: Vec<(i64, i64)> = keys[..500].iter().map(|&key| (key, 3)).collect();
            push_keys(&mut agg, &keys);
            assert!(agg.using_partitioned);
            assert_eq!(grouped_counts(&mut agg), want);
        }

        /// Text groups of many key lengths, each longest key so far followed
        /// by shorter ones, come out the same (keys, counts, first-row order)
        /// whether the groups stay in a map, stay in partitions, spill at every
        /// row or move to partitions at the threshold.
        #[test]
        fn text_groups_are_the_same_with_and_without_spill() {
            use tempfile::TempDir;

            let names = ["Gus", "Amsterdam", "", "Vincent Vega", "Mia"];
            let keys: Vec<Value> = (0..200)
                .map(|i| {
                    let name = names[i % names.len()];
                    Value::String(format!("{name} {}", "ż".repeat(i % 13)).into())
                })
                .collect();
            let grouped = |agg: &mut dyn PushOperator| {
                let mut sink = CollectorSink::new();
                for chunk in keys.chunks(50) {
                    let chunk = DataChunk::new(vec![ValueVector::from_values(chunk)]);
                    agg.push(chunk, &mut sink).unwrap();
                }
                agg.finalize(&mut sink).unwrap();
                sink.into_chunks()
                    .iter()
                    .flat_map(|chunk| {
                        chunk
                            .selected_indices()
                            .map(|row| {
                                let value = |column| chunk.column(column).unwrap().get_value(row);
                                (value(0).unwrap(), value(1).unwrap())
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            };
            let want = grouped(&mut AggregatePushOperator::new(
                vec![0],
                vec![AggregateExpr::count_star()],
            ));
            assert_eq!(want.len(), 65);
            for threshold in [usize::MAX, 20, 1] {
                let temp_dir = TempDir::new().unwrap();
                let manager = Arc::new(SpillManager::new(temp_dir.path()).unwrap());
                let mut agg = SpillableAggregatePushOperator::with_spilling(
                    vec![0],
                    vec![AggregateExpr::count_star()],
                    manager,
                    threshold,
                );
                assert_eq!(grouped(&mut agg), want, "threshold {threshold}");
            }
            let temp_dir = TempDir::new().unwrap();
            let mut agg =
                SpillableAggregatePushOperator::new(vec![0], vec![AggregateExpr::count_star()])
                    .with_threshold(30);
            agg.spill_manager = Some(Arc::new(SpillManager::new(temp_dir.path()).unwrap()));
            let moved = grouped(&mut agg);
            assert!(agg.using_partitioned);
            assert_eq!(moved, want, "moved at the threshold");
        }
    }

    // ---------------------------------------------------------------
    // AggregateState in push context: advanced functions now work
    // ---------------------------------------------------------------

    #[test]
    fn aggregate_state_last_returns_last_value() {
        let mut state = AggregateState::new(AggregateFunction::Last, false, None, None);
        state.update(Some(Value::Int64(10)));
        state.update(Some(Value::Int64(20)));
        assert_eq!(state.finalize().unwrap(), Value::Int64(20));
    }

    #[test]
    fn aggregate_state_collect_returns_list() {
        let mut state = AggregateState::new(AggregateFunction::Collect, false, None, None);
        state.update(Some(Value::Int64(1)));
        state.update(Some(Value::Int64(2)));
        assert_eq!(
            state.finalize().unwrap(),
            Value::List(vec![Value::Int64(1), Value::Int64(2)].into())
        );
    }

    #[test]
    fn aggregate_state_stdev_returns_value() {
        let mut state = AggregateState::new(AggregateFunction::StdDev, false, None, None);
        state.update(Some(Value::Float64(2.0)));
        state.update(Some(Value::Float64(4.0)));
        state.update(Some(Value::Float64(6.0)));
        let result = state.finalize().unwrap();
        assert!(matches!(result, Value::Float64(_)));
    }

    #[test]
    fn aggregate_state_first_returns_first_value() {
        let mut state = AggregateState::new(AggregateFunction::First, false, None, None);
        state.update(Some(Value::Int64(10)));
        state.update(Some(Value::Int64(20)));
        assert_eq!(state.finalize().unwrap(), Value::Int64(10));
    }

    #[test]
    fn aggregate_state_avg_empty_returns_null() {
        let state = AggregateState::new(AggregateFunction::Avg, false, None, None);
        assert_eq!(state.finalize().unwrap(), Value::Null);
    }

    #[test]
    fn aggregate_state_sum_empty_returns_null() {
        let state = AggregateState::new(AggregateFunction::Sum, false, None, None);
        assert_eq!(state.finalize().unwrap(), Value::Null);
    }

    #[test]
    fn aggregate_state_min_max_empty_returns_null() {
        let min = AggregateState::new(AggregateFunction::Min, false, None, None);
        let max = AggregateState::new(AggregateFunction::Max, false, None, None);
        assert_eq!(min.finalize().unwrap(), Value::Null);
        assert_eq!(max.finalize().unwrap(), Value::Null);
    }

    /// `COUNT(x)` counts the non-null operands; `None` is a `COUNT(*)` row.
    #[test]
    fn aggregate_state_count_non_null_skips_nulls() {
        let mut state = AggregateState::new(AggregateFunction::CountNonNull, false, None, None);
        state.update(Some(Value::Null));
        state.update(Some(Value::Int64(5)));
        state.update(Some(Value::Null));
        assert_eq!(state.finalize().unwrap(), Value::Int64(1));
        state.update(None);
        assert_eq!(state.finalize().unwrap(), Value::Int64(2));
    }

    #[test]
    fn test_empty_chunk_returns_ok() {
        let mut agg = AggregatePushOperator::global(vec![AggregateExpr::count_star()]);
        let mut sink = CollectorSink::new();
        let empty = DataChunk::new(vec![ValueVector::new()]);
        let result = agg.push(empty, &mut sink).unwrap();
        assert!(result);
    }

    // ---------------------------------------------------------------
    // Spill serialization round-trip tests
    // ---------------------------------------------------------------

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_count() {
        let state = GroupState {
            key_values: vec![Value::String("grp".into())],
            accumulators: vec![AggregateState::Count(42)],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(restored.key_values, vec![Value::String("grp".into())]);
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Int64(42)
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_sum_int() {
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::SumInt(100, 5)],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Int64(100)
        );
    }

    /// A running sum outside the 64-bit range survives a spill whole: added
    /// back into range after the reload, it finalizes to the exact value.
    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_sum_int_past_64_bits() {
        let past = i128::from(i64::MAX) + 2;
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::SumInt(past, 3)],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let mut restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert!(restored.accumulators[0].finalize().is_err());
        restored.accumulators[0].update(Some(Value::Int64(-2)));
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Int64(i64::MAX)
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_sum_float() {
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::SumFloat(3.125, 0.0, 2)],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Float64(3.125)
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_avg() {
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::Avg(30.0, 3)],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Float64(10.0)
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_min() {
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::Min(Some(Value::Int64(7)))],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Int64(7)
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_min_none() {
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::Min(None)],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(restored.accumulators[0].finalize().unwrap(), Value::Null);
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_max() {
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::Max(Some(Value::Int64(99)))],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Int64(99)
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_first() {
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::First(Some(Value::String("hello".into())))],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::String("hello".into())
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_last() {
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::Last(Some(Value::Float64(2.75)))],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Float64(2.75)
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_collect() {
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::Collect(vec![
                Value::Int64(10),
                Value::Int64(20),
                Value::Int64(30),
            ])],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::List(vec![Value::Int64(10), Value::Int64(20), Value::Int64(30)].into())
        );

        // A `collect` that keeps nulls comes back as one, its null items kept,
        // and keeps the nulls it reads after the restore.
        let mut collect = AggregateState::CollectKeepingNulls(Vec::new());
        collect.update(Some(Value::Int64(1)));
        collect.update(Some(Value::Null));
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![collect],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let mut restored = deserialize_group_state(&mut &buf[..]).unwrap();
        restored.accumulators[0].update(Some(Value::Null));
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::List(vec![Value::Int64(1), Value::Null, Value::Null].into())
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_all_variants_combined() {
        // A single GroupState with every common accumulator type
        let state = GroupState {
            key_values: vec![Value::String("combined".into()), Value::Int64(42)],
            accumulators: vec![
                AggregateState::Count(10),
                AggregateState::SumInt(50, 5),
                AggregateState::SumFloat(7.5, 0.0, 3),
                AggregateState::Avg(20.0, 4),
                AggregateState::Min(Some(Value::Int64(1))),
                AggregateState::Max(Some(Value::Int64(99))),
                AggregateState::First(Some(Value::String("first".into()))),
                AggregateState::Last(Some(Value::String("last".into()))),
                AggregateState::Collect(vec![Value::Int64(1), Value::Int64(2)]),
            ],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();

        assert_eq!(restored.key_values.len(), 2);
        assert_eq!(restored.key_values[0], Value::String("combined".into()));
        assert_eq!(restored.key_values[1], Value::Int64(42));
        assert_eq!(restored.accumulators.len(), 9);

        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Int64(10)
        );
        assert_eq!(
            restored.accumulators[1].finalize().unwrap(),
            Value::Int64(50)
        );
        assert_eq!(
            restored.accumulators[2].finalize().unwrap(),
            Value::Float64(7.5)
        );
        assert_eq!(
            restored.accumulators[3].finalize().unwrap(),
            Value::Float64(5.0)
        );
        assert_eq!(
            restored.accumulators[4].finalize().unwrap(),
            Value::Int64(1)
        );
        assert_eq!(
            restored.accumulators[5].finalize().unwrap(),
            Value::Int64(99)
        );
        assert_eq!(
            restored.accumulators[6].finalize().unwrap(),
            Value::String("first".into())
        );
        assert_eq!(
            restored.accumulators[7].finalize().unwrap(),
            Value::String("last".into())
        );
        assert_eq!(
            restored.accumulators[8].finalize().unwrap(),
            Value::List(vec![Value::Int64(1), Value::Int64(2)].into())
        );
    }

    // ---------------------------------------------------------------
    // DISTINCT variants retain their identities and current result.
    // ---------------------------------------------------------------

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_count_distinct() {
        use crate::execution::operators::accumulator::HashableValue;
        use grafeo_common::utils::hash::FxHashSet as HashSet;

        let mut seen = HashSet::default();
        seen.insert(HashableValue::from(Value::Int64(1)));
        seen.insert(HashableValue::from(Value::Int64(2)));
        seen.insert(HashableValue::from(Value::Int64(3)));
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::CountDistinct(3, seen)],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Int64(3)
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_avg_distinct() {
        use crate::execution::operators::accumulator::HashableValue;
        use grafeo_common::utils::hash::FxHashSet as HashSet;

        let mut seen = HashSet::default();
        seen.insert(HashableValue::from(Value::Float64(2.0)));
        seen.insert(HashableValue::from(Value::Float64(4.0)));
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::AvgDistinct(6.0, 2, seen)],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Float64(3.0)
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_collect_distinct() {
        use crate::execution::operators::accumulator::HashableValue;
        use grafeo_common::utils::hash::FxHashSet as HashSet;

        let mut seen = HashSet::default();
        seen.insert(HashableValue::from(Value::Int64(10)));
        seen.insert(HashableValue::from(Value::Int64(20)));
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::CollectDistinct(
                vec![Value::Int64(10), Value::Int64(20)],
                seen,
            )],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        let result = restored.accumulators[0].finalize().unwrap();
        assert!(matches!(result, Value::List(_)));
    }

    // ---------------------------------------------------------------
    // Statistical and collected states retain their current result.
    // ---------------------------------------------------------------

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_stddev() {
        // Build a StdDev state by feeding values
        let mut acc = AggregateState::new(AggregateFunction::StdDev, false, None, None);
        acc.update(Some(Value::Float64(2.0)));
        acc.update(Some(Value::Float64(4.0)));
        acc.update(Some(Value::Float64(6.0)));
        let expected = acc.finalize().unwrap();

        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![acc],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(restored.accumulators[0].finalize().unwrap(), expected);
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_percentile_disc() {
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::PercentileDisc {
                values: vec![
                    Value::Int64((1 << 53) + 1),
                    Value::Float64(1.5),
                    Value::Decimal(
                        grafeo_common::types::Decimal::parse("9007199254740995.5").unwrap(),
                    ),
                ],
                percentile: 0.5,
            }],
        };
        let expected = state.accumulators[0].finalize().unwrap();
        assert_eq!(expected, Value::Int64((1 << 53) + 1));
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(restored.accumulators[0].finalize().unwrap(), expected);
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_roundtrip_group_concat() {
        let state = GroupState {
            key_values: vec![Value::Int64(1)],
            accumulators: vec![AggregateState::GroupConcat(
                vec!["alix".to_string(), "gus".to_string(), "vincent".to_string()],
                ", ".to_string(),
            )],
        };
        let expected = state.accumulators[0].finalize().unwrap();
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();
        assert_eq!(restored.accumulators[0].finalize().unwrap(), expected);
    }

    // ---------------------------------------------------------------
    // SpillableAggregatePushOperator with Collect
    // ---------------------------------------------------------------

    #[test]
    #[cfg(feature = "spill")]
    fn test_spillable_aggregate_collect() {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().unwrap();
        let manager = Arc::new(SpillManager::new(temp_dir.path()).unwrap());

        let mut agg = SpillableAggregatePushOperator::with_spilling(
            vec![0],
            vec![AggregateExpr::collect(1)],
            manager,
            3, // Spill after 3 groups
        );
        let mut sink = CollectorSink::new();

        // Create groups: group 1 collects [10, 20], group 2 collects [30, 40]
        agg.push(
            create_two_column_chunk(&[1, 2, 1, 2], &[10, 30, 20, 40]),
            &mut sink,
        )
        .unwrap();
        // Add more groups to trigger spilling
        for i in 3..10 {
            agg.push(create_two_column_chunk(&[i], &[i * 10]), &mut sink)
                .unwrap();
        }
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 9); // 9 groups

        // Find group 1 and verify its collected list
        let mut found_group1 = false;
        for row in 0..chunks[0].len() {
            if let Some(Value::Int64(1)) = chunks[0].column(0).unwrap().get_value(row) {
                let collected = chunks[0].column(1).unwrap().get_value(row).unwrap();
                if let Value::List(list) = collected {
                    assert_eq!(list.len(), 2);
                    assert!(list.contains(&Value::Int64(10)));
                    assert!(list.contains(&Value::Int64(20)));
                    found_group1 = true;
                }
            }
        }
        assert!(found_group1, "Group 1 with collected values not found");
    }

    // ---------------------------------------------------------------
    // SpillableAggregatePushOperator with Min/Max
    // ---------------------------------------------------------------

    #[test]
    #[cfg(feature = "spill")]
    fn test_spillable_aggregate_min_max() {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().unwrap();
        let manager = Arc::new(SpillManager::new(temp_dir.path()).unwrap());

        let mut agg = SpillableAggregatePushOperator::with_spilling(
            vec![0],
            vec![AggregateExpr::min(1), AggregateExpr::max(1)],
            manager,
            3, // Spill after 3 groups
        );
        let mut sink = CollectorSink::new();

        // Group 1: values 50, 10, 30 => min=10, max=50
        // Group 2: values 20, 40 => min=20, max=40
        agg.push(
            create_two_column_chunk(&[1, 2, 1, 2, 1], &[50, 20, 10, 40, 30]),
            &mut sink,
        )
        .unwrap();

        // Add more groups to trigger spilling
        for i in 3..10 {
            agg.push(create_two_column_chunk(&[i], &[i * 10]), &mut sink)
                .unwrap();
        }
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 9); // 9 groups

        // Verify group 1: min=10, max=50
        let mut found_group1 = false;
        for row in 0..chunks[0].len() {
            if let Some(Value::Int64(1)) = chunks[0].column(0).unwrap().get_value(row) {
                assert_eq!(
                    chunks[0].column(1).unwrap().get_value(row),
                    Some(Value::Int64(10))
                );
                assert_eq!(
                    chunks[0].column(2).unwrap().get_value(row),
                    Some(Value::Int64(50))
                );
                found_group1 = true;
            }
        }
        assert!(found_group1, "Group 1 with min/max not found");

        // Verify group 2: min=20, max=40
        let mut found_group2 = false;
        for row in 0..chunks[0].len() {
            if let Some(Value::Int64(2)) = chunks[0].column(0).unwrap().get_value(row) {
                assert_eq!(
                    chunks[0].column(1).unwrap().get_value(row),
                    Some(Value::Int64(20))
                );
                assert_eq!(
                    chunks[0].column(2).unwrap().get_value(row),
                    Some(Value::Int64(40))
                );
                found_group2 = true;
            }
        }
        assert!(found_group2, "Group 2 with min/max not found");
    }

    // ---------------------------------------------------------------
    // Additional aggregate push operator coverage
    // ---------------------------------------------------------------

    #[test]
    fn test_aggregate_count_non_null() {
        // COUNT(column) with CountNonNull skips null values
        let expr = AggregateExpr::count(0);
        let mut agg = AggregatePushOperator::global(vec![expr]);
        let mut sink = CollectorSink::new();

        // Create a chunk with mixed values and nulls
        let mut col = ValueVector::new();
        col.push(Value::Int64(10)); // Alix's score
        col.push(Value::Null);
        col.push(Value::Int64(30)); // Gus's score
        col.push(Value::Null);
        col.push(Value::Int64(50)); // Vincent's score
        let chunk = DataChunk::new(vec![col]);

        agg.push(chunk, &mut sink).unwrap();
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(chunks.len(), 1);
        // Only 3 non-null values should be counted
        assert_eq!(
            chunks[0].column(0).unwrap().get_value(0),
            Some(Value::Int64(3))
        );
    }

    /// A group whose first operand is null aggregates its later operands:
    /// `min`, `max` and `first` kept that null, and `collect` listed it.
    #[test]
    fn grouped_aggregates_skip_a_leading_null() {
        let mut keys = ValueVector::new();
        let mut operands = ValueVector::new();
        for (key, operand) in [
            (1, Value::Null),
            (1, Value::Int64(19)),
            (1, Value::Int64(3)),
            (2, Value::Null),
        ] {
            keys.push(Value::Int64(key));
            operands.push(operand);
        }
        let mut agg = AggregatePushOperator::new(
            vec![0],
            vec![
                AggregateExpr::min(1),
                AggregateExpr::max(1),
                AggregateExpr::first(1),
                AggregateExpr::collect(1),
                AggregateExpr::count(1),
                AggregateExpr::count_star(),
            ],
        );
        let mut sink = CollectorSink::new();
        agg.push(DataChunk::new(vec![keys, operands]), &mut sink)
            .unwrap();
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(chunks.len(), 1);
        let mut rows: Vec<Vec<Value>> = chunks[0]
            .selected_indices()
            .map(|row| {
                (0..7)
                    .map(|column| chunks[0].column(column).unwrap().get_value(row).unwrap())
                    .collect()
            })
            .collect();
        rows.sort_by_key(|row| row[0].as_int64());
        let list = |values: &[i64]| {
            Value::List(
                values
                    .iter()
                    .map(|&value| Value::Int64(value))
                    .collect::<Vec<_>>()
                    .into(),
            )
        };
        assert_eq!(
            rows,
            [
                vec![
                    Value::Int64(1),
                    Value::Int64(3),
                    Value::Int64(19),
                    Value::Int64(19),
                    list(&[19, 3]),
                    Value::Int64(2),
                    Value::Int64(3),
                ],
                vec![
                    Value::Int64(2),
                    Value::Null,
                    Value::Null,
                    Value::Null,
                    list(&[]),
                    Value::Int64(0),
                    Value::Int64(1),
                ],
            ]
        );
    }

    #[test]
    fn test_grouped_aggregate_empty_groups() {
        // Grouped aggregate with empty input produces no output
        let mut agg = AggregatePushOperator::new(vec![0], vec![AggregateExpr::sum(1)]);
        let mut sink = CollectorSink::new();

        // Push an empty chunk
        let empty = DataChunk::new(vec![ValueVector::new(), ValueVector::new()]);
        agg.push(empty, &mut sink).unwrap();
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        // No groups produced, so no output chunk
        assert!(chunks.is_empty());
    }

    #[test]
    #[cfg(feature = "spill")]
    fn test_spillable_aggregate_threshold_transition() {
        // Test the transition from non-partitioned to partitioned mode
        // when the spill_manager is set but threshold is reached without
        // using with_spilling (tests the maybe_spill fallback path)
        use tempfile::TempDir;

        let temp_dir = TempDir::new().unwrap();
        let manager = Arc::new(SpillManager::new(temp_dir.path()).unwrap());

        // Use with_spilling to trigger the partitioned spill path
        let mut agg = SpillableAggregatePushOperator::with_spilling(
            vec![0],
            vec![AggregateExpr::count_star()],
            manager,
            2, // Very low threshold
        );
        let mut sink = CollectorSink::new();

        // Create 5 groups to force spilling
        for i in 0..5 {
            agg.push(create_test_chunk(&[i]), &mut sink).unwrap();
        }
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 5);
    }

    // ---------------------------------------------------------------
    // Serialization roundtrip: end-to-end through push operator
    // ---------------------------------------------------------------

    #[test]
    #[cfg(feature = "spill")]
    fn test_serialize_deserialize_sum_state() {
        // Sum with float values to exercise SumFloat serialization path
        let state = GroupState {
            key_values: vec![Value::String("Alix".into())],
            accumulators: vec![
                AggregateState::SumInt(42, 3),
                AggregateState::SumFloat(2.72, 0.001, 2),
            ],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();

        assert_eq!(restored.key_values, vec![Value::String("Alix".into())]);
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Int64(42)
        );
        assert_eq!(
            restored.accumulators[1].finalize().unwrap(),
            Value::Float64(2.72)
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn test_serialize_deserialize_avg_state() {
        // Avg with sum=30.0, count=6 => finalize should produce 5.0
        let state = GroupState {
            key_values: vec![Value::String("Gus".into())],
            accumulators: vec![AggregateState::Avg(30.0, 6)],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();

        assert_eq!(restored.key_values, vec![Value::String("Gus".into())]);
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Float64(5.0)
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn test_serialize_deserialize_count_state() {
        let state = GroupState {
            key_values: vec![Value::String("Vincent".into())],
            accumulators: vec![AggregateState::Count(17)],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();

        assert_eq!(restored.key_values, vec![Value::String("Vincent".into())]);
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Int64(17)
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn test_serialize_deserialize_min_max_state() {
        // Test with String values (not just Int64) to cover different value types
        let state = GroupState {
            key_values: vec![Value::String("Jules".into())],
            accumulators: vec![
                AggregateState::Min(Some(Value::String("Amsterdam".into()))),
                AggregateState::Max(Some(Value::Float64(99.9))),
                AggregateState::Min(None),
                AggregateState::Max(None),
            ],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();

        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::String("Amsterdam".into())
        );
        assert_eq!(
            restored.accumulators[1].finalize().unwrap(),
            Value::Float64(99.9)
        );
        // None values serialize as Null and deserialize as Min(None)
        assert_eq!(restored.accumulators[2].finalize().unwrap(), Value::Null);
        assert_eq!(restored.accumulators[3].finalize().unwrap(), Value::Null);
    }

    #[test]
    #[cfg(feature = "spill")]
    fn test_serialize_deserialize_collect_state() {
        // Collect with mixed value types
        let state = GroupState {
            key_values: vec![Value::String("Mia".into())],
            accumulators: vec![AggregateState::Collect(vec![
                Value::Int64(1),
                Value::String("Berlin".into()),
                Value::Float64(2.5),
                Value::Bool(true),
            ])],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let restored = deserialize_group_state(&mut &buf[..]).unwrap();

        let result = restored.accumulators[0].finalize().unwrap();
        if let Value::List(list) = result {
            assert_eq!(list.len(), 4);
            assert_eq!(list[0], Value::Int64(1));
            assert_eq!(list[1], Value::String("Berlin".into()));
            assert_eq!(list[2], Value::Float64(2.5));
            assert_eq!(list[3], Value::Bool(true));
        } else {
            panic!("expected List, got {result:?}");
        }
    }

    #[test]
    #[cfg(feature = "spill")]
    fn test_serialize_deserialize_count_distinct() {
        use crate::execution::operators::accumulator::HashableValue;
        use grafeo_common::utils::hash::FxHashSet as HashSet;

        let mut seen = HashSet::default();
        seen.insert(HashableValue::from(Value::String("Paris".into())));
        seen.insert(HashableValue::from(Value::String("Prague".into())));
        seen.insert(HashableValue::from(Value::String("Barcelona".into())));
        let state = GroupState {
            key_values: vec![Value::String("Butch".into())],
            accumulators: vec![AggregateState::CountDistinct(3, seen)],
        };
        let mut buf = Vec::new();
        serialize_group_state(&state, &mut buf).unwrap();
        let mut restored = deserialize_group_state(&mut &buf[..]).unwrap();

        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Int64(3)
        );
        assert!(
            matches!(restored.accumulators[0], AggregateState::CountDistinct(..)),
            "DISTINCT must retain its live accumulator"
        );
        restored.accumulators[0].update(Some(Value::String("Paris".into())));
        restored.accumulators[0].update(Some(Value::String("Berlin".into())));
        assert_eq!(
            restored.accumulators[0].finalize().unwrap(),
            Value::Int64(4)
        );
    }

    // ---------------------------------------------------------------
    // Push operator with empty chunks and empty input
    // ---------------------------------------------------------------

    #[test]
    fn test_global_aggregate_empty_input() {
        // Global aggregate with no input at all should produce correct defaults
        let mut agg = AggregatePushOperator::global(vec![
            AggregateExpr::count_star(),
            AggregateExpr::sum(0),
            AggregateExpr::min(0),
            AggregateExpr::max(0),
        ]);
        let mut sink = CollectorSink::new();

        // No push calls at all, directly finalize
        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(chunks.len(), 1);
        // COUNT(*) with no input should be 0
        assert_eq!(
            chunks[0].column(0).unwrap().get_value(0),
            Some(Value::Int64(0))
        );
        // SUM with no input should be Null
        assert_eq!(chunks[0].column(1).unwrap().get_value(0), Some(Value::Null));
        // MIN with no input should be Null
        assert_eq!(chunks[0].column(2).unwrap().get_value(0), Some(Value::Null));
        // MAX with no input should be Null
        assert_eq!(chunks[0].column(3).unwrap().get_value(0), Some(Value::Null));
    }

    #[cfg(feature = "spill")]
    fn restore_spilled_accumulator(state: &AggregateState) -> AggregateState {
        let group = GroupState {
            key_values: vec![Value::String("continuation".into())],
            accumulators: vec![state.clone()],
        };
        let mut bytes = Vec::new();
        serialize_group_state(&group, &mut bytes).unwrap();
        let mut restored = deserialize_group_state(&mut bytes.as_slice()).unwrap();
        assert_eq!(restored.key_values, group.key_values);
        restored.accumulators.remove(0)
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_every_live_variant_resumes() {
        let functions = [
            AggregateFunction::Count,
            AggregateFunction::CountNonNull,
            AggregateFunction::Sum,
            AggregateFunction::Avg,
            AggregateFunction::Min,
            AggregateFunction::Max,
            AggregateFunction::First,
            AggregateFunction::Last,
            AggregateFunction::Collect,
            AggregateFunction::StdDev,
            AggregateFunction::StdDevPop,
            AggregateFunction::Variance,
            AggregateFunction::VariancePop,
            AggregateFunction::PercentileDisc,
            AggregateFunction::GqlPercentileDisc,
            AggregateFunction::PercentileCont,
            AggregateFunction::GroupConcat,
            AggregateFunction::Sample,
            AggregateFunction::CovarSamp,
            AggregateFunction::CovarPop,
            AggregateFunction::Corr,
            AggregateFunction::RegrSlope,
            AggregateFunction::RegrIntercept,
            AggregateFunction::RegrR2,
            AggregateFunction::RegrCount,
            AggregateFunction::RegrSxx,
            AggregateFunction::RegrSyy,
            AggregateFunction::RegrSxy,
            AggregateFunction::RegrAvgx,
            AggregateFunction::RegrAvgy,
        ];
        let update = |state: &mut AggregateState, y, x, floats| {
            let operand = |n: i32| {
                if floats {
                    Value::Float64(f64::from(n))
                } else {
                    Value::Int64(i64::from(n))
                }
            };
            if state.is_bivariate() {
                state.update_bivariate(Some(operand(y)), Some(operand(x)));
            } else {
                state.update(Some(operand(y)));
            }
        };
        let mut failures = Vec::new();
        for function in functions {
            for distinct in [false, true] {
                for floats in [false, true] {
                    let mut uninterrupted =
                        AggregateState::new(function, distinct, Some(0.25), Some("|"));
                    update(&mut uninterrupted, 1, 2, floats);
                    update(&mut uninterrupted, 3, 4, floats);
                    let mut restored = restore_spilled_accumulator(&uninterrupted);
                    if std::mem::discriminant(&restored) != std::mem::discriminant(&uninterrupted) {
                        failures.push(format!(
                            "{function:?}, distinct={distinct}, floats={floats}: lost live state"
                        ));
                    }
                    // A duplicate tests retained DISTINCT identities; new values
                    // require numerical/list states to continue accumulating.
                    for (y, x) in [(3, 4), (5, 8), (9, 16)] {
                        update(&mut uninterrupted, y, x, floats);
                        update(&mut restored, y, x, floats);
                        if restored.finalize().unwrap() != uninterrupted.finalize().unwrap() {
                            failures.push(format!(
                                "{function:?}, distinct={distinct}, floats={floats}, y={y}: \
                                 {:?} != {:?}",
                                restored.finalize().unwrap(),
                                uninterrupted.finalize().unwrap()
                            ));
                        }
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// A DISTINCT statistical state keeps the values it has seen across a
    /// spill, so a copy after the reload is still dropped.
    #[test]
    #[cfg(feature = "spill")]
    fn spill_distinct_statistical_state_resumes() {
        let mut state = AggregateState::new(AggregateFunction::StdDevPop, true, None, None);
        for x in [3, 19, 3] {
            state.update(Some(Value::Int64(x)));
        }
        let mut restored = restore_spilled_accumulator(&state);
        for x in [19, 88, 3] {
            restored.update(Some(Value::Int64(x)));
        }
        let mut once = AggregateState::new(AggregateFunction::StdDevPop, false, None, None);
        for x in [3, 19, 88] {
            once.update(Some(Value::Int64(x)));
        }
        assert_eq!(restored.finalize().unwrap(), once.finalize().unwrap());
    }

    /// Each kind of DISTINCT identity survives a spill; a null is no operand,
    /// before the spill or after it.
    #[test]
    #[cfg(feature = "spill")]
    fn spill_distinct_identity_variants_resume() {
        let other = Value::List(vec![Value::Int64(1)].into());
        let identities = vec![
            Value::Bool(true),
            Value::Int64(1),
            Value::Float64(1.5),
            Value::String("seen".into()),
            Value::String(format!("{other:?}").into()),
            other,
        ];
        let operands: Vec<Value> = std::iter::once(Value::Null)
            .chain(identities.iter().cloned())
            .collect();
        let mut count = AggregateState::new(AggregateFunction::Count, true, None, None);
        let mut collect = AggregateState::new(AggregateFunction::Collect, true, None, None);
        for value in &operands {
            count.update(Some(value.clone()));
            collect.update(Some(value.clone()));
        }
        assert_eq!(count.finalize().unwrap(), Value::Int64(6));
        let mut restored_count = restore_spilled_accumulator(&count);
        let mut restored_collect = restore_spilled_accumulator(&collect);
        for value in operands.iter().chain(std::iter::once(&Value::Int64(2))) {
            restored_count.update(Some(value.clone()));
            restored_collect.update(Some(value.clone()));
        }
        assert_eq!(restored_count.finalize().unwrap(), Value::Int64(7));
        let mut expected = identities;
        expected.push(Value::Int64(2));
        assert_eq!(
            restored_collect.finalize().unwrap(),
            Value::List(expected.into())
        );
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_float_compensation_resumes() {
        use crate::execution::operators::accumulator::HashableValue;
        use grafeo_common::utils::hash::FxHashSet as HashSet;

        // A nonzero compensation is retained accumulator state, independently
        // of the numerical policy used to produce it from input rows.
        let sum = 9_007_199_254_740_992.0;
        let compensation = -1.0;
        let seen: HashSet<_> = [Value::Float64(sum), Value::Float64(1.0)]
            .iter()
            .map(HashableValue::from)
            .collect();
        for (mut state, next) in [
            (AggregateState::SumFloat(sum, compensation, 2), 1.0),
            (
                AggregateState::SumFloatDistinct(sum, compensation, 2, seen),
                2.0,
            ),
        ] {
            let mut restored = restore_spilled_accumulator(&state);
            let restored_compensation = match &restored {
                AggregateState::SumFloat(_, value, _)
                | AggregateState::SumFloatDistinct(_, value, _, _) => *value,
                _ => panic!("floating sum restored as a different state"),
            };
            assert_eq!(restored_compensation.to_bits(), compensation.to_bits());
            state.update(Some(Value::Float64(next)));
            restored.update(Some(Value::Float64(next)));
            assert_eq!(restored.finalize().unwrap(), state.finalize().unwrap());
        }
    }

    /// An optional state that saw no operand, or only nulls, spills empty; the
    /// reloaded state takes its next operand as its first and skips the nulls
    /// after it.
    #[test]
    #[cfg(feature = "spill")]
    fn spill_empty_optional_states_resume() {
        for (function, expected) in [
            (AggregateFunction::Min, 3),
            (AggregateFunction::Max, 19),
            (AggregateFunction::First, 19),
            (AggregateFunction::Last, 3),
            (AggregateFunction::Sample, 19),
        ] {
            for null_seen in [false, true] {
                let mut state = AggregateState::new(function, false, None, None);
                if null_seen {
                    state.update(Some(Value::Null));
                }
                let mut restored = restore_spilled_accumulator(&state);
                assert_eq!(restored.finalize().unwrap(), Value::Null, "{function:?}");
                for value in [
                    Value::Null,
                    Value::Int64(19),
                    Value::Null,
                    Value::Int64(3),
                    Value::Null,
                ] {
                    state.update(Some(value.clone()));
                    restored.update(Some(value));
                    assert_eq!(
                        restored.finalize().unwrap(),
                        state.finalize().unwrap(),
                        "{function:?}"
                    );
                }
                assert_eq!(
                    restored.finalize().unwrap(),
                    Value::Int64(expected),
                    "{function:?}"
                );
            }
        }
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_percentile_and_separator_configuration_resumes() {
        for (function, distinct, expected) in [
            (AggregateFunction::PercentileDisc, false, Value::Int64(2)),
            // Position 1 + 0.25 * 3, cut off
            (
                AggregateFunction::GqlPercentileDisc,
                false,
                Value::Float64(2.0),
            ),
            (
                AggregateFunction::PercentileCont,
                false,
                Value::Float64(3.5),
            ),
            (
                AggregateFunction::GroupConcat,
                false,
                Value::String("2|4|4|8".into()),
            ),
            (
                AggregateFunction::GroupConcat,
                true,
                Value::String("2|4|8".into()),
            ),
        ] {
            let mut state = AggregateState::new(function, distinct, Some(0.25), Some("|"));
            for value in [2, 4] {
                state.update(Some(Value::Int64(value)));
            }
            let mut restored = restore_spilled_accumulator(&state);
            for value in [4, 8] {
                restored.update(Some(Value::Int64(value)));
            }
            assert_eq!(restored.finalize().unwrap(), expected, "{function:?}");
        }
    }

    #[test]
    #[cfg(feature = "spill")]
    fn spill_partition_count_distinct_resumes() {
        use tempfile::TempDir;

        let directory = TempDir::new().unwrap();
        let manager = Arc::new(SpillManager::new(directory.path()).unwrap());
        let mut aggregate = SpillableAggregatePushOperator::with_spilling(
            vec![0],
            vec![AggregateExpr::count(1).with_distinct()],
            Arc::clone(&manager),
            usize::MAX,
        );
        let mut sink = CollectorSink::new();
        aggregate
            .push(create_two_column_chunk(&[7, 7], &[10, 10]), &mut sink)
            .unwrap();
        let partitioned = aggregate.partitioned_groups.as_mut().unwrap();
        let partition = partitioned.partition_for(&[Value::Int64(7)]);
        partitioned.spill_partition(partition).unwrap();
        assert!(!partitioned.is_in_memory(partition));
        assert!(manager.spilled_bytes() > 0);
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
        // The ordinary push updater reloads the same partition, ignores old
        // and new duplicates, and admits the new distinct operand once.
        aggregate
            .push(
                create_two_column_chunk(&[7, 7, 7], &[10, 20, 20]),
                &mut sink,
            )
            .unwrap();
        assert!(
            aggregate
                .partitioned_groups
                .as_ref()
                .unwrap()
                .is_in_memory(partition)
        );
        assert_eq!(manager.spilled_bytes(), 0);
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
        aggregate.finalize(&mut sink).unwrap();
        let chunks = sink.into_chunks();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 1);
        assert_eq!(
            chunks[0].column(0).unwrap().get_value(0),
            Some(Value::Int64(7))
        );
        assert_eq!(
            chunks[0].column(1).unwrap().get_value(0),
            Some(Value::Int64(2))
        );
        assert_eq!(manager.spilled_bytes(), 0);
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
    }

    // ---------------------------------------------------------------
    // Spillable aggregate: memory pressure triggers spilling
    // ---------------------------------------------------------------

    #[test]
    #[cfg(feature = "spill")]
    fn test_spillable_aggregate_memory_pressure() {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().unwrap();
        let manager = Arc::new(SpillManager::new(temp_dir.path()).unwrap());

        // Extremely low threshold of 2 to force spilling quickly
        let mut agg = SpillableAggregatePushOperator::with_spilling(
            vec![0],
            vec![AggregateExpr::sum(1)],
            Arc::clone(&manager),
            2,
        );
        let mut sink = CollectorSink::new();

        // Push many distinct groups to trigger memory pressure and spilling
        for i in 0..20 {
            let chunk = create_two_column_chunk(&[i], &[i * 5]);
            agg.push(chunk, &mut sink).unwrap();
        }

        // Verify spilling happened (manager should have active spill files)
        assert!(
            manager.active_file_count() > 0,
            "expected spill files to be created under memory pressure"
        );

        agg.finalize(&mut sink).unwrap();

        let chunks = sink.into_chunks();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 20);

        // Verify all sums are correct
        let mut sums: Vec<i64> = Vec::new();
        for i in 0..chunks[0].len() {
            if let Some(Value::Int64(sum)) = chunks[0].column(1).unwrap().get_value(i) {
                sums.push(sum);
            }
        }
        sums.sort_unstable();
        let expected: Vec<i64> = (0..20).map(|i| i * 5).collect();
        assert_eq!(sums, expected);
    }

    // ---------------------------------------------------------------
    // Grouped-query memory (#674, scenarios from #649)
    // ---------------------------------------------------------------
    #[cfg(feature = "spill")]
    mod grouped_query_memory {
        use super::*;

        /// A pipeline source of given chunks.
        struct Given(std::vec::IntoIter<DataChunk>);

        impl crate::execution::pipeline::Source for Given {
            fn next_chunk(&mut self, _size: usize) -> Result<Option<DataChunk>, OperatorError> {
                Ok(self.0.next())
            }

            fn reset(&mut self) {}

            fn name(&self) -> &'static str {
                "Given"
            }
        }

        /// The (key, count) rows of `chunks`, sorted.
        fn counted_groups(chunks: &[DataChunk]) -> Vec<(i64, i64)> {
            let mut groups = Vec::new();
            for chunk in chunks {
                for row in chunk.selected_indices() {
                    let value = |column: usize| chunk.column(column).unwrap().get_value(row);
                    let (Some(Value::Int64(key)), Some(Value::Int64(count))) = (value(0), value(1))
                    else {
                        panic!("a key and its count: {:?}, {:?}", value(0), value(1));
                    };
                    groups.push((key, count));
                }
            }
            groups.sort_unstable();
            groups
        }

        /// A statement that times out while its grouping holds spilled groups
        /// gives back every grant and leaves no spill file once it ends, and the
        /// next statement on the same buffer manager answers in full.
        #[test]
        fn a_deadline_after_a_spill_frees_the_statement_and_the_next_one_answers() {
            use crate::execution::memory::OperatorMemoryContext;
            use crate::execution::pipeline::{ChunkCollector, Pipeline};
            use grafeo_common::memory::buffer::BufferManager;

            let directory = tempfile::tempdir().unwrap();
            let buffers = BufferManager::with_budget(32 * 1024 * 1024);
            // One statement's context, with its own spill manager under the spill
            // path, as the session makes it.
            let statement = |number: u32| {
                let spill = Arc::new(
                    SpillManager::new(directory.path().join(format!("query_{number}")))
                        .unwrap()
                        .with_owned_dir(),
                );
                let context = OperatorMemoryContext::new(Arc::clone(&buffers))
                    .with_spill_manager(Some(Arc::clone(&spill)));
                (spill, context)
            };
            let keys: Vec<i64> = (0..1024).collect();
            let input = || create_two_column_chunk(&keys, &keys);
            let files = || std::fs::read_dir(directory.path()).unwrap().count();

            let (spill, context) = statement(0);
            let mut aggregate = SpillableAggregatePushOperator::with_memory_context(
                vec![0],
                vec![AggregateExpr::count_star()],
                context,
            );
            aggregate.push(input(), &mut CollectorSink::new()).unwrap();
            let partitioned = aggregate.partitioned_groups.as_mut().unwrap();
            for key in 0..64 {
                let partition = partitioned.partition_for(&[Value::Int64(key)]);
                partitioned.spill_partition(partition).unwrap();
            }
            assert!(spill.active_file_count() > 0, "the groups spilled");
            assert!(buffers.allocated() > 0, "the groups hold a grant");
            // The deadline has passed when the next chunk comes.
            let mut pipeline = Pipeline::new(
                Box::new(Given(vec![input()].into_iter())),
                vec![Box::new(aggregate)],
                Box::new(ChunkCollector::new()),
            )
            .with_deadline(Some(std::time::Instant::now()));
            assert!(matches!(pipeline.execute(), Err(OperatorError::Timeout)));
            // The statement ends: its operators, then its spill manager.
            drop(pipeline);
            drop(spill);
            assert_eq!(
                buffers.allocated(),
                0,
                "the timed-out statement holds nothing"
            );
            assert_eq!(files(), 0, "and leaves no spill file");

            let (spill, context) = statement(1);
            let mut fresh = Pipeline::new(
                Box::new(Given(vec![input(), input()].into_iter())),
                vec![Box::new(
                    SpillableAggregatePushOperator::with_memory_context(
                        vec![0],
                        vec![AggregateExpr::count_star()],
                        context,
                    ),
                )],
                Box::new(ChunkCollector::new()),
            );
            fresh.execute().unwrap();
            let chunks = fresh
                .into_sink()
                .into_any()
                .downcast::<ChunkCollector>()
                .unwrap()
                .into_chunks();
            let expected: Vec<(i64, i64)> = keys.iter().map(|&key| (key, 2)).collect();
            assert_eq!(counted_groups(&chunks), expected);
            drop(chunks);
            drop(spill);
            assert_eq!(buffers.allocated(), 0);
            assert_eq!(files(), 0);
        }

        /// A grouping whose one group (key 7, a sum and a DISTINCT count) is
        /// spilled, with its spill manager and the group's spill file.
        fn spilled_seven(
            directory: &std::path::Path,
        ) -> (
            SpillableAggregatePushOperator,
            Arc<SpillManager>,
            std::path::PathBuf,
        ) {
            let manager = Arc::new(SpillManager::new(directory).unwrap());
            let mut aggregate = SpillableAggregatePushOperator::with_spilling(
                vec![0],
                vec![
                    AggregateExpr::sum(1),
                    AggregateExpr::count(1).with_distinct(),
                ],
                Arc::clone(&manager),
                usize::MAX,
            );
            aggregate
                .push(
                    create_two_column_chunk(&[7, 7, 7], &[10, 20, 20]),
                    &mut CollectorSink::new(),
                )
                .unwrap();
            let partitioned = aggregate.partitioned_groups.as_mut().unwrap();
            let partition = partitioned.partition_for(&[Value::Int64(7)]);
            partitioned.spill_partition(partition).unwrap();
            let mut files = std::fs::read_dir(directory).unwrap();
            let path = files.next().unwrap().unwrap().path();
            assert!(files.next().is_none(), "one spill file");
            (aggregate, manager, path)
        }

        /// A spill file cut short fails the reload of its groups, wherever the
        /// cut falls, without a panic; once the statement ends no file is left.
        #[test]
        fn a_cut_spill_file_fails_the_reload_and_leaves_no_file() {
            let whole = {
                let directory = tempfile::tempdir().unwrap();
                let (_aggregate, _manager, path) = spilled_seven(directory.path());
                std::fs::read(path).unwrap()
            };
            assert!(whole.len() > 16, "{} bytes", whole.len());
            // In the count, in a key's length, in the key, in the state, and the
            // last byte.
            let mut cuts = vec![0, 4, 8, 12, 20, whole.len() / 2, whole.len() - 1];
            cuts.sort_unstable();
            cuts.dedup();
            for cut in cuts {
                let directory = tempfile::tempdir().unwrap();
                let (mut aggregate, manager, path) = spilled_seven(directory.path());
                std::fs::write(&path, &whole[..cut]).unwrap();
                let reloaded = aggregate.push(
                    create_two_column_chunk(&[7], &[30]),
                    &mut CollectorSink::new(),
                );
                assert!(
                    reloaded.is_err(),
                    "a spill file cut at {cut} of {} bytes",
                    whole.len()
                );
                drop(aggregate);
                drop(manager);
                assert_eq!(
                    std::fs::read_dir(directory.path()).unwrap().count(),
                    0,
                    "cut at {cut}"
                );
            }
        }

        /// A spill file whose entry count claims more than it holds fails the
        /// reload of its groups, without a panic: the count is checked against
        /// the groups the partition spilled before anything is sized by it.
        #[test]
        fn a_spill_file_claiming_more_entries_than_it_holds_fails_the_reload() {
            let directory = tempfile::tempdir().unwrap();
            let (mut aggregate, _manager, path) = spilled_seven(directory.path());
            let mut damaged = std::fs::read(&path).unwrap();
            damaged[..8].copy_from_slice(&u64::MAX.to_le_bytes());
            std::fs::write(&path, damaged).unwrap();
            let reloaded = aggregate.push(
                create_two_column_chunk(&[7], &[30]),
                &mut CollectorSink::new(),
            );
            assert!(reloaded.is_err(), "a reload of a damaged count");
        }

        /// A SPARQL SUM or AVG, DISTINCT or not, that saw only unbound values
        /// spills and comes back as it was, and goes on from its next numbers as
        /// the unspilled one does.
        #[test]
        fn spill_empty_sparql_sums_and_averages_resume() {
            for base in [AggregateExpr::sum(0), AggregateExpr::avg(0)] {
                for distinct in [false, true] {
                    let mut expr = if distinct {
                        base.clone().with_distinct()
                    } else {
                        base.clone()
                    };
                    expr.rdf_literals = true;
                    let mut state = AggregateState::for_expr(&expr);
                    state.update(Some(Value::Null));
                    let mut restored = restore_spilled_accumulator(&state);
                    assert_eq!(
                        restored.finalize().unwrap(),
                        state.finalize().unwrap(),
                        "{expr:?}"
                    );
                    for value in [
                        Value::Int64(4),
                        Value::Null,
                        Value::Int64(4),
                        Value::Int64(6),
                    ] {
                        state.update(Some(value.clone()));
                        restored.update(Some(value));
                        assert_eq!(
                            restored.finalize().unwrap(),
                            state.finalize().unwrap(),
                            "{expr:?}"
                        );
                    }
                }
            }
        }
    }
}
