//! Unified buffer manager implementation.

use super::consumer::{ConsumerStats, MemoryConsumer, SpillCause};
use super::grant::{GRANT_STEP, GrantReleaser, MemoryGrant};
use super::region::MemoryRegion;
use super::stats::{BufferStats, PressureLevel};
use crate::memory::system::detect_memory;
use crate::utils::error::{LimitBound, LimitRefusal};
use parking_lot::RwLock;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

/// Configuration for the buffer manager.
#[derive(Debug, Clone)]
pub struct BufferManagerConfig {
    /// Total memory budget in bytes.
    pub budget: usize,
    /// Soft limit threshold (default: 70%).
    pub soft_limit_fraction: f64,
    /// Eviction threshold (default: 85%).
    pub evict_limit_fraction: f64,
    /// Hard limit threshold, where reservations are refused (default: 100%, the budget).
    pub hard_limit_fraction: f64,
    /// Enable background eviction thread.
    pub background_eviction: bool,
    /// Directory for spilling data to disk.
    pub spill_path: Option<PathBuf>,
}

impl BufferManagerConfig {
    /// The memory this process may use, in bytes: [`detect_memory`]'s figure (the smaller of
    /// the machine's memory and every limit set on the process, or
    /// [`FALLBACK_SYSTEM_MEMORY`](crate::memory::FALLBACK_SYSTEM_MEMORY) when nothing can be
    /// read).
    #[must_use]
    pub fn detect_system_memory() -> usize {
        detect_memory().bytes
    }

    /// Creates a config with the given budget.
    #[must_use]
    pub fn with_budget(budget: usize) -> Self {
        Self {
            budget,
            soft_limit_fraction: 0.70,
            evict_limit_fraction: 0.85,
            // The limit means what it says: reservations are refused at the budget itself,
            // and the levels below it evict and spill first.
            hard_limit_fraction: 1.0,
            background_eviction: false, // Disabled by default for simplicity
            spill_path: None,
        }
    }
}

impl Default for BufferManagerConfig {
    /// The default budget: [`DEFAULT_MEMORY_FRACTION`](crate::memory::DEFAULT_MEMORY_FRACTION)
    /// of the memory this process may use.
    fn default() -> Self {
        Self::with_budget(detect_memory().default_budget())
    }
}

/// The central unified buffer manager.
///
/// Manages memory allocation across all subsystems with pressure-aware
/// eviction and optional spilling support.
pub struct BufferManager {
    /// Configuration.
    config: BufferManagerConfig,
    /// Total allocated bytes.
    allocated: AtomicUsize,
    /// Per-region allocated bytes.
    region_allocated: [AtomicUsize; 4],
    /// Registered memory consumers, held weakly: each has an owner of its own
    /// (the database, a store, an operator's registration), so the registry
    /// keeps nothing alive and closes no cycle through what a consumer holds
    /// (Lesson 7). A dead entry is skipped, and swept at the next registration.
    consumers: RwLock<Vec<Weak<dyn MemoryConsumer>>>,
    /// Set of consumer names pinned to RAM via `TierOverride::ForceRam`.
    ///
    /// Phase 8g enforcement: any spill loop ([`Self::run_eviction_internal`],
    /// [`Self::spill_all`], [`Self::spill_consumer_by_name`]) skips consumers
    /// whose name is in this set. Populated by the engine at startup based on
    /// `Config.section_configs`.
    force_ram_consumers: RwLock<HashSet<String>>,
    /// Set of consumer names kept on disk via `TierOverride::ForceDisk`:
    /// [`Self::reload_eligible`] never brings them back.
    force_disk_consumers: RwLock<HashSet<String>>,
    /// Computed soft limit in bytes.
    soft_limit: usize,
    /// Computed eviction limit in bytes.
    evict_limit: usize,
    /// Computed hard limit in bytes.
    hard_limit: usize,
    /// The step its grants grow and shrink by (see [`grant_step`](Self::grant_step)).
    grant_step: usize,
    /// Shutdown flag.
    shutdown: AtomicBool,
}

/// The smallest grant a settle rounds to, and the smallest grant step.
const GRANT_FLOOR: usize = 4 << 10;

/// The grant step of a manager of `budget` bytes (see [`BufferManager::grant_step`]).
fn grant_step_of(budget: usize) -> usize {
    (budget / 64).clamp(GRANT_FLOOR, GRANT_STEP)
}

impl BufferManager {
    /// Creates a new buffer manager with the given configuration.
    #[must_use]
    pub fn new(config: BufferManagerConfig) -> Arc<Self> {
        // reason: limit fractions (0.0..1.0) of a positive usize are always valid positive usizes
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let soft_limit = (config.budget as f64 * config.soft_limit_fraction) as usize;
        // reason: limit fractions (0.0..1.0) of a positive usize are always valid positive usizes
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let evict_limit = (config.budget as f64 * config.evict_limit_fraction) as usize;
        // reason: limit fractions (0.0..1.0) of a positive usize are always valid positive usizes
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let hard_limit = (config.budget as f64 * config.hard_limit_fraction) as usize;
        let grant_step = grant_step_of(config.budget);

        Arc::new(Self {
            config,
            allocated: AtomicUsize::new(0),
            region_allocated: [
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
            ],
            consumers: RwLock::new(Vec::new()),
            force_ram_consumers: RwLock::new(HashSet::new()),
            force_disk_consumers: RwLock::new(HashSet::new()),
            soft_limit,
            evict_limit,
            hard_limit,
            grant_step,
            shutdown: AtomicBool::new(false),
        })
    }

    /// Creates a buffer manager with default configuration.
    #[must_use]
    pub fn with_defaults() -> Arc<Self> {
        Self::new(BufferManagerConfig::default())
    }

    /// Creates a buffer manager with a specific budget.
    #[must_use]
    pub fn with_budget(budget: usize) -> Arc<Self> {
        Self::new(BufferManagerConfig::with_budget(budget))
    }

    /// Attempts to allocate memory for the given region.
    ///
    /// Returns `None` if allocation would exceed the hard limit after
    /// eviction attempts.
    pub fn try_allocate(
        self: &Arc<Self>,
        size: usize,
        region: MemoryRegion,
    ) -> Option<MemoryGrant> {
        // An impossible request cannot benefit from eviction.
        if size > self.hard_limit {
            return None;
        }
        if !self.reserve_bytes(size) {
            self.run_eviction_cycle(true);
            if !self.reserve_bytes(size) {
                return None;
            }
        }

        self.region_allocated[region.index()].fetch_add(size, Ordering::Relaxed);

        // Check pressure and potentially trigger background eviction
        self.check_pressure();

        Some(MemoryGrant::new(
            Arc::clone(self) as Arc<dyn GrantReleaser>,
            size,
            region,
        ))
    }

    /// An empty grant of `region`, for a part to grow with [`MemoryGrant::try_grow`].
    #[must_use]
    pub fn empty_grant(self: &Arc<Self>, region: MemoryRegion) -> MemoryGrant {
        MemoryGrant::new(Arc::clone(self) as Arc<dyn GrantReleaser>, 0, region)
    }

    /// A grant of `size` of `region`, after making what room it could, for work that asks for its
    /// estimate before it begins.
    ///
    /// # Errors
    ///
    /// The memory limit's refusal (`GRAFEO-S001`); nothing is reserved. As with
    /// [`make_room`](Self::make_room), the caller holds no store lock.
    pub fn reserve(
        self: &Arc<Self>,
        size: usize,
        region: MemoryRegion,
    ) -> Result<MemoryGrant, LimitRefusal> {
        let mut grant = self.empty_grant(region);
        if grant.try_grow(size) || (self.make_room(size) && grant.try_grow(size)) {
            Ok(grant)
        } else {
            Err(self.refusal(LimitBound::MemoryLimit, size))
        }
    }

    /// A grant of `size` whatever the limit, for memory that is held already or must be
    /// (a cold chunk at load, replay).
    #[must_use]
    pub fn reserve_forced(self: &Arc<Self>, size: usize, region: MemoryRegion) -> MemoryGrant {
        self.reserve_forced_raw(size, region);
        MemoryGrant::new(Arc::clone(self) as Arc<dyn GrantReleaser>, size, region)
    }

    /// Brings `grant` (an empty one of `region` from this manager when it is `None`) to cover
    /// `counted` bytes whatever the limit, for memory a part holds already (a commit's, a read's,
    /// a load's): to [`settled_size`](Self::settled_size). A compare while the grant is within
    /// its bound; an atomic only when it crosses one.
    pub fn settle_forced(
        self: &Arc<Self>,
        grant: &mut Option<MemoryGrant>,
        region: MemoryRegion,
        counted: usize,
    ) {
        let held = grant.as_ref().map_or(0, MemoryGrant::size);
        let size = self.settled_size(held, counted);
        if size > held {
            grant
                .get_or_insert_with(|| self.empty_grant(region))
                .grow_forced(size - held);
        } else if size < held
            && let Some(grant) = grant.as_mut()
        {
            grant.shrink(held - size);
        }
    }

    /// The size a grant of `held` bytes settles to for `counted` bytes (see
    /// [`settle_forced`](Self::settle_forced)): [`grant_size`](Self::grant_size) of `counted`
    /// when it is short. Otherwise it keeps what it holds, unless the count is below one step
    /// and the grant holds more than the rounding of twice its rounding (or of 8 KiB), when it
    /// shrinks to the rounding, or the count is larger and the grant holds two steps past it,
    /// when it shrinks to the step at or above `counted` plus one step. So a count that moves
    /// back and forth across a boundary does not settle on every call. Below one step a grant
    /// holds at most the rounding of twice its rounding (twice it at a step that is a power of
    /// two, up to two steps otherwise), above it less than two steps past `counted`.
    #[must_use]
    pub fn settled_size(&self, held: usize, counted: usize) -> usize {
        let step = self.grant_step;
        if held < counted {
            self.grant_size(counted)
        } else if counted < step {
            let rounded = self.grant_size(counted);
            // The rounding of twice the rounding, not twice it: at a step that is no power of
            // two an admit's want rounds up to the step, and must not shrink back at the settle.
            if held > self.grant_size(2 * rounded.max(GRANT_FLOOR)) {
                rounded
            } else {
                held
            }
        } else if held - counted >= 2 * step {
            self.grant_size(counted.saturating_add(step))
        } else {
            held
        }
    }

    /// The size a grant of `bytes` rounds up to: nothing for nothing; below one
    /// [`grant_step`](Self::grant_step), the next power of two, at least 4 KiB and at most the
    /// step, so a small holder takes at most twice what it counts (or 4 KiB); from one step up,
    /// the next multiple of the step, so a large one takes less than a step more. Saturating.
    #[must_use]
    pub fn grant_size(&self, bytes: usize) -> usize {
        Self::grant_size_by(self.grant_step, bytes)
    }

    /// [`grant_size`](Self::grant_size) under grants that grow by `step` bytes instead of this
    /// manager's step: the same rule for a holder with a smaller step of its own (a statement
    /// under a small query memory limit). A step below the 4 KiB floor rounds to the step. The
    /// step is never 0 (a statement's is at least 1); at 0 every grant would saturate.
    #[must_use]
    pub fn grant_size_by(step: usize, bytes: usize) -> usize {
        debug_assert!(step > 0, "a grant step is never 0");
        match bytes {
            0 => 0,
            small if small < step => small.next_power_of_two().max(GRANT_FLOOR).min(step),
            large => large.checked_next_multiple_of(step).unwrap_or(usize::MAX),
        }
    }

    /// Runs the eviction cycle until `needed` more bytes fit under the hard limit, or until a
    /// pass leaves the reserved bytes no lower (it freed nothing, or what it reports freed
    /// was not given back); whether they fit. A pass's eviction asks each consumer for at most
    /// half of what it holds (a spill after it may free more), so it may take several. Consumers
    /// take their own locks while they evict or spill, so a caller holds no store lock.
    pub fn make_room(&self, needed: usize) -> bool {
        let mut allocated = self.allocated.load(Ordering::Relaxed);
        loop {
            let over = allocated
                .saturating_add(needed)
                .saturating_sub(self.hard_limit);
            if over == 0 {
                return true;
            }
            let freed = self.run_eviction_internal(over);
            let now = self.allocated.load(Ordering::Relaxed);
            if freed == 0 || now >= allocated {
                return false;
            }
            allocated = now;
        }
    }

    /// The line past which reservations are refused.
    #[must_use]
    pub fn hard_limit(&self) -> usize {
        self.hard_limit
    }

    /// The step the grants of what it counts grow and shrink by: a 64th of
    /// the budget, from 4 KiB to [`GRANT_STEP`] (1 MiB). A small limit
    /// keeps small steps, so the grants' rounding does not eat it; the
    /// default budget's step is 1 MiB.
    #[must_use]
    pub fn grant_step(&self) -> usize {
        self.grant_step
    }

    /// The refusal of `requested` more bytes against `bound`, with this moment's figures: the
    /// bytes reserved and the budget.
    #[must_use]
    pub fn refusal(&self, bound: LimitBound, requested: usize) -> LimitRefusal {
        let bytes = |value: usize| u64::try_from(value).unwrap_or(u64::MAX);
        LimitRefusal::Memory {
            bound,
            requested: bytes(requested),
            used: bytes(self.allocated.load(Ordering::Relaxed)),
            limit: bytes(self.config.budget),
            detail: None,
        }
    }

    /// Reserves bytes without separating the limit check from the increment.
    fn reserve_bytes(&self, size: usize) -> bool {
        self.allocated
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current
                    .checked_add(size)
                    .filter(|next| *next <= self.hard_limit)
            })
            .is_ok()
    }

    /// Returns the current pressure level.
    #[must_use]
    pub fn pressure_level(&self) -> PressureLevel {
        let current = self.allocated.load(Ordering::Relaxed);
        self.compute_pressure_level(current)
    }

    /// The statistics of each registered consumer, in registration order:
    /// what it reports holding, its region and priority, and whether it can
    /// spill or evict. Asks each consumer for its usage.
    #[must_use]
    pub fn consumer_stats(&self) -> Vec<ConsumerStats> {
        self.live_consumers()
            .iter()
            .map(|consumer| ConsumerStats::from_consumer(consumer.as_ref()))
            .collect()
    }

    /// Returns current buffer statistics.
    #[must_use]
    pub fn stats(&self) -> BufferStats {
        let total_allocated = self.allocated.load(Ordering::Relaxed);
        BufferStats {
            budget: self.config.budget,
            total_allocated,
            region_allocated: [
                self.region_allocated[0].load(Ordering::Relaxed),
                self.region_allocated[1].load(Ordering::Relaxed),
                self.region_allocated[2].load(Ordering::Relaxed),
                self.region_allocated[3].load(Ordering::Relaxed),
            ],
            pressure_level: self.compute_pressure_level(total_allocated),
            consumer_count: self.live_consumers().len(),
        }
    }

    /// Registers a memory consumer for eviction callbacks, held weakly: the
    /// caller keeps it alive (its owner holds the `Arc`), and it leaves the
    /// registry when it drops. Sweeps the entries whose consumer dropped.
    ///
    /// A consumer only the registry would hold (a temporary `Arc`) drops at
    /// once and is never asked to evict: a release build registers nothing,
    /// and a debug build panics on it.
    pub fn register_consumer(&self, consumer: Arc<dyn MemoryConsumer>) {
        debug_assert!(
            Arc::strong_count(&consumer) > 1,
            "consumer {} has no owner but the registry: it would drop at once",
            consumer.name()
        );
        let mut consumers = self.consumers.write();
        consumers.retain(|weak| weak.strong_count() > 0);
        consumers.push(Arc::downgrade(&consumer));
    }

    /// The registered consumers still alive, each held for the caller's walk.
    fn live_consumers(&self) -> Vec<Arc<dyn MemoryConsumer>> {
        self.consumers
            .read()
            .iter()
            .filter_map(Weak::upgrade)
            .collect()
    }

    /// Unregisters a memory consumer by name.
    pub fn unregister_consumer(&self, name: &str) {
        self.consumers
            .write()
            .retain(|weak| weak.upgrade().is_some_and(|c| c.name() != name));
        // Also drop any ForceRam pin so re-registering with a different
        // tier doesn't carry over stale state.
        self.force_ram_consumers.write().remove(name);
        self.force_disk_consumers.write().remove(name);
    }

    /// Keeps a consumer on disk via [`crate::storage::TierOverride::ForceDisk`]:
    /// [`Self::reload_eligible`] skips it. Idempotent.
    pub fn mark_force_disk(&self, name: &str) {
        self.force_disk_consumers.write().insert(name.to_string());
    }

    /// Returns `true` if a consumer is kept on disk via ForceDisk.
    #[must_use]
    pub fn is_force_disk(&self, name: &str) -> bool {
        self.force_disk_consumers.read().contains(name)
    }

    /// Pins a consumer to RAM via [`crate::storage::TierOverride::ForceRam`].
    ///
    /// After this call, no spill loop in the buffer manager will spill the
    /// consumer with the given name. Allocation pressure that would otherwise
    /// have spilled this consumer instead falls through to other consumers,
    /// or fails if no other spillable consumer can free enough.
    ///
    /// Idempotent: calling twice with the same name is a no-op.
    pub fn mark_force_ram(&self, name: &str) {
        self.force_ram_consumers.write().insert(name.to_string());
    }

    /// Removes the [`crate::storage::TierOverride::ForceRam`] pin from a
    /// consumer (Phase 8g). After this call, the consumer participates in
    /// spill again like any other.
    pub fn clear_force_ram(&self, name: &str) {
        self.force_ram_consumers.write().remove(name);
    }

    /// Returns `true` if a consumer is currently pinned via ForceRam.
    #[must_use]
    pub fn is_force_ram(&self, name: &str) -> bool {
        self.force_ram_consumers.read().contains(name)
    }

    /// Forces eviction to reach the target usage.
    ///
    /// Returns the number of bytes actually freed.
    pub fn evict_to_target(&self, target_bytes: usize) -> usize {
        let current = self.allocated.load(Ordering::Relaxed);
        if current <= target_bytes {
            return 0;
        }

        let to_free = current - target_bytes;
        self.run_eviction_internal(to_free)
    }

    /// Spills all consumers that support it, regardless of memory pressure.
    ///
    /// Used when `TierOverride::ForceDisk` is configured. Returns total bytes freed.
    /// Consumers pinned via [`Self::mark_force_ram`] are skipped.
    pub fn spill_all(&self) -> usize {
        let consumers = self.live_consumers();
        let force_ram = self.force_ram_consumers.read();
        let mut total_freed = 0;
        for consumer in &consumers {
            if force_ram.contains(consumer.name()) {
                continue;
            }
            if consumer.can_spill()
                && let Ok(freed) = consumer.spill_for(usize::MAX, SpillCause::Explicit)
            {
                total_freed += freed;
            }
        }
        total_freed
    }

    /// Spills all consumers whose [`MemoryConsumer::name`] equals `name`.
    ///
    /// Used for targeted [`crate::storage::TierOverride::ForceDisk`] enforcement
    /// at database open: each section type configured as `ForceDisk` triggers a
    /// spill on its matching consumer only, leaving other consumers untouched.
    ///
    /// Best-effort: a failure on one consumer does not stop the others. Returns
    /// total bytes freed across all matching consumers.
    ///
    /// If `name` is pinned via [`Self::mark_force_ram`], this call is a no-op
    /// and returns `0`. The pin is honored even on explicit-by-name spill
    /// requests: `ForceRam` is a hard contract.
    pub fn spill_consumer_by_name(&self, name: &str) -> usize {
        if self.is_force_ram(name) {
            #[cfg(feature = "tracing")]
            tracing::debug!(
                target: "grafeo::buffer",
                consumer = name,
                "spill skipped: consumer pinned ForceRam"
            );
            return 0;
        }
        let consumers = self.live_consumers();
        let mut total_freed = 0;
        for consumer in &consumers {
            if consumer.name() == name
                && consumer.can_spill()
                && let Ok(freed) = consumer.spill_for(usize::MAX, SpillCause::Explicit)
            {
                total_freed += freed;
            }
        }
        #[cfg(feature = "tracing")]
        tracing::info!(
            target: "grafeo::buffer",
            consumer = name,
            freed_bytes = total_freed,
            "tier transition: spill"
        );
        total_freed
    }

    /// Reloads OnDisk consumers back into RAM, in priority order (highest
    /// priority first), as long as projected usage stays below
    /// `target_fraction` of the budget.
    ///
    /// Phase 9a: closes the loop on the spill / reload lifecycle. Today
    /// consumers spill on memory pressure and stay OnDisk forever; this
    /// method gives users (or a future background thread) an explicit
    /// trigger to bring spilled state back into RAM after pressure drops.
    ///
    /// The walk visits consumers whose
    /// [`MemoryConsumer::current_tier`] is
    /// [`super::tiered::StorageTier::OnDisk`], except those kept there by
    /// [`Self::mark_force_disk`], and calls
    /// [`MemoryConsumer::reload`] on each. After each reload, if current
    /// allocation exceeds `target_fraction * budget`, the loop stops and
    /// leaves remaining consumers on disk. `reload()` errors are
    /// logged-and-skipped: the operation is best-effort.
    ///
    /// Returns the number of consumers successfully reloaded.
    ///
    /// `target_fraction` is clamped to `[0.0, 1.0]`. A value of 0.7 means
    /// "stop bringing things back when we'd hit 70% of the budget" —
    /// matching the soft-limit threshold default.
    pub fn reload_eligible(&self, target_fraction: f64) -> usize {
        let target_fraction = target_fraction.clamp(0.0, 1.0);
        // reason: target byte count from a bounded fraction is non-negative and bounded by budget
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let target_bytes = (self.config.budget as f64 * target_fraction) as usize;

        let candidates: Vec<Arc<dyn MemoryConsumer>> = {
            let force_disk = self.force_disk_consumers.read();
            let mut out: Vec<_> = self
                .live_consumers()
                .into_iter()
                .filter(|c| {
                    c.current_tier() == super::tiered::StorageTier::OnDisk
                        && !force_disk.contains(c.name())
                })
                .collect();
            // Highest priority first: graph storage > active txn > index > query cache.
            crate::utils::sorting::sort_rarely_by(&mut out, |a, b| {
                b.eviction_priority().cmp(&a.eviction_priority())
            });
            out
        };

        let mut reloaded = 0;
        for consumer in candidates {
            let current = self.allocated.load(Ordering::Relaxed);
            if current >= target_bytes {
                break;
            }
            match consumer.reload() {
                Ok(()) => {
                    #[cfg(feature = "tracing")]
                    tracing::info!(
                        target: "grafeo::buffer",
                        consumer = consumer.name(),
                        "tier transition: reload"
                    );
                    reloaded += 1;
                }
                Err(_e) => {
                    #[cfg(feature = "tracing")]
                    tracing::warn!(
                        target: "grafeo::buffer",
                        consumer = consumer.name(),
                        error = %_e,
                        "tier reload failed"
                    );
                    continue;
                }
            }
        }
        #[cfg(feature = "tracing")]
        tracing::debug!(
            target: "grafeo::buffer",
            reloaded_count = reloaded,
            target_fraction = target_fraction,
            "reload_eligible cycle complete"
        );
        reloaded
    }

    /// Returns the current tier reported by each registered consumer that
    /// wraps a section.
    ///
    /// Tier is sourced from [`MemoryConsumer::current_tier`]. Consumers whose
    /// names don't follow the `"section:<TypeName>"` convention are skipped
    /// (e.g. CDC, overlay).
    #[must_use]
    pub fn snapshot_consumer_tiers(&self) -> Vec<(String, super::tiered::StorageTier)> {
        let consumers = self.live_consumers();
        consumers
            .iter()
            .filter_map(|c| {
                let name = c.name();
                if !name.starts_with("section:") {
                    return None;
                }
                Some((name.to_string(), c.current_tier()))
            })
            .collect()
    }

    /// Returns the configuration.
    #[must_use]
    pub fn config(&self) -> &BufferManagerConfig {
        &self.config
    }

    /// Returns the memory budget.
    #[must_use]
    pub fn budget(&self) -> usize {
        self.config.budget
    }

    /// Returns currently allocated bytes.
    #[must_use]
    pub fn allocated(&self) -> usize {
        self.allocated.load(Ordering::Relaxed)
    }

    /// Returns available bytes.
    #[must_use]
    pub fn available(&self) -> usize {
        self.config
            .budget
            .saturating_sub(self.allocated.load(Ordering::Relaxed))
    }

    /// Shuts down the buffer manager.
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Relaxed);
    }

    // === Internal methods ===

    fn compute_pressure_level(&self, current: usize) -> PressureLevel {
        if current >= self.hard_limit {
            PressureLevel::Critical
        } else if current >= self.evict_limit {
            PressureLevel::High
        } else if current >= self.soft_limit {
            PressureLevel::Moderate
        } else {
            PressureLevel::Normal
        }
    }

    fn check_pressure(&self) {
        let level = self.pressure_level();
        if level.requires_eviction() {
            // In a more complete implementation, this would signal
            // a background thread. For now, do synchronous eviction.
            let aggressive = level >= PressureLevel::High;
            self.run_eviction_cycle(aggressive);
        }
    }

    fn run_eviction_cycle(&self, aggressive: bool) -> usize {
        let target = if aggressive {
            self.soft_limit
        } else {
            self.evict_limit
        };

        let current = self.allocated.load(Ordering::Relaxed);
        if current <= target {
            return 0;
        }

        let to_free = current - target;
        self.run_eviction_internal(to_free)
    }

    fn run_eviction_internal(&self, to_free: usize) -> usize {
        let consumers = self.live_consumers();
        let force_ram = self.force_ram_consumers.read();

        // Sort consumers by priority (lowest first = evict first)
        let mut sorted: Vec<_> = consumers.iter().collect();
        crate::utils::sorting::sort_rarely_by(&mut sorted, |a, b| {
            a.eviction_priority().cmp(&b.eviction_priority())
        });

        let mut total_freed = 0;
        for consumer in &sorted {
            if total_freed >= to_free {
                break;
            }

            // Phase 8g: respect ForceRam pin even on the evict path.
            // evict() is typically a no-op for these consumers anyway,
            // but skipping is the principled choice.
            if force_ram.contains(consumer.name()) {
                continue;
            }
            // A consumer that cannot evict reports what it holds and frees nothing here.
            if !consumer.can_evict() {
                continue;
            }

            let remaining = to_free - total_freed;
            let consumer_usage = consumer.memory_usage();

            // Ask consumer to evict up to half its usage or remaining needed
            let target_evict = remaining.min(consumer_usage / 2);
            if target_evict > 0 {
                let freed = consumer.evict(target_evict);
                total_freed += freed;
            }
        }

        // If eviction was not enough, try spilling to disk for consumers
        // that support it (e.g., vector indexes with mmap storage).
        // Phase 8g: ForceRam consumers are skipped here too — that's the
        // hard contract ("never move me to disk").
        if total_freed < to_free {
            for consumer in &sorted {
                if total_freed >= to_free {
                    break;
                }
                if force_ram.contains(consumer.name()) {
                    continue;
                }
                // A consumer that can free nothing under pressure is not
                // asked (its spill would write and free nothing).
                if !consumer.can_spill() {
                    continue;
                }
                let remaining = to_free - total_freed;
                match consumer.spill_for(remaining, SpillCause::Pressure) {
                    Ok(freed) => total_freed += freed,
                    Err(_) => continue,
                }
            }
        }

        total_freed
    }
}

impl GrantReleaser for BufferManager {
    fn release(&self, size: usize, region: MemoryRegion) {
        self.allocated.fetch_sub(size, Ordering::Relaxed);
        self.region_allocated[region.index()].fetch_sub(size, Ordering::Relaxed);
    }

    fn try_allocate_raw(&self, size: usize, region: MemoryRegion) -> bool {
        if size > self.hard_limit {
            return false;
        }
        if !self.reserve_bytes(size) {
            self.run_eviction_cycle(true);
            if !self.reserve_bytes(size) {
                return false;
            }
        }

        self.region_allocated[region.index()].fetch_add(size, Ordering::Relaxed);
        true
    }

    fn try_reserve_raw(&self, size: usize, region: MemoryRegion) -> bool {
        if !self.reserve_bytes(size) {
            return false;
        }
        self.region_allocated[region.index()].fetch_add(size, Ordering::Relaxed);
        true
    }

    fn reserve_forced_raw(&self, size: usize, region: MemoryRegion) {
        self.allocated.fetch_add(size, Ordering::Relaxed);
        self.region_allocated[region.index()].fetch_add(size, Ordering::Relaxed);
    }
}

impl Drop for BufferManager {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grant step is a 64th of the budget, from 4 KiB to 1 MiB.
    #[test]
    fn the_grant_step_follows_the_budget() {
        assert_eq!(BufferManager::with_budget(64 << 20).grant_step(), 1 << 20);
        assert_eq!(BufferManager::with_budget(1 << 30).grant_step(), GRANT_STEP);
        assert_eq!(BufferManager::with_budget(4 << 20).grant_step(), 64 << 10);
        assert_eq!(BufferManager::with_budget(64 << 10).grant_step(), 4 << 10);
        assert_eq!(BufferManager::with_budget(1).grant_step(), 4 << 10);
    }

    /// A forced settle grows and shrinks by the manager's step from one step up.
    #[test]
    fn a_forced_settle_keeps_to_the_managers_step() {
        let manager = BufferManager::with_budget(4 << 20);
        let step = manager.grant_step();
        let mut grant = None;
        manager.settle_forced(&mut grant, MemoryRegion::GraphStorage, 1);
        assert_eq!(grant.as_ref().map(MemoryGrant::size), Some(4 << 10));
        manager.settle_forced(&mut grant, MemoryRegion::GraphStorage, 5 * step);
        assert_eq!(grant.as_ref().map(MemoryGrant::size), Some(5 * step));
        manager.settle_forced(&mut grant, MemoryRegion::GraphStorage, step);
        assert_eq!(grant.as_ref().map(MemoryGrant::size), Some(2 * step));
    }

    /// The size a forced settle of `counted` bytes grows an empty grant to.
    fn settled(manager: &Arc<BufferManager>, counted: usize) -> usize {
        let mut grant = None;
        manager.settle_forced(&mut grant, MemoryRegion::GraphStorage, counted);
        grant.as_ref().map_or(0, MemoryGrant::size)
    }

    /// Below one step a grant rounds to the next power of two, at least 4 KiB (at most the
    /// step); from one step up, to the next multiple of the step.
    #[test]
    fn a_small_grant_rounds_to_a_power_of_two() {
        let manager = BufferManager::with_budget(64 << 20);
        let step = manager.grant_step();
        assert_eq!(step, 1 << 20);
        for (counted, size) in [
            (0, 0),
            (1, 4 << 10),
            (4 << 10, 4 << 10),
            ((4 << 10) + 1, 8 << 10),
            (step - 1, step),
            (step, step),
            (step + 1, 2 * step),
        ] {
            assert_eq!(settled(&manager, counted), size, "{counted} bytes counted");
        }
        // A step that is not a power of two caps the rounding below it.
        let manager = BufferManager::with_budget(3 << 20);
        let step = manager.grant_step();
        assert_eq!(step, 48 << 10);
        assert_eq!(settled(&manager, step - 1), step);
        assert_eq!(settled(&manager, (32 << 10) + 1), step);
        assert_eq!(settled(&manager, step + 1), 2 * step);
        assert_eq!(manager.grant_size(usize::MAX), usize::MAX, "it saturates");
    }

    /// The rule at a step of the caller's: a step below the 4 KiB floor rounds to the step (it
    /// does not panic), and one that is no power of two caps the rounding below it.
    #[test]
    fn the_grant_rule_runs_at_any_step() {
        for (step, bytes, size) in [
            (1, 1, 1),
            (1, 5, 5),
            (1000, 1, 1000),
            (1000, 999, 1000),
            (1000, 1001, 2000),
            (15_625, 10_000, 15_625),
            (15_625, 4_000, 4 << 10),
            (16 << 10, 17 << 10, 32 << 10),
            (16 << 10, 33 << 10, 48 << 10),
        ] {
            assert_eq!(
                BufferManager::grant_size_by(step, bytes),
                size,
                "{bytes} bytes at a step of {step}"
            );
        }
    }

    /// A small grant shrinks only once it holds more than the rounding of twice its rounded
    /// size, so counts that go back and forth across a boundary settle a bounded number of
    /// times, at a step that is a power of two and at one that is not.
    #[test]
    fn a_small_grant_shrinks_with_hysteresis() {
        let size = |grant: &Option<MemoryGrant>| grant.as_ref().map_or(0, MemoryGrant::size);
        // A step that is a power of two (1 MiB), and one that is not (48 KiB): across the
        // largest power of two below it and the step, a count settles a bounded number of times.
        for budget in [64 << 20, 3 << 20] {
            let manager = BufferManager::with_budget(budget);
            let step = manager.grant_step();
            let mut grant = None;
            for (low, high) in [
                (8 << 10, (8 << 10) + 1),
                ((4 << 10) - 1, (4 << 10) + 1),
                (step, step + 1),
                (step - 1, step + 1),
                (30 << 10, 49 << 10),
                (28 << 10, 56 << 10),
            ] {
                let mut changes = 0;
                let mut last = size(&grant);
                for round in 0..100 {
                    let counted = if round % 2 == 0 { high } else { low };
                    manager.settle_forced(&mut grant, MemoryRegion::GraphStorage, counted);
                    assert!(size(&grant) >= counted, "{counted} bytes covered");
                    if size(&grant) != last {
                        changes += 1;
                        last = size(&grant);
                    }
                }
                assert!(
                    changes <= 2,
                    "{low} and {high} at a {step}-byte step: {changes} settles moved the grant"
                );
            }
            drop(grant);
        }
        let manager = BufferManager::with_budget(64 << 20);
        let step = manager.grant_step();
        // Held at twice the rounded size, a grant stays; past it, it shrinks to that size.
        let mut grant = None;
        manager.settle_forced(&mut grant, MemoryRegion::GraphStorage, 64 << 10);
        manager.settle_forced(&mut grant, MemoryRegion::GraphStorage, 32 << 10);
        assert_eq!(size(&grant), 64 << 10);
        manager.settle_forced(&mut grant, MemoryRegion::GraphStorage, 16 << 10);
        assert_eq!(size(&grant), 16 << 10);
        // A large grant whose count falls below a step shrinks to the small rounding.
        manager.settle_forced(&mut grant, MemoryRegion::GraphStorage, 5 * step);
        manager.settle_forced(&mut grant, MemoryRegion::GraphStorage, 1);
        assert_eq!(size(&grant), 4 << 10);
        manager.settle_forced(&mut grant, MemoryRegion::GraphStorage, 0);
        assert_eq!(size(&grant), 4 << 10, "the 4 KiB floor stays held at 0");
        drop(grant);
        assert_eq!(manager.stats().total_allocated, 0);
    }

    use crate::memory::buffer::consumer::priorities;
    use std::sync::atomic::AtomicUsize;

    struct TestConsumer {
        name: String,
        usage: AtomicUsize,
        priority: u8,
        region: MemoryRegion,
        evicted: AtomicUsize,
    }

    impl TestConsumer {
        fn new(name: &str, usage: usize, priority: u8, region: MemoryRegion) -> Arc<Self> {
            Arc::new(Self {
                name: name.to_string(),
                usage: AtomicUsize::new(usage),
                priority,
                region,
                evicted: AtomicUsize::new(0),
            })
        }
    }

    impl MemoryConsumer for TestConsumer {
        fn name(&self) -> &str {
            &self.name
        }

        fn memory_usage(&self) -> usize {
            self.usage.load(Ordering::Relaxed)
        }

        fn eviction_priority(&self) -> u8 {
            self.priority
        }

        fn region(&self) -> MemoryRegion {
            self.region
        }

        fn evict(&self, target_bytes: usize) -> usize {
            let current = self.usage.load(Ordering::Relaxed);
            let to_evict = target_bytes.min(current);
            self.usage.fetch_sub(to_evict, Ordering::Relaxed);
            self.evicted.fetch_add(to_evict, Ordering::Relaxed);
            to_evict
        }

        fn can_evict(&self) -> bool {
            true
        }

        fn current_tier(&self) -> super::super::tiered::StorageTier {
            if self.memory_usage() == 0 {
                super::super::tiered::StorageTier::Uninitialized
            } else {
                super::super::tiered::StorageTier::InMemory
            }
        }
    }

    #[test]
    fn test_basic_allocation() {
        let config = BufferManagerConfig {
            budget: 1024 * 1024, // 1MB
            ..Default::default()
        };
        let manager = BufferManager::new(config);

        let grant = manager.try_allocate(1024, MemoryRegion::ExecutionBuffers);
        assert!(grant.is_some());
        assert_eq!(manager.stats().total_allocated, 1024);
    }

    #[test]
    fn test_grant_raii_release() {
        let config = BufferManagerConfig {
            budget: 1024,
            ..Default::default()
        };
        let manager = BufferManager::new(config);

        {
            let _grant = manager.try_allocate(512, MemoryRegion::ExecutionBuffers);
            assert_eq!(manager.stats().total_allocated, 512);
        }

        // Grant dropped, memory should be released
        assert_eq!(manager.stats().total_allocated, 0);
    }

    #[test]
    fn test_pressure_levels() {
        let config = BufferManagerConfig {
            budget: 1000,
            soft_limit_fraction: 0.70,
            evict_limit_fraction: 0.85,
            hard_limit_fraction: 0.95,
            background_eviction: false,
            spill_path: None,
        };
        let manager = BufferManager::new(config);

        assert_eq!(manager.pressure_level(), PressureLevel::Normal);

        // Allocate to 70% (soft limit)
        let _g1 = manager.try_allocate(700, MemoryRegion::ExecutionBuffers);
        assert_eq!(manager.pressure_level(), PressureLevel::Moderate);

        // Allocate to 85% (evict limit)
        let _g2 = manager.try_allocate(150, MemoryRegion::ExecutionBuffers);
        assert_eq!(manager.pressure_level(), PressureLevel::High);

        // Note: Can't easily test Critical without blocking
    }

    #[test]
    fn test_region_tracking() {
        let config = BufferManagerConfig {
            budget: 10000,
            ..Default::default()
        };
        let manager = BufferManager::new(config);

        let _g1 = manager.try_allocate(100, MemoryRegion::GraphStorage);
        let _g2 = manager.try_allocate(200, MemoryRegion::IndexBuffers);
        let _g3 = manager.try_allocate(300, MemoryRegion::ExecutionBuffers);

        let stats = manager.stats();
        assert_eq!(stats.region_usage(MemoryRegion::GraphStorage), 100);
        assert_eq!(stats.region_usage(MemoryRegion::IndexBuffers), 200);
        assert_eq!(stats.region_usage(MemoryRegion::ExecutionBuffers), 300);
        assert_eq!(stats.total_allocated, 600);
    }

    /// The registry holds its consumers weakly: one its owner dropped is not kept alive, is
    /// skipped by eviction, which frees from the others, and leaves the list at the next
    /// registration.
    #[test]
    fn a_dropped_consumer_leaves_the_registry() {
        let manager = BufferManager::with_budget(10_000);
        manager.allocated.store(4_000, Ordering::Relaxed);
        let kept = TestConsumer::new("kept", 2_000, 10, MemoryRegion::IndexBuffers);
        let dropped = TestConsumer::new("dropped", 2_000, 0, MemoryRegion::IndexBuffers);
        manager.register_consumer(Arc::clone(&kept) as Arc<dyn MemoryConsumer>);
        manager.register_consumer(Arc::clone(&dropped) as Arc<dyn MemoryConsumer>);
        let gone = Arc::downgrade(&dropped);
        drop(dropped);
        assert!(gone.upgrade().is_none(), "the registry kept it alive");
        assert_eq!(
            manager.stats().consumer_count,
            1,
            "only the live one counts"
        );

        assert!(manager.evict_to_target(3_000) > 0);
        assert!(
            kept.evicted.load(Ordering::Relaxed) > 0,
            "eviction frees from the live consumer"
        );

        let another = TestConsumer::new("another", 0, 5, MemoryRegion::IndexBuffers);
        manager.register_consumer(Arc::clone(&another) as Arc<dyn MemoryConsumer>);
        assert_eq!(
            manager.consumers.read().len(),
            2,
            "the registration swept the dead entry"
        );
    }

    #[test]
    fn test_consumer_registration() {
        let manager = BufferManager::with_budget(10000);

        let consumer = TestConsumer::new(
            "test",
            1000,
            priorities::INDEX_BUFFERS,
            MemoryRegion::IndexBuffers,
        );

        // The test owns it: the registry holds it weakly.
        manager.register_consumer(Arc::clone(&consumer) as Arc<dyn MemoryConsumer>);
        assert_eq!(manager.stats().consumer_count, 1);

        manager.unregister_consumer("test");
        assert_eq!(manager.stats().consumer_count, 0);
    }

    #[test]
    fn test_eviction_ordering() {
        let manager = BufferManager::with_budget(10000);

        // Low priority consumer (evict first)
        let low_priority = TestConsumer::new(
            "low",
            500,
            priorities::SPILL_STAGING,
            MemoryRegion::SpillStaging,
        );

        // High priority consumer (evict last)
        let high_priority = TestConsumer::new(
            "high",
            500,
            priorities::ACTIVE_TRANSACTION,
            MemoryRegion::ExecutionBuffers,
        );

        manager.register_consumer(Arc::clone(&low_priority) as Arc<dyn MemoryConsumer>);
        manager.register_consumer(Arc::clone(&high_priority) as Arc<dyn MemoryConsumer>);

        // Manually set allocated to simulate memory usage
        // (consumers track their own usage separately from manager's allocation tracking)
        manager.allocated.store(1000, Ordering::Relaxed);

        // Request eviction to target 700 (need to free 300 bytes)
        let freed = manager.evict_to_target(700);

        // Low priority should be evicted first (up to half = 250)
        assert!(low_priority.evicted.load(Ordering::Relaxed) > 0);
        assert!(freed > 0);
    }

    #[test]
    fn test_hard_limit_blocking() {
        let config = BufferManagerConfig {
            budget: 1000,
            soft_limit_fraction: 0.70,
            evict_limit_fraction: 0.85,
            hard_limit_fraction: 0.95,
            background_eviction: false,
            spill_path: None,
        };
        let manager = BufferManager::new(config);

        // Allocate up to hard limit (950 bytes)
        let _g1 = manager.try_allocate(950, MemoryRegion::ExecutionBuffers);

        // This should fail (would exceed hard limit)
        let g2 = manager.try_allocate(100, MemoryRegion::ExecutionBuffers);
        assert!(g2.is_none());
    }

    #[test]
    fn overflow_reservation_leaves_counters_unchanged() {
        let manager = BufferManager::with_budget(1024);
        let held = manager
            .try_allocate(256, MemoryRegion::ExecutionBuffers)
            .unwrap();

        assert!(
            manager
                .try_allocate(usize::MAX, MemoryRegion::ExecutionBuffers)
                .is_none()
        );
        assert_eq!(manager.allocated(), 256);
        assert_eq!(held.size(), 256);
        drop(held);
        assert_eq!(manager.allocated(), 0);
    }

    #[test]
    fn overflow_resize_preserves_both_grants() {
        let manager = BufferManager::with_budget(1024);
        let mut first = manager
            .try_allocate(128, MemoryRegion::ExecutionBuffers)
            .unwrap();
        let second = manager
            .try_allocate(128, MemoryRegion::ExecutionBuffers)
            .unwrap();

        assert!(!first.resize(usize::MAX));
        assert_eq!(first.size(), 128);
        assert_eq!(second.size(), 128);
        assert_eq!(manager.allocated(), 256);
        drop(first);
        drop(second);
        assert_eq!(manager.allocated(), 0);
    }

    fn simultaneous_reservations(resize: bool) {
        use std::sync::Barrier;

        let workers = if cfg!(miri) { 4 } else { 16 };
        let rounds = if cfg!(miri) { 4 } else { 16_384 };
        let hard_limit = 1;
        let manager = BufferManager::new(BufferManagerConfig {
            budget: hard_limit,
            soft_limit_fraction: 1.0,
            evict_limit_fraction: 1.0,
            hard_limit_fraction: 1.0,
            background_eviction: false,
            spill_path: None,
        });
        let barrier = Barrier::new(workers);
        let overcommitted = AtomicBool::new(false);

        std::thread::scope(|scope| {
            for _ in 0..workers {
                let manager = &manager;
                let barrier = &barrier;
                let overcommitted = &overcommitted;
                let mut resize_grant = resize.then(|| {
                    manager
                        .try_allocate(0, MemoryRegion::ExecutionBuffers)
                        .unwrap()
                });
                scope.spawn(move || {
                    barrier.wait();
                    for _ in 0..rounds {
                        let grant = if let Some(ref mut grant) = resize_grant {
                            grant.resize(1);
                            None
                        } else {
                            manager.try_allocate(1, MemoryRegion::ExecutionBuffers)
                        };
                        if manager.allocated() > hard_limit {
                            overcommitted.store(true, Ordering::Relaxed);
                        }
                        if let Some(ref mut grant) = resize_grant {
                            grant.resize(0);
                        }
                        drop(grant);
                    }
                });
            }
        });

        assert!(
            !overcommitted.load(Ordering::Relaxed),
            "simultaneous reservations exceeded the hard limit"
        );
        assert_eq!(manager.allocated(), 0);
        assert_eq!(
            manager.stats().region_usage(MemoryRegion::ExecutionBuffers),
            0
        );
    }

    #[test]
    fn concurrent_grants_obey_hard_limit() {
        simultaneous_reservations(false);
    }

    #[test]
    fn concurrent_resizes_obey_hard_limit() {
        simultaneous_reservations(true);
    }

    #[test]
    fn test_available_memory() {
        let manager = BufferManager::with_budget(1000);

        assert_eq!(manager.available(), 1000);

        let _g = manager.try_allocate(300, MemoryRegion::ExecutionBuffers);
        assert_eq!(manager.available(), 700);
    }

    // --- Spill-aware test consumer ---

    struct SpillableConsumer {
        name: String,
        usage: AtomicUsize,
        priority: u8,
        region: MemoryRegion,
        evicted: AtomicUsize,
        spilled: AtomicUsize,
        spillable: bool,
        evict_returns_zero: bool,
    }

    impl SpillableConsumer {
        fn new(
            name: &str,
            usage: usize,
            priority: u8,
            region: MemoryRegion,
            spillable: bool,
        ) -> Arc<Self> {
            Arc::new(Self {
                name: name.to_string(),
                usage: AtomicUsize::new(usage),
                priority,
                region,
                evicted: AtomicUsize::new(0),
                spilled: AtomicUsize::new(0),
                spillable,
                evict_returns_zero: false,
            })
        }

        fn new_evict_fails(
            name: &str,
            usage: usize,
            priority: u8,
            region: MemoryRegion,
            spillable: bool,
        ) -> Arc<Self> {
            Arc::new(Self {
                name: name.to_string(),
                usage: AtomicUsize::new(usage),
                priority,
                region,
                evicted: AtomicUsize::new(0),
                spilled: AtomicUsize::new(0),
                spillable,
                evict_returns_zero: true,
            })
        }
    }

    impl MemoryConsumer for SpillableConsumer {
        fn name(&self) -> &str {
            &self.name
        }

        fn memory_usage(&self) -> usize {
            self.usage.load(Ordering::Relaxed)
        }

        fn eviction_priority(&self) -> u8 {
            self.priority
        }

        fn region(&self) -> MemoryRegion {
            self.region
        }

        fn evict(&self, target_bytes: usize) -> usize {
            if self.evict_returns_zero {
                return 0;
            }
            let current = self.usage.load(Ordering::Relaxed);
            let to_evict = target_bytes.min(current);
            self.usage.fetch_sub(to_evict, Ordering::Relaxed);
            self.evicted.fetch_add(to_evict, Ordering::Relaxed);
            to_evict
        }

        fn can_evict(&self) -> bool {
            true
        }

        fn can_spill(&self) -> bool {
            self.spillable
        }

        fn spill(
            &self,
            target_bytes: usize,
        ) -> Result<usize, crate::memory::buffer::consumer::SpillError> {
            if !self.spillable {
                return Err(crate::memory::buffer::consumer::SpillError::NotSupported);
            }
            let current = self.usage.load(Ordering::Relaxed);
            let to_spill = target_bytes.min(current);
            self.usage.fetch_sub(to_spill, Ordering::Relaxed);
            self.spilled.fetch_add(to_spill, Ordering::Relaxed);
            Ok(to_spill)
        }

        fn current_tier(&self) -> super::super::tiered::StorageTier {
            if self.spilled.load(Ordering::Relaxed) > 0 {
                super::super::tiered::StorageTier::OnDisk
            } else if self.memory_usage() == 0 {
                super::super::tiered::StorageTier::Uninitialized
            } else {
                super::super::tiered::StorageTier::InMemory
            }
        }
    }

    #[test]
    fn a_reload_skips_a_consumer_kept_on_disk_until_it_unregisters() {
        let manager = BufferManager::with_budget(10000);
        let consumer = |name| {
            let consumer = SpillableConsumer::new(
                name,
                500,
                priorities::INDEX_BUFFERS,
                MemoryRegion::IndexBuffers,
                true,
            );
            manager.register_consumer(Arc::clone(&consumer) as Arc<dyn MemoryConsumer>);
            consumer
        };
        let kept = consumer("kept");
        let _other = consumer("other");
        manager.mark_force_disk("kept");
        manager.spill_all();
        assert!(manager.is_force_disk("kept"));
        assert_eq!(manager.reload_eligible(1.0), 1, "only the other one");

        manager.unregister_consumer("kept");
        assert!(!manager.is_force_disk("kept"));
        manager.register_consumer(Arc::clone(&kept) as Arc<dyn MemoryConsumer>);
        assert_eq!(manager.reload_eligible(1.0), 2, "both, once unpinned");
    }

    #[test]
    fn test_spill_all_calls_spillable_consumers() {
        let manager = BufferManager::with_budget(10000);
        let spillable = SpillableConsumer::new(
            "spillable",
            500,
            priorities::QUERY_CACHE,
            MemoryRegion::ExecutionBuffers,
            true,
        );
        let non_spillable = SpillableConsumer::new(
            "non_spillable",
            500,
            priorities::QUERY_CACHE,
            MemoryRegion::ExecutionBuffers,
            false,
        );
        manager.register_consumer(Arc::clone(&spillable) as Arc<dyn MemoryConsumer>);
        manager.register_consumer(Arc::clone(&non_spillable) as Arc<dyn MemoryConsumer>);

        let freed = manager.spill_all();
        assert_eq!(freed, 500);
        assert_eq!(spillable.spilled.load(Ordering::Relaxed), 500);
        assert_eq!(non_spillable.spilled.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_spill_all_skips_non_spillable() {
        let manager = BufferManager::with_budget(10000);
        let consumer = SpillableConsumer::new(
            "no_spill",
            1000,
            priorities::INDEX_BUFFERS,
            MemoryRegion::IndexBuffers,
            false,
        );
        manager.register_consumer(Arc::clone(&consumer) as Arc<dyn MemoryConsumer>);

        assert_eq!(manager.spill_all(), 0);
        assert_eq!(consumer.memory_usage(), 1000);
    }

    #[test]
    fn test_eviction_falls_back_to_spill() {
        let manager = BufferManager::with_budget(10000);
        let consumer = SpillableConsumer::new_evict_fails(
            "spill_fallback",
            1000,
            priorities::QUERY_CACHE,
            MemoryRegion::ExecutionBuffers,
            true,
        );
        manager.register_consumer(Arc::clone(&consumer) as Arc<dyn MemoryConsumer>);
        manager.allocated.store(2000, Ordering::Relaxed);

        let freed = manager.evict_to_target(1500);
        assert_eq!(consumer.evicted.load(Ordering::Relaxed), 0);
        assert!(consumer.spilled.load(Ordering::Relaxed) > 0);
        assert!(freed > 0);
    }

    #[test]
    fn test_eviction_no_spill_when_sufficient() {
        let manager = BufferManager::with_budget(10000);
        let consumer = SpillableConsumer::new(
            "eviction_enough",
            1000,
            priorities::QUERY_CACHE,
            MemoryRegion::ExecutionBuffers,
            true,
        );
        manager.register_consumer(Arc::clone(&consumer) as Arc<dyn MemoryConsumer>);
        manager.allocated.store(1200, Ordering::Relaxed);

        let freed = manager.evict_to_target(1000);
        assert_eq!(freed, 200);
        assert_eq!(consumer.spilled.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_eviction_spill_skips_non_spillable() {
        let manager = BufferManager::with_budget(10000);
        let consumer = SpillableConsumer::new_evict_fails(
            "no_spill",
            1000,
            priorities::QUERY_CACHE,
            MemoryRegion::ExecutionBuffers,
            false,
        );
        manager.register_consumer(Arc::clone(&consumer) as Arc<dyn MemoryConsumer>);
        manager.allocated.store(2000, Ordering::Relaxed);

        let freed = manager.evict_to_target(1500);
        assert_eq!(freed, 0);
        assert_eq!(consumer.memory_usage(), 1000);
    }

    #[test]
    fn alix_with_defaults_creates_manager() {
        let manager = BufferManager::with_defaults();
        // with_defaults uses system memory detection, budget should be > 0
        assert!(manager.budget() > 0);
        assert_eq!(manager.allocated(), 0);
        assert_eq!(manager.available(), manager.budget());
    }

    #[test]
    fn gus_config_accessor_returns_budget() {
        let manager = BufferManager::with_budget(4096);
        let config = manager.config();
        assert_eq!(config.budget, 4096);
        assert!(!config.background_eviction);
        assert!(config.spill_path.is_none());
    }

    #[test]
    fn vincent_shutdown_sets_flag() {
        let manager = BufferManager::with_budget(1000);
        manager.shutdown();
        // shutdown stores true; drop also stores true, so this just verifies
        // the method runs without error and the manager remains usable
        assert_eq!(manager.allocated(), 0);
    }

    #[test]
    fn jules_critical_pressure_level() {
        let config = BufferManagerConfig {
            budget: 1000,
            soft_limit_fraction: 0.70,
            evict_limit_fraction: 0.85,
            hard_limit_fraction: 0.95,
            background_eviction: false,
            spill_path: None,
        };
        let manager = BufferManager::new(config);

        // Manually set allocated above hard limit to test Critical level
        manager.allocated.store(960, Ordering::Relaxed);
        assert_eq!(manager.pressure_level(), PressureLevel::Critical);
    }

    #[test]
    fn mia_evict_to_target_already_below() {
        let manager = BufferManager::with_budget(10000);
        // allocated is 0, target is 5000: already below target
        let freed = manager.evict_to_target(5000);
        assert_eq!(freed, 0);
    }

    #[test]
    fn butch_try_allocate_raw_success() {
        let config = BufferManagerConfig {
            budget: 1000,
            soft_limit_fraction: 0.70,
            evict_limit_fraction: 0.85,
            hard_limit_fraction: 0.95,
            background_eviction: false,
            spill_path: None,
        };
        let manager = BufferManager::new(config);

        // GrantReleaser::try_allocate_raw succeeds when under hard limit
        let success = manager.try_allocate_raw(100, MemoryRegion::GraphStorage);
        assert!(success);
        assert_eq!(manager.allocated(), 100);
        assert_eq!(
            manager.stats().region_usage(MemoryRegion::GraphStorage),
            100
        );
    }

    #[test]
    fn django_try_allocate_raw_fails_at_hard_limit() {
        let config = BufferManagerConfig {
            budget: 1000,
            soft_limit_fraction: 0.70,
            evict_limit_fraction: 0.85,
            hard_limit_fraction: 0.95,
            background_eviction: false,
            spill_path: None,
        };
        let manager = BufferManager::new(config);

        // Fill up to hard limit
        manager.allocated.store(940, Ordering::Relaxed);

        // This exceeds hard limit (940 + 100 = 1040 > 950), no consumers to evict
        let success = manager.try_allocate_raw(100, MemoryRegion::ExecutionBuffers);
        assert!(!success);
    }

    #[test]
    fn shosanna_drop_sets_shutdown() {
        // Create and immediately drop to exercise the Drop impl
        let manager = BufferManager::with_budget(512);
        drop(manager);
        // If we get here without panic, the Drop impl ran successfully.
    }

    #[test]
    fn hans_eviction_with_zero_usage_consumer() {
        let manager = BufferManager::with_budget(10000);
        // Consumer with zero usage: target_evict will be 0, so evict is skipped
        let consumer = TestConsumer::new(
            "empty",
            0,
            priorities::SPILL_STAGING,
            MemoryRegion::SpillStaging,
        );
        manager.register_consumer(Arc::clone(&consumer) as Arc<dyn MemoryConsumer>);
        manager.allocated.store(500, Ordering::Relaxed);

        let freed = manager.evict_to_target(200);
        // Consumer has 0 usage, so target_evict = min(300, 0/2) = 0, evict skipped
        assert_eq!(consumer.evicted.load(Ordering::Relaxed), 0);
        assert_eq!(freed, 0);
    }

    #[test]
    fn beatrix_grant_releaser_release_decrements() {
        let config = BufferManagerConfig {
            budget: 1000,
            soft_limit_fraction: 0.70,
            evict_limit_fraction: 0.85,
            hard_limit_fraction: 0.95,
            background_eviction: false,
            spill_path: None,
        };
        let manager = BufferManager::new(config);

        // Allocate via try_allocate_raw, then release via GrantReleaser trait
        assert!(manager.try_allocate_raw(200, MemoryRegion::IndexBuffers));
        assert_eq!(manager.allocated(), 200);

        manager.release(200, MemoryRegion::IndexBuffers);
        assert_eq!(manager.allocated(), 0);
        assert_eq!(manager.stats().region_usage(MemoryRegion::IndexBuffers), 0);
    }

    /// Consumer whose spill() returns an error to exercise the Err(_) => continue path.
    struct FailingSpillConsumer {
        name: String,
        usage: AtomicUsize,
        priority: u8,
        region: MemoryRegion,
    }

    impl FailingSpillConsumer {
        fn new(name: &str, usage: usize, priority: u8, region: MemoryRegion) -> Arc<Self> {
            Arc::new(Self {
                name: name.to_string(),
                usage: AtomicUsize::new(usage),
                priority,
                region,
            })
        }
    }

    impl MemoryConsumer for FailingSpillConsumer {
        fn name(&self) -> &str {
            &self.name
        }

        fn memory_usage(&self) -> usize {
            self.usage.load(Ordering::Relaxed)
        }

        fn eviction_priority(&self) -> u8 {
            self.priority
        }

        fn region(&self) -> MemoryRegion {
            self.region
        }

        fn evict(&self, _target_bytes: usize) -> usize {
            0 // eviction always fails
        }

        fn can_spill(&self) -> bool {
            true
        }

        fn spill(
            &self,
            _target_bytes: usize,
        ) -> Result<usize, crate::memory::buffer::consumer::SpillError> {
            Err(crate::memory::buffer::consumer::SpillError::IoError(
                "disk full".to_string(),
            ))
        }

        fn current_tier(&self) -> super::super::tiered::StorageTier {
            if self.memory_usage() == 0 {
                super::super::tiered::StorageTier::Uninitialized
            } else {
                super::super::tiered::StorageTier::InMemory
            }
        }
    }

    #[test]
    fn vincent_spill_error_continues_to_next_consumer() {
        let manager = BufferManager::with_budget(10000);

        // First consumer: spill fails
        let failing = FailingSpillConsumer::new(
            "failing_spill",
            500,
            priorities::SPILL_STAGING,
            MemoryRegion::SpillStaging,
        );

        // Second consumer: spill succeeds
        let working = SpillableConsumer::new_evict_fails(
            "working_spill",
            500,
            priorities::QUERY_CACHE,
            MemoryRegion::ExecutionBuffers,
            true,
        );

        manager.register_consumer(Arc::clone(&failing) as Arc<dyn MemoryConsumer>);
        manager.register_consumer(Arc::clone(&working) as Arc<dyn MemoryConsumer>);
        manager.allocated.store(2000, Ordering::Relaxed);

        let freed = manager.evict_to_target(1500);
        // failing consumer's spill errors out, working consumer's spill succeeds
        assert!(working.spilled.load(Ordering::Relaxed) > 0);
        assert!(freed > 0);
    }

    #[test]
    fn django_detect_system_memory_returns_positive() {
        let mem = BufferManagerConfig::detect_system_memory();
        assert!(mem > 0);
    }

    #[test]
    fn shosanna_spill_path_config() {
        let config = BufferManagerConfig {
            budget: 1024,
            spill_path: Some(PathBuf::from("/tmp/grafeo-spill")),
            ..Default::default()
        };
        assert_eq!(
            config.spill_path.as_ref().unwrap().to_str().unwrap(),
            "/tmp/grafeo-spill"
        );
        let manager = BufferManager::new(config);
        assert!(manager.config().spill_path.is_some());
    }
}
