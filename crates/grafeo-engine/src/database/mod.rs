//! The main database struct and operations.
//!
//! Start here with [`GrafeoDB`] - it's your handle to everything.
//!
//! # Stability
//!
//! The `grafeo` crate re-exports this module. Its items are stable unless
//! their documentation has a `# Stability: Experimental` section: see
//! <https://grafeo.dev/stability/>.
//!
//! Operations are split across focused submodules:
//! - `query` - Query execution (execute, execute_cypher, etc.)
//! - `crud` - Node/edge CRUD operations
//! - `index` - Property, vector, and text index management
//! - `search` - Vector, text, and hybrid search
//! - `embed` - Embedding model management
//! - `persistence` - Save, load, snapshots, iteration
//! - `admin` - Stats, introspection, diagnostics, CDC

mod admin;
#[cfg(feature = "arrow-export")]
pub mod arrow;
#[cfg(feature = "async-storage")]
mod async_ops;
#[cfg(all(feature = "wal", feature = "grafeo-file"))]
pub mod backup;
pub(crate) mod catalog_records;
pub(crate) mod catalog_section;
#[cfg(all(feature = "cdc", feature = "wal", feature = "grafeo-file"))]
pub(crate) mod cdc_cursor;
#[cfg(all(feature = "cdc", feature = "wal", feature = "grafeo-file"))]
mod cdc_feed;
#[cfg(feature = "grafeo-file")]
mod checkpoint_timer;
#[cfg(all(feature = "grafeo-file", feature = "testing-crash-injection"))]
pub(crate) use checkpoint_timer::RearmGate;
// What runs after each immediate call and commit: the version collect.
pub(crate) mod collect;
mod crud;
pub(crate) mod direct;
#[cfg(feature = "embed")]
mod embed;
#[cfg(feature = "grafeo-file")]
pub(crate) mod encryption;
#[cfg(feature = "grafeo-file")]
pub(crate) mod flush;
mod graph_handle;
#[cfg(feature = "grafeo-file")]
mod stored_config;
pub use direct::BatchEdge;
pub use graph_handle::GraphHandle;
#[cfg(feature = "hybrid-search")]
pub use hybrid_search_options::HybridSearchOptions;
#[cfg(feature = "gql")]
pub use upsert::{EdgeUpsertOptions, UpsertSummary};
#[cfg(all(
    test,
    feature = "gql",
    feature = "grafeo-file",
    feature = "testing-crash-injection"
))]
mod background_drop_tests;
#[cfg(all(test, feature = "gql", feature = "grafeo-file"))]
mod history_limit_tests;
#[cfg(feature = "hybrid-search")]
mod hybrid_search_options;
mod import;
pub(crate) mod index;
#[cfg(feature = "wal")]
mod legacy_index;
#[cfg(all(feature = "grafeo-file", feature = "vector-index"))]
mod legacy_spill;
#[cfg(feature = "grafeo-file")]
mod migration;
mod persistence;
#[cfg(all(test, feature = "gql"))]
mod processor_claims_tests;
mod query;
#[cfg(feature = "triple-store")]
pub(crate) mod rdf_ops;
#[cfg(feature = "wal")]
mod schema_replay;
mod search;
#[cfg(any(feature = "vector-index", feature = "text-index"))]
pub(crate) use search::filter_allowlist;
// The consumers of the RDF sections, the only sections it wraps.
#[cfg(any(feature = "triple-store", test))]
pub(crate) mod section_consumer;
mod sections;
mod spill_budget;
// The history's time index in the file (H2c).
mod time_index_section;
// Time travel: reads at an earlier epoch or time (H2c).
mod time_travel;
#[cfg(feature = "triple-store")]
pub use rdf_ops::RdfFormat;
pub use time_travel::{AsOfView, TimePoint};
// Checkpoint and load of the row-group store.
mod row_group_sections;
// Column spill of the row-group store and its memory consumers.
mod row_group_spill;
// Replay of the WAL v2 groups at open.
#[cfg(feature = "wal")]
mod backend_wal;
#[cfg(feature = "wal")]
mod replay;
pub(crate) mod root_store;
// The commit's WAL v2 group, written from its change set. Built for tests
// only until the commit path writes it (the switch from the v1 records).
mod spill_directory;
pub(crate) mod standalone;

#[cfg(feature = "gql")]
mod upsert;

// The commit's WAL group, written from its change set.
#[cfg(feature = "wal")]
pub(crate) mod wal_log;
#[cfg(all(feature = "wal", feature = "grafeo-file"))]
mod wal_retention;

use grafeo_common::grafeo_error;
use std::sync::Arc;
#[cfg(feature = "wal")]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;

use parking_lot::RwLock;

use grafeo_common::memory::buffer::{BufferManager, BufferManagerConfig};
use grafeo_common::memory::{DetectedMemory, MemorySource, detect_memory};
use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind, Result};
use grafeo_core::graph::GraphBackend;
use grafeo_core::graph::GraphStore;
#[cfg(feature = "triple-store")]
use grafeo_core::graph::rdf::RdfStore;
use grafeo_core::graph::rowgroup::RowGroupStore;
#[cfg(feature = "grafeo-file")]
use grafeo_storage::file::detect::{OnDisk, detect};
#[cfg(feature = "grafeo-file")]
use grafeo_storage::file::v3::header::new_database_id;
#[cfg(feature = "grafeo-file")]
use grafeo_storage::file::{GrafeoFileManager, ReusedChunks};
#[cfg(feature = "wal")]
use grafeo_storage::wal::DurabilityMode as WalDurabilityMode;
#[cfg(feature = "wal")]
use grafeo_storage::wal::{WalRecord, WalRecovery};

use crate::catalog::Catalog;
use crate::config::Config;
use crate::query::cache::{CacheStats, QueryCache};
use crate::session::Session;
use crate::transaction::TransactionManager;

/// `compact()` packs the file until its free pages are worth at most one in
/// ten of the used ones.
#[cfg(feature = "grafeo-file")]
const COMPACT_FREE_PART: u64 = 10;

/// As [`COMPACT_FREE_PART`], for a `close()` after a checkpoint: one in four.
#[cfg(feature = "grafeo-file")]
const CLOSE_FREE_PART: u64 = 4;

/// Free pages (256 KiB) that are not worth a checkpoint to give back, so a
/// small database closes with one.
#[cfg(feature = "grafeo-file")]
const FREE_PAGES_LEFT: u64 = 64;

/// The open state of a database: every store, index, cache, log and file it holds, owned
/// by its [`GrafeoDB`] alone and taken by `close()`, so it goes with the close whatever a
/// caller still holds (#712). A session or stream holds what its statements need in a slot
/// the open state lists and `close()` empties; the checkpoint timer's job holds strong
/// handles, and `close()` stops and joins it before it persists.
pub(crate) struct Open {
    /// Database configuration.
    pub(super) config: Config,
    /// The underlying graph store (None when using an external store). Read
    /// it through `root_store` or `lpg_store`.
    pub(super) store: Option<Arc<RowGroupStore>>,
    /// Schema and metadata catalog shared across sessions.
    pub(super) catalog: Arc<Catalog>,
    /// RDF triple store (if RDF feature is enabled).
    #[cfg(feature = "triple-store")]
    pub(super) rdf_store: Arc<RdfStore>,
    /// Transaction manager.
    pub(super) transaction_manager: Arc<TransactionManager>,
    /// Unified buffer manager.
    pub(super) buffer_manager: Arc<BufferManager>,
    /// The consumers of the stores' memory it registered with the buffer
    /// manager, which holds them weakly: they go with the database.
    consumers: Vec<Arc<dyn grafeo_common::memory::MemoryConsumer>>,
    /// Write-ahead log manager (if durability is enabled).
    #[cfg(feature = "wal")]
    pub(super) wal: Option<Arc<grafeo_storage::wal::Wal>>,
    /// The WAL's [`records_written`](grafeo_storage::wal::Wal::records_written)
    /// at the last checkpoint: the status reports the records after it.
    #[cfg(feature = "wal")]
    pub(super) wal_records_at_checkpoint: Arc<AtomicU64>,
    /// How much WAL a checkpoint keeps for the backup cursor at most, and
    /// the warnings it gave (see [`wal_retention`]).
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    pub(super) wal_retention: Arc<wal_retention::WalRetention>,
    /// Query cache for parsed and optimized plans.
    pub(super) query_cache: Arc<QueryCache>,
    /// Shared commit counter for auto-GC across sessions.
    pub(super) commit_counter: Arc<AtomicUsize>,
    /// Whether the database is open.
    pub(super) is_open: RwLock<bool>,
    /// Whether the open completed. A handle dropped before that, by an error of a step after
    /// it was built, closes nothing: a failed open writes nothing (#846). So a step that starts
    /// a thread or registers a strong hook comes after `opened = true`, or undoes it on its own
    /// error path.
    opened: bool,
    /// The sessions it handed out, which `close()` takes (#712).
    pub(crate) slots: Arc<crate::session::Slots>,
    /// Serializes backups, including their shared WAL cursor.
    #[cfg(feature = "wal")]
    backup_lock: parking_lot::Mutex<()>,
    /// Change data capture log for tracking mutations.
    #[cfg(feature = "cdc")]
    pub(super) cdc_log: Arc<crate::cdc::CdcLog>,
    /// Whether CDC is active for new sessions and direct CRUD (runtime-mutable).
    #[cfg(feature = "cdc")]
    cdc_enabled: std::sync::atomic::AtomicBool,
    /// Registered embedding models for text-to-vector conversion.
    #[cfg(feature = "embed")]
    pub(super) embedding_models:
        RwLock<hashbrown::HashMap<String, Arc<dyn crate::embedding::EmbeddingModel>>>,
    /// Single-file database manager (when using `.grafeo` format).
    #[cfg(feature = "grafeo-file")]
    pub(super) file_manager: Option<Arc<GrafeoFileManager>>,
    /// The automatic checkpointer (when a trigger is set). Wrapped in Mutex
    /// because `close()` takes `&self` but needs to stop it.
    #[cfg(feature = "grafeo-file")]
    checkpoint_timer: parking_lot::Mutex<Option<checkpoint_timer::CheckpointTimer>>,
    /// The automatic checkpoint triggers in force (see
    /// [`set_checkpoint_triggers`](Self::set_checkpoint_triggers)).
    #[cfg(feature = "grafeo-file")]
    checkpoint_triggers: parking_lot::Mutex<crate::admin::CheckpointTriggers>,
    /// What the automatic checkpoints met (see
    /// [`checkpoint_status`](Self::checkpoint_status)).
    #[cfg(feature = "grafeo-file")]
    checkpoint_failures: Arc<checkpoint_timer::Failures>,
    /// What the checkpoint thread did, for the test hook
    /// `checkpoint_thread_counts`.
    #[cfg(feature = "grafeo-file")]
    checkpoint_counts: Arc<checkpoint_timer::Counts>,
    /// The hold of the test hook `hold_checkpoint_rearm`.
    #[cfg(all(feature = "grafeo-file", feature = "testing-crash-injection"))]
    checkpoint_rearm_gate: Arc<checkpoint_timer::RearmGate>,
    /// Syncs the WAL in the background under `DurabilityMode::Adaptive`.
    /// Wrapped in Mutex because `close()` takes `&self` but stops it.
    #[cfg(feature = "wal")]
    wal_flusher: parking_lot::Mutex<Option<grafeo_storage::wal::AdaptiveFlusher>>,
    /// The hold on the WAL directory of a database on a backend of its own
    /// with a path, which no database file guards: taken at the open,
    /// released by `close()`.
    #[cfg(feature = "wal")]
    backend_wal_lock: parking_lot::Mutex<Option<grafeo_storage::wal::DirectoryLock>>,
    /// The spill directory this open owns (a read-only open's temp
    /// directory), removed with the database once nothing spills into it.
    _spill_root: Option<Arc<spill_directory::SpillDirectory>>,
    /// Where spilled vector columns write their cache files.
    #[cfg(all(feature = "vector-index", feature = "wal"))]
    vector_cache: Option<Arc<spill_directory::SpillDirectory>>,
    /// What the open found that its caller should know (see
    /// [`open_warnings`](Self::open_warnings)).
    open_warnings: Vec<crate::admin::OpenWarning>,
    /// What the open spills, against its cap and room (see `spill_budget`);
    /// `None` without a spill directory.
    pub(super) spill_account: Option<Arc<grafeo_core::execution::spill::SpillAccount>>,
    /// External read-only graph store (when using with_store() or with_read_store()).
    /// When set, sessions route queries through this store instead of the built-in
    /// row-group store.
    pub(super) external_read_store: Option<Arc<dyn GraphStore>>,
    /// External writable graph store (when using with_store()).
    /// None for read-only databases created via with_read_store().
    pub(super) external_write_store: Option<Arc<dyn GraphBackend>>,
    /// Metrics registry shared across all sessions.
    #[cfg(feature = "metrics")]
    pub(crate) metrics: Option<Arc<crate::metrics::MetricsRegistry>>,
    /// Persistent graph context for one-shot `execute()` calls.
    /// When set, each call to `session()` pre-configures the session to this graph.
    /// Updated after every one-shot `execute()` to reflect `USE GRAPH` / `SESSION RESET`.
    current_graph: RwLock<Option<String>>,
    /// Persistent schema context for one-shot `execute()` calls.
    /// When set, each call to `session()` pre-configures the session to this schema.
    /// Updated after every one-shot `execute()` to reflect `SESSION SET SCHEMA` / `SESSION RESET`.
    current_schema: RwLock<Option<String>>,
    /// Persistent time zone for one-shot `execute()` calls, as for the graph
    /// and the schema: `SESSION SET TIME ZONE` carries over to the next call.
    current_time_zone: RwLock<Option<String>>,
    /// Whether this database is open in read-only mode.
    /// When true, sessions automatically enforce read-only transactions.
    read_only: bool,
    /// The recorder of the direct calls that commit at once (while no
    /// transaction is open), made on the first one.
    immediate_writes: std::sync::OnceLock<Arc<direct::ImmediateRecorder>>,
    /// Named graph projections (virtual subgraphs), shared with sessions.
    projections:
        Arc<RwLock<std::collections::HashMap<String, Arc<grafeo_core::graph::GraphProjection>>>>,
}

/// Your handle to a Grafeo database.
///
/// Start here. Create one with [`new_in_memory()`](Self::new_in_memory) for
/// quick experiments, or [`open()`](Self::open) for persistent storage.
/// Then grab a [`session()`](Self::session) to start querying.
///
/// # Examples
///
/// ```
/// use grafeo_engine::GrafeoDB;
///
/// // Quick in-memory database
/// let db = GrafeoDB::new_in_memory();
///
/// // Add some data
/// db.create_node(&["Person"]);
///
/// // Query it
/// let session = db.session();
/// let result = session.execute("MATCH (p:Person) RETURN p")?;
/// # Ok::<(), grafeo_common::utils::error::Error>(())
/// ```
pub struct GrafeoDB {
    /// The open state; `None` once `close()` took it.
    state: RwLock<Option<Arc<Open>>>,
    /// The configuration it was opened with, which answers after `close()`.
    config: Config,
    /// What the open found, which answers after `close()`.
    open_warnings: Vec<crate::admin::OpenWarning>,
    /// Whether it was opened read-only, which answers after `close()`.
    read_only: bool,
}

impl GrafeoDB {
    /// The facade of an open state.
    fn from_open(open: Open) -> Self {
        Self {
            config: open.config.clone(),
            open_warnings: open.open_warnings.clone(),
            read_only: open.read_only,
            state: RwLock::new(Some(Arc::new(open))),
        }
    }

    /// The open state for one call; `GRAFEO-T007` once the database is closed. It holds the
    /// state's read lock for the call, so `close()` waits for the calls in flight (#712). No
    /// public method runs a caller's code under it (a caller's iterator is collected before it
    /// is taken), and none takes it twice in one call, so a pending `close()` never waits behind
    /// a call that waits for it.
    pub(crate) fn live(&self) -> Result<parking_lot::MappedRwLockReadGuard<'_, Open>> {
        self.live_if().ok_or(Error::Transaction(
            grafeo_common::utils::error::TransactionError::DatabaseClosed,
        ))
    }

    /// `GRAFEO-T007` once the database is closed, for a call that must refuse before it does
    /// any work of the caller's (pulling an iterator) and then takes [`live`](Self::live).
    pub(crate) fn refuse_if_closed(&self) -> Result<()> {
        self.live().map(drop)
    }

    /// [`live`](Self::live), `None` once the database is closed.
    pub(crate) fn live_if(&self) -> Option<parking_lot::MappedRwLockReadGuard<'_, Open>> {
        parking_lot::RwLockReadGuard::try_map(self.state.read(), |state| state.as_deref()).ok()
    }

    /// The open state as an owned handle, for work that outlives the call's borrow of the
    /// database (an async task); `GRAFEO-T007` once closed.
    #[cfg(any(feature = "async-storage", test))]
    pub(crate) fn live_arc(&self) -> Result<Arc<Open>> {
        self.state.read().clone().ok_or(Error::Transaction(
            grafeo_common::utils::error::TransactionError::DatabaseClosed,
        ))
    }

    /// Whether `close()` ran: every later call fails with `GRAFEO-T007`, and the calls that
    /// cannot fail answer an empty value.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.state.read().is_none()
    }
}

/// The open state `close()` took: put back unless the close completed.
struct Taken<'a> {
    state: &'a RwLock<Option<Arc<Open>>>,
    open: Option<Arc<Open>>,
}

impl Drop for Taken<'_> {
    fn drop(&mut self) {
        if let Some(open) = self.open.take() {
            *self.state.write() = Some(open);
        }
    }
}

impl Drop for GrafeoDB {
    /// `close()` releases everything and every later call fails with `GRAFEO-T007`; dropping
    /// the database without `close()` persists and refuses writes, and what a still-held
    /// session, stream or view holds, the database file and its lock included, is released
    /// when it drops.
    fn drop(&mut self) {
        if let Some(open) = self.state.get_mut().take()
            && let Err(e) = open.close()
        {
            grafeo_error!("Error closing database: {}", e);
        }
    }
}

impl Open {
    /// The built-in store, which what only it has (named graphs, indexes,
    /// search, the database file, imports, backups) works on.
    ///
    /// # Errors
    ///
    /// The unsupported error on a database built on a store of one's own
    /// ([`with_store()`](Self::with_store),
    /// [`with_read_store()`](Self::with_read_store)), which has none of them.
    pub(crate) fn lpg_store(&self) -> Result<Arc<RowGroupStore>> {
        self.root_store().ok_or_else(|| {
            Error::from(QueryError::unsupported(concat!(
                "this needs the built-in store: a database on a backend of its own has none ",
                "(named graphs, indexes, search, the database file, imports and backups)"
            )))
        })
    }

    /// The built-in LPG store, or `None` with an external store.
    fn root_store(&self) -> Option<Arc<RowGroupStore>> {
        self.store.clone()
    }

    /// Returns whether CDC is active (runtime check).
    #[cfg(feature = "cdc")]
    #[inline]
    pub(super) fn cdc_active(&self) -> bool {
        self.cdc_enabled.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[must_use]
    pub(crate) fn new_in_memory() -> Self {
        Self::with_config(Config::in_memory()).expect("In-memory database creation should not fail")
    }

    /// Fails the open after `step` when a test armed it (`testing-statement-injection`), so the
    /// error path of a step after the handle was built runs.
    fn injected_open_failure(step: &'static str) -> Result<()> {
        grafeo_common::testing::statement_failure::maybe_fail_open_step(step)
            .map_err(|error| Error::Internal(format!("{error} at {step}")))
    }

    /// Refuses an open whose database holds a stored procedure (`CREATE
    /// PROCEDURE`) of a name the configuration registers a procedure under
    /// ([`Config::with_procedure`]): a call could not tell them apart. The
    /// stored one is renamed or dropped in an open without the registration.
    fn refuse_stored_procedures_registered(&self) -> Result<()> {
        match self
            .config
            .procedures()
            .iter()
            .find(|registered| self.catalog.get_procedure(registered.name()).is_some())
        {
            None => Ok(()),
            Some(registered) => Err(Error::InvalidValue(format!(
                "the database holds the stored procedure '{name}', and the configuration \
                 registers the procedure '{name}': open it without the registration, then \
                 rename or drop the stored one",
                name = registered.name()
            ))),
        }
    }

    /// The warnings of an open that just finished (`fallback`: the memory
    /// detection's): the graph type scopes, and whether the database holds
    /// more than its memory limit (an open never refuses, O1).
    fn open_warnings_after_open(
        &self,
        fallback: Option<crate::admin::OpenWarning>,
    ) -> Vec<crate::admin::OpenWarning> {
        let mut warnings: Vec<crate::admin::OpenWarning> = fallback.into_iter().collect();
        warnings.extend(self.graph_type_scope_warnings().into_iter().map(|warning| {
            crate::admin::OpenWarning::GraphTypeScope {
                message: warning.message,
                context: warning.context,
            }
        }));
        let used = self.buffer_manager.allocated();
        // What the open left in the file counts, as when an open read it whole.
        #[cfg(feature = "grafeo-file")]
        let used = used.saturating_add(self.root_store().map_or(0, |store| {
            usize::try_from(store.bytes_on_file()).unwrap_or(usize::MAX)
        }));
        let limit = self.buffer_manager.hard_limit();
        if used > limit {
            warnings.push(crate::admin::OpenWarning::OverMemoryLimit {
                used: used as u64,
                limit: limit as u64,
            });
        }
        warnings
    }

    #[cfg(feature = "grafeo-file")]
    pub(crate) fn open_at(path: impl AsRef<std::path::Path>) -> Result<Self> {
        Self::with_config(Config::persistent(path.as_ref()))
    }

    #[cfg(feature = "grafeo-file")]
    pub(crate) fn open_read_only(path: impl AsRef<std::path::Path>) -> Result<Self> {
        Self::with_config(Config::read_only(path.as_ref()))
    }

    pub(crate) fn with_config(config: Config) -> Result<Self> {
        Self::with_config_and_spill(config, true)
    }

    /// [`with_config`](Self::with_config), where `derive_spill_path` false
    /// leaves a persistent database without the `<path>.spill` default when
    /// `config.spill_path` is `None`: the migration with a key reads the old
    /// database this way, so none of its data reaches a plaintext spill file.
    pub(crate) fn with_config_and_spill(config: Config, derive_spill_path: bool) -> Result<Self> {
        // One spelling of the path for every decision and every side-file
        // name: `db/` (a natural way to name a 0.5.x WAL directory) is `db`,
        // and `.` is the directory it names, so `<path>.pre-0.6` and the
        // other side files go next to it, never inside it. `config.path`
        // keeps the caller's spelling, which `path()` reports.
        let database_path = config.path().map(normalize_path).transpose()?;

        // An existing database file applies the configuration it stores to
        // every setting the open does not set itself (#551), before anything
        // is built: the memory limit sizes the buffer manager, the backward
        // edges shape the store.
        #[cfg(feature = "grafeo-file")]
        let config = match database_path.as_deref() {
            Some(path) if path.is_file() && matches!(detect(path)?, OnDisk::Current) => {
                match stored_config::read(path, &encryption::DatabaseKeys::from_config(&config))? {
                    Some(stored) => stored_config::applied(config, &stored, path)?,
                    None => config,
                }
            }
            _ => config,
        };

        // Validate configuration before proceeding
        config.validate().map_err(config_error)?;

        // An encrypted database spills nothing: a spill file would hold its
        // data in plaintext (`validate` refuses an explicit spill path).
        #[cfg(feature = "encryption")]
        let derive_spill_path = derive_spill_path && config.encryption().is_none();

        // The root store, with the backward edges the configuration (the
        // file's stored one applied) asks for (10b).
        let store = row_group_sections::row_group_root(&config);
        #[cfg(feature = "triple-store")]
        let rdf_store = Arc::new(RdfStore::new());
        let transaction_manager = Arc::new(TransactionManager::new());
        // On before the load and the replay, which record the history's
        // commit times; it starts at the end of the open (H2c). The root
        // keeps what replay replaces while the database keeps history; a
        // load sets it again from the history the file holds.
        transaction_manager.open_history(config.history_retention());
        transaction_manager.set_history_retention_limit(config.history_retention_limit());
        store.set_keeps_history(transaction_manager.history_image().is_some());

        let is_read_only = config.access_mode() == crate::config::AccessMode::ReadOnly;

        // Where this open spills (see `spill_directory`): a read-only open
        // writes nothing beside its file, and databases sharing an explicit
        // spill path keep their vector caches apart.
        let spill_layout = spill_directory::SpillLayout::for_open(
            config.spill_path(),
            database_path.as_deref().filter(|_| derive_spill_path),
            is_read_only,
        );
        // Where an older build may have spilled embeddings (#594).
        #[cfg(all(feature = "grafeo-file", feature = "vector-index"))]
        let legacy_spill_directories =
            legacy_spill::directories(database_path.as_deref(), config.spill_path());
        // Whether this open reads a 0.5.x database in place: only then are old
        // spill files in a configured spill path its own, and every vector
        // index is rebuilt (see `legacy_spill`).
        #[cfg(all(feature = "grafeo-file", feature = "vector-index"))]
        let mut reads_a_0_5_database = false;

        // Create buffer manager with configured limits
        let (budget, detected_memory) = memory_budget(&config);
        transaction_manager
            .set_snapshot_retention_limit(config.snapshot_retention_limit_for(budget));
        let config = config.with_open_memory_budget(budget);
        let buffer_config = BufferManagerConfig {
            spill_path: spill_layout.root.clone(),
            ..BufferManagerConfig::with_budget(budget)
        };
        let buffer_manager = BufferManager::new(buffer_config);
        // The store's account takes its grants from the database's manager,
        // from the load on: its cold chunks and its writes are counted there.
        store.attach_memory(Arc::clone(&buffer_manager));
        // Deleted rows wait for a reclamation up to this bound (#660).
        store.set_reclaim_limit(crate::config::reclaim_bound(
            config.reclaim_limit(),
            buffer_manager.hard_limit(),
        ));
        // So do the RDF store's and the change sets'.
        #[cfg(feature = "triple-store")]
        rdf_store.attach_memory(Arc::clone(&buffer_manager));
        // What it keeps for readers at an older snapshot goes when the last
        // of them ends.
        #[cfg(feature = "triple-store")]
        let rdf_snapshots = Self::release_rdf_snapshots(&rdf_store, &transaction_manager);
        let stale_bounds = Self::rebuild_stale_bounds(&store, &transaction_manager);
        transaction_manager.on_reader_end(move || {
            #[cfg(feature = "triple-store")]
            rdf_snapshots();
            stale_bounds();
        });
        transaction_manager.attach_memory(Arc::clone(&buffer_manager));

        // Create catalog early so WAL replay can restore schema definitions
        let catalog = Arc::new(Catalog::new());

        // The keys of an encrypted database (`Config::encryption`), derived
        // once the database id is known: from the file header of an existing
        // database, or picked here for a new one.
        #[cfg(feature = "grafeo-file")]
        let keys = encryption::DatabaseKeys::from_config(&config);
        // Only a single-file database is encrypted.
        #[cfg(all(feature = "encryption", not(feature = "grafeo-file")))]
        if config.encryption.is_some() {
            return Err(Error::InvalidValue(
                "encryption at rest requires a single-file database, which this build \
                 cannot open: enable the `grafeo-file` feature"
                    .to_string(),
            ));
        }

        // What the load repaired (see `sections::LoadedSections`).
        #[cfg(feature = "grafeo-file")]
        let mut repairs = Vec::new();
        // Where the WAL continues: the end of the replayed log, or the
        // checkpoint's log position when the log ends below it.
        #[cfg(feature = "wal")]
        let mut wal_start_lsn: u64 = 0;
        // A sidecar WAL this open replays but does not continue: one in the
        // first log format (0.5.x and 0.6.0-beta.1 wrote it), whose files the
        // segments of this release cannot share a directory with, or any
        // when a read-write open has `wal_enabled` off (nothing of this
        // handle would trim it), or one a salvage cut. The open writes the
        // replayed commits to the file and removes it before it returns
        // (`Some(true)` when the file must be written: it held commits, or
        // the log goes on at a later position).
        #[cfg(feature = "wal")]
        let mut retire_sidecar_wal: Option<bool> = None;
        // Whether a salvage cut that WAL, at this open or an earlier one that
        // did not finish: its cursors go with it.
        #[cfg(all(feature = "wal", feature = "grafeo-file"))]
        let mut salvaged_sidecar_wal = false;
        // The cursors of that WAL a salvage could not read.
        #[cfg(all(feature = "wal", feature = "grafeo-file"))]
        let mut unreadable_cursors: Vec<std::path::PathBuf> = Vec::new();
        // The last timestamp the replayed groups reserved for change events.
        #[cfg(all(feature = "wal", feature = "grafeo-file", feature = "cdc"))]
        let mut replayed_clock = None;
        // Whether that WAL holds damage a salvaging open stopped at: it is
        // then moved aside instead of removed.
        #[cfg(feature = "wal")]
        let mut set_aside_sidecar_wal = false;

        // Whether this open creates the database file, which then stores the
        // configuration (see `stored_config`).
        #[cfg(feature = "grafeo-file")]
        let mut creates_the_file = false;
        // Whether the file holds RDF sections of 0.6.0-beta.1, written in the
        // current version once it is open.
        #[cfg(all(feature = "grafeo-file", feature = "triple-store"))]
        let mut upgrades_rdf_sections = false;
        // Whether the file holds its graphs in an older version, or no image:
        // the WAL then marks its segments (`WalOptions::over_older_image`).
        #[cfg(all(feature = "wal", feature = "grafeo-file"))]
        let mut over_older_image = true;

        // The migration lock while a read-write open creates a database at a
        // missing path, released once the database exists (see
        // `migration::decide_read_write`).
        #[cfg(feature = "grafeo-file")]
        let mut create_lock: Option<migration::MigrateLock> = None;

        // --- Single-file format (.grafeo) ---
        #[cfg(feature = "grafeo-file")]
        let file_manager: Option<Arc<GrafeoFileManager>> = if is_read_only {
            // Read-only mode: load the file (and replay its sidecar WAL)
            // under a shared lock and write nothing; no WAL is opened.
            let Some(ref db_path) = database_path else {
                return Err(grafeo_common::utils::error::Error::InvalidValue(
                    "read-only mode requires a database path".to_string(),
                ));
            };
            // Only a read-write open finishes a migration a crash cut off.
            migration::check_read_only(db_path)?;
            match detect(db_path)? {
                // A 0.5.x database is read into memory as it is: a file with
                // its sidecar WAL, a WAL directory by replaying its WAL.
                // Nothing keeps it open, and nothing migrates it.
                on_disk @ (OnDisk::LegacyFile | OnDisk::WalDirectory) => {
                    // The 0.5.x reader loads into the LPG store: a build
                    // without it would open an empty database.
                    {
                        // It is never encrypted, and only a read-write open
                        // migrates it into an encrypted file.
                        if keys.is_encrypted() {
                            return Err(Error::InvalidValue(format!(
                                "the database is not encrypted, open it without a key: {} \
                                 (written by 0.5.x; a read-write open with the key migrates \
                                 it into an encrypted 0.6 file)",
                                db_path.display()
                            )));
                        }
                        grafeo_common::grafeo_info!(
                            "{} was written by Grafeo 0.5.x and is read in place; a read-write \
                             open migrates it to the 0.6 format (and keeps the 0.5.x files as \
                             {}.pre-0.6)",
                            db_path.display(),
                            db_path.display()
                        );
                        #[cfg(feature = "vector-index")]
                        {
                            reads_a_0_5_database = true;
                        }
                        if on_disk == OnDisk::WalDirectory {
                            Self::load_legacy_directory(
                                db_path,
                                &store,
                                &catalog,
                                #[cfg(feature = "triple-store")]
                                &rdf_store,
                                config.wal_salvage(),
                            )?;
                        } else {
                            Self::load_legacy_file(
                                db_path,
                                &store,
                                &catalog,
                                #[cfg(feature = "triple-store")]
                                &rdf_store,
                                config.wal_salvage(),
                            )?;
                        }
                        None
                    }
                }
                // The manager says what is wrong with a file it cannot read.
                OnDisk::Current | OnDisk::Unknown if db_path.is_file() => {
                    let fm = GrafeoFileManager::open_read_only_with_cipher_for(db_path, |id| {
                        keys.container_cipher(id)
                    })?;
                    // Without the `wal` feature its commits since the last
                    // checkpoint cannot be replayed: the file alone would
                    // show the database without them.
                    #[cfg(not(feature = "wal"))]
                    Self::refuse_unreplayable_sidecar_wal(db_path)?;
                    {
                        // Its parts read back from the file (#713): the
                        // store holds the file, never the manager.
                        store.attach_files(Arc::new(fm.chunk_reader()));
                        // Refused when it holds data this build cannot
                        // read: it would show the database without it.
                        let loaded = fm.read_image(|image| {
                            sections::load_sections(
                                image,
                                Some(db_path),
                                &store,
                                &catalog,
                                #[cfg(feature = "triple-store")]
                                &rdf_store,
                            )
                        })?;
                        Self::continue_from_checkpoint(&fm, &store);
                        row_group_sections::restore_row_group_history(
                            &store,
                            &transaction_manager,
                            loaded.history,
                        );
                        repairs = loaded.repairs;
                    }
                    // A writer that exited without `close()` left its commits
                    // since the last checkpoint in the sidecar WAL. They are
                    // replayed into memory, as a read-write open replays them,
                    // and nothing is written (a torn tail stays for the next
                    // read-write open, which seals it, or with `wal_enabled`
                    // off removes it with the WAL). The shared lock keeps writers
                    // out, so the WAL does not change while it is read.
                    #[cfg(feature = "wal")]
                    if fm.has_sidecar_wal() {
                        if Self::holds_first_format_wal(&fm.sidecar_wal_path())? {
                            let recovered = WalRecovery::with_cipher(
                                fm.sidecar_wal_path(),
                                keys.wal_cipher(fm.database_id()),
                            )
                            .with_salvage(config.wal_salvage())
                            .recover_with_tail()?;
                            Self::apply_wal_records(
                                &fm.sidecar_wal_path(),
                                &store,
                                &catalog,
                                #[cfg(feature = "triple-store")]
                                &rdf_store,
                                &recovered.records,
                            )?;
                        } else {
                            let replayed = replay::replay(
                                &fm.sidecar_wal_path(),
                                Self::scan_options(&fm, &keys, config.wal_salvage()),
                                &replay::Targets {
                                    store: &store,
                                    #[cfg(feature = "triple-store")]
                                    rdf: &rdf_store,
                                    catalog: &catalog,
                                    history: Some(&transaction_manager),
                                },
                            )?;
                            #[cfg(feature = "cdc")]
                            {
                                replayed_clock = replayed.clock;
                            }
                            #[cfg(not(feature = "cdc"))]
                            let _ = replayed;
                        }
                    }
                    Some(Arc::new(fm))
                }
                OnDisk::Missing => {
                    return Err(grafeo_common::utils::error::Error::InvalidValue(format!(
                        "read-only open requires an existing database: {} does not exist",
                        db_path.display()
                    )));
                }
                _ => return Err(not_a_database(db_path)),
            }
        } else if let Some(ref db_path) = database_path {
            // An existing path opens as what it holds, whatever the storage
            // format; the format only decides about a missing path, which is
            // always created as a single file. A migration a crash cut off is
            // finished first: until then the database file can be missing,
            // and the path would look new. A decision that creates a database
            // at a missing path is taken holding the migration lock, which a
            // migration holds while the file is missing between its renames.
            #[allow(
                deprecated,
                reason = "the crate names its own deprecated variant, until 0.7.0 removes it"
            )]
            let creates_nothing =
                config.storage_format == crate::config::StorageFormat::WalDirectory;
            // Refused before the migration lock creates the directory its
            // file goes in.
            if creates_nothing && migration::nothing_at(db_path)? {
                return Err(wal_directories_are_no_longer_created(db_path));
            }
            let (on_disk, lock) = migration::decide_read_write(db_path)?;
            create_lock = lock;
            let fm = match on_disk {
                OnDisk::Missing => {
                    if creates_nothing {
                        return Err(wal_directories_are_no_longer_created(db_path));
                    }
                    Self::refuse_leftover_sidecar_wal(db_path)?;
                    {
                        creates_the_file = true;
                    }
                    let database_id = new_database_id();
                    GrafeoFileManager::create_with_id(
                        db_path,
                        database_id,
                        keys.container_cipher(database_id),
                    )?
                }
                // A 0.5.x database (a file, or a WAL directory) is migrated
                // to a single file in the 0.6 format at the same path
                // (encrypted when a key is configured), then opened.
                OnDisk::LegacyFile | OnDisk::WalDirectory => {
                    // Taken only for a path that was missing: the migration
                    // takes the lock itself.
                    drop(create_lock.take());
                    migration::migrate(db_path, &config)?;
                    GrafeoFileManager::open_with_cipher_for(db_path, |id| {
                        keys.container_cipher(id)
                    })?
                }
                // The migration reads the old database into the LPG store,
                // so a build without it cannot migrate.
                // For any other file the manager says what is wrong.
                OnDisk::Current | OnDisk::Unknown if db_path.is_file() => {
                    let fm = GrafeoFileManager::open_with_cipher_for(db_path, |id| {
                        keys.container_cipher(id)
                    })?;
                    // Without the `wal` feature its commits since the last
                    // checkpoint cannot be replayed, and `close()` would
                    // remove the WAL that holds them.
                    #[cfg(not(feature = "wal"))]
                    Self::refuse_unreplayable_sidecar_wal(db_path)?;
                    fm
                }
                _ => return Err(not_a_database(db_path)),
            };

            // What earlier opens and crashed queries left in this open's
            // spill directory goes, under the exclusive lock, before the
            // spill account measures the volume.
            spill_directory::remove_leftovers(&spill_layout);

            // A 0.6.0-beta.1 file's RDF sections are written in the current
            // version right after the load, once a copy of the file is kept.
            #[cfg(feature = "triple-store")]
            {
                upgrades_rdf_sections =
                    fm.read_image(|image| Ok(sections::holds_beta_rdf_sections(image)))?;
                if upgrades_rdf_sections {
                    migration::keep_copy(&fm, migration::KEPT_BETA_SUFFIX)?;
                }
            }

            {
                // Its parts read back from the file (#713).
                store.attach_files(Arc::new(fm.chunk_reader()));
                // Refused when it holds data this build cannot read: the
                // next checkpoint would write the file without it.
                let loaded = fm.read_image(|image| {
                    #[cfg(feature = "wal")]
                    {
                        over_older_image = migration::graph_section_version(image)
                            != Some(grafeo_core::graph::rowgroup::section::LPG_SECTION_VERSION);
                    }
                    sections::load_sections(
                        image,
                        Some(db_path),
                        &store,
                        &catalog,
                        #[cfg(feature = "triple-store")]
                        &rdf_store,
                    )
                })?;
                // The graphs hold the active image's chunks: the next
                // checkpoint writes only what changes from here on (the
                // replay below included).
                row_group_sections::follow_image(&store, fm.active_image());
                Self::continue_from_checkpoint(&fm, &store);
                row_group_sections::restore_row_group_history(
                    &store,
                    &transaction_manager,
                    loaded.history,
                );
                repairs = loaded.repairs;
            }

            // A stored feed is durable only through the WAL: a writable open
            // without one is refused before it writes anything.
            #[cfg(feature = "cdc")]
            if (cfg!(not(feature = "wal")) || !config.wal_enabled())
                && catalog.cdc_config().is_some_and(|record| record.enabled)
            {
                return Err(config_error(crate::config::ConfigError::CdcWithoutWal));
            }

            // A sidecar WAL holds the commits since the last checkpoint that a
            // writer left without `close()`: they are replayed whatever
            // `wal_enabled` says (it decides only whether new commits are
            // logged), and reach the file at the next checkpoint, before
            // `close()` removes the WAL.
            #[cfg(feature = "wal")]
            if fm.has_sidecar_wal() {
                if Self::holds_first_format_wal(&fm.sidecar_wal_path())? {
                    let recovery = WalRecovery::with_cipher(
                        fm.sidecar_wal_path(),
                        keys.wal_cipher(fm.database_id()),
                    )
                    .with_salvage(config.wal_salvage());
                    let recovered = recovery.recover_with_tail()?;
                    set_aside_sidecar_wal = recovered.damage.is_some();
                    Self::apply_wal_records(
                        &fm.sidecar_wal_path(),
                        &store,
                        &catalog,
                        #[cfg(feature = "triple-store")]
                        &rdf_store,
                        &recovered.records,
                    )?;
                    retire_sidecar_wal = Some(!recovered.records.is_empty());
                } else {
                    let replayed = replay::replay(
                        &fm.sidecar_wal_path(),
                        Self::scan_options(&fm, &keys, config.wal_salvage()),
                        &replay::Targets {
                            store: &store,
                            #[cfg(feature = "triple-store")]
                            rdf: &rdf_store,
                            catalog: &catalog,
                            history: Some(&transaction_manager),
                        },
                    )?;
                    // Cut what no commit finished (a torn group) before the
                    // writer continues after the last complete group.
                    replayed.end.cut_torn_tail()?;
                    #[cfg(feature = "cdc")]
                    {
                        replayed_clock = replayed.clock;
                    }
                    wal_start_lsn = replayed.end.end_lsn.max(fm.active_header().checkpoint_lsn);
                    if !config.wal_enabled() {
                        retire_sidecar_wal = Some(replayed.groups > 0);
                    }
                    // The positions after a salvage's cut are used: a backup
                    // chain or a cursor may end there, over commits that are
                    // gone. So the log goes on past all of them.
                    let wal_dir = fm.sidecar_wal_path();
                    if let Some(set_aside) = grafeo_storage::wal::set_aside_end(&wal_dir)? {
                        // A cursor that cannot be read may name a position
                        // past what is left of the log: the log goes on far
                        // past the highest one known instead, 256 TiB of log.
                        const PAST_AN_UNREADABLE_CURSOR: u64 = 1 << 48;
                        let backup = match backup::read_backup_cursor(&wal_dir) {
                            Ok(cursor) => cursor.and_then(|cursor| cursor.wal_lsn),
                            Err(_) => {
                                unreadable_cursors
                                    .push(wal_dir.join(grafeo_storage::wal::BACKUP_CURSOR_FILE));
                                None
                            }
                        };
                        wal_start_lsn = wal_start_lsn.max(set_aside).max(backup.unwrap_or(0));
                        #[cfg(feature = "cdc")]
                        if cdc_cursor::default_exists(&wal_dir) {
                            match cdc_cursor::read_default(&wal_dir) {
                                Ok(cursor) => wal_start_lsn = wal_start_lsn.max(cursor.lsn),
                                Err(_) => {
                                    unreadable_cursors.push(cdc_cursor::default_path(&wal_dir));
                                }
                            }
                        }
                        if !unreadable_cursors.is_empty() {
                            wal_start_lsn = wal_start_lsn
                                .checked_add(PAST_AN_UNREADABLE_CURSOR)
                                .ok_or(grafeo_storage::wal::WalError::LsnOverflow)?;
                        }
                        retire_sidecar_wal = Some(true);
                        salvaged_sidecar_wal = true;
                    }
                }
            }

            Some(Arc::new(fm))
        } else {
            None
        };

        // The new database file exists now: other opens may look at the
        // path again.
        #[cfg(feature = "grafeo-file")]
        drop(create_lock);

        // Without the single file there is no exclusive lock to remove them
        // under earlier: they go here.
        #[cfg(not(feature = "grafeo-file"))]
        spill_directory::remove_leftovers(&spill_layout);

        // The spill account, measured after the leftovers went.
        let spill_account = spill_budget::open_account(
            config.spill_limit(),
            spill_layout.root.as_deref(),
            budget,
            #[cfg(feature = "grafeo-file")]
            file_manager.as_ref(),
            is_read_only,
        );

        // The WAL is the sidecar directory of the database file. It opens once
        // the open has replayed (and, if need be, retired) what the sidecar
        // held: see `open_wal` below. A read-only open, and one with
        // `wal_enabled` off, logs nothing and opens none.
        #[cfg(feature = "wal")]
        let wal: Option<Arc<grafeo_storage::wal::Wal>> = None;
        #[cfg(feature = "wal")]
        let wal_flusher: Option<grafeo_storage::wal::AdaptiveFlusher> = None;

        // The plan cache, bounded by the setting under the memory budget.
        let query_cache = Arc::new(QueryCache::with_limit(
            config
                .plan_cache_limit()
                .bytes_under(buffer_manager.hard_limit()),
        ));

        // After all snapshot/WAL recovery, the database continues at the
        // highest epoch the file, its WAL or any graph reached, collected at
        // the collect horizon; the history goes on from here: a read at a
        // time from now on finds its epoch.
        Self::continue_epochs(&store, &transaction_manager)?;
        // The counts the planner reads, as the open found them, anchor the
        // plans; a large move of one from now on moves the planning
        // generation.
        store.attach_planning_generation(Arc::clone(query_cache.planning_generation()));
        store.anchor_plan_statistics();

        // The stored setting, or `Config::with_cdc()` for this open only (as
        // every stored setting): only the stored one keeps a durable feed.
        #[cfg(feature = "cdc")]
        let cdc_enabled_val = {
            let stored = catalog.cdc_config().is_some_and(|record| record.enabled);
            if config.cdc_enabled() && !stored && config.path().is_some() {
                grafeo_common::grafeo_warn!(
                    "change data capture is on for this open only: Config::with_cdc() does not \
                     store it with the database; GrafeoDB::set_cdc(true) stores it"
                );
            }
            config.cdc_enabled() || stored
        };
        #[cfg(all(feature = "wal", feature = "grafeo-file"))]
        let wal_retention_limit = config.wal_retention_limit();
        #[cfg(feature = "cdc")]
        let cdc_log = {
            let log = crate::cdc::CdcLog::with_retention(
                config.cdc_retention_under(buffer_manager.hard_limit()),
            );
            log.attach_memory(Arc::clone(&buffer_manager));
            // Its timestamps go on past what the checkpoint stored and what
            // the replayed log reserved, so they rise across reopens.
            if let Some(record) = catalog.cdc_config() {
                log.clock()
                    .update(grafeo_common::types::HlcTimestamp::from_u64(record.clock));
            }
            catalog.attach_cdc_clock(Arc::clone(log.clock()));
            #[cfg(all(feature = "wal", feature = "grafeo-file"))]
            if let Some(floor) = replayed_clock {
                log.clock().update(floor);
            }
            Arc::new(log)
        };

        let mut db = Self {
            config,
            store: Some(store),
            catalog,
            #[cfg(feature = "triple-store")]
            rdf_store,
            transaction_manager,
            buffer_manager,
            consumers: Vec::new(),
            #[cfg(feature = "wal")]
            wal,
            query_cache,
            commit_counter: Arc::new(AtomicUsize::new(0)),
            is_open: RwLock::new(true),
            opened: false,
            slots: Arc::default(),
            #[cfg(feature = "wal")]
            backup_lock: parking_lot::Mutex::new(()),
            #[cfg(feature = "cdc")]
            cdc_log,
            #[cfg(feature = "cdc")]
            cdc_enabled: std::sync::atomic::AtomicBool::new(cdc_enabled_val),
            #[cfg(feature = "embed")]
            embedding_models: RwLock::new(hashbrown::HashMap::new()),
            #[cfg(feature = "grafeo-file")]
            file_manager,
            #[cfg(feature = "grafeo-file")]
            checkpoint_timer: parking_lot::Mutex::new(None),
            #[cfg(feature = "grafeo-file")]
            checkpoint_triggers: parking_lot::Mutex::new(crate::admin::CheckpointTriggers::none()),
            #[cfg(feature = "grafeo-file")]
            checkpoint_failures: Arc::default(),
            #[cfg(feature = "grafeo-file")]
            checkpoint_counts: Arc::default(),
            #[cfg(all(feature = "grafeo-file", feature = "testing-crash-injection"))]
            checkpoint_rearm_gate: Arc::default(),
            #[cfg(feature = "wal")]
            wal_records_at_checkpoint: Arc::new(AtomicU64::new(0)),
            #[cfg(all(feature = "wal", feature = "grafeo-file"))]
            wal_retention: Arc::new(wal_retention::WalRetention::new(wal_retention_limit)),
            #[cfg(feature = "wal")]
            wal_flusher: parking_lot::Mutex::new(wal_flusher),
            #[cfg(feature = "wal")]
            backend_wal_lock: parking_lot::Mutex::new(None),
            _spill_root: spill_layout.root_guard.clone(),
            #[cfg(all(feature = "vector-index", feature = "wal"))]
            vector_cache: spill_layout.vector_cache.clone(),
            spill_account,
            external_read_store: None,
            external_write_store: None,
            #[cfg(feature = "metrics")]
            metrics: Some(Arc::new(crate::metrics::MetricsRegistry::new())),
            current_graph: RwLock::new(None),
            current_schema: RwLock::new(None),
            current_time_zone: RwLock::new(None),
            read_only: is_read_only,
            projections: Arc::new(RwLock::new(std::collections::HashMap::new())),
            immediate_writes: std::sync::OnceLock::new(),
            open_warnings: Vec::new(),
        };

        // Register storage sections as memory consumers for pressure tracking
        db.register_section_consumers();

        // With `wal_enabled` off, no WAL of this handle marks or trims the
        // sidecar WAL it replayed: left in place, a crash after a later
        // checkpoint would replay it over the newer image and revert what
        // changed since. The replayed commits are written to the file now,
        // whose header records the end of the replayed log, and the WAL is
        // removed. A crash before the removal replays nothing again: the log
        // ends where the file's checkpoint starts it (a WAL of the first
        // format replays again, harmlessly, as its replay skips what the
        // file holds).
        #[cfg(feature = "wal")]
        if let (Some(held_records), Some(fm)) = (retire_sidecar_wal, db.file_manager.clone()) {
            if held_records {
                flush::flush_covering(&fm, &db.checkpoint_sources()?, Some(wal_start_lsn))?;
                over_older_image = false;
            }
            grafeo_common::testing::crash::maybe_crash("open:before_remove_replayed_wal");
            // Before the set-aside directories move out of the sidecar: they
            // tell the next open that a salvage did not finish.
            if salvaged_sidecar_wal {
                let wal_dir = fm.sidecar_wal_path();
                backup::remove_backup_cursor(&wal_dir)?;
                grafeo_common::testing::crash::maybe_crash("open:after_salvaged_backup_cursor");
                #[cfg(feature = "cdc")]
                cdc_cursor::remove_default(&wal_dir)?;
                grafeo_common::testing::crash::maybe_crash("open:after_salvaged_cdc_cursor");
            }
            if set_aside_sidecar_wal {
                let kept = fm.set_aside_sidecar_wal()?;
                grafeo_common::grafeo_warn!(
                    "salvaged the WAL of {}: the commits after its damage are not replayed, \
                     the WAL is kept in {}",
                    fm.path().display(),
                    kept.display()
                );
            } else {
                fm.remove_sidecar_wal()?;
            }
            // Durable before this handle commits past the log: a power loss
            // must not bring the sidecar back with its backup cursor.
            flush::sync_parent_dir(&fm.sidecar_wal_path())?;
        }
        Self::injected_open_failure("open:sidecar_retired")?;

        // The WAL continues after the replayed log, or, once the open removed
        // the sidecar, at the log position the file's checkpoint recorded.
        #[cfg(feature = "wal")]
        if !is_read_only
            && db.config.wal_enabled()
            && let Some(fm) = db.file_manager.clone()
        {
            if retire_sidecar_wal.is_some() {
                wal_start_lsn = fm.active_header().checkpoint_lsn;
            }
            // Never below the image's checkpoint LSN: without a sidecar (a
            // clean close removed it) the log starts where the image ends.
            db.open_wal(
                &fm,
                &keys,
                wal_start_lsn.max(fm.active_header().checkpoint_lsn),
                over_older_image,
            )?;
        }
        Self::injected_open_failure("open:wal_opened")?;

        // Embeddings an older build spilled come back into their columns
        // (#594), before the checkpoint timer could write the store. A 0.5.x
        // database read in place gets every vector index built again: one that
        // reloaded its spilled embeddings before it closed left no old file,
        // and an index that missed the embeddings set while spilled.
        #[cfg(all(feature = "grafeo-file", feature = "vector-index"))]
        db.fold_in_legacy_spill(
            &legacy_spill_directories
                .into_iter()
                .filter(|directory| directory.derived || reads_a_0_5_database)
                .collect::<Vec<_>>(),
            reads_a_0_5_database,
        )?;
        Self::injected_open_failure("open:legacy_spill_folded")?;

        // A stored procedure the configuration registers a procedure in
        // place of fails the open, before it writes anything.
        db.refuse_stored_procedures_registered()?;

        // The cursor follows the stored setting: one missing (removed by
        // hand, or a crash before a toggle's checkpoint wrote the setting)
        // starts at the image's checkpoint, which loses nothing; one left
        // behind by a setting stored off goes. Before the checkpoint timer
        // starts, so no checkpoint releases the log after the image first.
        #[cfg(all(feature = "cdc", feature = "wal", feature = "grafeo-file"))]
        if !db.read_only
            && let (Some(fm), Some(wal)) = (db.file_manager.as_ref(), db.wal.as_ref())
        {
            let stored = db.catalog.cdc_config().is_some_and(|record| record.enabled);
            cdc_cursor::follow_setting(wal.dir(), stored, fm.active_header().checkpoint_lsn)?;
            // Commits raise the mark from here on.
            wal.set_mark(if stored { db.feed_events_end() } else { 0 });
        }
        Self::injected_open_failure("open:cdc_cursor_followed")?;

        // Phase 8a: apply per-section ForceDisk overrides. Each section
        // type configured as ForceDisk triggers a targeted spill of its
        // matching consumer; sections with Auto/ForceRam are left alone.
        // Must happen after register_section_consumers() which creates
        // the consumers we're about to spill.
        db.apply_force_disk_overrides();

        // A vector index a first use builds is a change the next read-write
        // close or checkpoint saves. Weak, so a store handle that outlives
        // the database does not keep the manager.
        #[cfg(all(feature = "grafeo-file", feature = "vector-index"))]
        if let Some(store) = db.root_store() {
            use grafeo_core::graph::rowgroup::IndexNotice;

            let saves = !db.read_only && db.file_manager.is_some();
            let manager = Arc::downgrade(&db.transaction_manager);
            // With the vector store kept on disk, a first use's build goes back
            // there before its search returns, as the open's spill did.
            let force_disk = db
                .config
                .section_configs()
                .get(&grafeo_common::storage::SectionType::VectorStore)
                .is_some_and(|config| {
                    config.tier == grafeo_common::storage::TierOverride::ForceDisk
                });
            let buffers = Arc::downgrade(&db.buffer_manager);
            store.attach_index_notice(Arc::new(move |notice: IndexNotice<'_>| match notice {
                IndexNotice::Built => {
                    if saves && let Some(manager) = manager.upgrade() {
                        manager.count_own_change();
                    }
                    if force_disk && let Some(buffers) = buffers.upgrade() {
                        buffers.spill_consumer_by_name("section:VectorStore");
                    }
                }
                IndexNotice::Unusable { index, error } => {
                    grafeo_common::grafeo_warn!(
                        "the saved vector index {index} in the VectorStore section cannot be \
                         used ({error}): its next use builds it from the data"
                    );
                }
                IndexNotice::LeftOut { index, error } => {
                    grafeo_common::grafeo_warn!(
                        "the saved vector index {index} cannot be copied ({error}): the copy or \
                         checkpoint is written without it, and builds it from the data at its \
                         first use"
                    );
                }
            }));
        }

        // The RDF sections of a 0.6.0-beta.1 file, written in the current
        // version now (its copy is kept).
        #[cfg(all(feature = "grafeo-file", feature = "triple-store"))]
        if upgrades_rdf_sections && let Some(fm) = db.file_manager.clone() {
            db.checkpoint_to_file(&fm)?;
        }

        // A new database file stores its configuration, written at once so
        // the next open reads it from the image (it reads the record before
        // it replays the WAL).
        #[cfg(feature = "grafeo-file")]
        if creates_the_file
            && let (Some(fm), Some(path)) = (db.file_manager.clone(), database_path.as_deref())
        {
            db.catalog
                .set_stored_config(Some(stored_config::record_of(&db.config, path)));
            db.checkpoint_to_file(&fm)?;
        }
        Self::injected_open_failure("open:checkpointed")?;

        db.open_warnings = db.open_warnings_after_open(undetected_memory(budget, detected_memory));
        #[cfg(feature = "grafeo-file")]
        let repaired = !repairs.is_empty();
        #[cfg(feature = "grafeo-file")]
        db.open_warnings.extend(repairs);
        #[cfg(all(feature = "wal", feature = "grafeo-file"))]
        db.open_warnings.extend(
            unreadable_cursors
                .into_iter()
                .map(|file| crate::admin::OpenWarning::UnreadableCursor { file }),
        );
        for warning in &db.open_warnings {
            grafeo_common::grafeo_warn!("{warning}");
        }
        // What the load repaired is a change the next read-write close or
        // checkpoint saves too, counted once the open has completed: an open
        // that fails writes nothing.
        #[cfg(feature = "grafeo-file")]
        if repaired {
            db.transaction_manager.count_own_change();
        }
        // Start the automatic checkpointer if a trigger is configured.
        #[cfg(feature = "grafeo-file")]
        {
            *db.checkpoint_triggers.lock() = db.config.checkpoint_triggers();
            db.start_checkpoint_timer();
        }
        db.opened = true;
        Ok(db)
    }

    pub(crate) fn with_store(store: Arc<dyn GraphBackend>, config: Config) -> Result<Self> {
        config.validate().map_err(config_error)?;

        // Commits continue from the epoch the store is at.
        let transaction_manager = Arc::new(TransactionManager::new());
        transaction_manager.sync_epoch(store.committed_epoch());

        let (budget, detected_memory) = memory_budget(&config);
        transaction_manager
            .set_snapshot_retention_limit(config.snapshot_retention_limit_for(budget));
        let config = config.with_open_memory_budget(budget);
        let memory_warning = undetected_memory(budget, detected_memory);
        if let Some(warning) = &memory_warning {
            grafeo_common::grafeo_warn!("{warning}");
        }
        let buffer_config = BufferManagerConfig::with_budget(budget);
        let buffer_manager = BufferManager::new(buffer_config);
        transaction_manager.attach_memory(Arc::clone(&buffer_manager));
        #[cfg(feature = "triple-store")]
        let rdf_store = Arc::new(RdfStore::new());
        #[cfg(feature = "triple-store")]
        rdf_store.attach_memory(Arc::clone(&buffer_manager));
        // What it keeps for readers at an older snapshot goes when the last
        // of them ends.
        #[cfg(feature = "triple-store")]
        transaction_manager.on_reader_end(Self::release_rdf_snapshots(
            &rdf_store,
            &transaction_manager,
        ));
        #[cfg(feature = "cdc")]
        let cdc_log = Arc::new(crate::cdc::CdcLog::with_retention(
            config.cdc_retention_under(buffer_manager.hard_limit()),
        ));
        #[cfg(feature = "cdc")]
        cdc_log.attach_memory(Arc::clone(&buffer_manager));

        // The plan cache, bounded by the setting under the memory budget.
        let query_cache = Arc::new(QueryCache::with_limit(
            config
                .plan_cache_limit()
                .bytes_under(buffer_manager.hard_limit()),
        ));

        #[cfg(feature = "cdc")]
        let cdc_enabled_val = config.cdc_enabled();
        #[cfg(all(feature = "wal", feature = "grafeo-file"))]
        let wal_retention_limit = config.wal_retention_limit();

        let mut db = Self {
            config,
            store: None,
            catalog: Arc::new(Catalog::new()),
            #[cfg(feature = "triple-store")]
            rdf_store,
            transaction_manager,
            buffer_manager,
            consumers: Vec::new(),
            #[cfg(feature = "wal")]
            wal: None,
            query_cache,
            commit_counter: Arc::new(AtomicUsize::new(0)),
            is_open: RwLock::new(true),
            opened: false,
            slots: Arc::default(),
            #[cfg(feature = "wal")]
            backup_lock: parking_lot::Mutex::new(()),
            #[cfg(feature = "cdc")]
            cdc_log,
            #[cfg(feature = "cdc")]
            cdc_enabled: std::sync::atomic::AtomicBool::new(cdc_enabled_val),
            #[cfg(feature = "embed")]
            embedding_models: RwLock::new(hashbrown::HashMap::new()),
            #[cfg(feature = "grafeo-file")]
            file_manager: None,
            #[cfg(feature = "grafeo-file")]
            checkpoint_timer: parking_lot::Mutex::new(None),
            #[cfg(feature = "grafeo-file")]
            checkpoint_triggers: parking_lot::Mutex::new(crate::admin::CheckpointTriggers::none()),
            #[cfg(feature = "grafeo-file")]
            checkpoint_failures: Arc::default(),
            #[cfg(feature = "grafeo-file")]
            checkpoint_counts: Arc::default(),
            #[cfg(all(feature = "grafeo-file", feature = "testing-crash-injection"))]
            checkpoint_rearm_gate: Arc::default(),
            #[cfg(feature = "wal")]
            wal_records_at_checkpoint: Arc::new(AtomicU64::new(0)),
            #[cfg(all(feature = "wal", feature = "grafeo-file"))]
            wal_retention: Arc::new(wal_retention::WalRetention::new(wal_retention_limit)),
            #[cfg(feature = "wal")]
            wal_flusher: parking_lot::Mutex::new(None),
            #[cfg(feature = "wal")]
            backend_wal_lock: parking_lot::Mutex::new(None),
            _spill_root: None,
            #[cfg(all(feature = "vector-index", feature = "wal"))]
            vector_cache: None,
            spill_account: None,
            external_read_store: Some(Arc::clone(&store) as Arc<dyn GraphStore>),
            external_write_store: Some(Arc::clone(&store)),
            #[cfg(feature = "metrics")]
            metrics: Some(Arc::new(crate::metrics::MetricsRegistry::new())),
            current_graph: RwLock::new(None),
            current_schema: RwLock::new(None),
            current_time_zone: RwLock::new(None),
            read_only: false,
            projections: Arc::new(RwLock::new(std::collections::HashMap::new())),
            immediate_writes: std::sync::OnceLock::new(),
            open_warnings: memory_warning.into_iter().collect(),
        };
        // What it holds besides the backend (its RDF store and ring, its CDC
        // log) reports to the buffer manager, as on the built-in store.
        db.register_section_consumers();
        #[cfg(feature = "wal")]
        db.open_backend_wal(&store)?;
        db.refuse_stored_procedures_registered()?;
        db.opened = true;
        Ok(db)
    }

    pub(crate) fn with_read_store(store: Arc<dyn GraphStore>, config: Config) -> Result<Self> {
        config.validate().map_err(config_error)?;

        // Commits continue from the epoch the store is at.
        let transaction_manager = Arc::new(TransactionManager::new());
        transaction_manager.sync_epoch(store.committed_epoch());

        let (budget, detected_memory) = memory_budget(&config);
        transaction_manager
            .set_snapshot_retention_limit(config.snapshot_retention_limit_for(budget));
        let config = config.with_open_memory_budget(budget);
        let memory_warning = undetected_memory(budget, detected_memory);
        if let Some(warning) = &memory_warning {
            grafeo_common::grafeo_warn!("{warning}");
        }
        let buffer_config = BufferManagerConfig::with_budget(budget);
        let buffer_manager = BufferManager::new(buffer_config);
        transaction_manager.attach_memory(Arc::clone(&buffer_manager));
        #[cfg(feature = "triple-store")]
        let rdf_store = Arc::new(RdfStore::new());
        #[cfg(feature = "triple-store")]
        rdf_store.attach_memory(Arc::clone(&buffer_manager));
        // What it keeps for readers at an older snapshot goes when the last
        // of them ends.
        #[cfg(feature = "triple-store")]
        transaction_manager.on_reader_end(Self::release_rdf_snapshots(
            &rdf_store,
            &transaction_manager,
        ));
        #[cfg(feature = "cdc")]
        let cdc_log = Arc::new(crate::cdc::CdcLog::with_retention(
            config.cdc_retention_under(buffer_manager.hard_limit()),
        ));
        #[cfg(feature = "cdc")]
        cdc_log.attach_memory(Arc::clone(&buffer_manager));

        // The plan cache, bounded by the setting under the memory budget.
        let query_cache = Arc::new(QueryCache::with_limit(
            config
                .plan_cache_limit()
                .bytes_under(buffer_manager.hard_limit()),
        ));

        #[cfg(feature = "cdc")]
        let cdc_enabled_val = config.cdc_enabled();
        #[cfg(all(feature = "wal", feature = "grafeo-file"))]
        let wal_retention_limit = config.wal_retention_limit();

        let mut db = Self {
            config,
            store: None,
            catalog: Arc::new(Catalog::new()),
            #[cfg(feature = "triple-store")]
            rdf_store,
            transaction_manager,
            buffer_manager,
            consumers: Vec::new(),
            #[cfg(feature = "wal")]
            wal: None,
            query_cache,
            commit_counter: Arc::new(AtomicUsize::new(0)),
            is_open: RwLock::new(true),
            opened: false,
            slots: Arc::default(),
            #[cfg(feature = "wal")]
            backup_lock: parking_lot::Mutex::new(()),
            #[cfg(feature = "cdc")]
            cdc_log,
            #[cfg(feature = "cdc")]
            cdc_enabled: std::sync::atomic::AtomicBool::new(cdc_enabled_val),
            #[cfg(feature = "embed")]
            embedding_models: RwLock::new(hashbrown::HashMap::new()),
            #[cfg(feature = "grafeo-file")]
            file_manager: None,
            #[cfg(feature = "grafeo-file")]
            checkpoint_timer: parking_lot::Mutex::new(None),
            #[cfg(feature = "grafeo-file")]
            checkpoint_triggers: parking_lot::Mutex::new(crate::admin::CheckpointTriggers::none()),
            #[cfg(feature = "grafeo-file")]
            checkpoint_failures: Arc::default(),
            #[cfg(feature = "grafeo-file")]
            checkpoint_counts: Arc::default(),
            #[cfg(all(feature = "grafeo-file", feature = "testing-crash-injection"))]
            checkpoint_rearm_gate: Arc::default(),
            #[cfg(feature = "wal")]
            wal_records_at_checkpoint: Arc::new(AtomicU64::new(0)),
            #[cfg(all(feature = "wal", feature = "grafeo-file"))]
            wal_retention: Arc::new(wal_retention::WalRetention::new(wal_retention_limit)),
            #[cfg(feature = "wal")]
            wal_flusher: parking_lot::Mutex::new(None),
            #[cfg(feature = "wal")]
            backend_wal_lock: parking_lot::Mutex::new(None),
            _spill_root: None,
            #[cfg(all(feature = "vector-index", feature = "wal"))]
            vector_cache: None,
            spill_account: None,
            external_read_store: Some(store),
            external_write_store: None,
            #[cfg(feature = "metrics")]
            metrics: Some(Arc::new(crate::metrics::MetricsRegistry::new())),
            current_graph: RwLock::new(None),
            current_schema: RwLock::new(None),
            current_time_zone: RwLock::new(None),
            read_only: true,
            projections: Arc::new(RwLock::new(std::collections::HashMap::new())),
            immediate_writes: std::sync::OnceLock::new(),
            open_warnings: memory_warning.into_iter().collect(),
        };
        // What it holds besides the store reports to the buffer manager, as
        // on the built-in store.
        db.register_section_consumers();
        db.opened = true;
        Ok(db)
    }

    pub(crate) fn compact(&self) -> Result<crate::admin::CompactReport> {
        let started = grafeo_common::clock::Instant::now();
        // A collect never fetches (#713): what the rows deleted by its horizon need loads
        // first, so they go, and their values leave as compact() promises.
        if let Some(store) = self.root_store() {
            store.load_for_collect(self.transaction_manager.collect_horizon())?;
        }
        // Collect first, so the checkpoint's saved indexes hold no node the collect took out.
        let versions_collected = u64::try_from(self.collect_garbage()).unwrap_or(u64::MAX);
        // A saved vector index not used yet may hold them still: one loaded is written anew.
        #[cfg(feature = "vector-index")]
        if let Some(store) = self.root_store() {
            store.load_changed_vector_indexes()?;
        }
        let checkpointed = self.checkpoint_now(true)?;
        // The pages of earlier images still hold what this checkpoint left out.
        #[cfg(feature = "grafeo-file")]
        if checkpointed && let Some(fm) = &self.file_manager {
            let _open = self.hold_open()?;
            let passes = [
                ReusedChunks::MovedDown,
                ReusedChunks::Packed,
                ReusedChunks::Packed,
            ];
            self.pack_file(fm, &passes, COMPACT_FREE_PART)?;
            let _checkpoint = fm.checkpoint_guard();
            fm.zero_unused_pages()?;
        }
        self.clear_plan_cache();
        let rows_compressed = match self.root_store() {
            Some(store) => store.compress()?.rows,
            None => 0,
        };
        Ok(crate::admin::CompactReport {
            checkpointed,
            versions_collected,
            rows_compressed: u64::try_from(rows_compressed).unwrap_or(u64::MAX),
            duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        })
    }

    /// The reader-end work of `store` (see
    /// `TransactionManager::on_reader_end`): a check that met a column bound
    /// with a stale side asks for the collect that rebuilds it, so the next
    /// one prunes though no write follows. One atomic load when none asked.
    fn rebuild_stale_bounds(
        store: &Arc<RowGroupStore>,
        transaction_manager: &Arc<TransactionManager>,
    ) -> impl Fn() + Send + Sync + use<> {
        // Weakly, as the RDF store's work below.
        let asked = store.stale_bound_asked();
        let store = Arc::downgrade(store);
        let manager = Arc::downgrade(transaction_manager);
        move || {
            if !asked.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
            let (Some(store), Some(manager)) = (store.upgrade(), manager.upgrade()) else {
                return;
            };
            store.collect_stale_bounds(manager.collect_horizon());
        }
    }

    /// The reader-end work of `rdf_store`: lets what it keeps for readers at
    /// an older snapshot go once the last one that needs it ends, without
    /// waiting for a commit: at a reader's end (a read pin drops, a
    /// transaction aborts or publishes), the RDF writes kept for older
    /// commits' conflict checks and the overlay entries below the read
    /// horizon are released. Both are one atomic load when nothing is kept.
    #[cfg(feature = "triple-store")]
    fn release_rdf_snapshots(
        rdf_store: &Arc<RdfStore>,
        transaction_manager: &Arc<TransactionManager>,
    ) -> impl Fn() + Send + Sync + use<> {
        // The manager holds this work, so it holds nothing that holds data:
        // the store and the manager weakly, and two counts. A strong store
        // would close a cycle (the store's buffer manager holds consumers
        // that hold the manager) and keep the store, its dictionary and its
        // overlay alive past the database (#712).
        let store = Arc::downgrade(rdf_store);
        let entries = rdf_store.overlay().len_counter();
        let kept = transaction_manager.kept_rdf_writes_counter();
        let manager = Arc::downgrade(transaction_manager);
        move || {
            // Every read outside a transaction ends here: two atomic loads
            // when nothing is kept, no upgrade.
            if kept.load(std::sync::atomic::Ordering::Relaxed) == 0
                && entries.load(std::sync::atomic::Ordering::Acquire) == 0
            {
                return;
            }
            let (Some(store), Some(manager)) = (store.upgrade(), manager.upgrade()) else {
                return;
            };
            manager.release_kept_rdf_writes();
            crate::transaction::prune_rdf_overlay(&store, &manager);
        }
    }

    /// Moves the root store, every named graph and the transaction manager
    /// to one epoch, as a live commit keeps them on one: the highest epoch
    /// a store reached (see
    /// [`continue_row_group_epochs`](row_group_sections::continue_row_group_epochs),
    /// which also collects what the load and the replay stamped and anchors
    /// the history). A load leaves them apart: the root store holds the
    /// epoch of the file's checkpoint and of the last commit its WAL logs,
    /// and replay advances the graph each commit lands in (a 0.5.43 WAL
    /// never switched back to the default graph, so its named graphs can be
    /// ahead of the root store). Reads then see every loaded and replayed
    /// version, a checkpoint records that epoch, and new commits continue
    /// above it.
    fn continue_epochs(
        store: &RowGroupStore,
        transaction_manager: &TransactionManager,
    ) -> Result<()> {
        row_group_sections::continue_row_group_epochs(store, transaction_manager)
    }

    /// Raises the root store to the epoch of the file's last checkpoint, which
    /// its database header holds, before the commits its WAL logs after it
    /// are replayed.
    #[cfg(feature = "grafeo-file")]
    fn continue_from_checkpoint(fm: &GrafeoFileManager, store: &RowGroupStore) {
        store.sync_epoch(grafeo_common::types::EpochId::new(fm.active_header().epoch));
        // An image of the points revision may hold points: its next checkpoint,
        // its copies and the WAL keep marking the database for older versions.
        if fm.active_header().format_revision
            >= grafeo_storage::file::v3::header::POINTS_FORMAT_REVISION
        {
            store.mark_points();
        }
    }

    /// Opens the WAL in the sidecar directory of `fm`, continuing at
    /// `start_lsn`, with the configured durability and, for an encrypted
    /// database, a key per segment; `Adaptive` starts its flusher.
    ///
    /// # Errors
    ///
    /// The errors of creating the directory and of opening the WAL.
    #[cfg(feature = "wal")]
    fn open_wal(
        &mut self,
        fm: &GrafeoFileManager,
        keys: &encryption::DatabaseKeys,
        start_lsn: u64,
        over_older_image: bool,
    ) -> Result<()> {
        let path = fm.sidecar_wal_path();
        std::fs::create_dir_all(&path)?;
        // A checkpoint starts a new WAL segment, and the log grows on in it:
        // a checkpoint leaves room for one of the configured size (#726).
        fm.set_checkpoint_headroom(self.config.wal_segment_size());
        self.open_wal_at(&path, fm.database_id(), keys, start_lsn, over_older_image)
    }

    /// Opens the WAL in `path` of the database `database_id`, continuing at
    /// `start_lsn`, with the configured durability and, for an encrypted
    /// database, a key per segment; `Adaptive` starts its flusher.
    /// `over_older_image` marks its segments (see
    /// [`WalOptions::over_older_image`](grafeo_storage::wal::WalOptions)).
    ///
    /// # Errors
    ///
    /// The errors of opening the WAL and of starting its flusher.
    #[cfg(feature = "wal")]
    fn open_wal_at(
        &mut self,
        path: &std::path::Path,
        database_id: u128,
        keys: &encryption::DatabaseKeys,
        start_lsn: u64,
        over_older_image: bool,
    ) -> Result<()> {
        use grafeo_storage::wal::{Wal, WalOptions};

        let durability = match self.config.wal_durability() {
            crate::config::DurabilityMode::Sync => WalDurabilityMode::Sync,
            crate::config::DurabilityMode::Batch {
                max_delay_ms,
                max_records,
            } => WalDurabilityMode::Batch {
                max_delay_ms,
                max_records,
            },
            crate::config::DurabilityMode::Adaptive { target_interval_ms } => {
                WalDurabilityMode::Adaptive { target_interval_ms }
            }
            crate::config::DurabilityMode::NoSync => WalDurabilityMode::NoSync,
        };
        let wal = Arc::new(
            Wal::open(
                path,
                WalOptions {
                    durability,
                    segment_bytes: self.config.wal_segment_size(),
                    cipher_for_salt: keys.wal_segment_ciphers(database_id),
                    points: self
                        .store
                        .as_ref()
                        .is_some_and(|store| store.holds_points()),
                    over_older_image,
                    ..WalOptions::new(database_id, start_lsn)
                },
            )
            .map_err(Error::from)?,
        );
        if let crate::config::DurabilityMode::Adaptive { target_interval_ms } =
            self.config.wal_durability()
        {
            let synced = Arc::clone(&wal);
            *self.wal_flusher.lock() = Some(grafeo_storage::wal::AdaptiveFlusher::with_sync(
                move || synced.sync().map_err(Error::from),
                target_interval_ms,
            )?);
        }
        self.wal = Some(wal);
        Ok(())
    }

    /// Whether the file lacks a change: one no checkpoint covers, except the
    /// database's own (an index a first use built, what the open repaired)
    /// once a read met damage in the file, so that a damaged file is left as
    /// it was. Damage in a saved vector index is none of that: the built one
    /// replaces it. A user's change is saved as always.
    #[cfg(feature = "grafeo-file")]
    fn has_unsaved_changes(
        transaction_manager: &TransactionManager,
        fm: &GrafeoFileManager,
    ) -> bool {
        transaction_manager.changed_since_checkpoint()
            && !(fm.corruption_met() && transaction_manager.only_own_changes())
    }

    /// Whether a cursor needs the sidecar WAL of `fm` after `close()`: it
    /// holds a backup cursor, so the segments from the cursor's log position
    /// on (a checkpoint keeps them) are the next incremental backup's, or a
    /// change data capture cursor while the setting is stored on, whose
    /// consumer reads the segments after it (one left after the setting went
    /// off holds nothing). A backup cursor that cannot be read keeps the WAL
    /// too: removing it would end the chain.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    fn cursor_needs_wal(&self, fm: &GrafeoFileManager) -> bool {
        let wal_dir = fm.sidecar_wal_path();
        #[cfg(feature = "cdc")]
        if self
            .catalog
            .cdc_config()
            .is_some_and(|record| record.enabled)
            && cdc_cursor::any_in(&wal_dir)
        {
            return true;
        }
        match backup::read_backup_cursor(&wal_dir) {
            Ok(cursor) => cursor.is_some(),
            Err(error) => {
                grafeo_common::grafeo_warn!(
                    "keeping the WAL at close: cannot read the backup cursor: {error}"
                );
                true
            }
        }
    }

    /// Without the `wal` feature there are no cursors.
    #[cfg(all(feature = "grafeo-file", not(feature = "wal")))]
    fn cursor_needs_wal(&self, _fm: &GrafeoFileManager) -> bool {
        false
    }

    /// How to scan the sidecar WAL of `fm`: from the log position its
    /// checkpoint recorded, with a key per segment for an encrypted database.
    #[cfg(feature = "wal")]
    fn scan_options(
        fm: &GrafeoFileManager,
        keys: &encryption::DatabaseKeys,
        salvage: bool,
    ) -> grafeo_storage::wal::ScanOptions {
        grafeo_storage::wal::ScanOptions {
            cipher_for_salt: keys.wal_segment_ciphers(fm.database_id()),
            salvage,
            ..grafeo_storage::wal::ScanOptions::new(
                fm.database_id(),
                fm.active_header().checkpoint_lsn,
            )
        }
    }

    /// The log position the last checkpoint of the file recorded: replay
    /// starts there. 0 without a file.
    #[cfg(feature = "wal")]
    pub(super) fn checkpoint_lsn(&self) -> u64 {
        self.file_manager
            .as_ref()
            .map_or(0, |fm| fm.active_header().checkpoint_lsn)
    }

    /// Whether the sidecar WAL `dir` holds files of the first log format
    /// (0.5.x and 0.6.0-beta.1 wrote it): `wal_` with 8 digits and `.log`,
    /// or its `checkpoint.meta`. A segment of this release has 20 digits.
    #[cfg(feature = "wal")]
    fn holds_first_format_wal(dir: &std::path::Path) -> Result<bool> {
        let cannot_list = |error: std::io::Error| {
            Error::Io(std::io::Error::new(
                error.kind(),
                format!("cannot list the sidecar WAL {}: {error}", dir.display()),
            ))
        };
        for entry in std::fs::read_dir(dir).map_err(cannot_list)? {
            let name = entry.map_err(cannot_list)?.file_name();
            let name = name.to_string_lossy();
            if name == "checkpoint.meta" {
                return Ok(true);
            }
            if let Some(digits) = name
                .strip_prefix("wal_")
                .and_then(|rest| rest.strip_suffix(".log"))
                && digits.len() == 8
                && digits.bytes().all(|byte| byte.is_ascii_digit())
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Applies WAL records, those of the WAL `wal`, to restore the database
    /// state.
    ///
    /// Data mutation records are routed through a graph cursor that tracks
    /// `SwitchGraph` context markers, replaying mutations into the correct
    /// named graph (or the default graph when cursor is `None`).
    ///
    /// Graph commands and catalog changes (standalone changes) are applied
    /// as the statements that logged them applied them (see
    /// [`standalone::apply`]); the indexes they put wait for their first use.
    ///
    /// # Errors
    ///
    /// Returns an error if a record cannot be applied, naming the WAL for a
    /// standalone change, and at data this build cannot read (an RDF record
    /// without the `triple-store` feature, a vector or text index without
    /// its feature): it would be lost (see [`sections::FeatureData`]).
    #[cfg(feature = "wal")]
    fn apply_wal_records<S: root_store::RootStore>(
        wal: &std::path::Path,
        store: &Arc<S>,
        catalog: &Catalog,
        #[cfg(feature = "triple-store")] rdf_store: &Arc<RdfStore>,
        records: &[WalRecord],
    ) -> Result<()> {
        use grafeo_common::change::{Entity, StandaloneOp};
        use standalone::Applying;

        // Graph cursor: tracks which named graph receives data mutations.
        // `None` means the default graph.
        let mut current_graph: Option<String> = None;
        let mut target_store: Arc<S> = Arc::clone(store);
        // Defined once the whole WAL is replayed (#401).
        let mut indexes = legacy_index::LegacyIndexes::default();

        for record in records {
            match record {
                // --- Standalone changes: as the statement applied them ---
                WalRecord::CreateNamedGraph { name } => {
                    let op = StandaloneOp::CreateGraph { name: name.clone() };
                    standalone::apply(&op, None, Some(store), catalog, Applying::Replay)?;
                }
                WalRecord::DropNamedGraph { name } => {
                    let op = StandaloneOp::DropGraph { name: name.clone() };
                    standalone::apply(&op, None, Some(store), catalog, Applying::Replay)?;
                    // Reset cursor if the dropped graph was active
                    if current_graph.as_deref() == Some(name.as_str()) {
                        current_graph = None;
                        target_store = Arc::clone(store);
                    }
                }
                WalRecord::SwitchGraph { name } => {
                    current_graph.clone_from(name);
                    target_store = match &current_graph {
                        None => Arc::clone(store),
                        Some(graph_name) => store.graph_or_create(graph_name)?,
                    };
                }

                // --- Data mutations: routed through target_store ---
                //
                // Replay can see records the checkpoint container already
                // holds, so every record must be safe to apply twice.
                // Properties and labels are set operations; creating a node
                // or edge that exists would duplicate its label and adjacency
                // entries and counters, so those are skipped (#417).
                WalRecord::CreateNode { id, labels } => {
                    if target_store.node(*id, target_store.load_view())?.is_none() {
                        let label_refs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();
                        target_store.load_node(*id, &label_refs)?;
                    }
                }
                WalRecord::DeleteNode { id } => {
                    target_store.load_delete(Entity::Node(*id))?;
                }
                WalRecord::CreateEdge {
                    id,
                    src,
                    dst,
                    edge_type,
                } => {
                    if target_store.edge(*id, target_store.load_view())?.is_none()
                        && !target_store.load_edge(*id, *src, *dst, edge_type)?
                    {
                        grafeo_common::grafeo_warn!(
                            "left out edge {} of the WAL {}: its graph holds no node at one of its ends",
                            id.as_u64(),
                            wal.display()
                        );
                    }
                }
                WalRecord::DeleteEdge { id } => {
                    target_store.load_delete(Entity::Edge(*id))?;
                }
                WalRecord::SetNodeProperty { id, key, value } => {
                    target_store.load_value(Entity::Node(*id), key, value.clone(), None)?;
                }
                WalRecord::SetEdgeProperty { id, key, value } => {
                    target_store.load_value(Entity::Edge(*id), key, value.clone(), None)?;
                }
                WalRecord::AddNodeLabel { id, label } => {
                    target_store.load_label(*id, label, true)?;
                }
                WalRecord::RemoveNodeLabel { id, label } => {
                    target_store.load_label(*id, label, false)?;
                }
                WalRecord::RemoveNodeProperty { id, key } => {
                    target_store.load_remove_value(Entity::Node(*id), key)?;
                }
                WalRecord::RemoveEdgeProperty { id, key } => {
                    target_store.load_remove_value(Entity::Edge(*id), key)?;
                }

                // --- Schema DDL replay (always on root catalog) ---
                WalRecord::CreateNodeType { .. }
                | WalRecord::DropNodeType { .. }
                | WalRecord::CreateEdgeType { .. }
                | WalRecord::DropEdgeType { .. }
                | WalRecord::CreateGraphType { .. }
                | WalRecord::DropGraphType { .. }
                | WalRecord::CreateSchema { .. }
                | WalRecord::DropSchema { .. }
                | WalRecord::AlterNodeType { .. }
                | WalRecord::AlterEdgeType { .. }
                | WalRecord::AlterGraphType { .. }
                | WalRecord::CreateProcedure { .. }
                | WalRecord::DropProcedure { .. }
                | WalRecord::CreateConstraint { .. }
                | WalRecord::DropConstraint { .. } => {
                    schema_replay::apply_schema_record(catalog, record)?;
                }
                WalRecord::CreateIndex { .. } | WalRecord::DropIndex { .. } => {
                    indexes.record(record, current_graph.as_deref());
                }

                // --- RDF triple replay ---
                #[cfg(feature = "triple-store")]
                WalRecord::InsertRdfTriple { .. }
                | WalRecord::DeleteRdfTriple { .. }
                | WalRecord::ClearRdfGraph { .. }
                | WalRecord::CreateRdfGraph { .. }
                | WalRecord::DropRdfGraph { .. } => {
                    rdf_ops::replay_rdf_wal_record(rdf_store, record)?;
                }
                // This build cannot replay them: the next checkpoint would
                // write the file without the triples, and remove the WAL.
                #[cfg(not(feature = "triple-store"))]
                WalRecord::InsertRdfTriple { .. }
                | WalRecord::DeleteRdfTriple { .. }
                | WalRecord::ClearRdfGraph { .. }
                | WalRecord::CreateRdfGraph { .. }
                | WalRecord::DropRdfGraph { .. } => {
                    return Err(sections::refusal(
                        wal,
                        &[(&sections::RDF_TRIPLES, "WAL records".to_string())],
                    ));
                }

                WalRecord::TransactionCommit { .. } => {
                    // In temporal mode, advance the store epoch on each committed
                    // transaction so that subsequent property/label operations
                    // are recorded at the correct epoch in their VersionLogs.
                    target_store.replayed_commit();
                }
                WalRecord::TransactionAbort { .. } | WalRecord::Checkpoint { .. } => {
                    // Transaction control records don't need replay action
                    // (recovery already filtered to only committed transactions)
                }
                WalRecord::EpochAdvance { epoch } => {
                    // The epoch the commit before took: the database goes
                    // on at or above the last one the WAL logs, also
                    // without `temporal` (the epoch only moves up).
                    store.sync_epoch(*epoch);
                }
                WalRecord::Standalone { record } => {
                    standalone::replay(
                        record,
                        wal,
                        store,
                        #[cfg(feature = "triple-store")]
                        rdf_store,
                        catalog,
                    )?;
                }
            }
        }
        indexes.apply(wal, store, catalog)
    }

    // =========================================================================
    // Single-file format helpers
    // =========================================================================

    /// Whether the directory `dir` exists and holds at least one file.
    #[cfg(feature = "grafeo-file")]
    fn holds_files(dir: &std::path::Path) -> Result<bool> {
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(error) if !dir.is_dir() => {
                return Err(Error::Io(std::io::Error::new(
                    error.kind(),
                    format!("cannot inspect {}: {error}", dir.display()),
                )));
            }
            Err(error) => {
                return Err(Error::Io(std::io::Error::new(
                    error.kind(),
                    format!("cannot list {}: {error}", dir.display()),
                )));
            }
        };
        for entry in entries {
            let entry = entry.map_err(|error| {
                Error::Io(std::io::Error::new(
                    error.kind(),
                    format!("cannot list {}: {error}", dir.display()),
                ))
            })?;
            if entry.path().is_file() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Refuses to create a database at `db_path` next to a sidecar WAL that
    /// holds files. They belong to another database (one that was at this
    /// path, or a WAL moved here): the new database would replay them as its
    /// own or, encrypted under its new key, fail to decrypt them, take them
    /// for a torn tail and delete them at its next checkpoint.
    ///
    /// # Errors
    ///
    /// Returns an error naming the sidecar WAL in that case, or if it cannot
    /// be inspected.
    #[cfg(feature = "grafeo-file")]
    fn refuse_leftover_sidecar_wal(db_path: &std::path::Path) -> Result<()> {
        let wal = grafeo_storage::file::detect::sidecar_wal_path(db_path);
        if !Self::holds_files(&wal)? {
            return Ok(());
        }
        Err(Error::InvalidValue(format!(
            "cannot create a database at {}: the sidecar WAL {} holds files of another \
             database; move it away, or open it with the database it belongs to",
            db_path.display(),
            wal.display()
        )))
    }

    /// Refuses an open (read-write or read-only) of the 0.6 file at `db_path`
    /// in a build without the `wal` feature when its sidecar WAL holds a log
    /// file with records (a non-empty `*.log`, the files a replay reads): they
    /// hold commits since the last checkpoint (a writer exited without
    /// `close()`), which only a build with the `wal` feature can replay. The
    /// file alone would lack them, and a read-write `close()` would remove the
    /// WAL with them. A missing sidecar WAL, or one with nothing to replay
    /// (only `checkpoint.meta` or empty logs), is no obstacle.
    ///
    /// # Errors
    ///
    /// Returns an error naming the database, its WAL, the log files found
    /// and the feature in that case, or if the WAL cannot be inspected.
    #[cfg(all(feature = "grafeo-file", not(feature = "wal")))]
    fn refuse_unreplayable_sidecar_wal(db_path: &std::path::Path) -> Result<()> {
        let wal = grafeo_storage::file::detect::sidecar_wal_path(db_path);
        let cannot_list = |error: std::io::Error| {
            Error::Io(std::io::Error::new(
                error.kind(),
                format!("cannot list {}: {error}", wal.display()),
            ))
        };
        let entries = match std::fs::read_dir(&wal) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(cannot_list(error)),
        };
        let mut logs = Vec::new();
        for entry in entries {
            let entry = entry.map_err(cannot_list)?;
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            // A segment (`wal_` and 20 digits) starts with its header; an
            // older log file holds only records.
            let empty = match name
                .strip_prefix("wal_")
                .and_then(|n| n.strip_suffix(".log"))
            {
                Some(digits) if digits.len() == 20 => {
                    grafeo_storage::file::detect::WAL_SEGMENT_HEADER_BYTES
                }
                _ => 0,
            };
            if path.extension().is_some_and(|extension| extension == "log")
                && entry.metadata().map_err(cannot_list)?.len() > empty
            {
                logs.push(name);
            }
        }
        if logs.is_empty() {
            return Ok(());
        }
        grafeo_common::utils::sorting::sort_rarely_by(&mut logs, Ord::cmp);
        Err(Error::from(
            grafeo_common::utils::error::QueryError::unsupported(format!(
                "{} has records in its sidecar WAL {} (log files {}), commits that only a build with \
             the `wal` feature can replay: open it with such a build",
                db_path.display(),
                wal.display(),
                logs.join(", ")
            )),
        ))
    }

    /// Loads a 0.5.x WAL-directory database (the directory `path` holding its
    /// WAL in `wal/`) into the stores without writing anything, by replaying
    /// every file of its WAL. The WAL is the only copy of the data there, so
    /// every file is replayed even when an older version left checkpoint
    /// metadata, which would otherwise skip the files below its sequence
    /// (#419). A corrupt or torn record ends the replay of its file, and the
    /// replay goes on with the next file (the recovery is best effort).
    ///
    /// No lock is taken: the directory's `LOCK` has no shared mode, so a
    /// read-only open reads the WAL while a 0.5.44 writer may still append to
    /// it, and sees the commits that reached it. A migration locks the
    /// directory itself before it loads it. A migration in another process
    /// can move the directory away while it is read: afterwards the path is
    /// checked to still be the directory, so such a read fails instead of
    /// returning part of the database.
    ///
    /// # Errors
    ///
    /// Returns an error if `wal/` cannot be listed or a WAL file cannot be
    /// read, if the directory was migrated while it was read, or if a record
    /// cannot be replayed (an RDF record in a build without the
    /// `triple-store` feature); in a build without the `wal` feature, always
    /// (it cannot replay a WAL).
    #[cfg(feature = "grafeo-file")]
    fn load_legacy_directory<S: root_store::RootStore>(
        path: &std::path::Path,
        store: &Arc<S>,
        catalog: &Arc<Catalog>,
        #[cfg(feature = "triple-store")] rdf_store: &Arc<RdfStore>,
        salvage: bool,
    ) -> Result<()> {
        #[cfg(not(feature = "wal"))]
        {
            let _ = (store, catalog, salvage);
            #[cfg(feature = "triple-store")]
            let _ = rdf_store;
            Err(Error::from(
                grafeo_common::utils::error::QueryError::unsupported(format!(
                    "{} is a 0.5.x WAL-directory database, whose data only a build with the `wal` \
                 feature can replay: open or migrate it with such a build",
                    path.display()
                )),
            ))
        }
        #[cfg(feature = "wal")]
        {
            let recovered = WalRecovery::new(path.join("wal"))
                .with_salvage(salvage)
                .recover_all_with_tail();
            // Checked first: a recovery error may only be the directory
            // moving away while it was read.
            Self::refuse_migrated_while_read(path, OnDisk::WalDirectory)?;
            Self::apply_wal_records(
                &path.join("wal"),
                store,
                catalog,
                #[cfg(feature = "triple-store")]
                rdf_store,
                &recovered?.records,
            )
        }
    }

    /// Fails if `path` is no longer the 0.5.x database (`expected`, a file or
    /// a WAL directory) that was just read without a lock: a migration in
    /// another process moved it away meanwhile (a migration only moves the old
    /// database away, never back), and what was read may lack part of it.
    ///
    /// # Errors
    ///
    /// Returns an error saying so in that case, or if `path` cannot be
    /// inspected.
    #[cfg(feature = "wal")]
    fn refuse_migrated_while_read(path: &std::path::Path, expected: OnDisk) -> Result<()> {
        if detect(path)? == expected {
            return Ok(());
        }
        Err(Error::Internal(format!(
            "{} was migrated to the 0.6 format by another process while it was read; open it \
             again",
            path.display()
        )))
    }

    /// Loads a database file written by 0.5.x into the stores without
    /// writing anything: its sections (container v2) or its snapshot
    /// (container v1), then the records of its sidecar WAL, where a 0.5.x
    /// process that exited without `close()` left its last changes.
    ///
    /// The file is held under a shared lock only while it is read.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be locked or read, lists a section
    /// twice, a section or the snapshot cannot be decoded, the WAL cannot be
    /// recovered, or the file or its WAL holds data this build cannot read
    /// (see [`sections::FeatureData`]); in a build without the `wal`
    /// feature, also if the sidecar WAL holds files.
    #[cfg(feature = "grafeo-file")]
    fn load_legacy_file<S: root_store::RootStore>(
        path: &std::path::Path,
        store: &Arc<S>,
        catalog: &Arc<Catalog>,
        #[cfg(feature = "triple-store")] rdf_store: &Arc<RdfStore>,
        salvage: bool,
    ) -> Result<()> {
        use grafeo_common::storage::{MemoryImage, ServedOnce};
        use grafeo_storage::file::legacy::{LegacyContents, LegacyFile};

        // Without the `wal` feature the sidecar WAL cannot be replayed, and
        // the file alone would lack its changes.
        migration::refuse_unreplayable_wal(path, cfg!(feature = "wal"))?;
        #[cfg(not(feature = "wal"))]
        let _ = salvage;
        let file = LegacyFile::open(path, None)?;
        match file.contents()? {
            LegacyContents::Empty => {}
            LegacyContents::Snapshot(data) => Self::apply_snapshot_data(
                path,
                store,
                catalog,
                #[cfg(feature = "triple-store")]
                rdf_store,
                &data,
            )?,
            // Each section is served once and freed as soon as it is
            // loaded: a migration of a large 0.5.x file does not hold the
            // whole file's sections until the load returns.
            LegacyContents::Sections(stored) => {
                // A file with data this build cannot read (a compacted
                // base, triples, vector or text indexes) is neither read
                // nor migrated. It holds no history.
                S::load_image(
                    store,
                    &ServedOnce::new(MemoryImage::from_raw(stored)?),
                    Some(path),
                    catalog,
                    #[cfg(feature = "triple-store")]
                    rdf_store,
                )?;
            }
        }
        // The epoch of its last checkpoint. 0.5.x started the epochs over at
        // every open, so its WAL can log lower ones after it (replay keeps
        // the highest), and a migration continues above both.
        store.sync_epoch(grafeo_common::types::EpochId::new(file.header().epoch));

        #[cfg(feature = "wal")]
        {
            let wal_path = file.sidecar_wal_path();
            let recovered = wal_path
                .exists()
                .then(|| {
                    WalRecovery::new(&wal_path)
                        .with_salvage(salvage)
                        .recover_with_tail()
                })
                .transpose();
            // A migration in another process moves the file and then its
            // sidecar WAL: a WAL read (or found missing) meanwhile may lack
            // records, and a recovery error may only be that move.
            Self::refuse_migrated_while_read(path, OnDisk::LegacyFile)?;
            if let Some(recovered) = recovered? {
                Self::apply_wal_records(
                    &wal_path,
                    store,
                    catalog,
                    #[cfg(feature = "triple-store")]
                    rdf_store,
                    &recovered.records,
                )?;
            }
        }
        Ok(())
    }

    /// Applies the snapshot blob of the 0.5.x container v1 file `path` to
    /// restore the store and catalog.
    #[cfg(feature = "grafeo-file")]
    fn apply_snapshot_data<S: root_store::RootStore>(
        path: &std::path::Path,
        store: &Arc<S>,
        catalog: &Arc<crate::catalog::Catalog>,
        #[cfg(feature = "triple-store")] rdf_store: &Arc<RdfStore>,
        data: &[u8],
    ) -> Result<()> {
        // v1 blob format: pass through to legacy loader
        persistence::load_snapshot_into_store(
            path,
            store,
            catalog,
            #[cfg(feature = "triple-store")]
            rdf_store,
            data,
        )
    }

    // =========================================================================
    // Session & Configuration
    // =========================================================================

    #[must_use]
    pub(crate) fn session(&self) -> Session {
        self.slots.register_session(self.create_session_inner(None))
    }

    /// A session for one call of the database, not listed with the slots: it ends with the
    /// call, which holds the open state while it runs.
    pub(crate) fn session_unlisted(&self) -> crate::session::SessionInner {
        let mut session = self.create_session_inner(None);
        session.turn_off_session_plans();
        session
    }

    #[must_use]
    pub(crate) fn session_with_identity(&self, identity: crate::auth::Identity) -> Session {
        let force_read_only = !identity.can_write();
        self.slots
            .register_session(self.create_session_inner_full(None, force_read_only, identity))
    }

    #[must_use]
    pub(crate) fn session_with_role(&self, role: crate::auth::Role) -> Session {
        self.session_with_identity(crate::auth::Identity::new("anonymous", [role]))
    }

    #[cfg(feature = "cdc")]
    #[must_use]
    pub(crate) fn session_with_cdc(&self, cdc_enabled: bool) -> Session {
        self.slots
            .register_session(self.create_session_inner(Some(cdc_enabled)))
    }

    #[must_use]
    pub(crate) fn session_read_only(&self) -> Session {
        self.session_with_role(crate::auth::Role::ReadOnly)
    }

    /// Shared session creation logic.
    ///
    /// `cdc_override` overrides the database-wide `cdc_enabled` default when
    /// `Some`. `None` falls back to the database default.
    #[allow(unused_variables)] // cdc_override unused when cdc feature is off
    fn create_session_inner(&self, cdc_override: Option<bool>) -> crate::session::SessionInner {
        self.create_session_inner_full(cdc_override, false, crate::auth::Identity::anonymous())
    }

    /// Shared session creation with all overrides.
    #[allow(unused_variables)]
    fn create_session_inner_full(
        &self,
        cdc_override: Option<bool>,
        force_read_only: bool,
        identity: crate::auth::Identity,
    ) -> crate::session::SessionInner {
        let session_cfg = || crate::session::SessionConfig {
            transaction_manager: Arc::clone(&self.transaction_manager),
            query_cache: Arc::clone(&self.query_cache),
            #[cfg(feature = "gql")]
            slots: Arc::clone(&self.slots),
            catalog: Arc::clone(&self.catalog),
            #[cfg(lpg_language)]
            factorized_execution: self.config.factorized_execution(),
            #[cfg(query_language)]
            shuffle_unordered: self.config.shuffle_unordered(),
            graph_model: self.config.graph_model(),
            #[cfg(query_language)]
            query_timeout: self.config.query_timeout(),
            max_property_size: self.config.max_property_size(),
            #[cfg(query_language)]
            path_search_budget: self.config.path_search_budget(),
            #[cfg(query_language)]
            parse_limits: self.config.parse_limits(),
            #[cfg(lpg_language)]
            path_expansion_limit: self.config.path_expansion_limit(),
            #[cfg(any(lpg_language, rdf_language))]
            buffer_manager: Some(Arc::clone(&self.buffer_manager)),
            #[cfg(feature = "spill")]
            spill_account: self.spill_account.clone(),
            #[cfg(any(lpg_language, rdf_language))]
            query_memory_limit: self.config.query_memory_limit(),
            commit_counter: Arc::clone(&self.commit_counter),
            gc_interval: self.config.gc_interval(),
            read_only: self.read_only || force_read_only,
            identity: identity.clone(),
            #[cfg(lpg_language)]
            projections: Arc::clone(&self.projections),
            #[cfg(query_language)]
            procedures: self.config.procedures().clone(),
        };

        // A session on a backend of one's own, or on the built-in store; the
        // rest of its set-up is the same for both.
        let mut session = match (self.root_store(), &self.external_read_store) {
            (Some(root), _) => {
                #[cfg(feature = "triple-store")]
                let session = crate::session::SessionInner::with_rdf_store(
                    root,
                    Arc::clone(&self.rdf_store),
                    session_cfg(),
                );
                #[cfg(not(feature = "triple-store"))]
                let session = crate::session::SessionInner::with_store(root, session_cfg());
                session
            }
            (None, Some(ext_read)) => crate::session::SessionInner::with_external_store(
                Arc::clone(ext_read),
                self.external_write_store.as_ref().map(Arc::clone),
                session_cfg(),
            )
            .expect("arena allocation for external store session"),
            (None, None) => unreachable!("a database holds the built-in store or one of its own"),
        };

        #[cfg(feature = "wal")]
        if let Some(ref wal) = self.wal {
            session.set_wal(Arc::clone(wal));
        }

        #[cfg(feature = "cdc")]
        {
            let should_enable = cdc_override.unwrap_or_else(|| self.cdc_active());
            if should_enable {
                session.set_cdc_log(Arc::clone(&self.cdc_log));
            }
        }

        #[cfg(feature = "metrics")]
        {
            if let Some(ref m) = self.metrics {
                session.set_metrics(Arc::clone(m));
                m.session_created
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                m.session_active
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }

        // Propagate persistent graph context to the new session
        if let Some(ref graph) = *self.current_graph.read() {
            session.use_graph(graph);
        }

        // Propagate persistent schema context to the new session
        if let Some(ref schema) = *self.current_schema.read() {
            session.set_schema(schema);
        }

        // And the time zone a one-shot SESSION SET TIME ZONE left
        if let Some(ref zone) = *self.current_time_zone.read() {
            session.inherit_time_zone(zone.clone());
        }

        // The session's home is where it starts
        session.set_home(session.current_schema(), session.current_graph());

        session
    }

    #[must_use]
    pub(crate) fn current_graph(&self) -> Option<String> {
        self.current_graph.read().clone()
    }

    pub(crate) fn set_current_graph(&self, name: Option<&str>) -> Result<()> {
        if let Some(name) = name
            && !name.eq_ignore_ascii_case("default")
            && self
                .root_store()
                .is_none_or(|store| store.graph(name).is_none())
        {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::InvalidReference,
                format!("Graph '{name}' does not exist"),
            )));
        }
        *self.current_graph.write() = name.map(ToString::to_string);
        Ok(())
    }

    #[must_use]
    pub(crate) fn current_schema(&self) -> Option<String> {
        self.current_schema.read().clone()
    }

    pub(crate) fn set_current_schema(&self, name: Option<&str>) -> Result<()> {
        if let Some(name) = name
            && !self.catalog.schema_exists(name)
        {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::InvalidReference,
                format!("Schema '{name}' does not exist"),
            )));
        }
        *self.current_schema.write() = name.map(ToString::to_string);
        Ok(())
    }

    #[must_use]
    pub(crate) fn query_deadline(&self) -> Option<grafeo_common::clock::Instant> {
        Config::deadline_after(self.config.query_timeout())
    }

    #[cfg(feature = "metrics")]
    #[must_use]
    pub(crate) fn metrics(&self) -> crate::metrics::MetricsSnapshot {
        let mut snapshot = self
            .metrics
            .as_ref()
            .map_or_else(crate::metrics::MetricsSnapshot::default, |m| m.snapshot());

        // Augment with cache stats from the query cache (not tracked in the registry)
        let cache_stats = self.query_cache.stats();
        snapshot.cache_hits =
            cache_stats.parsed_hits + cache_stats.optimized_hits + cache_stats.session_hits;
        snapshot.cache_misses = cache_stats.parsed_misses + cache_stats.optimized_misses;
        snapshot.cache_size = cache_stats.parsed_size + cache_stats.optimized_size;
        snapshot.cache_invalidations = cache_stats.invalidations;

        snapshot
    }

    #[cfg(feature = "metrics")]
    #[must_use]
    pub(crate) fn metrics_prometheus(&self) -> String {
        self.metrics
            .as_ref()
            .map_or_else(String::new, |m| m.to_prometheus())
    }

    #[cfg(feature = "metrics")]
    pub(crate) fn reset_metrics(&self) {
        if let Some(ref m) = self.metrics {
            m.reset();
        }
        self.query_cache.reset_stats();
    }

    pub(crate) fn store(&self) -> Result<Arc<RowGroupStore>> {
        self.lpg_store()
    }

    // === Named Graph Management ===

    pub(crate) fn create_graph(&self, name: &str) -> Result<bool> {
        refuse_empty_graph_name(name)?;
        if self.root_store().is_none() {
            return Err(grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::new(
                    grafeo_common::utils::error::QueryErrorKind::Unsupported,
                    "Named graphs need the built-in store; this database uses an external store",
                ),
            ));
        }
        let held = self.hold_for_standalone(false)?;
        // Checked under the hold, as every standalone change.
        if self.lpg_store()?.graph(name).is_some() {
            return Ok(false);
        }
        let mut change = crate::transaction::StandaloneChange::new();
        change.push(grafeo_common::change::StandaloneOp::CreateGraph {
            name: name.to_string(),
        });
        standalone::index_new_graph_for_its_rules(&mut change, &self.catalog, name)?;
        self.commit_standalone(change, &held)?;
        Ok(true)
    }

    pub(crate) fn drop_graph(&self, name: &str) -> Result<bool> {
        if self.root_store().is_none() {
            return Ok(false);
        }
        let held = self.hold_for_standalone(true)?;
        // Checked under the hold, as every standalone change.
        let Some(graph) = self.lpg_store()?.graph(name) else {
            return Ok(false);
        };
        standalone::refuse_drop_with_open_changes(&self.transaction_manager, &held, name)?;
        let mut change = crate::transaction::StandaloneChange::new();
        // The names only this graph has an index of go with it (#723).
        self.drop_names_left_without_index(&mut change, Some(name), |target| {
            index::store_has(&graph, target)
        })?;
        change.push(grafeo_common::change::StandaloneOp::DropGraph {
            name: name.to_string(),
        });
        self.commit_standalone(change, &held)?;
        let mut current = self.current_graph.write();
        if current
            .as_deref()
            .is_some_and(|g| g.eq_ignore_ascii_case(name))
        {
            *current = None;
        }
        Ok(true)
    }

    #[must_use]
    pub(crate) fn list_graphs(&self) -> Vec<String> {
        // A snapshot restore waits for it, or it for the restore.
        let _read = self.transaction_manager.hold_direct_read();
        let mut names = self
            .root_store()
            .map_or_default(|store| store.graph_names());
        names.sort_unstable();
        names
    }

    // === Graph Projections ===

    pub(crate) fn create_projection(
        &self,
        name: impl Into<String>,
        spec: grafeo_core::graph::ProjectionSpec,
    ) -> Result<bool> {
        use grafeo_core::graph::GraphProjection;
        use std::collections::hash_map::Entry;

        let store = self.read_store(direct::DirectTarget::Current)?;
        let projection = Arc::new(GraphProjection::new(store, spec));
        let mut projections = self.projections.write();
        Ok(match projections.entry(name.into()) {
            Entry::Occupied(_) => false,
            Entry::Vacant(e) => {
                e.insert(projection);
                true
            }
        })
    }

    pub(crate) fn drop_projection(&self, name: &str) -> bool {
        self.projections.write().remove(name).is_some()
    }

    #[must_use]
    pub(crate) fn list_projections(&self) -> Vec<String> {
        self.projections.read().keys().cloned().collect()
    }

    #[must_use]
    pub(crate) fn projection(&self, name: &str) -> Option<crate::Snapshot> {
        let pin = self.transaction_manager.pin_read();
        let store = self
            .projections
            .read()
            .get(name)
            .map(|p| Arc::clone(p) as Arc<dyn GraphStore>)?;
        let view = grafeo_common::types::ReadView::committed(pin.epoch());
        Some(crate::Snapshot::pinned(store, view, pin))
    }

    pub(crate) fn snapshot(&self) -> Result<crate::Snapshot> {
        // Pinned first, then read: no collect passes the view meanwhile.
        let pin = self.transaction_manager.pin_read();
        let store = self.read_store(direct::DirectTarget::Current)?;
        let view = grafeo_common::types::ReadView::committed(pin.epoch());
        Ok(crate::Snapshot::pinned(store, view, pin))
    }

    /// A [`Snapshot`](crate::Snapshot) of the default graph's store (the
    /// external one, for a database built on one), pinned at the current
    /// epoch: what the counts and the admin reports read, one state for all
    /// of a report's reads.
    pub(crate) fn default_snapshot(&self) -> crate::Snapshot {
        let pin = self.transaction_manager.pin_read();
        let view = grafeo_common::types::ReadView::committed(pin.epoch());
        crate::Snapshot::pinned(self.graph_store(), view, pin)
    }

    /// The default graph's store as a trait object: the external store of a
    /// database built on one, else the built-in row-group store.
    pub(crate) fn graph_store(&self) -> Arc<dyn GraphStore> {
        match (&self.external_read_store, self.root_store()) {
            (Some(ext_read), _) => Arc::clone(ext_read),
            (None, Some(root)) => root,
            (None, None) => unreachable!("a database holds the built-in store or one of its own"),
        }
    }

    pub(crate) fn gc(&self) {
        self.collect_garbage();
    }

    /// What [`gc()`](Self::gc) does; returns how many versions it dropped.
    fn collect_garbage(&self) -> usize {
        let versions = self.root_store().map_or(0, |store| {
            let min_epoch = self.transaction_manager.collect_horizon();
            let named: usize = store
                .graph_names()
                .iter()
                .filter_map(|name| store.graph(name))
                .map(|graph| graph.gc_versions(min_epoch))
                .sum();
            store.gc_versions(min_epoch) + named
        });
        #[cfg(feature = "cdc")]
        let current_epoch = self.transaction_manager.current_epoch();
        self.transaction_manager.gc();

        // Prune CDC events based on retention config (epoch + count limits)
        #[cfg(feature = "cdc")]
        if self.cdc_enabled.load(std::sync::atomic::Ordering::Relaxed) {
            self.cdc_log.apply_retention(current_epoch);
        }
        versions
    }

    #[must_use]
    pub(crate) fn buffer_manager(&self) -> &Arc<BufferManager> {
        &self.buffer_manager
    }

    #[must_use]
    pub(crate) fn query_cache(&self) -> &Arc<QueryCache> {
        &self.query_cache
    }

    #[cfg(feature = "testing-plan-cache")]
    #[must_use]
    pub(crate) fn hold_plan_puts(&self) -> crate::query::cache::PlanPutHold {
        self.query_cache.hold_puts()
    }

    pub(crate) fn clear_plan_cache(&self) {
        self.query_cache.advance();
    }

    // =========================================================================
    // Lifecycle
    // =========================================================================

    pub(crate) fn close(&self) -> Result<()> {
        let mut is_open = self.is_open.write();
        if !*is_open {
            return Ok(());
        }

        // The cached plans keep their statements' literals (#712).
        self.clear_plan_cache();

        // A closing handle spills no more: once the lock is released,
        // `<file>.spill/cache/` belongs to the next read-write open (#594).
        #[cfg(all(feature = "vector-index", feature = "wal"))]
        if let Some(ref cache) = self.vector_cache {
            cache.close_for_writes();
        }

        // From here on, commits, writes outside a transaction and schema
        // changes fail: one that ran after the final checkpoint below would be
        // written only to the WAL this close removes (or, without a WAL,
        // nowhere). A commit or checkpoint in progress completes first (the
        // commit lock), and the final checkpoint holds it. Taken before the
        // timer stops: the lock is released again before the timer thread is
        // joined. An in-memory database has nothing to persist and keeps
        // taking writes.
        if self.config.path().is_some() && !self.read_only {
            self.transaction_manager.close_for_writes();
        }

        // Stop the periodic checkpoint timer first, before any early return,
        // so it does not race with the closed file manager.
        #[cfg(feature = "grafeo-file")]
        {
            if let Some(mut timer) = self.checkpoint_timer.lock().take() {
                timer.stop();
            }
            self.transaction_manager.clear_interval_hooks();
        }

        // Stop the WAL flusher before the WAL is synced and closed below; its
        // shutdown syncs once more.
        #[cfg(feature = "wal")]
        if let Some(mut flusher) = self.wal_flusher.lock().take()
            && let Err(e) = flusher.shutdown()
        {
            grafeo_common::grafeo_warn!("failed to stop the WAL flusher: {e}");
        }

        // Read-only databases: just release the shared lock, no checkpointing
        if self.read_only {
            #[cfg(feature = "grafeo-file")]
            if let Some(ref fm) = self.file_manager {
                fm.close()?;
            }
            *is_open = false;
            return Ok(());
        }

        // After a commit that did not complete, the store holds its stamped
        // part, which no checkpoint may write. The WAL holds every complete
        // commit, and the failed one only as a complete group (when it failed
        // after writing it): it stays for the next open to replay, the file
        // keeps its last checkpoint, and both are released.
        if self.transaction_manager.has_incomplete_commit() {
            #[cfg(feature = "wal")]
            if let Some(ref wal) = self.wal {
                if let Err(e) = wal.sync() {
                    grafeo_common::grafeo_warn!("failed to sync the WAL while closing: {e}");
                }
                wal.close();
            }
            #[cfg(feature = "grafeo-file")]
            if let Some(ref fm) = self.file_manager
                && let Err(e) = fm.close()
            {
                grafeo_common::grafeo_warn!("failed to release the database file: {e}");
            }
            *is_open = false;
            return self.transaction_manager.check_no_incomplete_commit();
        }

        // A database on a backend of its own: a checkpoint through the
        // backend, then the log is closed; it stays for the next open, which
        // replays what the backend does not hold durably.
        #[cfg(feature = "wal")]
        if let (Some(backend), Some(wal)) = (self.external_write_store.as_ref(), self.wal.as_ref())
        {
            wal.sync()?;
            let checkpointed = self.checkpoint_backend(backend);
            wal.close();
            drop(self.backend_wal_lock.lock().take());
            *is_open = false;
            return checkpointed.map(|_| ());
        }

        // After a checkpoint whose outcome is unknown, only a reopen knows
        // which image the file holds: no checkpoint runs, and the WAL stays
        // for the reopen to replay on top of it.
        #[cfg(feature = "grafeo-file")]
        if let Some(ref fm) = self.file_manager
            && let Err(refused) = fm.check_checkpoint_allowed()
        {
            #[cfg(feature = "wal")]
            if let Some(ref wal) = self.wal {
                if let Err(e) = wal.sync() {
                    grafeo_common::grafeo_warn!("failed to sync the WAL while closing: {e}");
                }
                wal.close();
            }
            if let Err(e) = fm.close() {
                grafeo_common::grafeo_warn!("failed to release the database file: {e}");
            }
            *is_open = false;
            return Err(refused);
        }

        // Checkpoint to the database file, then remove the sidecar WAL.
        #[cfg(feature = "grafeo-file")]
        if let Some(ref fm) = self.file_manager {
            // Flush WAL first so all records are on disk before we snapshot
            #[cfg(feature = "wal")]
            if let Some(ref wal) = self.wal {
                wal.sync()?;
            }
            // A close with nothing new leaves the file as it is: no change
            // committed since the last checkpoint (none since the open, when
            // none ran), no log record past the image and no transaction
            // still open (the final checkpoint holds its commit off). A
            // checkpoint would rewrite the header and, under copy-on-write,
            // the whole image. A database with a backup chain checkpoints
            // still: its checkpoint releases the log segments the chain no
            // longer needs. The question is asked with commits held off, so a
            // commit that began before `close_for_writes` above has completed
            // and is counted; the hold stays until the file is closed.
            let held = self.transaction_manager.hold_commits()?;
            #[cfg(feature = "wal")]
            let log_ahead = self
                .wal
                .as_ref()
                .is_some_and(|wal| wal.end_lsn() > self.checkpoint_lsn());
            #[cfg(not(feature = "wal"))]
            let log_ahead = false;
            let nothing_new = !log_ahead
                && !Self::has_unsaved_changes(&self.transaction_manager, fm)
                && self.transaction_manager.active_count() == 0
                && !self.cursor_needs_wal(fm);
            let (flush_result, mut held) = if nothing_new {
                (flush::FlushResult::default(), Some(held))
            } else {
                drop(held);
                (self.checkpoint_to_file(fm)?, None)
            };
            // A handle that wrote the file leaves it near its live size, but
            // for one a read met damage in, whose pages stay as they are. No
            // commit can come once the hold is dropped: none was running.
            if fm.last_checkpoint_stats().is_some()
                && !fm.corruption_met()
                && Self::is_sparse(fm, CLOSE_FREE_PART)
            {
                drop(held.take());
                self.pack_file(fm, &[ReusedChunks::MovedDown; 2], CLOSE_FREE_PART)?;
            }

            // Release WAL file handles before removing sidecar directory.
            // On Windows, open handles prevent directory deletion.
            #[cfg(feature = "wal")]
            if let Some(ref wal) = self.wal {
                wal.close();
            }

            // Only remove the sidecar WAL after verifying the checkpoint wrote
            // data to the container. If nothing was written and the WAL holds
            // groups after the image's log position, keep the sidecar so the
            // next open can recover from it.
            #[cfg(feature = "wal")]
            let has_wal_records = self
                .wal
                .as_ref()
                .is_some_and(|wal| wal.end_lsn() > self.checkpoint_lsn());
            #[cfg(not(feature = "wal"))]
            let has_wal_records = false;

            if flush_result.sections_written > 0 || !has_wal_records {
                {
                    use grafeo_common::testing::crash::maybe_crash;
                    maybe_crash("close:before_remove_sidecar_wal");
                }
                // A backup chain, or a change data capture consumer, reads
                // the segments after its cursor: the checkpoint kept them,
                // and they stay, with the cursor, for the next incremental
                // backup or feed read after a reopen.
                if !self.cursor_needs_wal(fm) {
                    fm.remove_sidecar_wal()?;
                }
            } else {
                grafeo_common::grafeo_warn!(
                    "keeping sidecar WAL for recovery: checkpoint wrote 0 sections but WAL has records"
                );
            }
            fm.close()?;
        }

        *is_open = false;
        Ok(())
    }

    /// Whether [`close`](Self::close) ran to its end, on an error path too.
    pub(crate) fn has_closed(&self) -> bool {
        !*self.is_open.read()
    }

    /// Holds `close()` off while a checkpoint, backup or save runs (it waits
    /// for the returned guard), and fails once the database is closed.
    ///
    /// After `close()` the file of a persistent database is released and its
    /// WAL removed: another handle may have opened and written it since, so
    /// nothing is persisted from this one any more (an in-memory database has
    /// no file, and is not refused). Lock order: this guard, then the
    /// checkpoint guard, then the commit lock, as in `close()`.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError::DatabaseClosed`](grafeo_common::utils::error::TransactionError::DatabaseClosed)
    /// once `close()` of a database with a path has run.
    pub(crate) fn hold_open(&self) -> Result<parking_lot::RwLockReadGuard<'_, bool>> {
        let open = self.is_open.read();
        if !*open && self.config.path().is_some() {
            return Err(Error::Transaction(
                grafeo_common::utils::error::TransactionError::DatabaseClosed,
            ));
        }
        Ok(open)
    }

    /// Fails when an import or an RDF batch insert would be refused now, with
    /// the errors of [`hold_commits_for_import`](Self::hold_commits_for_import),
    /// without holding commits off: an import calls this before it reads or
    /// parses its input (or pulls the caller's iterator), so a refused call
    /// does no work first. The answer can change before the import holds
    /// commits off (another thread may close the database or fail a commit
    /// meanwhile): `hold_commits_for_import` checks again, under the hold.
    ///
    /// # Errors
    ///
    /// The database-closed error after `close()`, the read-only error on a read-only database, and
    /// the incomplete-commit error after a commit that did not complete.
    fn check_import_allowed(&self) -> Result<()> {
        // A read-only `close()` sets no closed state for `check_open`: the
        // open state refuses a closed handle of either kind.
        drop(self.hold_open()?);
        if self.read_only {
            return Err(Error::Transaction(
                grafeo_common::utils::error::TransactionError::ReadOnly,
            ));
        }
        self.transaction_manager.check_no_incomplete_commit()?;
        self.transaction_manager.check_open()
    }

    /// Holds commits off while an import or an RDF batch insert changes the
    /// store, for as long as the guard lives (see
    /// [`TransactionManager::hold_commits_for_change`](crate::transaction::TransactionManager)):
    /// it writes its WAL records as it goes, through
    /// [`streaming_changes`](Self::streaming_changes), as one group that
    /// nothing else may write into, and a checkpoint or `close()` waits and
    /// holds all of the change or none of it. Meanwhile commits, new
    /// transactions, writes outside a transaction and checkpoints wait; the
    /// input is parsed before, outside the hold, once
    /// [`check_import_allowed`](Self::check_import_allowed) has passed.
    ///
    /// Nothing would persist the change on a read-only database or after
    /// `close()`, so it fails with the read-only error on a read-only
    /// database and with the database-closed error after `close()`, as `restore_snapshot` does.
    /// Otherwise it waits for a commit in progress, then fails once a
    /// `close()` has started, and after a commit that did not complete (the
    /// change would be stamped at an epoch that is never published, and no
    /// checkpoint runs any more).
    fn hold_commits_for_import(&self) -> Result<crate::transaction::CommitsHeld<'_>> {
        self.check_import_allowed()?;
        // Checks the incomplete-commit and closed states again, under the
        // hold: they may have changed since.
        let held = self.transaction_manager.hold_commits_for_change()?;
        // An import counts as a committed change as the hold is released.
        #[cfg(feature = "grafeo-file")]
        let held = {
            let mut held = held;
            held.changed(&self.transaction_manager);
            held
        };
        // Tests start a checkpoint or `close()` here, which must wait.
        #[cfg(feature = "testing-statement-injection")]
        grafeo_common::testing::commit_hook::run_during_held_change();
        Ok(held)
    }

    /// The changes of an import or an RDF batch insert that holds commits
    /// off (`held`), written to the WAL as it goes (see
    /// [`StreamingChanges`](crate::transaction::StreamingChanges)).
    ///
    /// `advances_epoch`: whether it commits at the next epoch (an import of
    /// rows) or at the published one (an RDF batch insert, whose triples have
    /// no epoch); its WAL group names that epoch.
    fn streaming_changes(
        &self,
        held: &crate::transaction::CommitsHeld<'_>,
        advances_epoch: bool,
    ) -> crate::transaction::StreamingChanges<'_> {
        let changes = crate::transaction::StreamingChanges::new(
            Arc::clone(&self.transaction_manager),
            self.transaction_manager.bulk_writer(held),
        );
        #[cfg(feature = "wal")]
        let changes = {
            let published = self.transaction_manager.current_epoch();
            let epoch = if advances_epoch {
                grafeo_common::types::EpochId::new(published.as_u64() + 1)
            } else {
                published
            };
            changes.logged_to(self.wal.as_deref(), epoch)
        };
        #[cfg(not(feature = "wal"))]
        let _ = advances_epoch;
        changes
    }

    #[cfg(feature = "wal")]
    #[must_use]
    pub(crate) fn wal(&self) -> Option<&Arc<grafeo_storage::wal::Wal>> {
        self.wal.as_ref()
    }

    /// Holds commits off for a standalone change (a graph command or an
    /// index call, see [`standalone`]) for as long as the guard lives, so a
    /// checkpoint or `close()` sees all of it or none of it. With
    /// `writes_too` (a graph drop) it also waits for the writes of open
    /// transactions in progress and keeps new ones out meanwhile, so what
    /// their change sets hold is what the stores hold.
    ///
    /// # Errors
    ///
    /// The database-closed error after `close()`,
    /// and the incomplete-commit error after a commit that did not complete.
    pub(crate) fn hold_for_standalone(
        &self,
        writes_too: bool,
    ) -> Result<crate::transaction::CommitsHeld<'_>> {
        standalone::hold(&self.transaction_manager, writes_too)
    }

    /// Logs `change` as a WAL group of its own and applies it (see
    /// [`standalone::commit`]), holding commits off (`held`).
    ///
    /// # Errors
    ///
    /// A write conflict (`GRAFEO-T001`) while an open transaction holds a
    /// name the change claims without an op (an index name a direct drop
    /// decides about); else as [`standalone::commit`].
    pub(crate) fn commit_standalone(
        &self,
        change: crate::transaction::StandaloneChange,
        held: &crate::transaction::CommitsHeld<'_>,
    ) -> Result<()> {
        for claim in change.claims() {
            self.transaction_manager.refuse_claimed(claim, None)?;
        }
        standalone::commit(
            change,
            held,
            #[cfg(feature = "wal")]
            self.wal.as_deref(),
            self.store.as_ref(),
            &self.catalog,
            &self.transaction_manager,
        )?;
        // A graph, index, constraint or type changed: a cached plan may have
        // been optimized for what was there before (an index it now lacks or
        // could use), so every plan is made again.
        self.query_cache.advance();
        Ok(())
    }

    /// Registers storage sections as [`MemoryConsumer`]s with the BufferManager.
    ///
    /// Each section reports its memory usage to the buffer manager, enabling
    /// accurate pressure tracking. Called once after database construction.
    fn register_section_consumers(&mut self) {
        // The root store's section (its heap, every named graph's), its
        // vector indexes, whose embedding columns spill into the open's
        // vector cache, and its text indexes.
        if let Some(store) = self.store.as_ref() {
            self.consumers = row_group_spill::register_row_group_consumers(
                &self.buffer_manager,
                store,
                #[cfg(all(feature = "wal", feature = "vector-index"))]
                self.vector_cache.clone(),
                #[cfg(all(feature = "wal", feature = "vector-index"))]
                self.spill_account.clone(),
                #[cfg(all(feature = "wal", feature = "vector-index"))]
                Some({
                    // Weakly: the buffer manager holds the consumer, and the
                    // store's account holds the buffer manager, so a strong
                    // manager would keep a commit that did not complete, and
                    // through its changes the store, past the database. Gone,
                    // it collects nothing.
                    let manager = Arc::downgrade(&self.transaction_manager);
                    Arc::new(move || {
                        manager
                            .upgrade()
                            .map_or(grafeo_common::types::EpochId::new(0), |manager| {
                                manager.collect_horizon()
                            })
                    })
                }),
            );
        }

        // RDF store: always, as triples may come after the open; it
        // reports what its account counts (none while empty).
        #[cfg(feature = "triple-store")]
        {
            let rdf = grafeo_core::graph::rdf::RdfStoreSection::new(Arc::clone(&self.rdf_store));
            let consumer: Arc<dyn grafeo_common::memory::MemoryConsumer> =
                Arc::new(section_consumer::SectionConsumer::new(Arc::new(rdf)));
            self.buffer_manager.register_consumer(Arc::clone(&consumer));
            self.consumers.push(consumer);
        }

        // Ring index: always too, as a ring may be built after the open; it
        // reports none until then.
        #[cfg(feature = "ring-index")]
        {
            let ring = grafeo_core::index::ring::RdfRingSection::new(Arc::clone(&self.rdf_store));
            // Without a spill directory: the ring's `swap_to_mmap` copies
            // the mapped bytes back onto the heap, so a spill would free
            // nothing. The consumer reports it cannot spill until the ring
            // reads from a file.
            let consumer: Arc<dyn grafeo_common::memory::MemoryConsumer> =
                Arc::new(section_consumer::SectionConsumer::new(Arc::new(ring)));
            self.buffer_manager.register_consumer(Arc::clone(&consumer));
            self.consumers.push(consumer);
        }

        // CDC log: register as memory consumer so the buffer manager can
        // prune events under memory pressure.
        #[cfg(feature = "cdc")]
        self.buffer_manager.register_consumer(
            Arc::clone(&self.cdc_log) as Arc<dyn grafeo_common::memory::MemoryConsumer>
        );
    }

    /// Applies `TierOverride::ForceDisk` and `TierOverride::ForceRam`
    /// overrides at database open time.
    ///
    /// For each section type in [`Config::section_configs`]:
    ///
    /// - `ForceDisk`: spills the matching registered consumer (named
    ///   `"section:<TypeName>"`) once.
    /// - `ForceRam` (Phase 8g): pins the matching consumer in the buffer
    ///   manager so subsequent spill loops (pressure-driven, explicit, or
    ///   targeted) skip it.
    /// - `Auto`: no action; the BufferManager applies its default policy.
    ///
    /// Must be called after [`Self::register_section_consumers`].
    fn apply_force_disk_overrides(&self) {
        use grafeo_common::storage::TierOverride;

        for (section_type, mem_config) in self.config.section_configs() {
            let consumer_name = format!("section:{section_type:?}");
            match mem_config.tier {
                TierOverride::ForceDisk => {
                    #[cfg(feature = "tracing")]
                    tracing::info!(
                        target: "grafeo::tier",
                        section = ?section_type,
                        tier = "ForceDisk",
                        "applying tier override at db open"
                    );
                    self.buffer_manager.spill_consumer_by_name(&consumer_name);
                    // A reload does not bring it back either.
                    self.buffer_manager.mark_force_disk(&consumer_name);
                    // What the open left on the file stays on disk once read.
                    #[cfg(all(feature = "wal", feature = "vector-index"))]
                    if *section_type == grafeo_common::storage::SectionType::VectorStore
                        && let Some(store) = self.store.as_ref()
                    {
                        match self.vector_cache.clone() {
                            Some(directory) => store.keep_vector_columns_on_disk(Arc::new(
                                row_group_spill::ColumnSpillFiles::new(
                                    directory,
                                    self.spill_account.clone(),
                                ),
                            )),
                            None => grafeo_common::grafeo_warn!(
                                "ForceDisk on the vector store keeps no embeddings on disk: \
                                 this database has no spill directory, so the embeddings it \
                                 reads stay in memory"
                            ),
                        }
                    }
                }
                TierOverride::ForceRam => {
                    #[cfg(feature = "tracing")]
                    tracing::info!(
                        target: "grafeo::tier",
                        section = ?section_type,
                        tier = "ForceRam",
                        "pinning consumer to RAM"
                    );
                    self.buffer_manager.mark_force_ram(&consumer_name);
                }
                TierOverride::Auto => {}
                _ => {}
            }
        }
    }

    pub(crate) fn reload_eligible(&self, target_fraction: f64) -> usize {
        self.buffer_manager.reload_eligible(target_fraction)
    }

    #[must_use]
    pub(crate) fn storage_tiers(
        &self,
    ) -> hashbrown::HashMap<
        grafeo_common::storage::SectionType,
        grafeo_common::memory::buffer::StorageTier,
    > {
        use grafeo_common::storage::SectionType;
        let snapshot = self.buffer_manager.snapshot_consumer_tiers();
        let mut out = hashbrown::HashMap::new();
        for (name, tier) in snapshot {
            let Some(suffix) = name.strip_prefix("section:") else {
                continue;
            };
            let section_type = match suffix {
                "LpgStore" => SectionType::LpgStore,
                "RdfStore" => SectionType::RdfStore,
                "CompactStore" => SectionType::CompactStore,
                "VectorStore" => SectionType::VectorStore,
                "TextIndex" => SectionType::TextIndex,
                "RdfRing" => SectionType::RdfRing,
                "PropertyIndex" => SectionType::PropertyIndex,
                "Catalog" => SectionType::Catalog,
                _ => continue,
            };
            out.insert(section_type, tier);
        }
        out
    }

    /// What a checkpoint writes: the complete current state (see
    /// [`sections::CheckpointSources`]).
    ///
    /// # Errors
    ///
    /// The unsupported error on a database on a backend of its own: what a
    /// checkpoint, a copy or a backup writes is the built-in store's.
    fn checkpoint_sources(&self) -> Result<sections::CheckpointSources> {
        Ok(sections::CheckpointSources {
            store: self.lpg_store()?,
            catalog: Arc::clone(&self.catalog),
            transaction_manager: Arc::clone(&self.transaction_manager),
            #[cfg(feature = "triple-store")]
            rdf_store: Arc::clone(&self.rdf_store),
            #[cfg(feature = "wal")]
            wal: self.wal.clone(),
            #[cfg(feature = "wal")]
            wal_records_at_checkpoint: Arc::clone(&self.wal_records_at_checkpoint),
            #[cfg(all(feature = "wal", feature = "grafeo-file"))]
            wal_retention: Arc::clone(&self.wal_retention),
            #[cfg(feature = "grafeo-file")]
            reused: ReusedChunks::InPlace,
            fallback_stored_config: None,
        })
    }

    /// Starts the automatic checkpointer when a trigger can fire (an
    /// interval, or a WAL size with a WAL), replacing a running one.
    #[cfg(feature = "grafeo-file")]
    fn start_checkpoint_timer(&self) {
        // A closed database has released its file.
        if *self.is_open.read() {
            self.restart_checkpoint_timer();
        }
    }

    /// [`start_checkpoint_timer`](Self::start_checkpoint_timer) for a
    /// caller that holds the database open.
    #[cfg(feature = "grafeo-file")]
    fn restart_checkpoint_timer(&self) {
        // One lock from the stop to the start: two restarts at once cannot
        // each start a thread, and the old thread, which clears the WAL's
        // waker as it exits, is gone before the new one sets it. The thread
        // and its checkpoints never take this lock.
        let mut running = self.checkpoint_timer.lock();
        if let Some(mut timer) = running.take() {
            timer.stop();
        }
        self.transaction_manager.clear_interval_hooks();
        let triggers = *self.checkpoint_triggers.lock();
        // The WAL the size trigger watches: without one it never fires.
        #[cfg(feature = "wal")]
        let log: Option<Box<dyn checkpoint_timer::WatchedLog>> =
            match (&self.file_manager, &self.wal) {
                (Some(fm), Some(wal)) => Some(Box::new(WalWatch {
                    wal: Arc::clone(wal),
                    file_manager: Arc::clone(fm),
                })),
                _ => None,
            };
        #[cfg(not(feature = "wal"))]
        let log: Option<Box<dyn checkpoint_timer::WatchedLog>> = None;
        let can_fire =
            triggers.interval.is_some() || (triggers.wal_bytes.is_some() && log.is_some());
        // A file opened read-only stays so. A database with a file has the
        // built-in store, which its checkpoints write.
        if let Some(fm) = &self.file_manager
            && can_fire
            && !self.read_only
            && !fm.is_read_only()
            && let Ok(sources) = self.checkpoint_sources()
        {
            let checkpoint_fm = Arc::clone(fm);
            let hopeless_fm = Arc::clone(fm);
            let reclaim_root = Arc::downgrade(&sources.store);
            let transaction_manager = Arc::clone(&self.transaction_manager);
            // The interval's work is what the close would save: log records
            // past the file's checkpoint, or a change no checkpoint covers.
            let changed_tm = Arc::clone(&self.transaction_manager);
            let changed_fm = Arc::clone(fm);
            #[cfg(feature = "wal")]
            let changed_wal = self.wal.clone();
            let changed: Option<Box<dyn Fn() -> bool + Send>> = Some(Box::new(move || {
                #[cfg(feature = "wal")]
                let log_ahead = changed_wal
                    .as_ref()
                    .is_some_and(|wal| wal.end_lsn() > changed_fm.active_header().checkpoint_lsn);
                #[cfg(not(feature = "wal"))]
                let log_ahead = false;
                log_ahead || Self::has_unsaved_changes(&changed_tm, &changed_fm)
            }));
            let job = checkpoint_timer::Job {
                checkpoint: Box::new(move || flush::flush(&checkpoint_fm, &sources).map(|_| ())),
                hopeless: Box::new(move || {
                    transaction_manager.has_incomplete_commit()
                        || hopeless_fm.outcome_unknown().is_some()
                }),
                log,
                segment_bytes: self.config.wal_segment_size(),
                changed,
                reclaim: Some(Box::new(move || {
                    if let Some(root) = reclaim_root.upgrade() {
                        grafeo_common::testing::pause::maybe_pause(
                            "checkpoint_timer:before_reclaim",
                        );
                        root.reclaim(
                            grafeo_core::graph::rowgroup::ReclaimBudget::All,
                            grafeo_core::graph::rowgroup::ReclaimCause::Task,
                        );
                    }
                })),
            };
            let shared = checkpoint_timer::Shared {
                failures: Arc::clone(&self.checkpoint_failures),
                counts: Arc::clone(&self.checkpoint_counts),
                #[cfg(feature = "testing-crash-injection")]
                gate: Arc::clone(&self.checkpoint_rearm_gate),
            };
            // Armed, not started: the thread starts the first time it has work
            // (see `CheckpointTimer`).
            let without_log = job.log.is_none();
            let timer = checkpoint_timer::CheckpointTimer::arm(triggers, job, shared);
            // A vector index a first use builds crosses no WAL group either.
            // One built between the arming and the hook starts it here.
            if triggers.interval.is_some() {
                self.transaction_manager
                    .set_own_change_hook(timer.starter());
                if Self::has_unsaved_changes(&self.transaction_manager, fm) {
                    timer.start();
                }
            }
            // No WAL group to cross: the first commit with changes starts the
            // interval, or the arming does when one came after the file's
            // last checkpoint (one read at arming, never on the commit path).
            if without_log && triggers.interval.is_some() {
                #[cfg(feature = "testing-statement-injection")]
                grafeo_common::testing::commit_hook::run_before_first_commit_arming();
                let changed = self
                    .transaction_manager
                    .arm_first_commit_hook(timer.starter());
                #[cfg(feature = "testing-statement-injection")]
                grafeo_common::testing::commit_hook::run_after_first_commit_arming();
                if changed {
                    timer.start();
                }
            }
            *running = Some(timer);
        }
        // The store's waiting rows past half their bound are reclaimed on the
        // checkpoint thread, or without one a slice at a commit (#660). A wake
        // the old thread was to take (or that reached it as it stopped) is
        // lost, so the ledger is asked again.
        if let Some(store) = self.root_store() {
            store.set_reclaim_waker(running.as_ref().map(|timer| timer.reclaimer()));
            store.wake_reclaim_if_past_half();
        }
    }

    #[cfg(all(feature = "grafeo-file", feature = "testing-crash-injection"))]
    #[must_use]
    pub(crate) fn checkpoint_thread_counts(&self) -> crate::admin::CheckpointThreadCounts {
        self.checkpoint_counts.snapshot()
    }

    #[cfg(all(feature = "grafeo-file", feature = "testing-crash-injection"))]
    pub(crate) fn hold_checkpoint_rearm(&self) -> crate::admin::CheckpointRearmHold {
        self.checkpoint_rearm_gate.hold();
        crate::admin::CheckpointRearmHold {
            gate: Arc::clone(&self.checkpoint_rearm_gate),
        }
    }

    #[cfg(feature = "grafeo-file")]
    pub(crate) fn set_stored_config(&self, changes: &Config) -> Result<()> {
        let _open = self.hold_open()?;
        let unsupported =
            |what: &str| Error::from(grafeo_common::utils::error::QueryError::unsupported(what));
        let (Some(fm), Some(path)) = (self.file_manager.as_ref(), self.config.path()) else {
            return Err(unsupported(
                "a stored configuration needs a database file: an in-memory database stores none",
            ));
        };
        if self.read_only {
            return Err(unsupported(
                "a database opened read-only cannot change its stored configuration",
            ));
        }
        // A disk override the next open would refuse is refused now.
        changes.check_section_tiers().map_err(config_error)?;
        let path = normalize_path(path)?;
        // Under the checkpoint guard, from reading the stored record to the
        // checkpoint that stores the new one: two calls never lose one
        // change, and after a checkpoint whose outcome is unknown nothing
        // more is stored.
        let sources = self.checkpoint_sources()?;
        let _checkpoint = fm.checkpoint_guard();
        fm.check_checkpoint_allowed()?;
        let stored = self
            .catalog
            .stored_config()
            .unwrap_or_else(|| stored_config::record_of(&self.config, &path));
        let changed = stored_config::changed(stored, changes, &path)?;
        let retention = stored_config::history_retention(changed.history_retention);
        flush::keep_older_database(fm, &sources)?;
        let commits = self.transaction_manager.hold_commits()?;
        let previous = self.catalog.set_stored_config(Some(changed));
        // The history retention takes effect from now on, and before the
        // checkpoint, which then holds the history it keeps (H2c).
        let previous_retention = self.transaction_manager.history_retention();
        self.transaction_manager.set_history_retention(retention);
        // The store keeps what a replayed write replaces while history is
        // kept, as an open sets it.
        let root = self.lpg_store()?;
        let keeps_history =
            || root.set_keeps_history(self.transaction_manager.history_image().is_some());
        keeps_history();
        if let Err(error) = flush::flush_held(fm, &sources, None, commits) {
            // A checkpoint whose outcome is unknown may have stored it: the
            // new record stays, as a reopen may find it.
            if flush::is_outcome_unknown(&error) {
                return Err(error);
            }
            // Nothing was stored: the record goes back to what the file holds.
            self.catalog.set_stored_config(previous);
            self.transaction_manager
                .set_history_retention(previous_retention);
            keeps_history();
            return Err(error);
        }
        Ok(())
    }

    // =========================================================================
    // Backup API
    // =========================================================================

    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    pub(crate) fn backup_full(
        &self,
        backup_dir: &std::path::Path,
    ) -> Result<backup::BackupSegment> {
        let _open = self.hold_open()?;
        let _backup = self.hold_backup();
        self.lpg_store()?;
        let fm = self.file_manager.as_ref().ok_or_else(|| {
            Error::from(grafeo_common::utils::error::QueryError::unsupported(
                "a backup needs a persistent database",
            ))
        })?;

        // A refused backup leaves the destination as it was.
        self.transaction_manager.check_no_incomplete_commit()?;
        self.transaction_manager.check_no_failed_restore()?;
        let _destination = backup::lock_backup_directory(backup_dir, true)?;
        let sources = self.checkpoint_sources()?;

        // An image of the state at an epoch, written with commits going on
        // (#362).
        let keys = encryption::DatabaseKeys::from_config(&self.config);
        backup::do_backup_full(backup_dir, fm, &sources, &keys, self.wal.as_deref(), || {
            self.log_end_without_wal(fm, &keys)
        })
    }

    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    pub(crate) fn backup_incremental(
        &self,
        backup_dir: &std::path::Path,
    ) -> Result<backup::BackupSegment> {
        let _open = self.hold_open()?;
        let _backup = self.hold_backup();
        // A backend's own log follows no full backup.
        self.lpg_store()?;
        let wal = self.wal.as_ref().ok_or_else(|| {
            Error::from(grafeo_common::utils::error::QueryError::unsupported(
                "an incremental backup needs a database with a WAL",
            ))
        })?;

        let _destination = backup::lock_backup_directory(backup_dir, false)?;
        let current_epoch = self.transaction_manager.current_epoch();
        backup::do_backup_incremental(backup_dir, wal, &self.wal_retention, current_epoch)
    }

    /// Waits for the previous backup before capturing any backup state.
    #[cfg(feature = "wal")]
    fn hold_backup(&self) -> parking_lot::MutexGuard<'_, ()> {
        self.backup_lock.try_lock().unwrap_or_else(|| {
            grafeo_common::testing::commit_hook::run_before_backup_wait();
            self.backup_lock.lock()
        })
    }

    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    pub(crate) fn read_backup_manifest(
        backup_dir: &std::path::Path,
    ) -> Result<Option<backup::BackupManifest>> {
        backup::read_manifest(backup_dir)
    }

    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[must_use]
    pub(crate) fn backup_cursor(&self) -> Option<backup::BackupCursor> {
        self.wal
            .as_ref()
            .and_then(|wal| backup::read_backup_cursor(wal.dir()).ok().flatten())
    }

    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    pub(crate) fn release_backup_cursor(&self) -> Result<bool> {
        let _open = self.hold_open()?;
        let _backup = self.hold_backup();
        match self.wal.as_ref() {
            Some(wal) => backup::remove_backup_cursor(wal.dir()),
            None => Ok(false),
        }
    }

    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    pub(crate) fn restore_to_epoch(
        backup_dir: &std::path::Path,
        target_epoch: grafeo_common::types::EpochId,
        output_path: &std::path::Path,
    ) -> Result<()> {
        backup::do_restore_to_epoch(
            backup_dir,
            target_epoch,
            output_path,
            &encryption::DatabaseKeys::none(),
        )
    }

    #[cfg(all(feature = "wal", feature = "grafeo-file", feature = "encryption"))]
    pub(crate) fn restore_to_epoch_with(
        backup_dir: &std::path::Path,
        target_epoch: grafeo_common::types::EpochId,
        output_path: &std::path::Path,
        encryption: &crate::config::EncryptionConfig,
    ) -> Result<()> {
        backup::do_restore_to_epoch(
            backup_dir,
            target_epoch,
            output_path,
            &encryption::DatabaseKeys::from_encryption(encryption),
        )
    }

    /// Writes the current database state to the `.grafeo` file using the unified flush.
    ///
    /// Does NOT remove the sidecar WAL: callers that want to clean up
    /// the sidecar (e.g. `close()`) should call `fm.remove_sidecar_wal()`
    /// separately after this returns.
    #[cfg(feature = "grafeo-file")]
    fn checkpoint_to_file(&self, fm: &GrafeoFileManager) -> Result<flush::FlushResult> {
        flush::flush(fm, &self.checkpoint_sources()?)
    }

    /// Whether the disk has room for two more copies of the file's image,
    /// which is logged when it does not.
    #[cfg(feature = "grafeo-file")]
    fn has_room_to_pack(fm: &GrafeoFileManager) -> bool {
        let two_copies = fm.image_pages().0 * 2 * grafeo_storage::file::v3::header::PAGE_SIZE;
        let has_room = fm.check_checkpoint_space_with(two_copies).is_ok();
        if !has_room {
            grafeo_common::grafeo_warn!(
                "{} may keep some of its free space: to give it all back, compact() needs {two_copies} \
                 bytes of free disk space beyond those of a checkpoint (the size of the file and \
                 one log segment)",
                fm.path().display()
            );
        }
        has_room
    }

    /// Whether the free pages between those the file's image uses are worth
    /// more than one in `part` of them, and more than [`FREE_PAGES_LEFT`].
    #[cfg(feature = "grafeo-file")]
    fn is_sparse(fm: &GrafeoFileManager, part: u64) -> bool {
        let (used, free) = fm.image_pages();
        free > FREE_PAGES_LEFT && free.saturating_mul(part) > used
    }

    /// Writes a checkpoint for each of `passes`, with the reused chunks where
    /// it says, while the file [is sparse](Self::is_sparse) by `part`: a chunk
    /// cannot move to a page the image before it uses, so one is not always
    /// enough. The caller has just written a checkpoint, which stands whole
    /// when one of these cannot be written: that is only logged.
    ///
    /// [`ReusedChunks::Packed`] may first write a copy past the end of the
    /// file, and every checkpoint asks for as much free space as the file is
    /// long. So without room for two more copies before the first of them,
    /// which is logged, the chunks only move down, and the file never gets
    /// longer than it was.
    ///
    /// # Errors
    ///
    /// The outcome of one is unknown (see [`flush::is_outcome_unknown`]).
    #[cfg(feature = "grafeo-file")]
    fn pack_file(&self, fm: &GrafeoFileManager, passes: &[ReusedChunks], part: u64) -> Result<()> {
        let mut has_room = None;
        for &pass in passes {
            if !Self::is_sparse(fm, part) {
                break;
            }
            let packs = pass == ReusedChunks::Packed
                && *has_room.get_or_insert_with(|| Self::has_room_to_pack(fm));
            let reused = if packs { pass } else { ReusedChunks::MovedDown };
            // Asked first: a checkpoint refused once it took what changed
            // makes the next one write every chunk.
            let packed = fm.check_checkpoint_space().and_then(|()| {
                let mut sources = self.checkpoint_sources()?;
                sources.reused = reused;
                flush::flush(fm, &sources)
            });
            if let Err(error) = packed {
                if flush::is_outcome_unknown(&error) {
                    return Err(error);
                }
                grafeo_common::grafeo_warn!(
                    "{} is saved, but its free space could not be given back ({error})",
                    fm.path().display()
                );
                break;
            }
            grafeo_common::testing::crash::maybe_crash("pack:after_pass");
        }
        Ok(())
    }

    #[cfg(feature = "grafeo-file")]
    #[must_use]
    pub(crate) fn file_manager(&self) -> Option<&Arc<GrafeoFileManager>> {
        self.file_manager.as_ref()
    }
}

/// The spelling of a database path that decisions and side-file names use:
/// `path` without trailing separators and inner `.` components (`db/` and
/// `data/./db` name the same databases as `db` and `data/db`). A path that
/// ends in `.` or `..` (or is a root) is resolved to the directory it names:
/// side-file names (`<path>.wal`, `<path>.pre-0.6`, ...) are appended to the
/// path, and `..pre-0.6` would name a file inside the directory `.` names.
/// Its longest existing prefix is resolved through the file system (so
/// `link/..` is the parent of the symlink's target, as the file system reads
/// it, also in `link/../new/..`), and only the components past that prefix,
/// which do not exist, lexically.
///
/// # Errors
///
/// Returns an error if such a path cannot be made absolute (the current
/// directory is unknown, or the path is empty).
pub(crate) fn normalize_path(path: &std::path::Path) -> Result<std::path::PathBuf> {
    use std::path::Component;

    if matches!(path.components().next_back(), Some(Component::Normal(_))) {
        return Ok(path.components().collect());
    }
    let absolute = std::path::absolute(path).map_err(|error| {
        Error::InvalidValue(format!(
            "cannot resolve the database path {:?}: {error}",
            path.display()
        ))
    })?;
    Ok(resolve_through_longest_existing_prefix(
        &absolute,
        |prefix| std::fs::canonicalize(prefix),
    ))
}

/// `absolute` with its longest prefix that `canonicalize` resolves replaced
/// by that resolution, and the components past it resolved lexically (`.`
/// dropped, `..` removing the component before it). A component past that
/// prefix does not exist, so the lexical reading is the only one there is.
fn resolve_through_longest_existing_prefix(
    absolute: &std::path::Path,
    canonicalize: impl Fn(&std::path::Path) -> std::io::Result<std::path::PathBuf>,
) -> std::path::PathBuf {
    use std::path::{Component, PathBuf};

    let components: Vec<Component<'_>> = absolute.components().collect();
    let (mut resolved, rest) = (1..=components.len())
        .rev()
        .find_map(|split| {
            let prefix: PathBuf = components[..split].iter().collect();
            canonicalize(&prefix)
                .ok()
                .map(|resolved| (resolved, &components[split..]))
        })
        .unwrap_or((PathBuf::new(), &components[..]));
    for component in rest {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            other => resolved.push(other),
        }
    }
    resolved
}

/// The error of an open with the deprecated `StorageFormat::WalDirectory` at
/// a path where nothing exists: WAL directories are no longer created.
#[cfg(feature = "grafeo-file")]
fn wal_directories_are_no_longer_created(path: &std::path::Path) -> Error {
    Error::InvalidValue(format!(
        "cannot create a database at {}: WAL directories are no longer created (since 0.6 a \
         database is a single file); use `StorageFormat::Auto`, which creates a single file at \
         any path",
        path.display()
    ))
}

/// The WAL as the checkpoint thread's size trigger watches it.
#[cfg(feature = "wal")]
struct WalWatch {
    wal: Arc<grafeo_storage::wal::Wal>,
    file_manager: Arc<GrafeoFileManager>,
}

#[cfg(feature = "wal")]
impl checkpoint_timer::WatchedLog for WalWatch {
    fn checkpoint_lsn(&self) -> u64 {
        self.file_manager.active_header().checkpoint_lsn
    }

    fn end_lsn(&self) -> u64 {
        self.wal.end_lsn()
    }

    fn arm_wake(&self, lsn: u64) -> bool {
        self.wal.arm_wake(lsn)
    }

    fn set_waker(&self, waker: Option<grafeo_storage::wal::Waker>) {
        if waker.is_none() {
            self.wal.disarm_wake();
        }
        self.wal.set_waker(waker);
    }
}

/// The buffer budget of `config`: its memory limit, or its fraction (or the default share) of
/// the memory detected now, with the detection when one ran, for the open to warn about.
fn memory_budget(config: &Config) -> (usize, Option<DetectedMemory>) {
    if let Some(limit) = config.explicit_memory_limit() {
        return (limit, None);
    }
    let detected = detect_memory();
    let budget = config.memory_fraction().map_or_else(
        || detected.default_budget(),
        |fraction| grafeo_common::memory::system::fraction_of(detected.bytes, fraction),
    );
    (budget, Some(detected))
}

/// The warning that the memory budget rests on the fallback figure because the memory this
/// process may use could not be detected, when it does.
fn undetected_memory(
    budget: usize,
    detected: Option<DetectedMemory>,
) -> Option<crate::admin::OpenWarning> {
    detected
        .is_some_and(|detected| detected.source == MemorySource::Fallback)
        .then_some(crate::admin::OpenWarning::MemoryDetectionFallback {
            budget: budget as u64,
        })
}

/// Refuses `name` when it is empty, with the one error every entry point that
/// creates a graph gives (GQL and SQL/PGQ, SPARQL, the direct API): the
/// zero-length name is the GQL catalog root's (ISO/IEC 39075 4.3), so it
/// names no graph. A graph with an empty name a file already holds stays
/// readable and writable.
///
/// # Errors
///
/// The Semantic error "A graph name must not be empty" for an empty `name`.
pub(crate) fn refuse_empty_graph_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::from(grafeo_common::utils::error::QueryError::new(
            grafeo_common::utils::error::QueryErrorKind::Semantic,
            "A graph name must not be empty",
        )));
    }
    Ok(())
}

/// The error of a configuration [`Config::validate`] refuses: a setting the
/// caller gave that does not fit is invalid input, and a graph model this
/// build cannot run is unsupported.
fn config_error(error: crate::config::ConfigError) -> Error {
    match error {
        crate::config::ConfigError::RdfFeatureRequired => Error::from(
            grafeo_common::utils::error::QueryError::unsupported(error.to_string()),
        ),
        other => Error::InvalidValue(other.to_string()),
    }
}

/// The error of an open of a path that holds neither a database file nor a
/// 0.5.x WAL directory: a directory without `wal/` inside, or something that
/// is neither a file nor a directory.
#[cfg(feature = "grafeo-file")]
fn not_a_database(path: &std::path::Path) -> Error {
    Error::InvalidValue(format!(
        "cannot open {}: it is not a database file, and not a 0.5.x WAL-directory database (a \
         directory holding `wal/`); nothing was changed",
        path.display()
    ))
}

impl Drop for Open {
    fn drop(&mut self) {
        if !self.opened {
            return;
        }
        if let Err(e) = self.close() {
            grafeo_error!("Error closing database: {}", e);
        }
        // The buffer manager holds its consumers weakly, so they, the stores
        // they hold and the manager with its spill directory go with the
        // database's fields.
    }
}

impl crate::admin::AdminService for GrafeoDB {
    fn info(&self) -> Result<crate::admin::DatabaseInfo> {
        self.info()
    }

    fn detailed_stats(&self) -> Result<crate::admin::DatabaseStats> {
        self.detailed_stats()
    }

    fn schema(&self) -> Result<crate::admin::SchemaInfo> {
        self.schema()
    }

    fn validate(&self) -> Result<crate::admin::ValidationResult> {
        self.validate()
    }

    fn wal_status(&self) -> crate::admin::WalStatus {
        self.wal_status()
    }

    fn wal_checkpoint(&self) -> Result<()> {
        self.wal_checkpoint()
    }
}

// =========================================================================
// Query Result Types
// =========================================================================

pub use crate::query::profile::{OperatorProfile, QueryProfile};
pub use grafeo_common::utils::warning::{QueryWarning, WarningKind};
pub use grafeo_core::execution::operators::WriteCounters;

/// What a [`QueryResult`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ResultKind {
    /// Rows of values: SPARQL SELECT and updates, and every other query
    /// language.
    #[default]
    Rows,
    /// One boolean (SPARQL ASK): one row with one `boolean` column.
    Boolean,
    /// An RDF graph (SPARQL CONSTRUCT and DESCRIBE): `subject`, `predicate`
    /// and `object` columns, one row per triple.
    Graph,
}

/// The result of running a query.
///
/// Contains rows and columns, like a table. Use [`iter()`](Self::iter) to
/// loop through rows, or [`scalar()`](Self::scalar) if you expect a single value.
///
/// # Examples
///
/// ```
/// use grafeo_engine::GrafeoDB;
///
/// let db = GrafeoDB::new_in_memory();
/// db.create_node(&["Person"]);
///
/// let result = db.execute("MATCH (p:Person) RETURN count(p) AS total")?;
///
/// // Check what we got
/// println!("Columns: {:?}", result.columns);
/// println!("Rows: {}", result.row_count());
///
/// // Iterate through results
/// for row in result.iter() {
///     println!("{:?}", row);
/// }
/// # Ok::<(), grafeo_common::utils::error::Error>(())
/// ```
#[derive(Debug)]
pub struct QueryResult {
    /// Column names from the RETURN clause.
    pub columns: Vec<String>,
    /// Column types - useful for distinguishing NodeId/EdgeId from plain integers.
    ///
    /// The types of the first rows: a result whose later rows were built
    /// with other types (the branches of a `UNION` returning nodes in one and
    /// edges in the other) reports each row's with [`cell_type`](Self::cell_type).
    pub column_types: Vec<grafeo_common::types::LogicalType>,
    /// The rows from `.0` on have the column types `.1`, up to the next run;
    /// the rows before the first run have `column_types`. Empty when every
    /// row has `column_types`.
    pub(crate) type_runs: Vec<(usize, Vec<grafeo_common::types::LogicalType>)>,
    /// The actual result rows.
    ///
    /// Use [`rows()`](Self::rows) for borrowed access or
    /// [`into_rows()`](Self::into_rows) to take ownership.
    pub(crate) rows: Vec<Vec<grafeo_common::types::Value>>,
    /// The time of the whole call, in milliseconds: parsing, planning,
    /// execution and, for a statement outside a transaction, its commit.
    pub execution_time_ms: Option<f64>,
    /// The rows the statement read from storage, before any filter: the
    /// nodes its scans, label scans, index lookups and range scans read, the
    /// hits of its text and vector searches, the edges its expands read and
    /// the triples its RDF scans read. A count over a whole label reports
    /// every node it read, not the one row it returns.
    pub rows_scanned: Option<u64>,
    /// Status message for DDL and session commands (e.g., "Created node type 'Person'").
    pub status_message: Option<String>,
    /// GQLSTATUS code per ISO/IEC 39075:2024, sec 23: `00001` (omitted
    /// result) for a statement without a result (a write without `RETURN`,
    /// `FINISH`, a schema or transaction command), `00000` for one with a
    /// result, also when it has no rows.
    pub gql_status: grafeo_common::utils::GqlStatus,
    /// What the statement's writes changed: nodes and edges created and
    /// deleted, properties set, labels added and removed.
    pub counters: WriteCounters,
    /// The operators of a statement run with `PROFILE`, as a tree with their
    /// rows and times; `None` for every other statement.
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.0: the operators and their fields may still change, with a
    /// CHANGELOG entry. See <https://grafeo.dev/stability/>.
    pub profile: Option<QueryProfile>,
    /// What the result holds: rows, a SPARQL ASK boolean, or a SPARQL graph.
    pub kind: ResultKind,
    /// The warnings the statement raised, each once, ordered by code: a
    /// deprecated form it wrote or ran, or a notice (GQLSTATUS class `01`).
    /// Empty when it raised none, and for a statement that failed, which
    /// returns its error only.
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.2: new warnings and kinds may be added in any release,
    /// with a CHANGELOG entry. See <https://grafeo.dev/stability/>.
    pub warnings: Vec<QueryWarning>,
}

/// The type each cell of a result was built with, kept apart from its rows
/// (see [`QueryResult::cell_types`]).
///
/// # Stability: Experimental
///
/// New in 0.6.4, as [`QueryResult::cell_type`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CellTypes {
    first: Vec<grafeo_common::types::LogicalType>,
    runs: Vec<(usize, Vec<grafeo_common::types::LogicalType>)>,
}

impl CellTypes {
    /// The type of the value in `row` and `column`, as
    /// [`QueryResult::cell_type`] says it.
    #[must_use]
    pub fn get(&self, row: usize, column: usize) -> &grafeo_common::types::LogicalType {
        type_at(&self.first, &self.runs, row, column)
    }

    /// The column types of the rows before the first run.
    #[must_use]
    pub fn columns(&self) -> &[grafeo_common::types::LogicalType] {
        &self.first
    }

    /// The runs: from the row `.0` on, the columns have the types `.1`, up
    /// to the next run.
    #[must_use]
    pub fn runs(&self) -> &[(usize, Vec<grafeo_common::types::LogicalType>)] {
        &self.runs
    }
}

/// The type of the cell in `row` and `column` of rows whose types are
/// `first`, then the runs `runs` (each from its first row on); `Any` outside
/// them.
fn type_at<'a>(
    first: &'a [grafeo_common::types::LogicalType],
    runs: &'a [(usize, Vec<grafeo_common::types::LogicalType>)],
    row: usize,
    column: usize,
) -> &'a grafeo_common::types::LogicalType {
    static ANY: grafeo_common::types::LogicalType = grafeo_common::types::LogicalType::Any;
    let types = match runs.partition_point(|(start, _)| *start <= row) {
        0 => first,
        run => &runs[run - 1].1,
    };
    types.get(column).unwrap_or(&ANY)
}

/// The type a result reports for a column of type `column`: the shape of its
/// records for a record column, the column's type otherwise.
pub(crate) fn record_shape(
    column: &grafeo_common::types::LogicalType,
) -> grafeo_common::types::LogicalType {
    shape_of(column).clone()
}

/// [`record_shape`] without the copy.
fn shape_of(column: &grafeo_common::types::LogicalType) -> &grafeo_common::types::LogicalType {
    match column {
        grafeo_common::types::LogicalType::Records(shape) => shape,
        other => other,
    }
}

impl QueryResult {
    /// Checks that no column name repeats (#371). Bindings read rows by column
    /// name, so a repeated name would silently drop values. Used by every
    /// constructor that takes columns and by the streaming open path.
    ///
    /// # Errors
    ///
    /// Returns [`QueryErrorKind::Semantic`] if any column name appears more than
    /// once in `columns`.
    pub(crate) fn validate_unique_columns(columns: &[String]) -> Result<()> {
        // Column lists are short; report the first duplicate in column order.
        for (idx, name) in columns.iter().enumerate() {
            if columns[..idx].contains(name) {
                return Err(Error::from(QueryError::new(
                    QueryErrorKind::Semantic,
                    format!(
                        "duplicate column name '{name}' in query result: a result cannot carry \
                         two columns with the same name because name-addressed consumers would \
                         silently drop one; give the projections distinct aliases (e.g. `AS {name}_2`)"
                    ),
                )));
            }
        }
        Ok(())
    }

    /// The GQLSTATUS of a successful statement whose result has `columns`:
    /// none means the statement has no result (an omitted result, `00001`),
    /// as a write without `RETURN` and `FINISH` plan it.
    fn success_status(columns: &[String]) -> grafeo_common::utils::GqlStatus {
        if columns.is_empty() {
            grafeo_common::utils::GqlStatus::SUCCESS_OMITTED_RESULT
        } else {
            grafeo_common::utils::GqlStatus::SUCCESS
        }
    }

    /// Creates a fully empty query result (no columns, no rows).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            columns: Vec::new(),
            column_types: Vec::new(),
            type_runs: Vec::new(),
            rows: Vec::new(),
            execution_time_ms: None,
            rows_scanned: None,
            status_message: None,
            gql_status: grafeo_common::utils::GqlStatus::SUCCESS,
            counters: Default::default(),
            profile: None,
            kind: ResultKind::Rows,
            warnings: Vec::new(),
        }
    }

    /// Creates a query result with only a status message (for DDL commands),
    /// an omitted result (GQLSTATUS `00001`).
    #[must_use]
    pub fn status(msg: impl Into<String>) -> Self {
        Self {
            columns: Vec::new(),
            column_types: Vec::new(),
            type_runs: Vec::new(),
            rows: Vec::new(),
            execution_time_ms: None,
            rows_scanned: None,
            status_message: Some(msg.into()),
            gql_status: grafeo_common::utils::GqlStatus::SUCCESS_OMITTED_RESULT,
            counters: Default::default(),
            profile: None,
            kind: ResultKind::Rows,
            warnings: Vec::new(),
        }
    }

    /// Creates a new empty query result.
    ///
    /// # Errors
    ///
    /// Returns a semantic error if `columns` contains a repeated column name.
    pub fn new(columns: Vec<String>) -> Result<Self> {
        Self::validate_unique_columns(&columns)?;
        let gql_status = Self::success_status(&columns);
        let len = columns.len();
        Ok(Self {
            columns,
            column_types: vec![grafeo_common::types::LogicalType::Any; len],
            type_runs: Vec::new(),
            rows: Vec::new(),
            execution_time_ms: None,
            rows_scanned: None,
            status_message: None,
            gql_status,
            counters: Default::default(),
            profile: None,
            kind: ResultKind::Rows,
            warnings: Vec::new(),
        })
    }

    /// Creates a new empty query result with column types.
    ///
    /// # Errors
    ///
    /// Returns a semantic error if `columns` contains a repeated column name.
    pub fn with_types(
        columns: Vec<String>,
        column_types: Vec<grafeo_common::types::LogicalType>,
    ) -> Result<Self> {
        Self::validate_unique_columns(&columns)?;
        let gql_status = Self::success_status(&columns);
        Ok(Self {
            columns,
            column_types,
            type_runs: Vec::new(),
            rows: Vec::new(),
            execution_time_ms: None,
            rows_scanned: None,
            status_message: None,
            gql_status,
            counters: Default::default(),
            profile: None,
            kind: ResultKind::Rows,
            warnings: Vec::new(),
        })
    }

    /// Creates a query result with pre-populated rows.
    ///
    /// # Errors
    ///
    /// Returns a semantic error if `columns` contains a repeated column name.
    pub fn from_rows(
        columns: Vec<String>,
        rows: Vec<Vec<grafeo_common::types::Value>>,
    ) -> Result<Self> {
        Self::validate_unique_columns(&columns)?;
        let gql_status = Self::success_status(&columns);
        let len = columns.len();
        Ok(Self {
            columns,
            column_types: vec![grafeo_common::types::LogicalType::Any; len],
            type_runs: Vec::new(),
            rows,
            execution_time_ms: None,
            rows_scanned: None,
            status_message: None,
            gql_status,
            counters: Default::default(),
            profile: None,
            kind: ResultKind::Rows,
            warnings: Vec::new(),
        })
    }

    /// The type the value in `row` and `column` was built with, `Any` outside
    /// the result. It says where the value's nodes and edges are: a node or
    /// edge record (a map) is a node or edge exactly where its type says
    /// `Node` or `Edge`, also inside a list (`List`, `Tuple`), a map
    /// (`Struct`, `Map`) or a path (`Path`). A map whose type does not say
    /// so is a map, whatever its keys (`{_id: 1, _labels: []}`).
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.4, until node and edge values have types of their own: it
    /// may change or be removed in any release, with a CHANGELOG entry. See
    /// <https://grafeo.dev/stability/>.
    #[must_use]
    pub fn cell_type(&self, row: usize, column: usize) -> &grafeo_common::types::LogicalType {
        type_at(&self.column_types, &self.type_runs, row, column)
    }

    /// The cell types of this result, for a reader that takes its rows apart
    /// ([`into_rows`](Self::into_rows)) and reads the nodes and edges later.
    ///
    /// # Stability: Experimental
    ///
    /// As [`cell_type`](Self::cell_type).
    #[must_use]
    pub fn cell_types(&self) -> CellTypes {
        CellTypes {
            first: self.column_types.clone(),
            runs: self.type_runs.clone(),
        }
    }

    /// Notes the column types of the rows pushed from now on, a chunk's:
    /// record columns report the shape of their records. The first types
    /// noted are `column_types`; later ones that differ start a run.
    pub(crate) fn note_types<'a>(
        &mut self,
        types: impl Iterator<Item = &'a grafeo_common::types::LogicalType> + Clone,
    ) {
        if self.rows.is_empty() && self.type_runs.is_empty() {
            self.column_types = types.map(record_shape).collect();
            return;
        }
        // A run that has no rows yet is replaced.
        if self
            .type_runs
            .last()
            .is_some_and(|(first, _)| *first == self.rows.len())
        {
            self.type_runs.pop();
        }
        let current = self
            .type_runs
            .last()
            .map_or(&self.column_types, |(_, types)| types);
        // Compared in place: a chunk of the same types allocates nothing.
        let same = current.len() == types.clone().count()
            && current
                .iter()
                .zip(types.clone())
                .all(|(noted, column)| noted == shape_of(column));
        if !same {
            self.type_runs
                .push((self.rows.len(), types.map(record_shape).collect()));
        }
    }

    /// Appends a row to this result.
    pub fn push_row(&mut self, row: Vec<grafeo_common::types::Value>) {
        self.rows.push(row);
    }

    /// Returns the result marked as holding `kind`.
    #[must_use]
    pub fn with_kind(mut self, kind: ResultKind) -> Self {
        self.kind = kind;
        self
    }

    /// Sets the execution metrics on this result.
    pub fn with_metrics(mut self, execution_time_ms: f64, rows_scanned: u64) -> Self {
        self.execution_time_ms = Some(execution_time_ms);
        self.rows_scanned = Some(rows_scanned);
        self
    }

    /// The operator tree of a statement run with `PROFILE`, `None` for every
    /// other statement.
    #[must_use]
    pub fn profile(&self) -> Option<&QueryProfile> {
        self.profile.as_ref()
    }

    /// Returns the execution time in milliseconds, if available.
    #[must_use]
    pub fn execution_time_ms(&self) -> Option<f64> {
        self.execution_time_ms
    }

    /// The rows the statement read from storage, before any filter (see the
    /// field of the same name).
    #[must_use]
    pub fn rows_scanned(&self) -> Option<u64> {
        self.rows_scanned
    }

    /// Returns the number of rows.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.rows.len()
    }

    /// Returns the number of columns.
    #[must_use]
    pub fn column_count(&self) -> usize {
        self.columns.len()
    }

    /// Returns true if the result is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Extracts a single value from the result.
    ///
    /// Use this when your query returns exactly one row with one column,
    /// like `RETURN count(n)` or `RETURN sum(p.amount)`.
    ///
    /// # Errors
    ///
    /// Returns an error if the result has multiple rows or columns.
    pub fn scalar<T: FromValue>(&self) -> Result<T> {
        if self.rows.len() != 1 || self.columns.len() != 1 {
            return Err(grafeo_common::utils::error::Error::InvalidValue(
                "Expected single value".to_string(),
            ));
        }
        T::from_value(&self.rows[0][0])
    }

    /// The warnings the statement raised (see [`warnings`](Self::warnings)).
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.2. See <https://grafeo.dev/stability/>.
    #[must_use]
    pub fn warnings(&self) -> &[QueryWarning] {
        &self.warnings
    }

    /// Returns the result with the statement's `warnings`, each once,
    /// ordered by code.
    #[cfg(any(lpg_language, rdf_language))]
    #[must_use]
    pub(crate) fn with_warnings(
        mut self,
        warnings: &grafeo_common::utils::warning::WarningSink,
    ) -> Self {
        self.warnings = warnings.to_query_warnings();
        self
    }

    /// Returns a slice of all result rows.
    #[must_use]
    pub fn rows(&self) -> &[Vec<grafeo_common::types::Value>] {
        &self.rows
    }

    /// Takes ownership of all result rows.
    #[must_use]
    pub fn into_rows(self) -> Vec<Vec<grafeo_common::types::Value>> {
        self.rows
    }

    /// Returns an iterator over the rows.
    pub fn iter(&self) -> impl Iterator<Item = &Vec<grafeo_common::types::Value>> {
        self.rows.iter()
    }

    /// Converts this query result to an Arrow [`RecordBatch`](arrow_array::RecordBatch).
    ///
    /// Each column in the result becomes an Arrow array. Type mapping:
    /// - `Int64` / `Float64` / `Bool` / `String` / `Bytes`: direct Arrow equivalents
    /// - `Timestamp` / `ZonedDatetime`: `Timestamp(Microsecond, UTC)`
    /// - `Date`: `Date32`, `Time`: `Time64(Nanosecond)`
    /// - `Vector`: `FixedSizeList(Float32, dim)`; beside a list, or a vector of
    ///   another length, `List(Float64)`
    /// - `List`: `List` of its elements' type; `Map` and `Duration`: `Struct`
    /// - `Path`: serialized as `Utf8`
    ///
    /// Heterogeneous columns (mixed types) fall back to `Utf8`.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowExportError`](arrow::ArrowExportError) if Arrow array construction fails.
    #[cfg(feature = "arrow-export")]
    pub fn to_record_batch(
        &self,
    ) -> std::result::Result<arrow_array::RecordBatch, arrow::ArrowExportError> {
        arrow::query_result_to_record_batch(&self.columns, &self.column_types, &self.rows)
    }

    /// Serializes this query result as Arrow IPC stream bytes.
    ///
    /// The returned bytes can be read by any Arrow implementation:
    /// - Python: `pyarrow.ipc.open_stream(buf).read_all()`
    /// - Polars: `pl.read_ipc(buf)`
    /// - Node.js: `apache-arrow` `RecordBatchStreamReader`
    ///
    /// # Errors
    ///
    /// Returns [`ArrowExportError`](arrow::ArrowExportError) on conversion or serialization failure.
    #[cfg(feature = "arrow-export")]
    pub fn to_arrow_ipc(&self) -> std::result::Result<Vec<u8>, arrow::ArrowExportError> {
        let batch = self.to_record_batch()?;
        arrow::record_batch_to_ipc_stream(&batch)
    }
}

impl std::fmt::Display for QueryResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let table = grafeo_common::fmt::format_result_table(
            &self.columns,
            &self.rows,
            self.execution_time_ms,
            self.status_message.as_deref(),
        );
        f.write_str(&table)
    }
}

/// Converts a [`grafeo_common::types::Value`] to a concrete Rust type.
///
/// Implemented for common types like `i64`, `f64`, `String`, and `bool`.
/// Used by [`QueryResult::scalar()`] to extract typed values.
pub trait FromValue: Sized {
    /// Attempts the conversion, returning an error on type mismatch.
    ///
    /// # Errors
    ///
    /// Returns `Error::TypeMismatch` if the value is not the expected type.
    fn from_value(value: &grafeo_common::types::Value) -> Result<Self>;
}

impl FromValue for i64 {
    fn from_value(value: &grafeo_common::types::Value) -> Result<Self> {
        value.as_int64().ok_or_else(|| {
            grafeo_common::utils::error::Error::type_mismatch(
                "INT64".to_string(),
                value.type_name().to_string(),
            )
        })
    }
}

impl FromValue for f64 {
    fn from_value(value: &grafeo_common::types::Value) -> Result<Self> {
        value.as_float64().ok_or_else(|| {
            grafeo_common::utils::error::Error::type_mismatch(
                "FLOAT64".to_string(),
                value.type_name().to_string(),
            )
        })
    }
}

impl FromValue for String {
    fn from_value(value: &grafeo_common::types::Value) -> Result<Self> {
        value.as_str().map(String::from).ok_or_else(|| {
            grafeo_common::utils::error::Error::type_mismatch(
                "STRING".to_string(),
                value.type_name().to_string(),
            )
        })
    }
}

impl FromValue for bool {
    fn from_value(value: &grafeo_common::types::Value) -> Result<Self> {
        value.as_bool().ok_or_else(|| {
            grafeo_common::utils::error::Error::type_mismatch(
                "BOOL".to_string(),
                value.type_name().to_string(),
            )
        })
    }
}

// The database's public methods: each reaches the open state for its call (#712).
impl GrafeoDB {
    /// Creates an in-memory database, fast to create, gone when dropped.
    ///
    /// Use this for tests, experiments, or when you don't need persistence.
    /// For data that survives restarts, use [`open()`](Self::open) instead.
    ///
    /// # Panics
    ///
    /// Panics if the internal arena allocator cannot be initialized (out of memory).
    /// Use [`with_config()`](Self::with_config) for a fallible alternative.
    ///
    /// # Examples
    ///
    /// ```
    /// use grafeo_engine::GrafeoDB;
    ///
    /// let db = GrafeoDB::new_in_memory();
    /// let session = db.session();
    /// session.execute("INSERT (:Person {name: 'Alix'})")?;
    /// # Ok::<(), grafeo_common::utils::error::Error>(())
    /// ```
    #[must_use]
    pub fn new_in_memory() -> Self {
        Self::from_open(Open::new_in_memory())
    }

    /// What the open found that the caller should know, without failing:
    /// a graph type's rules that no longer reach elements, a memory limit
    /// taken of a fallback figure, a database over its memory limit. Each
    /// was logged at the open too.
    #[must_use]
    pub fn open_warnings(&self) -> &[crate::admin::OpenWarning] {
        &self.open_warnings
    }

    /// Opens a database at the given path, creating it if it doesn't exist.
    ///
    /// If you've used this path before, Grafeo recovers your data from the
    /// write-ahead log automatically. First open on a new path creates an
    /// empty database: a single file, whatever the path's extension, with its
    /// write-ahead log in the sidecar directory `<path>.wal/` while it is open.
    ///
    /// A build without the `wal` feature (the `grafeo` crate's default
    /// features include it since 0.6.4, as do its `storage` group and `lpg`
    /// profile) keeps no write-ahead log: commits stay in memory until a checkpoint
    /// writes them to the file (`close()`, dropping the database, or
    /// [`wal_checkpoint`](Self::wal_checkpoint)), and a process that exits
    /// without one loses the commits since the last.
    ///
    /// A database written by 0.5.x is migrated to the 0.6 file format first:
    /// a `.grafeo` file, or a WAL directory (a directory holding `wal/`),
    /// which becomes a single file at the same path. The old files are kept,
    /// byte for byte: the file (or the whole directory) as `<path>.pre-0.6`,
    /// a file's sidecar WAL as `<path>.pre-0.6.wal`, a checkpoint image
    /// 0.5.44 left pending as `<path>.pre-0.6.checkpoint` and the spill
    /// directory as `<path>.pre-0.6.spill` (embeddings spilled before the
    /// database was closed are read into the 0.6 file). The migration
    /// refuses to start while one of these names is taken (it never replaces
    /// a kept copy), and an open waits up to five seconds for a migration
    /// another process is running before it fails. A kept copy itself (a
    /// 0.5.x database whose name ends in `.pre-0.6`) is never migrated: its
    /// read-write open fails, and a read-only open reads it.
    ///
    /// # Errors
    ///
    /// Returns an error if the path isn't writable or recovery fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use grafeo_engine::GrafeoDB;
    ///
    /// let db = GrafeoDB::open("./my_social_network")?;
    /// # Ok::<(), grafeo_common::utils::error::Error>(())
    /// ```
    #[cfg(feature = "grafeo-file")]
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        Open::open_at(path).map(Self::from_open)
    }

    /// Opens an existing database in read-only mode: it does not allow
    /// mutations, and writes nothing to the file.
    ///
    /// A file written by 0.6 or later is held under a shared file lock until
    /// the database is closed, so multiple processes can read the same
    /// `.grafeo` file concurrently. The database loads the last checkpoint
    /// and replays the sidecar WAL `<path>.wal/` into memory, where a writer
    /// that exited without `close()` left its last commits. Nothing is
    /// written: the WAL stays for the next read-write open. A build without
    /// the `wal` feature cannot replay it, and refuses a file whose sidecar
    /// WAL holds files.
    ///
    /// A database written by 0.5.x is different: it is read once into
    /// memory, a file with its sidecar WAL replayed, a WAL directory by
    /// replaying its WAL, and no lock is held once it is loaded. It is not
    /// migrated, and nothing in it changes.
    ///
    /// # Errors
    ///
    /// Returns an error if the database doesn't exist or can't be read, and,
    /// in a build without the `wal` feature, if its sidecar WAL holds commits
    /// to replay (a non-empty log file; for a 0.5.x file, any file); also
    /// if the database holds data this build cannot read (by 0.5.x too): RDF
    /// triples without `triple-store`, vector or text indexes without
    /// `vector-index` or `text-index`.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use grafeo_engine::GrafeoDB;
    ///
    /// let db = GrafeoDB::open_read_only("./my_graph.grafeo")?;
    /// let session = db.session();
    /// let result = session.execute("MATCH (n) RETURN n LIMIT 10")?;
    /// // Mutations will return an error:
    /// // session.execute("INSERT (:Person)") => Err(ReadOnly)
    /// # Ok::<(), grafeo_common::utils::error::Error>(())
    /// ```
    #[cfg(feature = "grafeo-file")]
    pub fn open_read_only(path: impl AsRef<std::path::Path>) -> Result<Self> {
        Open::open_read_only(path).map(Self::from_open)
    }

    /// Creates a database with custom configuration.
    ///
    /// Use this when you need fine-grained control over memory limits,
    /// thread counts, or persistence settings. For most cases,
    /// [`new_in_memory()`](Self::new_in_memory) or [`open()`](Self::open)
    /// are simpler.
    ///
    /// With `Config::encryption` (feature `encryption`), a new database is
    /// created encrypted, and an existing one opens only with the key chain
    /// it was created with.
    ///
    /// # Errors
    ///
    /// Returns an error if the database can't be created or recovery fails,
    /// if the deprecated `StorageFormat::WalDirectory` is given for a path
    /// where nothing exists (WAL directories are no longer created), or if
    /// the path holds neither a database file nor a 0.5.x WAL directory; with
    /// encryption, also if an encrypted database is opened without its key or
    /// with another one, or an unencrypted one is opened with a key; in a
    /// build without the `wal` feature, also if the sidecar WAL of the
    /// database file holds commits only a build with `wal` can replay (a
    /// non-empty log file; for a 0.5.x file, any file); and if the database
    /// holds data this build cannot read, which it would open without and
    /// its next checkpoint drop (by 0.5.x too): RDF triples (in the file or
    /// its WAL) without `triple-store`, vector or text indexes without
    /// `vector-index` or `text-index`.
    ///
    /// # Examples
    ///
    /// ```
    /// use grafeo_engine::{GrafeoDB, Config};
    ///
    /// // In-memory with a 512MB limit
    /// let config = Config::in_memory()
    ///     .with_memory_limit(512 * 1024 * 1024);
    ///
    /// let db = GrafeoDB::with_config(config)?;
    /// # Ok::<(), grafeo_common::utils::error::Error>(())
    /// ```
    pub fn with_config(config: Config) -> Result<Self> {
        Open::with_config(config).map(Self::from_open)
    }

    /// Creates a database on a backend of one's own: a [`GraphBackend`],
    /// the store contract's write side over its read side
    /// ([`GraphStore`]).
    ///
    /// Queries in every language, the optimizer and the planner read the
    /// backend, and every write applies in a transaction the backend opens
    /// ([`GraphBackend::begin`]) and the engine commits or rolls back through
    /// it, also a rollback to a savepoint and the rollback of a failed
    /// statement. The engine reserves the ids of what a write creates. The
    /// built-in store's features are not there: named graphs (and schemas,
    /// whose default graph is one), property, vector and text indexes, and the
    /// `.grafeo` file: such a statement or call is an unsupported error. A
    /// schema statement applies its types and constraints.
    ///
    /// With a path (`Config::persistent(path)`) and the WAL on, the database
    /// logs every commit to its own write-ahead log, `<path>.wal`, which this
    /// process holds while it is open, and writes no database file. An open
    /// replays the log: the catalog, and the commits after the backend's
    /// [`durable_epoch`](GraphBackend::durable_epoch). A checkpoint
    /// ([`wal_checkpoint`](Self::wal_checkpoint), and `close()`) asks the
    /// backend to [`flush`](GraphBackend::flush) up to the committed epoch;
    /// once the backend reports it durable, the log starts again with the
    /// catalog and drops the older commits. A backend that keeps nothing
    /// across a restart reports [`EpochId::INITIAL`](grafeo_common::types::EpochId::INITIAL):
    /// its log keeps every commit and replays them all at every open. Change
    /// data capture hears its commits as it hears the built-in store's.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    /// use grafeo_core::graph::GraphBackend;
    /// use grafeo_engine::{Config, GrafeoDB};
    ///
    /// fn example(store: Arc<dyn GraphBackend>) -> grafeo_common::utils::error::Result<()> {
    ///     let db = GrafeoDB::with_store(store, Config::in_memory())?;
    ///     db.execute("INSERT (:Person {name: 'Alix'})")?;
    ///     let result = db.execute("MATCH (n) RETURN count(n)")?;
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if config validation fails.
    ///
    /// # Stability: Experimental
    ///
    /// Implementing [`GraphBackend`] is experimental through 0.6.x.
    pub fn with_store(store: Arc<dyn GraphBackend>, config: Config) -> Result<Self> {
        Open::with_store(store, config).map(Self::from_open)
    }

    /// Creates a database backed by a read-only [`GraphStore`].
    ///
    /// The database is set to read-only mode. Write queries (CREATE, SET,
    /// DELETE) will return `TransactionError::ReadOnly`.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    /// use grafeo_engine::{GrafeoDB, Config};
    /// use grafeo_core::graph::GraphStore;
    ///
    /// fn example(store: Arc<dyn GraphStore>) -> grafeo_common::utils::error::Result<()> {
    ///     let db = GrafeoDB::with_read_store(store, Config::in_memory())?;
    ///     let result = db.execute("MATCH (n) RETURN count(n)")?;
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if config validation fails.
    ///
    /// # Stability: Experimental
    ///
    /// Implementing [`GraphStore`] is experimental through 0.6.x.
    ///
    /// [`GraphStore`]: grafeo_core::graph::GraphStore
    pub fn with_read_store(store: Arc<dyn GraphStore>, config: Config) -> Result<Self> {
        Open::with_read_store(store, config).map(Self::from_open)
    }

    /// Compacts the database: drops the old versions no open transaction can
    /// see any more, in every graph (as [`gc()`](Self::gc) does), writes a
    /// checkpoint of a persistent database (as
    /// [`wal_checkpoint()`](Self::wal_checkpoint) does), whose saved vector
    /// indexes then hold no node the collect took out, then compresses the property values every
    /// graph holds decoded in memory, in a persistent database and in memory
    /// alike, and reports what it did. An in-memory or read-only database
    /// writes no checkpoint.
    ///
    /// The checkpoint removes the WAL it covers, except the segments a
    /// backup cursor still needs (until the next backup or
    /// `release_backup_cursor()`) or the change feed does (until it is
    /// acknowledged or turned off), up to
    /// [`Config::with_wal_retention_limit`](crate::Config::with_wal_retention_limit):
    /// a deleted value in those segments stays on disk until then.
    ///
    /// While more than about a tenth of the file is free space (and more than
    /// 256 KiB), up to three more checkpoints cut the file: one moves the end
    /// of it into the free space, and if that is not enough, two move the data
    /// together. Those two need free disk space for two more copies of the
    /// data; with less, they give back what they can without making the file
    /// longer, and the room they need is logged. One that cannot be written is
    /// only logged: the checkpoint before it holds everything.
    ///
    /// Compression encodes each row group's property columns the way a
    /// database file holds them, kept in memory and read without decoding;
    /// a column goes back to its decoded form when it is written, until the
    /// next `compact()`. A column whose old values an open transaction may
    /// still read stays decoded, as does one its encoded form would not make
    /// smaller. Every read returns what it returned before, at every view.
    ///
    /// The database keeps its one store throughout: writes after `compact()`
    /// go through the same path, and to the WAL, as before it, and open
    /// transactions keep their snapshots and their changes.
    ///
    /// It also empties the shared plan cache, whose plans keep the literals
    /// of their statements' text, so a value written or matched by a literal
    /// and deleted since leaves memory with it (#712); a session's own
    /// prepared plans go when the session does.
    ///
    /// # Errors
    ///
    /// The errors of [`wal_checkpoint()`](Self::wal_checkpoint): a failed
    /// checkpoint, a commit that did not complete, and the database-closed
    /// error after `close()`; and a failed read of what the collect takes
    /// out, which leaves the database as it was. When the checkpoint fails, the versions the
    /// collect dropped stay dropped and nothing is compressed. A value the
    /// encoder cannot hold fails the compression; the row groups compressed
    /// before it stay so.
    pub fn compact(&mut self) -> Result<crate::admin::CompactReport> {
        self.live()?.compact()
    }

    /// Compacts the database: the same as [`compact()`](Self::compact).
    ///
    /// # Errors
    ///
    /// The errors of [`compact()`](Self::compact).
    #[deprecated(since = "0.6.0", note = "use `compact()`, which this calls")]
    pub fn recompact(&mut self) -> Result<crate::admin::CompactReport> {
        self.live()?.compact()
    }

    /// Opens a new session for running queries. After `close()` it returns a session whose every
    /// call fails with `GRAFEO-T007`.
    ///
    /// Sessions are cheap to create: spin up as many as you need. Each
    /// gets its own transaction context, so concurrent sessions won't
    /// block each other on reads.
    ///
    /// # Panics
    ///
    /// Panics if the database was configured with an external graph store and
    /// the internal arena allocator cannot be initialized (out of memory).
    ///
    /// # Examples
    ///
    /// ```
    /// use grafeo_engine::GrafeoDB;
    ///
    /// let db = GrafeoDB::new_in_memory();
    /// let session = db.session();
    ///
    /// // Run queries through the session
    /// let result = session.execute("MATCH (n) RETURN count(n)")?;
    /// # Ok::<(), grafeo_common::utils::error::Error>(())
    /// ```
    #[must_use]
    pub fn session(&self) -> Session {
        self.live_if()
            .map_or_else(Session::closed, |open| open.session())
    }

    /// Creates a session scoped to the given identity. After `close()` it returns a session whose
    /// every call fails with `GRAFEO-T007`.
    ///
    /// The identity determines what operations the session is allowed to
    /// perform. A [`Role::ReadOnly`](crate::auth::Role::ReadOnly) identity
    /// creates a read-only session; a [`Role::ReadWrite`](crate::auth::Role::ReadWrite)
    /// identity allows data mutations but not schema DDL; a
    /// [`Role::Admin`](crate::auth::Role::Admin) identity has full access.
    ///
    /// # Examples
    ///
    /// ```
    /// use grafeo_engine::{GrafeoDB, auth::{Identity, Role}};
    ///
    /// let db = GrafeoDB::new_in_memory();
    /// let identity = Identity::new("app-service", [Role::ReadWrite]);
    /// let session = db.session_with_identity(identity);
    /// ```
    #[must_use]
    pub fn session_with_identity(&self, identity: crate::auth::Identity) -> Session {
        self.live_if()
            .map_or_else(Session::closed, |open| open.session_with_identity(identity))
    }

    /// Creates a session scoped to a single role. After `close()` it returns a session whose every
    /// call fails with `GRAFEO-T007`.
    ///
    /// Convenience shorthand for
    /// `session_with_identity(Identity::new("anonymous", [role]))`.
    ///
    /// # Examples
    ///
    /// ```
    /// use grafeo_engine::{GrafeoDB, auth::Role};
    ///
    /// let db = GrafeoDB::new_in_memory();
    /// let reader = db.session_with_role(Role::ReadOnly);
    /// ```
    #[must_use]
    pub fn session_with_role(&self, role: crate::auth::Role) -> Session {
        self.live_if()
            .map_or_else(Session::closed, |open| open.session_with_role(role))
    }

    /// Creates a session with an explicit CDC override. After `close()` it returns a session whose
    /// every call fails with `GRAFEO-T007`.
    ///
    /// When `cdc_enabled` is `true`, mutations in this session are tracked
    /// regardless of the database default. When `false`, mutations are not
    /// tracked regardless of the database default.
    ///
    /// # Examples
    ///
    /// ```
    /// use grafeo_engine::GrafeoDB;
    ///
    /// let db = GrafeoDB::new_in_memory();
    ///
    /// // Opt in to CDC for just this session
    /// let tracked = db.session_with_cdc(true);
    /// tracked.execute("INSERT (:Person {name: 'Alix'})")?;
    /// # Ok::<(), grafeo_common::utils::error::Error>(())
    /// ```
    #[cfg(feature = "cdc")]
    #[must_use]
    pub fn session_with_cdc(&self, cdc_enabled: bool) -> Session {
        self.live_if()
            .map_or_else(Session::closed, |open| open.session_with_cdc(cdc_enabled))
    }

    /// Creates a read-only session regardless of the database's access mode. After `close()` it
    /// returns a session whose every call fails with `GRAFEO-T007`.
    ///
    /// Mutations executed through this session will fail with
    /// `TransactionError::ReadOnly`. Useful for replication replicas where
    /// the database itself must remain writable (for applying CDC changes)
    /// but client-facing queries must be read-only.
    ///
    /// **Deprecated**: Use `session_with_role(Role::ReadOnly)` instead.
    #[deprecated(
        since = "0.5.36",
        note = "use session_with_role(Role::ReadOnly) instead"
    )]
    #[must_use]
    pub fn session_read_only(&self) -> Session {
        self.live_if()
            .map_or_else(Session::closed, |open| open.session_read_only())
    }

    /// Returns the current graph name, if any. After `close()` it returns `None`; it returns a
    /// `Result` from 0.7.0.
    ///
    /// This is the persistent graph context used by one-shot `execute()` calls.
    /// It is updated whenever `execute()` encounters `USE GRAPH`, `SESSION SET GRAPH`,
    /// or `SESSION RESET`.
    #[must_use]
    pub fn current_graph(&self) -> Option<String> {
        self.live_if()
            .map_or_else(Default::default, |open| open.current_graph())
    }

    /// Sets the current graph context for subsequent one-shot `execute()` calls.
    ///
    /// This is equivalent to running `USE GRAPH <name>` but without creating a session.
    /// Pass `None` to reset to the default graph.
    ///
    /// # Errors
    ///
    /// Returns an error if the named graph does not exist.
    pub fn set_current_graph(&self, name: Option<&str>) -> Result<()> {
        self.live()?.set_current_graph(name)
    }

    /// Returns the current schema name, if any. After `close()` it returns `None`; it returns a
    /// `Result` from 0.7.0.
    ///
    /// This is the persistent schema context used by one-shot `execute()` calls.
    /// It is updated whenever `execute()` encounters `SESSION SET SCHEMA` or `SESSION RESET`.
    #[must_use]
    pub fn current_schema(&self) -> Option<String> {
        self.live_if()
            .map_or_else(Default::default, |open| open.current_schema())
    }

    /// Sets the current schema context for subsequent one-shot `execute()` calls.
    ///
    /// This is equivalent to running `SESSION SET SCHEMA <name>` but without creating
    /// a session. Pass `None` to clear the schema context.
    ///
    /// # Errors
    ///
    /// Returns an error if the named schema does not exist.
    pub fn set_current_schema(&self, name: Option<&str>) -> Result<()> {
        self.live()?.set_current_schema(name)
    }

    /// Returns `true` if this database was opened in read-only mode.
    #[must_use]
    pub fn is_read_only(&self) -> bool {
        // How it was opened: it answers after `close()` too.
        self.read_only
    }

    /// Returns the configuration.
    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The deadline of a statement that starts now under the database's query timeout
    /// ([`Config::query_timeout`]), as a query reckons it; `None` without a timeout. A binding's
    /// algorithm call runs under it, so it stops as `execute` past its timeout does. After
    /// `close()` it returns `None`; it returns a `Result` from 0.7.0.
    #[must_use]
    pub fn query_deadline(&self) -> Option<grafeo_common::clock::Instant> {
        self.live_if()
            .map_or_else(Default::default, |open| open.query_deadline())
    }

    /// Returns the graph data model of this database.
    #[must_use]
    pub fn graph_model(&self) -> crate::config::GraphModel {
        // From the configuration it was opened with: it answers after `close()` too.
        self.config.graph_model()
    }

    /// Returns the configured memory limit in bytes, if any.
    #[must_use]
    pub fn memory_limit(&self) -> Option<usize> {
        // From the configuration it was opened with: it answers after `close()` too.
        self.config.memory_limit()
    }

    /// Returns a point-in-time snapshot of all metrics. After `close()` it returns a snapshot of
    /// zero counts; it returns a `Result` from 0.7.0.
    ///
    /// If the `metrics` feature is disabled or the registry is not
    /// initialized, returns a default (all-zero) snapshot.
    #[cfg(feature = "metrics")]
    #[must_use]
    pub fn metrics(&self) -> crate::metrics::MetricsSnapshot {
        self.live_if()
            .map_or_else(Default::default, |open| open.metrics())
    }

    /// Returns all metrics in Prometheus text exposition format. After `close()` it returns an
    /// empty string; it returns a `Result` from 0.7.0.
    ///
    /// The output is ready to serve from an HTTP `/metrics` endpoint.
    #[cfg(feature = "metrics")]
    #[must_use]
    pub fn metrics_prometheus(&self) -> String {
        self.live_if()
            .map_or_else(Default::default, |open| open.metrics_prometheus())
    }

    /// Resets all metrics counters and histograms to zero. After `close()` it does nothing; it
    /// returns a `Result` from 0.7.0.
    #[cfg(feature = "metrics")]
    pub fn reset_metrics(&self) {
        if let Some(open) = self.live_if() {
            open.reset_metrics();
        }
    }

    /// The reclamations of deleted rows that ran on the default graph's store and its named
    /// graphs, by cause (#660, for tests); all zero after `close()`.
    #[cfg(feature = "testing-reclaim")]
    #[doc(hidden)]
    #[must_use]
    pub fn reclaim_counts(&self) -> grafeo_core::graph::rowgroup::ReclaimCounts {
        self.live_if()
            .and_then(|open| open.root_store())
            .map_or_else(Default::default, |store| store.reclaim_counts())
    }

    /// Sets the test hook run when the default graph's store wakes its background
    /// reclamation, between the clone of the waker and its call (#660, for tests).
    #[cfg(feature = "testing-reclaim")]
    #[doc(hidden)]
    pub fn set_reclaim_wake_hook(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        if let Some(store) = self.live_if().and_then(|open| open.root_store()) {
            store.set_reclaim_wake_hook(hook);
        }
    }

    /// Sets the test hook run in a reclamation of every waiting row after its last slice,
    /// before it opens the gate of the wake (#660, for tests).
    #[cfg(feature = "testing-reclaim")]
    #[doc(hidden)]
    pub fn set_reclaiming_hook(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        if let Some(store) = self.live_if().and_then(|open| open.root_store()) {
            store.set_reclaiming_hook(hook);
        }
    }

    /// The rows of the default graph's store that were reclaimed while a compressed column
    /// still holds a value of theirs (parked), by a walk (#660, for tests); 0 after `close()`.
    #[cfg(feature = "testing-reclaim")]
    #[doc(hidden)]
    #[must_use]
    pub fn parked_rows(&self) -> usize {
        self.live_if()
            .and_then(|open| open.root_store())
            .map_or(0, |store| store.parked_rows())
    }

    /// The node and edge rows the default graph's store holds, by a walk: the rows that exist
    /// and the deleted rows whose data waits, dead or parked (#660, for tests); `(0, 0)` after
    /// `close()`.
    #[cfg(feature = "testing-reclaim")]
    #[doc(hidden)]
    #[must_use]
    pub fn rows_held(&self) -> (usize, usize) {
        self.live_if()
            .and_then(|open| open.root_store())
            .map_or((0, 0), |store| store.rows_held())
    }

    /// The chunks of `section` in the active image of its database file,
    /// with their places, in directory order; empty without a file (#713,
    /// for tests).
    #[cfg(all(feature = "testing-residency", feature = "grafeo-file"))]
    #[must_use]
    pub fn active_section_chunks(
        &self,
        section: grafeo_common::storage::SectionType,
    ) -> Vec<(
        grafeo_common::storage::ChunkMeta,
        grafeo_common::storage::ChunkPlace,
    )> {
        let Some(fm) = self.live_if().and_then(|open| open.file_manager().cloned()) else {
            return Vec::new();
        };
        fm.read_image(|image| {
            Ok(image
                .section_source(section)
                .map_or_else(Vec::new, |source| {
                    source
                        .chunks()
                        .iter()
                        .enumerate()
                        .filter_map(|(index, meta)| source.place(index).map(|place| (*meta, place)))
                        .collect()
                }))
        })
        .unwrap_or_default()
    }

    /// Returns the underlying (default) row-group store, for admin work
    /// (index management, schema introspection, MVCC internals) and its own
    /// writes, which bypass the WAL, transactions and change capture.
    ///
    /// To read the graph, take a [`snapshot`](Self::snapshot): it reads one
    /// pinned state of the selected graph through [`GraphStore`].
    ///
    /// # Stability: Experimental
    ///
    /// The row-group store's own methods may change in any release.
    ///
    /// # Errors
    ///
    /// The unsupported error on a database on a store of its own
    /// ([`with_store`](Self::with_store), [`with_read_store`](Self::with_read_store)).
    ///
    /// # Deprecated
    ///
    /// Its writes skip the WAL, transactions and change capture, so a crash
    /// or a rollback loses them unnoticed, and reads through the database see
    /// such a write only after the database's next commit. Write through a session or the
    /// direct API and read through [`snapshot`](Self::snapshot). Code that
    /// denies deprecated items no longer builds with it:
    ///
    /// ```compile_fail
    /// #![deny(deprecated)]
    /// let _store = grafeo_engine::GrafeoDB::new_in_memory().store();
    /// ```
    #[deprecated(
        since = "0.6.1",
        note = "its writes skip the WAL and transactions: write through a session or the direct API (`batch_create_nodes`, `batch_create_edges`, the `import_*` calls for bulk loads) and read through `snapshot()` instead; removed in 0.7.0"
    )]
    pub fn store(&self) -> Result<Arc<RowGroupStore>> {
        self.live()?.store()
    }

    /// Creates a named graph. Returns `true` if created, `false` if it already exists.
    ///
    /// The graph exists at once, outside any transaction (also while one is
    /// open, whose rollback keeps it), and is logged as a change of its own:
    /// commits are held off meanwhile, so a checkpoint or `close()` sees all
    /// of it or none of it.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty name (as GQL's `CREATE GRAPH` refuses
    /// it), if arena allocation fails, or if the database uses an
    /// external store ([`with_store`](Self::with_store),
    /// [`with_read_store`](Self::with_read_store)), which has no named graphs;
    /// the database-closed error after `close()`,
    /// and the incomplete-commit error after a commit that did not complete.
    pub fn create_graph(&self, name: &str) -> Result<bool> {
        self.live()?.create_graph(name)
    }

    /// Drops a named graph. Returns `true` if dropped, `false` if it did not
    /// exist (also on an external store, which has no named graphs).
    ///
    /// If the dropped graph was the active graph context, the context is reset
    /// to the default graph. As [`create_graph`](Self::create_graph), it holds
    /// commits off while it runs, and it also waits for the writes of open
    /// transactions in progress: a graph an open transaction has changes in
    /// is not dropped (the transaction would commit into a graph that no
    /// longer exists), and a write that resolved the graph before the drop
    /// fails after it.
    ///
    /// # Errors
    ///
    /// Returns a write conflict while an open transaction has changes in the
    /// graph (drop it once that transaction commits or rolls back); the
    /// database-closed error after `close()`, and
    /// the incomplete-commit error after a commit that did not complete.
    pub fn drop_graph(&self, name: &str) -> Result<bool> {
        self.live()?.drop_graph(name)
    }

    /// Returns all named graph names, sorted, so every run gives the same
    /// order (none on an external store). After `close()` it returns an empty list; it returns a
    /// `Result` from 0.7.0.
    #[must_use]
    pub fn list_graphs(&self) -> Vec<String> {
        self.live_if()
            .map_or_else(Default::default, |open| open.list_graphs())
    }

    /// Creates a named graph projection (virtual subgraph).
    ///
    /// The projection filters the graph selected now (see
    /// [`set_current_graph`](Self::set_current_graph); the default graph when
    /// none is selected) to the nodes with the specified labels and the edges
    /// with the specified types, and keeps reading that graph whatever is
    /// selected later. Returns `true` if created, `false` if a projection with
    /// that name already exists.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected graph no longer exists.
    ///
    /// # Examples
    ///
    /// ```
    /// use grafeo_engine::GrafeoDB;
    /// use grafeo_core::graph::ProjectionSpec;
    ///
    /// let db = GrafeoDB::new_in_memory();
    /// let spec = ProjectionSpec::new()
    ///     .with_node_labels(["Person", "City"])
    ///     .with_edge_types(["LIVES_IN"]);
    /// assert!(db.create_projection("social", spec)?);
    /// # Ok::<(), grafeo_common::utils::error::Error>(())
    /// ```
    pub fn create_projection(
        &self,
        name: impl Into<String>,
        spec: grafeo_core::graph::ProjectionSpec,
    ) -> Result<bool> {
        self.live()?.create_projection(name, spec)
    }

    /// Drops a named graph projection. Returns `true` if it existed. After `close()` it returns
    /// `false`; it returns a `Result` from 0.7.0.
    pub fn drop_projection(&self, name: &str) -> bool {
        self.live_if()
            .map_or_else(Default::default, |open| open.drop_projection(name))
    }

    /// Returns the names of all graph projections. After `close()` it returns an empty list; it
    /// returns a `Result` from 0.7.0.
    #[must_use]
    pub fn list_projections(&self) -> Vec<String> {
        self.live_if()
            .map_or_else(Default::default, |open| open.list_projections())
    }

    /// A [`Snapshot`](crate::Snapshot) of the named projection, as a committed reader at the
    /// current epoch sees it, pinned while it lives; `None` when there is no
    /// projection of that name. Holding it keeps the graph alive past `close()`, and the spill
    /// files it reads stay until it drops. After `close()` it returns `None`; it returns a `Result`
    /// from 0.7.0.
    #[must_use]
    pub fn projection(&self, name: &str) -> Option<crate::Snapshot> {
        self.live_if()
            .map_or_else(Default::default, |open| open.projection(name))
    }

    /// A [`Snapshot`](crate::Snapshot) of the graph
    /// [`set_current_graph`](Self::set_current_graph) and
    /// [`set_current_schema`](Self::set_current_schema) select (the default
    /// graph when they select none), as a committed reader at the current
    /// epoch sees it: the graph the direct API and graph algorithms read.
    /// Every read through it sees that one state while it lives. Holding it keeps the graph alive
    /// past `close()`, and the database file (locked) and the spill files it reads stay until
    /// it drops.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected graph no longer exists.
    pub fn snapshot(&self) -> Result<crate::Snapshot> {
        self.live()?.snapshot()
    }

    /// Garbage collects old MVCC versions that are no longer visible. After `close()` it does
    /// nothing; it returns a `Result` from 0.7.0.
    ///
    /// Determines the minimum epoch required by active transactions and prunes
    /// the versions older than that threshold, in the default graph and every
    /// named graph. Also cleans up completed transaction metadata in the
    /// transaction manager, and prunes the CDC event log according to its
    /// retention policy.
    pub fn gc(&self) {
        if let Some(open) = self.live_if() {
            open.gc();
        }
    }

    /// Returns the buffer manager for memory-aware operations.
    ///
    /// Since 0.6.4 it returns an owned handle, and after `close()` an empty one: holding it keeps
    /// that part of the database alive past `close()`.
    #[must_use]
    #[deprecated(
        since = "0.6.4",
        note = "hold the database, not its buffer manager: `memory_usage()` reports what it holds; removed in 0.7.0"
    )]
    pub fn buffer_manager(&self) -> Arc<BufferManager> {
        self.live_if()
            .map_or_else(BufferManager::with_defaults, |open| {
                Arc::clone(open.buffer_manager())
            })
    }

    /// Returns the query cache.
    ///
    /// Since 0.6.4 it returns an owned handle, and after `close()` an empty one: holding it keeps
    /// that part of the database alive past `close()`.
    #[must_use]
    #[deprecated(
        since = "0.6.4",
        note = "hold the database, not its plan cache: `plan_cache_stats()` reports its counts and `clear_plan_cache()` clears it; removed in 0.7.0"
    )]
    pub fn query_cache(&self) -> Arc<QueryCache> {
        self.live_if().map_or_else(
            || Arc::new(QueryCache::default()),
            |open| Arc::clone(open.query_cache()),
        )
    }

    /// Holds the plan cache's puts until the returned guard drops: a
    /// statement that planned waits before it stores its plan (feature
    /// `testing-plan-cache`, for tests of a change racing a statement's plan). After `close()` it
    /// returns a hold that holds nothing; it returns a `Result` from 0.7.0.
    #[cfg(feature = "testing-plan-cache")]
    #[must_use]
    pub fn hold_plan_puts(&self) -> crate::query::cache::PlanPutHold {
        self.live_if().map_or_else(
            || crate::query::cache::QueryCache::default().hold_puts(),
            |open| open.hold_plan_puts(),
        )
    }

    /// The plan cache's counts, read at the call: the plans each stage (parsed and optimized)
    /// holds, its hits and misses, and how many times its plans were dropped as stale (for
    /// example after a schema change, a restore, `compact()`, a large change in the data or
    /// `clear_plan_cache()`). A value: it holds nothing of the database.
    ///
    /// # Errors
    ///
    /// The database-closed error after `close()`.
    pub fn plan_cache_stats(&self) -> Result<CacheStats> {
        Ok(self.live()?.query_cache().stats())
    }

    /// Clears all cached query plans. After `close()` it does nothing; it returns a `Result` from
    /// 0.7.0.
    ///
    /// This is called automatically after DDL operations, but can also be
    /// invoked manually after external schema changes (e.g., WAL replay,
    /// import) or when you want to force re-optimization of all queries.
    pub fn clear_plan_cache(&self) {
        if let Some(open) = self.live_if() {
            open.clear_plan_cache();
        }
    }

    /// Closes the database: persists it and releases everything it holds (#712).
    ///
    /// From the moment `close()` starts, every call on the database, and on the sessions,
    /// transactions, streams, graph handles and views it handed out, fails with
    /// [`TransactionError::DatabaseClosed`](grafeo_common::utils::error::TransactionError::DatabaseClosed)
    /// (`GRAFEO-T007`), reads included and on an in-memory database too. The methods that
    /// return no `Result` answer an empty value instead (`0`, an empty list, `None`); they
    /// return a `Result` from 0.7.0. Calling `close()` again does nothing.
    ///
    /// The exception: a [`Snapshot`](crate::Snapshot) taken before (from
    /// [`snapshot`](Self::snapshot), [`projection`](Self::projection),
    /// [`GraphHandle::snapshot`](crate::GraphHandle::snapshot) or
    /// [`AsOfView::snapshot`](crate::AsOfView::snapshot), and the store
    /// [`Snapshot::shared`](crate::Snapshot::shared) hands out) and the iterators of
    /// [`iter_nodes`](Self::iter_nodes) and [`iter_edges`](Self::iter_edges) read on: holding one
    /// keeps the graph alive past `close()`, and the database file (locked) and the spill files
    /// it reads stay until it drops. They fail with `GRAFEO-T007` from 0.7.0. What `close()`
    /// revokes (sessions, transactions, streams, views) holds nothing past it.
    ///
    /// `close()` waits for the statements and calls already in flight, which complete and are
    /// in the final checkpoint. A transaction still open is rolled back and left out of the
    /// file (the checkpoint writes the committed state), and its commit then fails.
    ///
    /// Dropping the database without `close()` persists it the same way and, on a persistent
    /// database, refuses writes; a session, stream or view still held reads on until it is
    /// dropped, and keeps the database file locked until then (a second open fails as
    /// locked).
    ///
    /// # Errors
    ///
    /// Returns an error if the WAL can't be flushed (check disk space/permissions).
    /// After a commit that did not complete (see
    /// [`TransactionManager`]), it
    /// writes no checkpoint, keeps the WAL, releases the database, and
    /// returns that commit's error. The next open shows the database without
    /// the failed commit when it failed before its WAL records were written;
    /// after them, the WAL holds the whole commit, and the next open replays
    /// it whole. That close, and one through a backend of the database's own
    /// whose checkpoint fails, is complete: every later call fails with
    /// `GRAFEO-T007`.
    ///
    /// A close that fails before it released the database (the WAL sync or
    /// the final checkpoint) leaves the data as it was: reads answer, while
    /// commits, writes and schema changes of a persistent database fail with
    /// `GRAFEO-T007`, and a later `close()` or the drop persists. The
    /// sessions, streams and views it had handed out stay revoked, their open
    /// transactions rolled back, and fail with `GRAFEO-T007`: open new ones.
    ///
    /// After a checkpoint whose outcome is unknown (`GRAFEO-S008`: it failed
    /// between writing its header and syncing it), `close()` writes no
    /// checkpoint and keeps the WAL: it releases the database and returns that
    /// error, and the next open finds one of the two images and replays the
    /// WAL on top. A database without a WAL takes no commits from that
    /// failure on, as none could be stored.
    pub fn close(&self) -> Result<()> {
        // Taken first: a statement or session that starts from here on fails with `T007`, and a
        // second `close()` finds nothing to do. The open state then waits for the statements in
        // flight, persists, and goes when the last of them lets go of it (#712).
        let Some(open) = self.state.write().take() else {
            return Ok(());
        };
        // A close that fails before it released the database, or unwinds from a panic (in the
        // revoke too), puts the open state back: reads answer, writes stay refused, and a later
        // `close()` (or the drop) persists. The sessions, streams and views it had handed out
        // stay revoked, their transactions rolled back.
        let mut taken = Taken {
            state: &self.state,
            open: Some(open),
        };
        let closed = taken.open.as_ref().map_or(Ok(()), |open| {
            // Each slot's write lock waits for the statement in flight on it.
            open.slots.revoke();
            open.close()
        });
        // A close that finished on an error path (a commit that did not complete, a backend's
        // checkpoint) released the database: it is complete, and its error is returned.
        if closed.is_ok() || taken.open.as_ref().is_some_and(|open| open.has_closed()) {
            // Goes once the statements still holding it end.
            drop(taken.open.take());
        }
        closed
    }

    /// Returns the typed WAL if available.
    ///
    /// Since 0.6.4 it returns an owned handle, and after `close()` an empty one: holding it keeps
    /// that part of the database alive past `close()`.
    #[cfg(feature = "wal")]
    #[must_use]
    #[deprecated(
        since = "0.6.4",
        note = "hold the database, not its WAL: `wal_status()` and `wal_checkpoint()` reach it; removed in 0.7.0"
    )]
    pub fn wal(&self) -> Option<Arc<grafeo_storage::wal::Wal>> {
        self.live_if().and_then(|open| open.wal().cloned())
    }

    /// Reloads spilled consumers back into RAM up to a target memory fraction. After `close()` it
    /// returns 0; it returns a `Result` from 0.7.0.
    ///
    /// Phase 9a: closes the spill / reload loop. After memory pressure drops
    /// (e.g. a workload finishes, or a checkpoint freed mutation overlay
    /// state), call this to bring spilled section data back into RAM for
    /// faster subsequent reads.
    ///
    /// Walks consumers currently reporting `StorageTier::OnDisk`, in priority
    /// order (highest first), reloading each as long as projected memory
    /// usage stays below `target_fraction * memory_limit`.
    ///
    /// Returns the number of consumers successfully reloaded.
    ///
    /// `target_fraction` is clamped to `[0.0, 1.0]`. A typical value is `0.7`
    /// (matching the default `soft_limit_fraction`).
    pub fn reload_eligible(&self, target_fraction: f64) -> usize {
        self.live_if().map_or_else(Default::default, |open| {
            open.reload_eligible(target_fraction)
        })
    }

    /// Returns the current [`StorageTier`] of every registered section consumer. After `close()` it
    /// returns an empty map; it returns a `Result` from 0.7.0.
    ///
    /// The map keys are the [`SectionType`]s parsed from each consumer's name
    /// (consumers whose names don't follow the `"section:<TypeName>"` convention
    /// are skipped). A consumer with data only a file holds is `OnDisk`, whether
    /// a spill moved it there or the open has not loaded it yet; one with data
    /// only in RAM is `InMemory`, and one with no data anywhere `Uninitialized`.
    ///
    /// Useful for tests, observability, and binding-side introspection.
    ///
    /// [`StorageTier`]: grafeo_common::memory::buffer::StorageTier
    /// [`SectionType`]: grafeo_common::storage::SectionType
    #[must_use]
    pub fn storage_tiers(
        &self,
    ) -> hashbrown::HashMap<
        grafeo_common::storage::SectionType,
        grafeo_common::memory::buffer::StorageTier,
    > {
        self.live_if()
            .map_or_else(Default::default, |open| open.storage_tiers())
    }

    /// What the checkpoint thread did since the database opened: the times
    /// it woke and the checkpoints it ran. For tests only. After `close()` it returns zero counts;
    /// it returns a `Result` from 0.7.0.
    #[cfg(all(feature = "grafeo-file", feature = "testing-crash-injection"))]
    #[must_use]
    pub fn checkpoint_thread_counts(&self) -> crate::admin::CheckpointThreadCounts {
        self.live_if()
            .map_or_else(Default::default, |open| open.checkpoint_thread_counts())
    }

    /// Holds the checkpoint thread after its next checkpoint, before it arms
    /// the WAL mark that wakes it again, until the returned hold is dropped:
    /// no commit wakes it meanwhile. For tests only. After `close()` it returns a hold that holds
    /// nothing; it returns a `Result` from 0.7.0.
    #[cfg(all(feature = "grafeo-file", feature = "testing-crash-injection"))]
    pub fn hold_checkpoint_rearm(&self) -> crate::admin::CheckpointRearmHold {
        self.live_if().map_or_else(
            || crate::admin::CheckpointRearmHold {
                gate: Arc::default(),
            },
            |open| open.hold_checkpoint_rearm(),
        )
    }

    /// Changes the configuration the database file stores (#551): the
    /// settings `changes` sets with its builders replace the stored ones,
    /// and the database checkpoints at once, so the next open applies them
    /// (`GrafeoDB::open` and `Config::read_only` apply what the file stores
    /// to every setting they do not set themselves). This database keeps the
    /// configuration it opened with.
    ///
    /// What a file stores: the graph model and the backward edges (both
    /// fixed at creation), schema constraints, the WAL and its durability
    /// mode, the memory limit, the section tier overrides, and the spill
    /// path when it lies in the database's directory.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # fn main() -> grafeo_common::utils::error::Result<()> {
    /// use grafeo_engine::config::DurabilityMode;
    /// use grafeo_engine::{Config, GrafeoDB};
    ///
    /// let db = GrafeoDB::open("berlin.grafeo")?;
    /// db.set_stored_config(
    ///     &Config::in_memory()
    ///         .with_memory_limit(88 * 1024 * 1024)
    ///         .with_wal_durability(DurabilityMode::Sync),
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// An unsupported-query error for an in-memory or read-only database,
    /// [`Error::InvalidValue`] when `changes` sets the graph model or the
    /// backward edges to another value than the database was created with,
    /// or pins a section that cannot be moved to disk to
    /// [`TierOverride::ForceDisk`](grafeo_common::storage::TierOverride::ForceDisk),
    /// the database-closed error after `close()`, and the errors of the
    /// checkpoint. After a checkpoint whose outcome is unknown
    /// (`GRAFEO-S008`: it failed between writing its header and syncing it),
    /// the new configuration stays, as the next open may find it, and the
    /// call is refused until a reopen.
    #[cfg(feature = "grafeo-file")]
    pub fn set_stored_config(&self, changes: &Config) -> Result<()> {
        self.live()?.set_stored_config(changes)
    }

    /// Creates a full backup of the database in the given directory.
    ///
    /// Writes a `.grafeo` image of the database at the epoch E it starts at,
    /// from the snapshot a checkpoint takes, and adds it to the backup
    /// manifest. Commits wait only while the snapshot is taken and the
    /// catalog and RDF data are copied, and go on while the graphs are
    /// written; the image holds exactly the commits up to E. The database's
    /// own file is not checkpointed. Backups on this database wait for one
    /// another, also across destinations. Another database or process using
    /// the destination makes the call fail with a busy error.
    /// Subsequent incremental backups hold the
    /// commits after E. A read-only database writes what it sees, the
    /// commits it replayed from the WAL included.
    ///
    /// After a checkpoint whose outcome is unknown (`GRAFEO-S008`), a copy
    /// holds the state in memory, including the new value of the call that
    /// failed. With a WAL, reopen first for a copy that matches the source.
    /// Without a WAL, copy first, since a reopen loses the commits made after
    /// the last good checkpoint.
    ///
    /// # Errors
    ///
    /// After a [`restore_snapshot`](Self::restore_snapshot) whose checkpoint
    /// failed, the error a commit gives until the reopen: the next open may
    /// find the state from before the restore, which no backup of the
    /// restored one can go on from.
    ///
    /// Returns an error if the database has no file manager or I/O fails,
    /// and the database-closed error after `close()`; the unsupported error
    /// on a database on a backend of its own
    /// ([`with_store`](Self::with_store)), whose data the backend keeps.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    pub fn backup_full(&self, backup_dir: &std::path::Path) -> Result<backup::BackupSegment> {
        self.live()?.backup_full(backup_dir)
    }

    /// Creates an incremental backup containing WAL records since the last backup.
    ///
    /// Requires a prior full backup in the backup directory. Backups on
    /// this database wait for one another; a destination in use by another
    /// database or process fails with a busy error. With nothing new since
    /// the last backup it writes nothing and returns the chain's newest
    /// segment (0.7.0 returns `None` instead).
    ///
    /// # Errors
    ///
    /// Returns an invalid-input error when the backup directory holds no full
    /// backup yet; `GRAFEO-S005`
    /// ([`ErrorCode::BackupChainBroken`](grafeo_common::utils::error::ErrorCode::BackupChainBroken))
    /// when the chain cannot continue, which a new full backup fixes, its
    /// message naming the cause: the database has no backup cursor (none was
    /// written, [`release_backup_cursor`](Self::release_backup_cursor)
    /// released it, [`restore_snapshot`](Self::restore_snapshot) replaced
    /// the data, or an open salvaged a damaged WAL), the cursor is of the WAL
    /// format before 0.6.0, the chain
    /// ends before the cursor, the WAL from the cursor on passed the
    /// [retention limit](crate::Config::with_wal_retention_limit) and was
    /// removed, the segment where the last backup ended was removed from
    /// outside, or the WAL has a gap; the database-closed error after
    /// `close()`; the
    /// unsupported error on a database on a backend of its own
    /// ([`with_store`](Self::with_store)), which has no full backup to
    /// follow.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    pub fn backup_incremental(
        &self,
        backup_dir: &std::path::Path,
    ) -> Result<backup::BackupSegment> {
        self.live()?.backup_incremental(backup_dir)
    }

    /// Returns the backup manifest for a backup directory, if one exists.
    ///
    /// # Errors
    ///
    /// Returns an error if the manifest file exists but cannot be parsed.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    pub fn read_backup_manifest(
        backup_dir: &std::path::Path,
    ) -> Result<Option<backup::BackupManifest>> {
        Open::read_backup_manifest(backup_dir)
    }

    /// Returns the current backup cursor (last backed-up position), if any. After `close()` it
    /// returns `None`; it returns a `Result` from 0.7.0.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[must_use]
    pub fn backup_cursor(&self) -> Option<backup::BackupCursor> {
        self.live_if()
            .map_or_else(Default::default, |open| open.backup_cursor())
    }

    /// Releases the backup cursor: the next backup must be a full one.
    ///
    /// After a full backup, every checkpoint keeps the WAL from where the
    /// last backup ended, so the next incremental backup can copy it (up to
    /// the [retention limit](crate::Config::with_wal_retention_limit)).
    /// When you stop taking incremental backups, release the cursor, and
    /// checkpoints keep only the WAL a reopen needs. An incremental backup
    /// after the release fails with `GRAFEO-S005`
    /// ([`ErrorCode::BackupChainBroken`](grafeo_common::utils::error::ErrorCode::BackupChainBroken)),
    /// and a full backup starts a new chain. Returns whether there was a
    /// cursor to release.
    ///
    /// # Errors
    ///
    /// Returns an error if the cursor cannot be removed, and the
    /// database-closed error after `close()`.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    pub fn release_backup_cursor(&self) -> Result<bool> {
        self.live()?.release_backup_cursor()
    }

    /// Restores a database from a backup chain to a specific epoch.
    ///
    /// Copies the full backup to `output_path`, then replays incremental
    /// WAL segments up to `target_epoch`. The restored database can be
    /// opened with [`GrafeoDB::open`]. An epoch past the end of the chain
    /// restores the latest state the chain holds.
    ///
    /// The backups of an encrypted database are encrypted: a restore that
    /// needs only the full backup copies its encrypted file (open it with its
    /// key), and one that replays incremental segments needs the key, see
    /// `restore_to_epoch_with` (feature `encryption`).
    ///
    /// # Errors
    ///
    /// Returns an error if `output_path` or its `<output_path>.wal` sidecar
    /// already exists (restores never overwrite a database), if the backup
    /// chain does not cover the target epoch, segment checksums fail, or I/O
    /// fails; also, before anything is written, if the backup is encrypted
    /// and segments are to be replayed.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    pub fn restore_to_epoch(
        backup_dir: &std::path::Path,
        target_epoch: grafeo_common::types::EpochId,
        output_path: &std::path::Path,
    ) -> Result<()> {
        Open::restore_to_epoch(backup_dir, target_epoch, output_path)
    }

    /// Restores an encrypted database from a backup chain to a specific
    /// epoch, as [`restore_to_epoch`](Self::restore_to_epoch) does, with the
    /// key chain the database was encrypted with.
    ///
    /// The key is checked against the full backup before anything is
    /// written. The incremental segments are decrypted with the WAL key of
    /// the backup's database, and the WAL the restore writes next to the
    /// restored file is encrypted with that same key: open the restored
    /// database with the same `encryption`.
    ///
    /// # Errors
    ///
    /// The errors of [`restore_to_epoch`](Self::restore_to_epoch); also, before
    /// anything is written, if the backup was encrypted with another key or is
    /// not encrypted.
    #[cfg(all(feature = "wal", feature = "grafeo-file", feature = "encryption"))]
    pub fn restore_to_epoch_with(
        backup_dir: &std::path::Path,
        target_epoch: grafeo_common::types::EpochId,
        output_path: &std::path::Path,
        encryption: &crate::config::EncryptionConfig,
    ) -> Result<()> {
        Open::restore_to_epoch_with(backup_dir, target_epoch, output_path, encryption)
    }

    /// Returns the file manager if using single-file format.
    ///
    /// Since 0.6.4 it returns an owned handle, and after `close()` an empty one: holding it keeps
    /// that part of the database alive past `close()`.
    #[cfg(feature = "grafeo-file")]
    #[must_use]
    #[deprecated(
        since = "0.6.4",
        note = "hold the database, not its file: `checkpoint_status()` and `wal_checkpoint()` reach it; removed in 0.7.0"
    )]
    pub fn file_manager(&self) -> Option<Arc<GrafeoFileManager>> {
        self.live_if().and_then(|open| open.file_manager().cloned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use grafeo_common::types::{LogicalType, Value};

    /// `note_types` as it was before it compared in place, on a vector of
    /// shaped types: the oracle for the version that does.
    fn noted_before(
        column_types: &mut Vec<LogicalType>,
        type_runs: &mut Vec<(usize, Vec<LogicalType>)>,
        rows: usize,
        types: &[LogicalType],
    ) {
        let types: Vec<_> = types.iter().map(record_shape).collect();
        if rows == 0 && type_runs.is_empty() {
            *column_types = types;
            return;
        }
        if type_runs.last().is_some_and(|(first, _)| *first == rows) {
            type_runs.pop();
        }
        let current = type_runs.last().map_or(&*column_types, |(_, types)| types);
        if *current != types {
            type_runs.push((rows, types));
        }
    }

    /// Every sequence of up to five chunks and row pushes notes the same
    /// types and runs as before: a column that is null in one chunk and an
    /// integer in the next, record columns, a run that gets no rows, and a
    /// chunk of another width.
    #[test]
    fn noted_types_are_the_same_whatever_the_chunks() {
        let records = |shape| LogicalType::Records(Box::new(shape));
        let chunks: Vec<Vec<LogicalType>> = vec![
            vec![LogicalType::Null, LogicalType::String],
            vec![LogicalType::Int64, LogicalType::String],
            vec![records(LogicalType::Node), LogicalType::String],
            vec![LogicalType::Node, LogicalType::String],
            vec![LogicalType::Int64],
        ];
        // 0..chunks.len() notes that chunk's types; chunks.len() pushes a row.
        let steps = chunks.len() + 1;
        let mut sequences = 0;
        for length in 1..=5u32 {
            for code in 0..steps.pow(length) {
                let mut result = QueryResult::empty();
                let (mut column_types, mut type_runs) = (Vec::new(), Vec::new());
                let mut rest = code;
                for _ in 0..length {
                    let step = rest % steps;
                    rest /= steps;
                    if let Some(types) = chunks.get(step) {
                        result.note_types(types.iter());
                        noted_before(&mut column_types, &mut type_runs, result.rows.len(), types);
                    } else {
                        result.push_row(vec![Value::Null]);
                    }
                    assert_eq!(
                        result.column_types, column_types,
                        "sequence {code} of {length}"
                    );
                    assert_eq!(result.type_runs, type_runs, "sequence {code} of {length}");
                }
                sequences += 1;
            }
        }
        assert_eq!(sequences, 6 + 36 + 216 + 1296 + 7776);
    }

    /// The 0.5.x loader gives the store the vector and text indexes of a
    /// 0.5.44 file: their first use builds them.
    #[cfg(all(
        feature = "grafeo-file",
        feature = "vector-index",
        feature = "text-index"
    ))]
    #[test]
    fn a_0_5_file_gives_the_store_its_search_indexes() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/released/0.5.44/closed.grafeo");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("closed.grafeo");
        std::fs::copy(&fixture, &path).unwrap();
        let store = Arc::new(RowGroupStore::new());
        let catalog = Arc::new(Catalog::new());
        #[cfg(feature = "triple-store")]
        let rdf_store = Arc::new(RdfStore::new());
        Open::load_legacy_file(
            &path,
            &store,
            &catalog,
            #[cfg(feature = "triple-store")]
            &rdf_store,
            false,
        )
        .unwrap();
        assert!(
            store.get_vector_index("Document", "embedding").is_some(),
            "the vector index"
        );
        assert!(
            store.get_text_index("Document", "content").is_some(),
            "the text index"
        );
    }

    /// `DurabilityMode::Adaptive` syncs the WAL from a background flusher.
    /// None was started, so an adaptive database never synced its WAL.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn adaptive_durability_syncs_the_wal_in_the_background() {
        let dir = tempfile::tempdir().unwrap();
        let db = GrafeoDB::with_config(
            Config::persistent(dir.path().join("db.grafeo"))
                .with_storage_format(crate::config::StorageFormat::Auto)
                .with_wal_durability(crate::config::DurabilityMode::Adaptive {
                    target_interval_ms: 10,
                }),
        )
        .unwrap();
        db.create_node(&["Person"]).unwrap();
        // Waits for a flush, with a deadline long enough for a loaded
        // machine or an instrumented build (one fixed short sleep made this
        // test fail under load).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while db
            .live()
            .unwrap()
            .wal_flusher
            .lock()
            .as_ref()
            .expect("a flusher runs")
            .stats()
            .flush_count
            == 0
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        let mut flusher = db
            .live()
            .unwrap()
            .wal_flusher
            .lock()
            .take()
            .expect("a flusher runs");
        let stats = flusher.shutdown().unwrap();
        assert!(stats.flush_count > 0, "{stats:?}");
        db.close().unwrap();
    }

    /// `compact()` reports what it did: an in-memory database writes no
    /// checkpoint, a persistent one does; a read-only one writes none.
    #[cfg(feature = "grafeo-file")]
    #[test]
    fn compact_reports_whether_it_checkpointed() {
        let mut memory = GrafeoDB::new_in_memory();
        memory.create_node(&["Person"]).unwrap();
        let report = memory.compact().unwrap();
        assert!(!report.checkpointed, "no file to write: {report:?}");

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("db.grafeo");
        let mut db = GrafeoDB::open(&path).unwrap();
        db.create_node(&["Person"]).unwrap();
        let report = db.compact().unwrap();
        assert!(report.checkpointed, "the file is written: {report:?}");
        db.close().unwrap();

        let mut read_only = GrafeoDB::open_read_only(&path).unwrap();
        let report = read_only.compact().unwrap();
        assert!(
            !report.checkpointed,
            "a read-only file is left alone: {report:?}"
        );
    }

    /// `compact()` drops the old versions of every graph, the named ones
    /// too, and a second `compact()` finds none left. Only builds that keep
    /// property history hold old versions.
    #[test]
    fn compact_collects_old_versions_in_every_graph() {
        use grafeo_common::types::Value;

        let mut db = GrafeoDB::new_in_memory();
        let alix = db.create_node(&["Person"]).unwrap();
        db.create_graph("trips").unwrap();
        let trips = db.graph("trips").unwrap();
        trips.execute("INSERT (:City {name: 'Paris'})").unwrap();
        // A transaction open since before the writes keeps what they
        // replace, in both graphs, until it ends.
        let mut reader = db.session();
        reader.begin_transaction().unwrap();
        for age in [30, 31, 32] {
            db.set_node_property(alix, "age", Value::Int64(age))
                .unwrap();
        }
        for name in ["Prague", "Berlin"] {
            trips
                .execute(&format!("MATCH (c:City) SET c.name = '{name}'"))
                .unwrap();
        }
        let named = db
            .live()
            .unwrap()
            .lpg_store()
            .unwrap()
            .graph("trips")
            .unwrap();
        let held = named.memory().total_bytes();
        reader.rollback().unwrap();

        let report = db.compact().unwrap();
        assert!(
            report.versions_collected > 0,
            "the versions the reader held are collected: {report:?}"
        );
        assert!(
            named.memory().total_bytes() < held,
            "the named graph's older city names are collected too"
        );
        assert_eq!(
            db.compact().unwrap().versions_collected,
            0,
            "nothing is left to collect"
        );
        assert_eq!(
            db.get_node(alix)
                .unwrap()
                .unwrap()
                .properties
                .get(&"age".into()),
            Some(&Value::Int64(32)),
            "the current value stays"
        );
    }

    /// `recompact()` is a deprecated alias of `compact()`.
    #[test]
    #[expect(deprecated, reason = "the deprecated alias is what this tests")]
    fn recompact_is_compact() {
        let mut db = GrafeoDB::new_in_memory();
        let report = db.recompact().unwrap();
        assert!(!report.checkpointed);
        assert_eq!(report.versions_collected, 0);
    }

    /// `compact()` of a database opened read-only changes nothing, and no
    /// checkpoint timer may run against its file.
    #[cfg(feature = "grafeo-file")]
    #[test]
    fn compacting_a_read_only_database_starts_no_checkpoint_timer() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("db.grafeo");
        {
            let db = GrafeoDB::open(&path).unwrap();
            db.create_node(&["Person"]).unwrap();
            db.close().unwrap();
        }
        let mut db = GrafeoDB::with_config(
            Config::read_only(&path).with_checkpoint_interval(std::time::Duration::from_secs(60)),
        )
        .unwrap();
        db.compact().unwrap();
        assert!(db.live().unwrap().checkpoint_timer.lock().is_none());
    }

    /// A value spilled to disk before `close()` is not read after it: the read fails with `T007`.
    /// Vector columns are what a row group spills. (Moved from the integration tests, where
    /// the buffer manager's accessor is deprecated, #712.)
    #[cfg(all(feature = "vector-index", feature = "spill", feature = "mmap"))]
    #[test]
    fn a_spilled_value_is_not_read_after_close() {
        use grafeo_common::types::Value;

        let dir = tempfile::tempdir().unwrap();
        let db = GrafeoDB::with_config(
            Config::persistent(dir.path().join("spilled.grafeo"))
                .with_history_retention(crate::config::HistoryRetention::Forever),
        )
        .unwrap();
        db.execute("INSERT (:Person {name: 'Alix'}), (:Person {name: 'Gus'})")
            .unwrap();
        let ids: Vec<_> = (0..3u8)
            .map(|item| {
                db.create_node_with_props(
                    &["Item"],
                    [(
                        "embedding",
                        Value::Vector(vec![f32::from(item), 19.0, 88.0].into()),
                    )],
                )
                .unwrap()
            })
            .collect();
        db.create_vector_index("Item", "embedding", None, None, None, None, None)
            .unwrap();
        db.live().unwrap().buffer_manager().spill_all();
        assert!(
            db.memory_usage().spill.vector_column_bytes > 0,
            "the positive control: a column is spilled"
        );

        db.close().unwrap();

        for (what, result) in [
            (
                "a spilled value's point read",
                db.get_node(ids[1]).map(drop),
            ),
            (
                "a spilled value's scan",
                db.execute("MATCH (i:Item) RETURN i.embedding").map(drop),
            ),
        ] {
            let error = result.expect_err(what);
            assert!(
                matches!(
                    error,
                    Error::Transaction(
                        grafeo_common::utils::error::TransactionError::DatabaseClosed
                    )
                ),
                "{what}: {error:?}"
            );
        }
    }

    /// `compact()` after `close()` fails and starts no checkpoint timer: its
    /// checkpoints would write a file the database no longer holds.
    #[cfg(all(feature = "wal", feature = "grafeo-file", feature = "gql"))]
    #[test]
    fn compacting_a_closed_database_starts_no_checkpoint_timer() {
        let dir = tempfile::tempdir().unwrap();
        let mut db = GrafeoDB::with_config(
            Config::persistent(dir.path().join("db.grafeo"))
                .with_checkpoint_interval(std::time::Duration::from_secs(60)),
        )
        .unwrap();
        let open = db.live_arc().unwrap();
        assert!(
            open.checkpoint_timer.lock().is_some(),
            "an open database runs its timer"
        );
        db.close().unwrap();

        let error = db.compact().expect_err("compact() after close() fails");
        assert!(
            matches!(
                error,
                Error::Transaction(grafeo_common::utils::error::TransactionError::DatabaseClosed)
            ),
            "{error:?}"
        );
        assert!(
            open.checkpoint_timer.lock().is_none(),
            "no timer was started"
        );
    }

    #[test]
    fn test_create_in_memory_database() {
        let db = GrafeoDB::new_in_memory();
        assert_eq!(db.node_count().unwrap(), 0);
        assert_eq!(db.edge_count().unwrap(), 0);
    }

    #[test]
    #[expect(
        deprecated,
        reason = "the deprecated no-op settings still read back what their builders set, until 0.7.0 removes them"
    )]
    fn test_database_config() {
        let config = Config::in_memory().with_threads(4).with_query_logging();

        let db = GrafeoDB::with_config(config).unwrap();
        assert_eq!(db.config().threads(), 4);
        assert!(db.config().query_logging());
    }

    #[test]
    fn test_database_session() {
        let db = GrafeoDB::new_in_memory();
        let _session = db.session();
        // Session should be created successfully
    }

    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn test_persistent_database_recovery() {
        use grafeo_common::types::Value;
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let db_path = dir.path().join("test_db.grafeo");

        // Create database and add some data
        {
            let db = GrafeoDB::open(&db_path).unwrap();

            let alix = db.create_node(&["Person"]).unwrap();
            db.set_node_property(alix, "name", Value::from("Alix"))
                .unwrap();

            let gus = db.create_node(&["Person"]).unwrap();
            db.set_node_property(gus, "name", Value::from("Gus"))
                .unwrap();

            let _edge = db.create_edge(alix, gus, "KNOWS").unwrap();

            // close() checkpoints: the file holds everything written
            db.close().unwrap();
        }

        // Reopen and verify the data was read back from the file
        {
            let db = GrafeoDB::open(&db_path).unwrap();

            assert_eq!(db.node_count().unwrap(), 2);
            assert_eq!(db.edge_count().unwrap(), 1);

            // Verify nodes exist
            let node0 = db.get_node(grafeo_common::types::NodeId::new(0)).unwrap();
            assert!(node0.is_some());

            let node1 = db.get_node(grafeo_common::types::NodeId::new(1)).unwrap();
            assert!(node1.is_some());
        }
    }

    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn test_wal_logging() {
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let db_path = dir.path().join("wal_test_db.grafeo");

        let db = GrafeoDB::open(&db_path).unwrap();

        // Create some data
        let node = db.create_node(&["Test"]).unwrap();
        db.delete_node(node).unwrap();

        // The WAL holds a group of each direct call, with its GroupBegin.
        let wal = db
            .live()
            .unwrap()
            .wal()
            .cloned()
            .expect("a persistent database has a WAL");
        assert!(wal.records_written() >= 4, "{}", wal.records_written());

        db.close().unwrap();
    }

    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn test_wal_recovery_multiple_sessions() {
        // Tests that WAL recovery works correctly across multiple open/crash
        // cycles: sessions 1 and 2 run in child processes that exit without
        // close(), so nothing is checkpointed and each open replays the WAL.
        use grafeo_common::types::Value;
        use tempfile::tempdir;

        const SESSION_VAR: &str = "GRAFEO_MULTI_SESSION_TEST_SESSION";
        const PATH_VAR: &str = "GRAFEO_MULTI_SESSION_TEST_PATH";

        if let (Ok(session), Some(path)) = (std::env::var(SESSION_VAR), std::env::var_os(PATH_VAR))
        {
            let db = GrafeoDB::open(&path).unwrap();
            match session.as_str() {
                // Session 1: Create initial data
                "1" => {
                    let alix = db.create_node(&["Person"]).unwrap();
                    db.set_node_property(alix, "name", Value::from("Alix"))
                        .unwrap();
                }
                // Session 2: Add more data
                "2" => {
                    assert_eq!(db.node_count().unwrap(), 1); // Previous data recovered
                    let gus = db.create_node(&["Person"]).unwrap();
                    db.set_node_property(gus, "name", Value::from("Gus"))
                        .unwrap();
                }
                other => panic!("unknown session {other}"),
            }
            // Crash: no close(), no checkpoint, no destructors.
            std::process::exit(0);
        }

        let dir = tempdir().unwrap();
        let db_path = dir.path().join("multi_session_db.grafeo");
        for session in ["1", "2"] {
            let status = grafeo_common::testing::child_process::run(
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "database::tests::test_wal_recovery_multiple_sessions",
                        "--nocapture",
                    ])
                    .env(SESSION_VAR, session)
                    .env(PATH_VAR, &db_path),
            )
            .unwrap();
            assert!(status.success(), "session {session} failed");
        }

        // Session 3: Verify all data
        {
            let db = GrafeoDB::open(&db_path).unwrap();
            assert_eq!(db.node_count().unwrap(), 2);

            // Verify properties were recovered correctly
            let node0 = db
                .get_node(grafeo_common::types::NodeId::new(0))
                .unwrap()
                .unwrap();
            assert!(node0.labels.iter().any(|l| l.as_str() == "Person"));

            let node1 = db
                .get_node(grafeo_common::types::NodeId::new(1))
                .unwrap()
                .unwrap();
            assert!(node1.labels.iter().any(|l| l.as_str() == "Person"));
        }
    }

    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn test_database_consistency_after_mutations() {
        // Tests that database remains consistent after a series of create/delete operations
        use grafeo_common::types::Value;
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let db_path = dir.path().join("consistency_db.grafeo");

        {
            let db = GrafeoDB::open(&db_path).unwrap();

            // Create nodes
            let a = db.create_node(&["Node"]).unwrap();
            let b = db.create_node(&["Node"]).unwrap();
            let c = db.create_node(&["Node"]).unwrap();

            // Create edges
            let e1 = db.create_edge(a, b, "LINKS").unwrap();
            let e2 = db.create_edge(b, c, "LINKS").unwrap();

            // Delete the middle node's edges, then the node
            db.delete_edge(e1).unwrap();
            db.delete_edge(e2).unwrap();
            db.delete_node(b).unwrap();

            // Set properties on remaining nodes
            db.set_node_property(a, "value", Value::Int64(1)).unwrap();
            db.set_node_property(c, "value", Value::Int64(3)).unwrap();

            db.close().unwrap();
        }

        // Reopen and verify consistency
        {
            let db = GrafeoDB::open(&db_path).unwrap();

            // Should have 2 nodes (a and c), b was deleted
            // Note: node_count includes deleted nodes in some implementations
            // What matters is that the non-deleted nodes are accessible
            let node_a = db.get_node(grafeo_common::types::NodeId::new(0)).unwrap();
            assert!(node_a.is_some());

            let node_c = db.get_node(grafeo_common::types::NodeId::new(2)).unwrap();
            assert!(node_c.is_some());

            // Middle node should be deleted
            let node_b = db.get_node(grafeo_common::types::NodeId::new(1)).unwrap();
            assert!(node_b.is_none());
        }
    }

    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn test_close_is_idempotent() {
        // Calling close() multiple times should not cause errors
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let db_path = dir.path().join("close_test_db.grafeo");

        let db = GrafeoDB::open(&db_path).unwrap();
        db.create_node(&["Test"]).unwrap();

        // First close should succeed
        assert!(db.close().is_ok());

        // Second close should also succeed (idempotent)
        assert!(db.close().is_ok());
    }

    #[cfg(feature = "gql")]
    #[test]
    fn test_with_store_external_backend() {
        use grafeo_core::graph::rowgroup::RowGroupStore;

        let external = Arc::new(RowGroupStore::new());

        // Seed data on the external store directly
        let n1 = external.create_node(&["Person"]);
        external.set_node_property(n1, "name", grafeo_common::types::Value::from("Alix"));

        let db = GrafeoDB::with_store(
            Arc::clone(&external) as Arc<dyn GraphBackend>,
            Config::in_memory(),
        )
        .unwrap();

        let session = db.session();

        // Session should see data from the external store via execute
        let result = session.execute("MATCH (p:Person) RETURN p.name").unwrap();
        assert_eq!(result.rows.len(), 1);
    }

    #[test]
    fn test_with_config_custom_memory_limit() {
        let config = Config::in_memory().with_memory_limit(64 * 1024 * 1024); // 64 MB

        let db = GrafeoDB::with_config(config).unwrap();
        assert_eq!(db.config().memory_limit(), Some(64 * 1024 * 1024));
        assert_eq!(db.node_count().unwrap(), 0);
    }

    #[cfg(feature = "metrics")]
    #[test]
    fn test_database_metrics_registry() {
        let db = GrafeoDB::new_in_memory();

        // Perform some operations
        db.create_node(&["Person"]).unwrap();
        db.create_node(&["Person"]).unwrap();

        // Check that metrics snapshot returns data
        let snap = db.metrics();
        // Session created counter should reflect at least 0 (metrics is initialized)
        assert_eq!(snap.query_count, 0); // No queries executed yet
    }

    #[test]
    fn test_query_result_has_metrics() {
        // Verifies that query results include execution metrics
        let db = GrafeoDB::new_in_memory();
        db.create_node(&["Person"]).unwrap();
        db.create_node(&["Person"]).unwrap();

        #[cfg(feature = "gql")]
        {
            let result = db.execute("MATCH (n:Person) RETURN n").unwrap();

            // Metrics should be populated
            assert!(result.execution_time_ms.is_some());
            assert!(result.rows_scanned.is_some());
            assert!(result.execution_time_ms.unwrap() >= 0.0);
            assert_eq!(result.rows_scanned.unwrap(), 2);
        }
    }

    #[test]
    fn test_empty_query_result_metrics() {
        // Verifies metrics are correct for queries returning no results
        let db = GrafeoDB::new_in_memory();
        db.create_node(&["Person"]).unwrap();

        #[cfg(feature = "gql")]
        {
            // Query that matches nothing
            let result = db.execute("MATCH (n:NonExistent) RETURN n").unwrap();

            assert!(result.execution_time_ms.is_some());
            assert!(result.rows_scanned.is_some());
            assert_eq!(result.rows_scanned.unwrap(), 0);
        }
    }

    #[cfg(feature = "cdc")]
    mod cdc_integration {
        use super::*;

        /// Helper: creates an in-memory database with CDC enabled.
        fn cdc_db() -> GrafeoDB {
            GrafeoDB::with_config(Config::in_memory().with_cdc()).unwrap()
        }

        #[test]
        fn test_node_lifecycle_history() {
            let db = cdc_db();

            // Create
            let id = db.create_node(&["Person"]).unwrap();
            // Update
            db.set_node_property(id, "name", "Alix".into()).unwrap();
            db.set_node_property(id, "name", "Gus".into()).unwrap();
            // Delete
            db.delete_node(id).unwrap();

            let history = db.history(id).unwrap();
            assert_eq!(history.len(), 4); // create + 2 updates + delete
            assert_eq!(history[0].kind, crate::cdc::ChangeKind::Create);
            assert_eq!(history[1].kind, crate::cdc::ChangeKind::Update);
            assert!(history[1].before.is_none()); // first set_node_property has no prior value
            assert_eq!(history[2].kind, crate::cdc::ChangeKind::Update);
            assert!(history[2].before.is_some()); // second update has prior "Alix"
            assert_eq!(history[3].kind, crate::cdc::ChangeKind::Delete);
        }

        #[test]
        fn test_edge_lifecycle_history() {
            let db = cdc_db();

            let alix = db.create_node(&["Person"]).unwrap();
            let gus = db.create_node(&["Person"]).unwrap();
            let edge = db.create_edge(alix, gus, "KNOWS").unwrap();
            db.set_edge_property(edge, "since", 2024i64.into()).unwrap();
            db.delete_edge(edge).unwrap();

            let history = db.history(edge).unwrap();
            assert_eq!(history.len(), 3); // create + update + delete
            assert_eq!(history[0].kind, crate::cdc::ChangeKind::Create);
            assert_eq!(history[1].kind, crate::cdc::ChangeKind::Update);
            assert_eq!(history[2].kind, crate::cdc::ChangeKind::Delete);
        }

        #[test]
        fn test_create_node_with_props_cdc() {
            let db = cdc_db();

            let id = db
                .create_node_with_props(
                    &["Person"],
                    vec![
                        ("name", grafeo_common::types::Value::from("Alix")),
                        ("age", grafeo_common::types::Value::from(30i64)),
                    ],
                )
                .unwrap();

            let history = db.history(id).unwrap();
            assert_eq!(history.len(), 1);
            assert_eq!(history[0].kind, crate::cdc::ChangeKind::Create);
            // Props should be captured
            let after = history[0].after.as_ref().unwrap();
            assert_eq!(after.len(), 2);
        }

        #[test]
        fn test_changes_between() {
            let db = cdc_db();

            let id1 = db.create_node(&["A"]).unwrap();
            let _id2 = db.create_node(&["B"]).unwrap();
            db.set_node_property(id1, "x", 1i64.into()).unwrap();

            // All events should be at the same epoch (in-memory, epoch doesn't advance without tx)
            let changes = db
                .changes_between(
                    grafeo_common::types::EpochId(0),
                    grafeo_common::types::EpochId(u64::MAX),
                )
                .unwrap();
            assert_eq!(changes.len(), 3); // 2 creates + 1 update
        }

        #[test]
        fn test_cdc_disabled_by_default() {
            let db = GrafeoDB::new_in_memory();
            assert!(!db.is_cdc_enabled());

            let id = db.create_node(&["Person"]).unwrap();
            db.set_node_property(id, "name", "Alix".into()).unwrap();

            let history = db.history(id).unwrap();
            assert!(history.is_empty(), "CDC off by default: no events recorded");
        }

        #[test]
        fn test_session_with_cdc_override_on() {
            // Database default is off, but session opts in
            let db = GrafeoDB::new_in_memory();
            let session = db.session_with_cdc(true);
            session.execute("INSERT (:Person {name: 'Alix'})").unwrap();
            // The CDC log should have events from the opted-in session
            let changes = db
                .changes_between(
                    grafeo_common::types::EpochId(0),
                    grafeo_common::types::EpochId(u64::MAX),
                )
                .unwrap();
            assert!(
                !changes.is_empty(),
                "session_with_cdc(true) should record events"
            );
        }

        #[test]
        fn test_session_with_cdc_override_off() {
            // Database default is on, but session opts out
            let db = cdc_db();
            let session = db.session_with_cdc(false);
            session.execute("INSERT (:Person {name: 'Alix'})").unwrap();
            let changes = db
                .changes_between(
                    grafeo_common::types::EpochId(0),
                    grafeo_common::types::EpochId(u64::MAX),
                )
                .unwrap();
            assert!(
                changes.is_empty(),
                "session_with_cdc(false) should not record events"
            );
        }

        #[test]
        fn test_set_cdc_enabled_runtime() {
            let db = GrafeoDB::new_in_memory();
            assert!(!db.is_cdc_enabled());

            // Enable at runtime
            db.set_cdc(true).unwrap();
            assert!(db.is_cdc_enabled());

            let id = db.create_node(&["Person"]).unwrap();
            let history = db.history(id).unwrap();
            assert_eq!(history.len(), 1, "CDC enabled at runtime records events");

            // Disable again
            db.set_cdc(false).unwrap();
            let id2 = db.create_node(&["Person"]).unwrap();
            let history2 = db.history(id2).unwrap();
            assert!(
                history2.is_empty(),
                "CDC disabled at runtime stops recording"
            );
        }
    }

    #[test]
    fn test_with_store_basic() {
        use grafeo_core::graph::rowgroup::RowGroupStore;

        let store = Arc::new(RowGroupStore::new());
        let n1 = store.create_node(&["Person"]);
        store.set_node_property(n1, "name", "Alix".into());

        let graph_store = Arc::clone(&store) as Arc<dyn GraphBackend>;
        let db = GrafeoDB::with_store(graph_store, Config::in_memory()).unwrap();

        let result = db.execute("MATCH (n:Person) RETURN n.name").unwrap();
        assert_eq!(result.rows.len(), 1);
    }

    #[test]
    fn test_with_store_session() {
        use grafeo_core::graph::rowgroup::RowGroupStore;

        let store = Arc::new(RowGroupStore::new());
        let graph_store = Arc::clone(&store) as Arc<dyn GraphBackend>;
        let db = GrafeoDB::with_store(graph_store, Config::in_memory()).unwrap();

        let session = db.session();
        let result = session.execute("MATCH (n) RETURN count(n)").unwrap();
        assert_eq!(result.rows.len(), 1);
    }

    #[test]
    fn test_with_store_mutations() {
        use grafeo_core::graph::rowgroup::RowGroupStore;

        let store = Arc::new(RowGroupStore::new());
        let graph_store = Arc::clone(&store) as Arc<dyn GraphBackend>;
        let db = GrafeoDB::with_store(graph_store, Config::in_memory()).unwrap();

        let mut session = db.session();

        // Use an explicit transaction so INSERT and MATCH share the same
        // transaction context. With PENDING epochs, uncommitted versions are
        // only visible to the owning transaction.
        session.begin_transaction().unwrap();
        session.execute("INSERT (:Person {name: 'Alix'})").unwrap();

        let result = session.execute("MATCH (n:Person) RETURN n.name").unwrap();
        assert_eq!(result.rows.len(), 1);

        session.commit().unwrap();
    }

    // =========================================================================
    // QueryResult tests
    // =========================================================================

    #[test]
    fn test_query_result_empty() {
        let result = QueryResult::empty();
        assert!(result.is_empty());
        assert_eq!(result.row_count(), 0);
        assert_eq!(result.column_count(), 0);
        assert!(result.execution_time_ms().is_none());
        assert!(result.rows_scanned().is_none());
        assert!(result.status_message.is_none());
    }

    #[test]
    fn test_query_result_status() {
        let result = QueryResult::status("Created node type 'Person'");
        assert!(result.is_empty());
        assert_eq!(result.column_count(), 0);
        assert_eq!(
            result.status_message.as_deref(),
            Some("Created node type 'Person'")
        );
    }

    #[test]
    fn test_query_result_new_with_columns() {
        let result = QueryResult::new(vec!["name".into(), "age".into()]).unwrap();
        assert_eq!(result.column_count(), 2);
        assert_eq!(result.row_count(), 0);
        assert!(result.is_empty());
        // Column types should default to Any
        assert_eq!(
            result.column_types,
            vec![
                grafeo_common::types::LogicalType::Any,
                grafeo_common::types::LogicalType::Any
            ]
        );
    }

    #[test]
    fn test_query_result_with_types() {
        use grafeo_common::types::LogicalType;
        let result = QueryResult::with_types(
            vec!["name".into(), "age".into()],
            vec![LogicalType::String, LogicalType::Int64],
        )
        .unwrap();
        assert_eq!(result.column_count(), 2);
        assert_eq!(result.column_types[0], LogicalType::String);
        assert_eq!(result.column_types[1], LogicalType::Int64);
    }

    #[test]
    fn test_query_result_rejects_duplicate_columns() {
        // The fail-closed result-column uniqueness invariant. A result must
        // never carry two columns with the same name (name-addressed FFI
        // consumers would silently drop one), so the column-bearing constructors
        // fail closed with a structured error that names the duplicate.
        let dup_new = QueryResult::new(vec!["x".into(), "x".into()]);
        assert!(dup_new.is_err());
        assert!(
            dup_new
                .unwrap_err()
                .to_string()
                .to_lowercase()
                .contains("duplicate column"),
            "error should name the duplicate column"
        );

        use grafeo_common::types::LogicalType;
        assert!(
            QueryResult::with_types(
                vec!["a".into(), "a".into()],
                vec![LogicalType::Any, LogicalType::Any],
            )
            .is_err()
        );
        assert!(QueryResult::from_rows(vec!["c".into(), "c".into()], vec![]).is_err());

        // Distinct column names still construct successfully.
        assert!(QueryResult::new(vec!["a".into(), "b".into()]).is_ok());
        assert!(QueryResult::from_rows(vec!["a".into(), "b".into()], vec![]).is_ok());
        // The zero/one-column cases are trivially unique.
        assert!(QueryResult::new(vec![]).is_ok());
        assert!(QueryResult::new(vec!["only".into()]).is_ok());
    }

    #[test]
    fn test_query_result_with_metrics() {
        let result = QueryResult::new(vec!["x".into()])
            .unwrap()
            .with_metrics(42.5, 100);
        assert_eq!(result.execution_time_ms(), Some(42.5));
        assert_eq!(result.rows_scanned(), Some(100));
    }

    #[test]
    fn test_query_result_scalar_success() {
        use grafeo_common::types::Value;
        let mut result = QueryResult::new(vec!["count".into()]).unwrap();
        result.rows.push(vec![Value::Int64(42)]);

        let val: i64 = result.scalar().unwrap();
        assert_eq!(val, 42);
    }

    #[test]
    fn test_query_result_scalar_wrong_shape() {
        use grafeo_common::types::Value;
        // Multiple rows
        let mut result = QueryResult::new(vec!["x".into()]).unwrap();
        result.rows.push(vec![Value::Int64(1)]);
        result.rows.push(vec![Value::Int64(2)]);
        assert!(result.scalar::<i64>().is_err());

        // Multiple columns
        let mut result2 = QueryResult::new(vec!["a".into(), "b".into()]).unwrap();
        result2.rows.push(vec![Value::Int64(1), Value::Int64(2)]);
        assert!(result2.scalar::<i64>().is_err());

        // Empty
        let result3 = QueryResult::new(vec!["x".into()]).unwrap();
        assert!(result3.scalar::<i64>().is_err());
    }

    #[test]
    fn test_query_result_iter() {
        use grafeo_common::types::Value;
        let mut result = QueryResult::new(vec!["x".into()]).unwrap();
        result.rows.push(vec![Value::Int64(1)]);
        result.rows.push(vec![Value::Int64(2)]);

        let collected: Vec<_> = result.iter().collect();
        assert_eq!(collected.len(), 2);
    }

    #[test]
    fn test_query_result_display() {
        use grafeo_common::types::Value;
        let mut result = QueryResult::new(vec!["name".into()]).unwrap();
        result.rows.push(vec![Value::from("Alix")]);
        let display = result.to_string();
        assert!(display.contains("name"));
        assert!(display.contains("Alix"));
    }

    // =========================================================================
    // FromValue error paths
    // =========================================================================

    #[test]
    fn test_from_value_i64_type_mismatch() {
        use grafeo_common::types::Value;
        let val = Value::from("not a number");
        assert!(i64::from_value(&val).is_err());
    }

    #[test]
    fn test_from_value_f64_type_mismatch() {
        use grafeo_common::types::Value;
        let val = Value::from("not a float");
        assert!(f64::from_value(&val).is_err());
    }

    #[test]
    fn test_from_value_string_type_mismatch() {
        use grafeo_common::types::Value;
        let val = Value::Int64(42);
        assert!(String::from_value(&val).is_err());
    }

    #[test]
    fn test_from_value_bool_type_mismatch() {
        use grafeo_common::types::Value;
        let val = Value::Int64(1);
        assert!(bool::from_value(&val).is_err());
    }

    #[test]
    fn test_from_value_all_success() {
        use grafeo_common::types::Value;
        assert_eq!(i64::from_value(&Value::Int64(99)).unwrap(), 99);
        assert!((f64::from_value(&Value::Float64(2.72)).unwrap() - 2.72).abs() < f64::EPSILON);
        assert_eq!(String::from_value(&Value::from("hello")).unwrap(), "hello");
        assert!(bool::from_value(&Value::Bool(true)).unwrap());
    }

    // =========================================================================
    // GrafeoDB accessor tests
    // =========================================================================

    #[test]
    fn test_database_is_read_only_false_by_default() {
        let db = GrafeoDB::new_in_memory();
        assert!(!db.is_read_only());
    }

    #[test]
    fn test_database_graph_model() {
        let db = GrafeoDB::new_in_memory();
        assert_eq!(db.graph_model(), crate::config::GraphModel::Lpg);
    }

    #[test]
    fn test_database_memory_limit_none_by_default() {
        let db = GrafeoDB::new_in_memory();
        assert!(db.memory_limit().is_none());
    }

    #[test]
    fn test_database_memory_limit_custom() {
        let config = Config::in_memory().with_memory_limit(128 * 1024 * 1024);
        let db = GrafeoDB::with_config(config).unwrap();
        assert_eq!(db.memory_limit(), Some(128 * 1024 * 1024));
    }

    #[test]
    #[expect(deprecated, reason = "the accessor's own test, until 0.7.0 removes it")]
    fn test_database_buffer_manager() {
        let db = GrafeoDB::new_in_memory();
        let _bm = db.buffer_manager();
        // Just verify it doesn't panic
    }

    #[test]
    #[expect(deprecated, reason = "the accessor's own test, until 0.7.0 removes it")]
    fn test_database_query_cache() {
        let db = GrafeoDB::new_in_memory();
        let _qc = db.query_cache();
    }

    #[test]
    fn test_database_clear_plan_cache() {
        let db = GrafeoDB::new_in_memory();
        // Execute a query to populate the cache
        #[cfg(feature = "gql")]
        {
            let _ = db.execute("MATCH (n) RETURN count(n)");
        }
        db.clear_plan_cache();
        // No panic means success
    }

    #[test]
    fn test_database_gc() {
        let db = GrafeoDB::new_in_memory();
        db.create_node(&["Person"]).unwrap();
        db.gc();
        // Verify no panic, node still accessible
        assert_eq!(db.node_count().unwrap(), 1);
    }

    // =========================================================================
    // Named graph management
    // =========================================================================

    #[test]
    fn test_create_and_list_graphs() {
        let db = GrafeoDB::new_in_memory();
        let created = db.create_graph("social").unwrap();
        assert!(created);

        // Creating same graph again returns false
        let created_again = db.create_graph("social").unwrap();
        assert!(!created_again);

        let names = db.list_graphs();
        assert!(names.contains(&"social".to_string()));
    }

    #[test]
    fn test_drop_graph() {
        let db = GrafeoDB::new_in_memory();
        db.create_graph("temp").unwrap();
        assert!(db.drop_graph("temp").unwrap());
        assert!(!db.drop_graph("temp").unwrap()); // Already dropped
    }

    #[test]
    fn test_drop_graph_resets_current_graph() {
        let db = GrafeoDB::new_in_memory();
        db.create_graph("active").unwrap();
        db.set_current_graph(Some("active")).unwrap();
        assert_eq!(db.current_graph(), Some("active".to_string()));

        db.drop_graph("active").unwrap();
        assert_eq!(db.current_graph(), None);
    }

    // =========================================================================
    // Current graph / schema context
    // =========================================================================

    #[test]
    fn test_current_graph_default_none() {
        let db = GrafeoDB::new_in_memory();
        assert_eq!(db.current_graph(), None);
    }

    #[test]
    fn test_set_current_graph_valid() {
        let db = GrafeoDB::new_in_memory();
        db.create_graph("social").unwrap();
        db.set_current_graph(Some("social")).unwrap();
        assert_eq!(db.current_graph(), Some("social".to_string()));
    }

    #[test]
    fn test_set_current_graph_nonexistent() {
        let db = GrafeoDB::new_in_memory();
        let result = db.set_current_graph(Some("nonexistent"));
        assert!(result.is_err());
    }

    #[test]
    fn test_set_current_graph_none_resets() {
        let db = GrafeoDB::new_in_memory();
        db.create_graph("social").unwrap();
        db.set_current_graph(Some("social")).unwrap();
        db.set_current_graph(None).unwrap();
        assert_eq!(db.current_graph(), None);
    }

    #[test]
    fn test_set_current_graph_default_keyword() {
        let db = GrafeoDB::new_in_memory();
        // "default" is a special case that always succeeds
        db.set_current_graph(Some("default")).unwrap();
        assert_eq!(db.current_graph(), Some("default".to_string()));
    }

    #[test]
    fn test_current_schema_default_none() {
        let db = GrafeoDB::new_in_memory();
        assert_eq!(db.current_schema(), None);
    }

    #[test]
    fn test_set_current_schema_nonexistent() {
        let db = GrafeoDB::new_in_memory();
        let result = db.set_current_schema(Some("nonexistent"));
        assert!(result.is_err());
    }

    #[test]
    fn test_set_current_schema_none_resets() {
        let db = GrafeoDB::new_in_memory();
        db.set_current_schema(None).unwrap();
        assert_eq!(db.current_schema(), None);
    }

    // =========================================================================
    // snapshot / graph_store_mut
    // =========================================================================

    #[test]
    fn test_snapshot_reads_the_built_in_store_by_default() {
        let db = GrafeoDB::new_in_memory();
        db.create_node(&["Person"]).unwrap();
        let snapshot = db.snapshot().unwrap();
        assert_eq!(snapshot.node_count(snapshot.view()).unwrap(), 1);
    }

    #[test]
    fn test_with_read_store() {
        use grafeo_core::graph::rowgroup::RowGroupStore;

        let store = Arc::new(RowGroupStore::new());
        store.create_node(&["Person"]);

        let read_store = Arc::clone(&store) as Arc<dyn GraphStore>;
        let db = GrafeoDB::with_read_store(read_store, Config::in_memory()).unwrap();

        assert!(db.is_read_only());

        // Read queries should work
        let snapshot = db.snapshot().unwrap();
        assert_eq!(snapshot.node_count(snapshot.view()).unwrap(), 1);
    }

    #[test]
    fn test_with_store_graph_store_methods() {
        use grafeo_core::graph::rowgroup::RowGroupStore;

        let store = Arc::new(RowGroupStore::new());
        store.create_node(&["Person"]);

        let db = GrafeoDB::with_store(
            Arc::clone(&store) as Arc<dyn GraphBackend>,
            Config::in_memory(),
        )
        .unwrap();

        assert!(!db.is_read_only());
        let snapshot = db.snapshot().unwrap();
        assert_eq!(snapshot.node_count(snapshot.view()).unwrap(), 1);
    }

    // =========================================================================
    // session_read_only
    // =========================================================================

    #[cfg(feature = "gql")]
    #[test]
    #[allow(deprecated)]
    fn test_session_read_only() {
        let db = GrafeoDB::new_in_memory();
        db.create_node(&["Person"]).unwrap();

        let session = db.session_read_only();
        // Read queries should work
        let result = session.execute("MATCH (n) RETURN count(n)").unwrap();
        assert_eq!(result.rows.len(), 1);
    }

    // =========================================================================
    // close on in-memory database
    // =========================================================================

    #[test]
    fn test_close_in_memory_database() {
        let db = GrafeoDB::new_in_memory();
        db.create_node(&["Person"]).unwrap();
        assert!(db.close().is_ok());
        // Second close should also be fine (idempotent)
        assert!(db.close().is_ok());
    }

    // =========================================================================
    // with_config validation failure
    // =========================================================================

    #[test]
    #[expect(
        deprecated,
        reason = "validation still refuses zero threads, a no-op setting, until 0.7.0 removes it"
    )]
    fn test_with_config_invalid_config_zero_threads() {
        let config = Config::in_memory().with_threads(0);
        let result = GrafeoDB::with_config(config);
        assert!(result.is_err());
    }

    #[test]
    fn test_with_config_invalid_config_zero_memory_limit() {
        let config = Config::in_memory().with_memory_limit(0);
        let result = GrafeoDB::with_config(config);
        assert!(result.is_err());
    }

    // =========================================================================
    // StorageFormat display (for config.rs coverage)
    // =========================================================================

    #[test]
    #[allow(
        deprecated,
        reason = "the crate names its own deprecated variant, until 0.7.0 removes it"
    )]
    fn test_storage_format_display() {
        use crate::config::StorageFormat;
        assert_eq!(StorageFormat::Auto.to_string(), "auto");
        assert_eq!(StorageFormat::WalDirectory.to_string(), "wal-directory");
        assert_eq!(StorageFormat::SingleFile.to_string(), "single-file");
    }

    #[test]
    fn test_storage_format_default() {
        use crate::config::StorageFormat;
        assert_eq!(StorageFormat::default(), StorageFormat::Auto);
    }

    #[test]
    #[allow(
        deprecated,
        reason = "the crate names its own deprecated variant, until 0.7.0 removes it"
    )]
    fn test_config_with_storage_format() {
        use crate::config::StorageFormat;
        let config = Config::in_memory().with_storage_format(StorageFormat::SingleFile);
        assert_eq!(config.storage_format, StorageFormat::SingleFile);
    }

    // =========================================================================
    // Config CDC
    // =========================================================================

    #[test]
    fn test_config_with_cdc() {
        let config = Config::in_memory().with_cdc();
        assert!(config.cdc_enabled());
    }

    #[test]
    fn test_config_cdc_default_false() {
        let config = Config::in_memory();
        assert!(!config.cdc_enabled());
    }

    // =========================================================================
    // ConfigError as std::error::Error
    // =========================================================================

    #[test]
    fn test_config_error_is_error_trait() {
        use crate::config::ConfigError;
        let err: Box<dyn std::error::Error> = Box::new(ConfigError::ZeroMemoryLimit);
        assert!(err.source().is_none());
    }

    // =========================================================================
    // Metrics tests
    // =========================================================================

    #[cfg(feature = "metrics")]
    #[test]
    fn test_metrics_prometheus_output() {
        let db = GrafeoDB::new_in_memory();
        let prom = db.metrics_prometheus();
        // Should contain at least some metric names
        assert!(!prom.is_empty(), "prom is empty");
    }

    #[cfg(feature = "metrics")]
    #[test]
    fn test_reset_metrics() {
        let db = GrafeoDB::new_in_memory();
        // Execute something to generate metrics
        let _session = db.session();
        db.reset_metrics();
        let snap = db.metrics();
        assert_eq!(snap.query_count, 0);
    }

    // =========================================================================
    // drop_graph on external store
    // =========================================================================

    #[test]
    fn test_drop_graph_on_external_store() {
        use grafeo_core::graph::rowgroup::RowGroupStore;

        let store = Arc::new(RowGroupStore::new());
        let read_store = Arc::clone(&store) as Arc<dyn GraphStore>;
        let db = GrafeoDB::with_read_store(read_store, Config::in_memory()).unwrap();

        // drop_graph with external store (no built-in store) returns false
        assert!(!db.drop_graph("anything").unwrap());
    }
}

#[cfg(test)]
mod normalize_path_tests {
    use std::path::{Path, PathBuf};

    /// A path ending in `..` names the directory the file system reads:
    /// through a symlink, the parent of its target, not the lexical parent.
    #[cfg(unix)]
    #[test]
    fn a_path_ending_in_parent_follows_a_symlink_as_the_file_system_does() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("amsterdam").join("berlin");
        std::fs::create_dir_all(&target).unwrap();
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let resolved = super::normalize_path(&link.join("..")).unwrap();
        assert_eq!(
            resolved,
            std::fs::canonicalize(dir.path().join("amsterdam")).unwrap(),
            "link/.. is the parent of the link's target"
        );
    }

    /// A component that does not exist after a symlink does not make the
    /// whole path lexical: `link/..` still goes through the link, and only
    /// `new/..` (which the file system cannot read) resolves lexically.
    #[cfg(unix)]
    #[test]
    fn a_missing_component_after_a_symlink_keeps_the_link_resolved() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("amsterdam").join("berlin");
        std::fs::create_dir_all(&target).unwrap();
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let resolved = super::normalize_path(&link.join("..").join("paris").join("..")).unwrap();
        assert_eq!(
            resolved,
            std::fs::canonicalize(dir.path().join("amsterdam")).unwrap(),
            "link/../paris/.. is the parent of the link's target, paris does not exist"
        );
    }

    /// Windows reads `..` lexically, before a junction is followed, so
    /// `junction\..\paris\..` is the directory that holds the junction.
    #[cfg(windows)]
    #[test]
    fn windows_reads_parent_before_a_junction() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("amsterdam").join("berlin");
        std::fs::create_dir_all(&target).unwrap();
        let junction = dir.path().join("junction");
        // A junction needs no elevation, so a failure here is a broken setup,
        // never a reason to pass without the check.
        let output = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&junction)
            .arg(&target)
            .output()
            .expect("cmd runs mklink /J");
        assert!(
            output.status.success(),
            "mklink /J could not create the junction ({}): {}{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let resolved =
            super::normalize_path(&junction.join("..").join("paris").join("..")).unwrap();
        assert_eq!(
            resolved,
            std::fs::canonicalize(dir.path()).unwrap(),
            "junction\\..\\paris\\.. is the directory that holds the junction"
        );
    }

    /// The part of the path that exists is resolved by the file system (on
    /// Windows that gives the `\\?\` form, on macOS `/private/var` for
    /// `/var`), the rest lexically: the spelling is the same whether or not
    /// the last components exist.
    #[test]
    fn a_missing_tail_is_appended_to_the_resolved_existing_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let existing = dir.path().join("amsterdam");
        std::fs::create_dir_all(&existing).unwrap();

        let resolved =
            super::normalize_path(&existing.join("paris").join("prague").join("..")).unwrap();
        assert_eq!(
            resolved,
            std::fs::canonicalize(&existing).unwrap().join("paris"),
            "amsterdam is resolved by the file system, paris/prague/.. lexically"
        );
    }

    /// The prefix logic, with a file system that holds one link: only the
    /// components past the longest prefix it can resolve are resolved
    /// lexically.
    #[test]
    fn only_the_part_past_the_longest_resolvable_prefix_is_lexical() {
        let path = |text: &str| -> PathBuf { Path::new(text).components().collect() };
        // `/data/link` links to `/real/amsterdam/berlin`; nothing else exists.
        let canonicalize = |prefix: &Path| -> std::io::Result<PathBuf> {
            if prefix == path("/data/link/..") {
                Ok(path("/real/amsterdam"))
            } else if prefix == path("/data/link") {
                Ok(path("/real/amsterdam/berlin"))
            } else if prefix == path("/data") || prefix == path("/") {
                Ok(prefix.to_path_buf())
            } else {
                Err(std::io::ErrorKind::NotFound.into())
            }
        };
        let resolve =
            |text: &str| super::resolve_through_longest_existing_prefix(&path(text), canonicalize);

        assert_eq!(resolve("/data/link/../paris/.."), path("/real/amsterdam"));
        assert_eq!(
            resolve("/data/link/paris/../.."),
            path("/real/amsterdam"),
            "paris does not exist: the rest pops from the link's target"
        );
        assert_eq!(resolve("/data/gone/prague/.."), path("/data/gone"));
        assert_eq!(resolve("/data/.."), path("/"));
    }
}
