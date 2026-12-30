//! Main entry point for using Grafeo from Node.js.
//!
//! [`JsGrafeoDB`] wraps the Rust database engine and gives you a JavaScript API.

use std::collections::HashMap;
use std::sync::Arc;

use napi::JsString;
use napi::bindgen_prelude::*;
use napi_derive::napi;
use parking_lot::RwLock;

use grafeo_common::types::{EdgeId, NodeId, Value};
use grafeo_engine::config::Config;
use grafeo_engine::database::{GrafeoDB, QueryResult as EngineQueryResult};

use crate::error::NodeGrafeoError;
use crate::graph::{JsEdge, JsNode};
use crate::query::QueryResult;
use crate::transaction::Transaction;
use crate::types;

/// The property filters of a search, converted by [`types::js_to_value`]
/// when the call is made.
#[cfg(any(
    feature = "vector-index",
    feature = "text-index",
    feature = "hybrid-search"
))]
fn convert_json_filters(
    filters: Option<types::Properties>,
) -> Result<Option<HashMap<String, Value>>> {
    filters
        .map(|filters| {
            filters
                .into_entries()
                .map(|entries| entries.into_iter().collect())
        })
        .transpose()
}

/// A JavaScript number as an unsigned 64-bit id: a whole number from 0 to
/// `Number.MAX_SAFE_INTEGER`. Negative values, fractions (`1.9` is not node
/// 1), NaN and Infinity give `None`.
fn whole_id(value: f64) -> Option<u64> {
    let whole = (0.0..=9_007_199_254_740_991.0).contains(&value) && value.fract() == 0.0;
    // reason: a whole number in [0, 2^53-1] converts to u64 exactly
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    whole.then_some(value as u64)
}

/// Validate a JavaScript number as a node ID (see [`whole_id`]).
pub(crate) fn validate_node_id(id: f64) -> Result<NodeId> {
    whole_id(id)
        .map(NodeId)
        .ok_or_else(|| NodeGrafeoError::InvalidArgument(format!("Invalid node ID: {id}")).into())
}

/// Validate a JavaScript number as an edge ID (see [`whole_id`]).
pub(crate) fn validate_edge_id(id: f64) -> Result<EdgeId> {
    whole_id(id)
        .map(EdgeId)
        .ok_or_else(|| NodeGrafeoError::InvalidArgument(format!("Invalid edge ID: {id}")).into())
}

/// Validate a JavaScript number as an epoch (see [`whole_id`]).
#[cfg(any(feature = "storage", feature = "cdc"))]
fn validate_epoch(epoch: f64) -> Result<grafeo_common::types::EpochId> {
    whole_id(epoch)
        .map(grafeo_common::types::EpochId::new)
        .ok_or_else(|| NodeGrafeoError::InvalidArgument(format!("Invalid epoch: {epoch}")).into())
}

/// Your connection to a Grafeo database.
/// The database every object of this binding shares: the database itself, and the
/// sessions, transactions, streams, graph handles and views it hands out.
///
/// The only ways to reach it check that it is open, so no call answers from a closed
/// database: each fails with `GRAFEO-T007` after `close()`, a getter as much as a query.
/// Only [`close`](Self::close) reaches a closed one, as a no-op.
pub(crate) struct SharedDb(Arc<RwLock<GrafeoDB>>);

impl SharedDb {
    pub(crate) fn new(db: GrafeoDB) -> Self {
        Self(Arc::new(RwLock::new(db)))
    }

    /// The open database; `GRAFEO-T007` once closed.
    pub(crate) fn read(
        &self,
    ) -> std::result::Result<parking_lot::RwLockReadGuard<'_, GrafeoDB>, NodeGrafeoError> {
        let db = self.0.read();
        if db.is_closed() {
            return Err(closed_error());
        }
        Ok(db)
    }

    /// The open database, alone (no statement runs beside it); `GRAFEO-T007` once closed.
    pub(crate) fn write(
        &self,
    ) -> std::result::Result<parking_lot::RwLockWriteGuard<'_, GrafeoDB>, NodeGrafeoError> {
        let db = self.0.write();
        if db.is_closed() {
            return Err(closed_error());
        }
        Ok(db)
    }

    /// `GRAFEO-T007` once closed, for a call that reaches the database only later.
    pub(crate) fn check(&self) -> std::result::Result<(), NodeGrafeoError> {
        self.read().map(drop)
    }

    /// Another handle on the same database, for an object it hands out or a task it
    /// starts; `GRAFEO-T007` once closed.
    pub(crate) fn share(&self) -> std::result::Result<Self, NodeGrafeoError> {
        self.check()?;
        Ok(Self(Arc::clone(&self.0)))
    }

    /// Closes the database: persists it and releases what it holds; a no-op once closed.
    pub(crate) fn close(&self) -> std::result::Result<(), NodeGrafeoError> {
        Ok(self.0.read().close()?)
    }
}

/// The error of a call on a closed database (`GRAFEO-T007`).
pub(crate) fn closed_error() -> NodeGrafeoError {
    grafeo_common::utils::error::Error::Transaction(
        grafeo_common::utils::error::TransactionError::DatabaseClosed,
    )
    .into()
}

/// Your connection to a Grafeo database.
#[napi(js_name = "GrafeoDB")]
pub struct JsGrafeoDB {
    inner: SharedDb,
}

/// Options for `getNodeEdges`.
#[napi(object)]
pub struct NodeEdgesOptions {
    /// `"out"` (default), `"in"` or `"both"`.
    pub direction: Option<String>,
    /// Only edges of these types (default: every type).
    pub edge_types: Option<Vec<String>>,
}

/// The direction and edge types of `getNodeEdges`, defaults filled in.
fn node_edges_options(
    options: Option<NodeEdgesOptions>,
) -> Result<(grafeo_engine::Direction, Vec<String>)> {
    let (direction, edge_types) = options.map_or((None, None), |options| {
        (options.direction, options.edge_types)
    });
    let direction = match direction.as_deref() {
        None | Some("out" | "outgoing") => grafeo_engine::Direction::Outgoing,
        Some("in" | "incoming") => grafeo_engine::Direction::Incoming,
        Some("both") => grafeo_engine::Direction::Both,
        Some(other) => {
            return Err(NodeGrafeoError::InvalidArgument(format!(
                "direction must be 'out', 'in' or 'both', not '{other}'"
            ))
            .into());
        }
    };
    Ok((direction, edge_types.unwrap_or_default()))
}

/// `[neighborId, edgeId]` pairs for JavaScript.
fn edge_pairs(edges: Vec<(NodeId, EdgeId)>) -> Vec<Vec<f64>> {
    edges
        .into_iter()
        .map(|(neighbor, edge)| vec![js_number(neighbor.as_u64()), js_number(edge.as_u64())])
        .collect()
}

/// When a database checkpoints by itself (`GrafeoDB.setCheckpointTriggers`).
#[napi(object)]
pub struct CheckpointTriggers {
    /// Checkpoint every this many milliseconds.
    pub interval_ms: Option<f64>,
    /// Checkpoint once the WAL holds this many bytes since the last
    /// checkpoint.
    pub wal_bytes: Option<f64>,
}

/// How the automatic checkpoints fare (`GrafeoDB.checkpointStatus`).
#[napi(object)]
pub struct CheckpointStatus {
    /// The interval trigger in milliseconds, absent when off.
    pub interval_ms: Option<f64>,
    /// The WAL size trigger in bytes, absent when off.
    pub wal_bytes: Option<f64>,
    /// When the last checkpoint of any kind finished (Unix seconds).
    pub last_checkpoint: Option<f64>,
    /// Automatic checkpoints that failed since the last that succeeded.
    pub failures: f64,
    /// The error of the last failed automatic checkpoint.
    pub last_error: Option<String>,
    /// When it failed (Unix seconds).
    pub last_failure: Option<f64>,
    /// Whether no automatic checkpoint can succeed until a reopen.
    pub stopped: bool,
}

/// `value` as a JavaScript number: exact up to `Number.MAX_SAFE_INTEGER`, at
/// which it stops.
fn js_number(value: u64) -> f64 {
    const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;
    #[allow(
        clippy::cast_precision_loss,
        reason = "clamped to 2^53 - 1, which an f64 holds exactly"
    )]
    let number = value.min(MAX_SAFE_INTEGER) as f64;
    number
}

/// A JavaScript number as a whole, positive count of `what`.
fn whole_count(value: f64, what: &str) -> Result<u64> {
    whole_id(value).ok_or_else(|| {
        NodeGrafeoError::InvalidArgument(format!("{what} must be a whole number: {value}")).into()
    })
}

/// Options for `GrafeoDB.create`.
#[napi(object)]
pub struct CreateOptions {
    /// Return the rows of every query without ORDER BY in random order
    /// (default `false`): a test option that finds code relying on a row
    /// order that is unspecified.
    pub shuffle_unordered: Option<bool>,
    /// Open a database whose WAL has damage before its end, which an open
    /// refuses, with the commits before the damage (default `false`); what
    /// it does not replay is kept in `<path>.wal.damaged`. For this open
    /// only.
    pub wal_salvage: Option<bool>,
    /// Keep the database's history for time-travel reads (`asOf`,
    /// `executeAsOf`): `'off'` (the default for a new database),
    /// `'forever'`, or a number of milliseconds, how far back it reaches. A
    /// database file stores it; leave it out to keep the stored one.
    #[napi(ts_type = "'off' | 'forever' | number")]
    pub history_retention: Option<Either<String, f64>>,
    /// How many milliseconds a query may run before it fails (30 000 by
    /// default); `null` or `Infinity` runs queries without a limit.
    #[napi(ts_type = "number | null")]
    pub query_timeout: Option<Either<f64, Null>>,
    /// How many bytes of WAL a checkpoint keeps at most for the next
    /// incremental backup (1 GiB by default). Past it, the oldest part goes
    /// and the next incremental backup fails, asking for a full backup. For
    /// this open only.
    pub wal_retention_limit: Option<i64>,
    /// How many bytes of WAL past the last checkpoint make the database
    /// checkpoint by itself, on a background thread: 256 MiB when left out,
    /// at least 1 MiB. `null` turns automatic checkpoints off: the WAL then
    /// grows until close or `walCheckpoint()`. For this open only.
    #[napi(ts_type = "number | null")]
    pub checkpoint_wal_size: Option<Either<i64, Null>>,
    /// The size a WAL file grows to before the log goes on in a new one:
    /// 64 MiB by default, from 1 MiB to 1 GiB. A checkpoint removes whole
    /// files and keeps one segment of free disk space for the WAL. For this
    /// open only.
    pub wal_segment_size: Option<i64>,
    /// How many bytes the database may hold: by default 75% of the memory
    /// the process may use (a container's limit included). A write past it
    /// throws `GRAFEO-S001` and changes nothing; reads keep working. An open
    /// never refuses for memory: when the file's data and a replayed WAL pass
    /// the memory limit, it opens and lists `MEMORY_LIMIT_PASSED` in
    /// `openWarnings()`; what reads load stays until close. A database file
    /// stores an explicit limit.
    pub memory_limit: Option<i64>,
    /// How many bytes one statement's sorts, joins and aggregates may hold,
    /// never more than `memoryLimit` (its default). Past it they spill to
    /// disk where they can, else the statement throws `GRAFEO-S001`. For
    /// this open only.
    pub query_memory_limit: Option<i64>,
    /// How many bytes the in-memory change log may hold: past it the oldest
    /// commits go. By default a sixteenth of `memoryLimit`, and never more
    /// than `memoryLimit`. For this open only.
    pub cdc_memory_limit: Option<i64>,
    /// How many bytes one path search may hold: everything a variable-length,
    /// shortest-path or RDF property path search holds at once (the nodes it
    /// visits, its queues and the paths it keeps), which counts against
    /// `queryMemoryLimit` too. By default a quarter of `memoryLimit`, at
    /// most 256 MiB, and never more than `memoryLimit`. A search over it
    /// throws `GRAFEO-S001`. For this open only.
    pub path_search_budget: Option<i64>,
    /// How many path expansions one statement's variable-length and
    /// shortest-path searches may make together: each edge they read to extend
    /// a path, and each node and edge they copy out of a path into a row. 100
    /// million by default; a statement over it throws `GRAFEO-Q009`. For this
    /// open only.
    pub path_expansion_limit: Option<i64>,
    /// How many bytes a statement's text may have; the values passed as
    /// parameters do not count. 16 MiB by default; a longer statement throws
    /// `GRAFEO-Q002`. For this open only.
    pub max_query_length: Option<i64>,
    /// How many bytes one name in a statement may have, as written between its
    /// delimiters (string literals and IRIs are not names). 16 KiB by default; a
    /// statement with a longer name throws `GRAFEO-Q002`. For this open only.
    pub max_identifier_length: Option<i64>,
    /// How many bytes of replaced data an open transaction's snapshot may
    /// keep: what the commits since it began replaced that it can still read. By
    /// default a quarter of `memoryLimit`, at least 1 MiB; below 1 MiB the open
    /// throws. Past it the transaction's next call throws the retryable
    /// `GRAFEO-T012` and rolls it back. For this open only.
    pub snapshot_retention_limit: Option<i64>,
    /// How many bytes of replaced data the history window may keep: once the
    /// commits since its start replaced more, the start moves forward,
    /// whichever of time or bytes comes first, and a read before it is
    /// refused. No limit by default; zero throws at the open. Not stored with
    /// the database: pass it at every open.
    pub history_retention_limit: Option<i64>,
    /// How many bytes may spill to disk (0: nothing spills), half the spill
    /// volume's free space by default. An in-memory database spills
    /// nothing. For this open only.
    pub spill_limit: Option<i64>,
    /// Lift the spill limit (default `false`); it wins over `spillLimit`.
    /// For this open only.
    pub unlimited_spill: Option<bool>,
    /// How many bytes of plans the database keeps for repeated statements,
    /// by a deep estimate of what each plan holds; 0 keeps none, so every
    /// statement plans. By default a sixty-fourth of `memoryLimit`, from
    /// 4 MiB to 64 MiB; never more than `memoryLimit`.
    /// `memoryUsage().caches.planCacheLimitBytes` reads it back. For this
    /// open only.
    pub plan_cache_limit: Option<i64>,
}

/// The memory settings of `options`, on `config`.
fn memory_settings(mut config: Config, options: &CreateOptions) -> Result<Config> {
    let positive = |bytes: i64, what: &str| -> Result<usize> {
        usize::try_from(size_option(bytes, what)?)
            .ok()
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| {
                NodeGrafeoError::InvalidArgument(format!(
                    "{what} must be a positive number of bytes: {bytes}"
                ))
                .into()
            })
    };
    if let Some(bytes) = options.memory_limit {
        config = config.with_memory_limit(positive(bytes, "memoryLimit")?);
    }
    if let Some(bytes) = options.query_memory_limit {
        config = config.with_query_memory_limit(positive(bytes, "queryMemoryLimit")?);
    }
    if let Some(bytes) = options.cdc_memory_limit {
        let bytes = positive(bytes, "cdcMemoryLimit")?;
        #[cfg(feature = "cdc")]
        {
            config = config.with_cdc_memory_limit(bytes);
        }
        #[cfg(not(feature = "cdc"))]
        return Err(NodeGrafeoError::InvalidArgument(format!(
            "cdcMemoryLimit={bytes} needs the cdc feature, which this build lacks"
        ))
        .into());
    }
    if let Some(bytes) = options.path_search_budget {
        config = config.with_path_search_budget(positive(bytes, "pathSearchBudget")?);
    }
    if let Some(expansions) = options.path_expansion_limit {
        let limit = u64::try_from(expansions)
            .ok()
            .filter(|expansions| *expansions > 0)
            .ok_or_else(|| {
                NodeGrafeoError::InvalidArgument(format!(
                    "pathExpansionLimit must be a positive number: {expansions}"
                ))
            })?;
        config = config.with_path_expansion_limit(limit);
    }
    if let Some(bytes) = options.max_query_length {
        config = config.with_max_query_length(positive(bytes, "maxQueryLength")?);
    }
    if let Some(bytes) = options.max_identifier_length {
        config = config.with_max_identifier_length(positive(bytes, "maxIdentifierLength")?);
    }
    if let Some(bytes) = options.snapshot_retention_limit {
        config =
            config.with_snapshot_retention_limit(size_option(bytes, "snapshotRetentionLimit")?);
    }
    if let Some(bytes) = options.history_retention_limit {
        config = config.with_history_retention_limit(size_option(bytes, "historyRetentionLimit")?);
    }
    if options.unlimited_spill.unwrap_or(false) {
        config = config.with_unlimited_spill();
    } else if let Some(bytes) = options.spill_limit {
        config = config.with_spill_limit(size_option(bytes, "spillLimit")?);
    }
    if let Some(bytes) = options.plan_cache_limit {
        // Past the platform's size, the bound is the memory budget anyway.
        let bytes = usize::try_from(size_option(bytes, "planCacheLimit")?).unwrap_or(usize::MAX);
        config = config.with_plan_cache_limit(bytes);
    }
    Ok(config)
}

/// `value` with each object key in camelCase, as the rest of the API names fields:
/// `limit_bytes` becomes `limitBytes`.
fn camel_case_keys(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => serde_json::Value::Object(
            map.into_iter()
                .map(|(key, value)| {
                    let mut camel = String::with_capacity(key.len());
                    let mut upper = false;
                    for c in key.chars() {
                        if c == '_' {
                            upper = true;
                        } else if upper {
                            camel.extend(c.to_uppercase());
                            upper = false;
                        } else {
                            camel.push(c);
                        }
                    }
                    (camel, camel_case_keys(value))
                })
                .collect(),
        ),
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(camel_case_keys).collect())
        }
        other => other,
    }
}

/// A size in bytes from the option `what`: an error for a negative number.
fn size_option(bytes: i64, what: &str) -> Result<u64> {
    u64::try_from(bytes).map_err(|_| {
        NodeGrafeoError::InvalidArgument(format!(
            "{what} must be a number of bytes, not negative: {bytes}"
        ))
        .into()
    })
}

/// The query timeout `options.queryTimeout` sets: `None` for `null` or
/// `Infinity` (no limit), an error for a number of milliseconds that is not
/// positive.
fn query_timeout(value: Either<f64, Null>) -> Result<Option<std::time::Duration>> {
    match value {
        Either::B(_) => Ok(None),
        Either::A(millis) if millis == f64::INFINITY => Ok(None),
        Either::A(millis) => std::time::Duration::try_from_secs_f64(millis / 1000.0)
            .ok()
            .filter(|timeout| !timeout.is_zero())
            .map(Some)
            .ok_or_else(|| {
                NodeGrafeoError::InvalidArgument(format!(
                    "queryTimeout must be a positive number of milliseconds, null or Infinity: {millis}"
                ))
                .into()
            }),
    }
}

#[napi]
impl JsGrafeoDB {
    /// Create a database. Pass a path for persistence, or omit for in-memory.
    ///
    /// `options.shuffleUnordered` returns the rows of every query without
    /// ORDER BY in random order: for tests, to find code that relies on a row
    /// order that is unspecified. `options.walSalvage` opens a database whose
    /// WAL is damaged with the commits before the damage.
    /// `options.queryTimeout` sets how many milliseconds a query may run
    /// (`null` for no limit).
    #[napi(factory)]
    pub fn create(path: Option<String>, options: Option<CreateOptions>) -> Result<Self> {
        let config = match path {
            Some(p) => Config::persistent(p),
            None => Config::in_memory(),
        };
        let shuffle_unordered = options
            .as_ref()
            .and_then(|options| options.shuffle_unordered)
            .unwrap_or(false);
        let mut config = config.with_shuffle_unordered(shuffle_unordered);
        if let Some(options) = &options {
            config = memory_settings(config, options)?;
        }
        let (
            wal_salvage,
            history_retention,
            timeout,
            wal_retention_limit,
            checkpoint_wal_size,
            wal_segment_size,
        ) = options.map_or((None, None, None, None, None, None), |options| {
            (
                options.wal_salvage,
                options.history_retention,
                options.query_timeout,
                options.wal_retention_limit,
                options.checkpoint_wal_size,
                options.wal_segment_size,
            )
        });
        if wal_salvage.unwrap_or(false) {
            config = config.with_wal_salvage();
        }
        if let Some(timeout) = timeout {
            config = match query_timeout(timeout)? {
                Some(timeout) => config.with_query_timeout(timeout),
                None => config.without_query_timeout(),
            };
        }
        if let Some(retention) = history_retention {
            config =
                config.with_history_retention(crate::time_travel::history_retention(retention)?);
        }
        if let Some(bytes) = wal_retention_limit {
            config = config.with_wal_retention_limit(size_option(bytes, "walRetentionLimit")?);
        }
        match checkpoint_wal_size {
            Some(Either::A(bytes)) => {
                config = config.with_checkpoint_wal_size(size_option(bytes, "checkpointWalSize")?);
            }
            Some(Either::B(_)) => config = config.without_checkpoint_wal_size(),
            None => {}
        }
        if let Some(bytes) = wal_segment_size {
            config = config.with_wal_segment_size(size_option(bytes, "walSegmentSize")?);
        }
        let db = GrafeoDB::with_config(config).map_err(NodeGrafeoError::from)?;
        Ok(Self {
            inner: SharedDb::new(db),
        })
    }

    /// Open an existing database at the given path.
    #[napi(factory)]
    pub fn open(path: String) -> Result<Self> {
        let config = Config::persistent(path);
        let db = GrafeoDB::with_config(config).map_err(NodeGrafeoError::from)?;
        Ok(Self {
            inner: SharedDb::new(db),
        })
    }

    /// Open an existing database in read-only mode.
    ///
    /// Uses a shared file lock, so multiple processes can read the same
    /// database file concurrently. Mutations will throw an error. A database
    /// written by 0.5.x (a file, or a WAL directory) is read in place and not
    /// migrated.
    #[napi(factory)]
    pub fn open_read_only(path: String) -> Result<Self> {
        let config = Config::read_only(path);
        let db = GrafeoDB::with_config(config).map_err(NodeGrafeoError::from)?;
        Ok(Self {
            inner: SharedDb::new(db),
        })
    }

    /// Shared implementation for all language-specific execute methods.
    async fn execute_language_impl(
        &self,
        language: &'static str,
        query: String,
        params: Option<types::Params>,
    ) -> Result<QueryResult> {
        let params = params.map(types::Params::into_map).transpose()?;
        let db = self.inner.share()?;
        let result = tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            execute_language_query(&db, &query, language, params)
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))??;

        Ok(js_result(result))
    }

    /// The epoch of the last commit, as a `bigint`: a point for `asOf`.
    #[napi(js_name = "currentEpoch")]
    pub fn current_epoch(&self) -> Result<BigInt> {
        Ok(crate::time_travel::epoch_bigint(
            self.inner.read()?.current_epoch(),
        ))
    }

    /// A read-only view of the database as it was at `point`: a `bigint`
    /// (an epoch), a `Date` (the state the last commit at or before it
    /// left) or `{ ago: milliseconds }`. A `number` is a `TypeError`. It
    /// keeps the history it reads while open: `close()` it when done.
    ///
    /// Throws for a point before the history the database keeps (see
    /// `historyRetention`).
    #[napi(
        js_name = "asOf",
        ts_args_type = "point: bigint | Date | { ago: number }",
        ts_return_type = "AsOfView"
    )]
    pub fn as_of(&self, env: Env, point: Unknown<'_>) -> Result<crate::time_travel::JsAsOfView> {
        let point = crate::time_travel::time_point(env, point)?;
        let view = self
            .inner
            .read()?
            .as_of(point)
            .map_err(NodeGrafeoError::from)?;
        Ok(crate::time_travel::JsAsOfView::new(
            self.inner.share()?,
            view,
        ))
    }

    /// Runs a GQL query as the database was at `point` (as `asOf` reads
    /// it). Returns a Promise<QueryResult>.
    #[napi(
        js_name = "executeAsOf",
        ts_args_type = "query: string, point: bigint | Date | { ago: number }, params?: Record<string, unknown> | undefined | null",
        ts_return_type = "Promise<QueryResult>"
    )]
    pub fn execute_as_of(
        &self,
        env: Env,
        query: String,
        point: Unknown<'_>,
        params: Option<types::Params>,
    ) -> Result<AsyncTask<crate::time_travel::ExecuteAsOf>> {
        let point = crate::time_travel::time_point(env, point)?;
        Ok(AsyncTask::new(crate::time_travel::ExecuteAsOf {
            db: self.inner.share()?,
            query,
            point,
            params,
        }))
    }

    /// The epoch a read as of `point` reads at (see `asOf`), as a `bigint`.
    #[napi(
        js_name = "epochAsOf",
        ts_args_type = "point: bigint | Date | { ago: number }"
    )]
    pub fn epoch_as_of(&self, env: Env, point: Unknown<'_>) -> Result<BigInt> {
        let point = crate::time_travel::time_point(env, point)?;
        let epoch = self
            .inner
            .read()?
            .epoch_as_of(point)
            .map_err(NodeGrafeoError::from)?;
        Ok(crate::time_travel::epoch_bigint(epoch))
    }

    /// Execute a GQL query. Returns a Promise<QueryResult>.
    #[napi]
    pub async fn execute(
        &self,
        query: String,
        #[napi(ts_arg_type = "any | undefined | null")] params: Option<types::Params>,
    ) -> Result<QueryResult> {
        self.execute_language_impl("gql", query, params).await
    }

    /// Runs a read-only GQL query and returns an async cursor.
    ///
    /// The returned `ResultStream` yields one row at a time via `await
    /// stream.next()`. Memory stays bounded regardless of result-set size.
    ///
    /// Rejects mutations (INSERT / DELETE / SET), EXPLAIN / PROFILE,
    /// SESSION / SCHEMA commands, and queries that require push-based
    /// operators (ORDER BY, aggregate, DISTINCT). Use `execute()` for those.
    ///
    /// **Stability:** experimental. Parameterized streaming queries are not
    /// yet supported.
    #[napi(js_name = "executeStream")]
    pub async fn execute_stream(&self, query: String) -> Result<crate::stream::JsResultStream> {
        let db_arc = self.inner.share()?;
        let keepalive = self.inner.share()?;
        let stream = tokio::task::spawn_blocking(move || {
            let db = db_arc.read()?;
            db.execute_streaming(&query).map_err(NodeGrafeoError::from)
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))??;
        Ok(crate::stream::JsResultStream::new(keepalive, stream))
    }

    /// Create a node with labels and optional properties.
    #[napi(js_name = "createNode")]
    pub fn create_node(
        &self,
        env: Env,
        labels: Vec<String>,
        properties: Option<Object<'_>>,
    ) -> Result<JsNode> {
        let db = self.inner.read()?;
        let label_refs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();

        let id = if let Some(props_obj) = properties {
            db.create_node_with_props(&label_refs, object_properties(env, &props_obj)?)
                .map_err(NodeGrafeoError::from)?
        } else {
            db.create_node(&label_refs).map_err(NodeGrafeoError::from)?
        };

        fetch_node(&db, id)
    }

    /// Create an edge between two nodes.
    #[napi(js_name = "createEdge")]
    pub fn create_edge(
        &self,
        env: Env,
        source_id: f64,
        target_id: f64,
        edge_type: String,
        properties: Option<Object<'_>>,
    ) -> Result<JsEdge> {
        let db = self.inner.read()?;
        let src = validate_node_id(source_id)?;
        let dst = validate_node_id(target_id)?;

        let id = if let Some(props_obj) = properties {
            db.create_edge_with_props(src, dst, &edge_type, object_properties(env, &props_obj)?)
                .map_err(NodeGrafeoError::from)?
        } else {
            db.create_edge(src, dst, &edge_type)
                .map_err(NodeGrafeoError::from)?
        };

        fetch_edge(&db, id)
    }

    /// Get a node by ID.
    #[napi(js_name = "getNode")]
    pub fn get_node(&self, id: f64) -> Result<Option<JsNode>> {
        let node_id = validate_node_id(id)?;
        let db = self.inner.read()?;
        let node = db.get_node(node_id).map_err(NodeGrafeoError::from)?;
        Ok(node.map(|node| {
            let labels: Vec<String> = node.labels.iter().map(|s| s.to_string()).collect();
            let properties = node.properties.into_iter().collect();
            JsNode::new(node_id, labels, properties)
        }))
    }

    /// The edges of a node as `[neighborId, edgeId]` pairs, without a query:
    /// `options.direction` is `"out"` (default), `"in"` or `"both"` (which
    /// lists a self-loop once), and `options.edgeTypes` keeps only those
    /// types. Committed edges; none for a node that does not exist.
    #[napi(js_name = "getNodeEdges")]
    pub fn get_node_edges(
        &self,
        id: f64,
        options: Option<NodeEdgesOptions>,
    ) -> Result<Vec<Vec<f64>>> {
        let node_id = validate_node_id(id)?;
        let (direction, edge_types) = node_edges_options(options)?;
        let edge_types: Vec<&str> = edge_types.iter().map(String::as_str).collect();
        let db = self.inner.read()?;
        Ok(edge_pairs(
            db.get_node_edges(node_id, direction, &edge_types)
                .map_err(NodeGrafeoError::from)?,
        ))
    }

    /// Get an edge by ID.
    #[napi(js_name = "getEdge")]
    pub fn get_edge(&self, id: f64) -> Result<Option<JsEdge>> {
        let edge_id = validate_edge_id(id)?;
        let db = self.inner.read()?;
        let edge = db.get_edge(edge_id).map_err(NodeGrafeoError::from)?;
        Ok(edge.map(|edge| {
            let properties = edge.properties.into_iter().collect();
            JsEdge::new(
                edge_id,
                edge.edge_type.to_string(),
                edge.src,
                edge.dst,
                properties,
            )
        }))
    }

    /// Delete a node by ID. Returns true if the node existed.
    #[napi(js_name = "deleteNode")]
    pub fn delete_node(&self, id: f64) -> Result<bool> {
        let node_id = validate_node_id(id)?;
        let db = self.inner.read()?;
        Ok(db.delete_node(node_id).map_err(NodeGrafeoError::from)?)
    }

    /// Delete a node with all its edges, as `DETACH DELETE` does. Returns
    /// true if the node existed; the node and its edges are one change.
    #[napi(js_name = "detachDeleteNode")]
    pub fn detach_delete_node(&self, id: f64) -> Result<bool> {
        let node_id = validate_node_id(id)?;
        let db = self.inner.read()?;
        Ok(db
            .detach_delete_node(node_id)
            .map_err(NodeGrafeoError::from)?)
    }

    /// Delete an edge by ID. Returns true if the edge existed.
    #[napi(js_name = "deleteEdge")]
    pub fn delete_edge(&self, id: f64) -> Result<bool> {
        let edge_id = validate_edge_id(id)?;
        let db = self.inner.read()?;
        Ok(db.delete_edge(edge_id).map_err(NodeGrafeoError::from)?)
    }

    /// Set a property on a node.
    #[napi(js_name = "setNodeProperty")]
    pub fn set_node_property(
        &self,
        env: Env,
        id: f64,
        key: String,
        value: Unknown<'_>,
    ) -> Result<()> {
        let node_id = validate_node_id(id)?;
        let db = self.inner.read()?;
        let val = types::js_to_named_value(env, value, "property", &key)?;
        db.set_node_property(node_id, &key, val)
            .map_err(NodeGrafeoError::from)?;
        Ok(())
    }

    /// Set a property on an edge.
    #[napi(js_name = "setEdgeProperty")]
    pub fn set_edge_property(
        &self,
        env: Env,
        id: f64,
        key: String,
        value: Unknown<'_>,
    ) -> Result<()> {
        let edge_id = validate_edge_id(id)?;
        let db = self.inner.read()?;
        let val = types::js_to_named_value(env, value, "property", &key)?;
        db.set_edge_property(edge_id, &key, val)
            .map_err(NodeGrafeoError::from)?;
        Ok(())
    }

    /// Get the number of nodes.
    #[napi(js_name = "nodeCount")]
    pub fn node_count(&self) -> Result<u32> {
        let count = self
            .inner
            .read()?
            .node_count()
            .map_err(NodeGrafeoError::from)?;
        // reason: WASM targets use 32-bit usize; on 64-bit, graphs with >4B nodes are unrealistic
        #[allow(clippy::cast_possible_truncation)]
        let count = count as u32;
        Ok(count)
    }

    /// Get the number of edges.
    #[napi(js_name = "edgeCount")]
    pub fn edge_count(&self) -> Result<u32> {
        let count = self
            .inner
            .read()?
            .edge_count()
            .map_err(NodeGrafeoError::from)?;
        // reason: WASM targets use 32-bit usize; on 64-bit, graphs with >4B edges are unrealistic
        #[allow(clippy::cast_possible_truncation)]
        let count = count as u32;
        Ok(count)
    }

    /// Begin a transaction with an optional isolation level.
    ///
    /// Isolation levels: "read_committed", "snapshot" (default), "serializable" (refused for now:
    /// snapshot isolation is the strongest level until queries record their reads).
    #[napi(js_name = "beginTransaction")]
    pub fn begin_transaction(&self, isolation_level: Option<String>) -> Result<Transaction> {
        Transaction::new(self.inner.share()?, isolation_level.as_deref())
    }

    /// Open a session whose limits bind every statement run through it: its
    /// `execute` methods, its transactions and its streams.
    ///
    /// `readOnly: true` refuses writes. `externalAccess: false` refuses every
    /// statement that reads or writes outside the database (`LOAD DATA`,
    /// `LOAD CSV`, the load procedures, SPARQL `LOAD`) before any file is
    /// opened, with an error of GQLSTATUS class 42 that names external
    /// access. The two are independent: `readOnly: true` keeps file access
    /// unless `externalAccess: false` is passed too. With no options the
    /// session runs as `db.execute` does. An unknown option is an error.
    #[napi(ts_args_type = "options?: { readOnly?: boolean; externalAccess?: boolean }")]
    pub fn session(&self, options: Option<Object<'_>>) -> Result<crate::session::JsSession> {
        crate::session::JsSession::open(self.inner.share()?, options.as_ref())
    }

    /// Create a vector similarity index on a node property.
    #[napi(js_name = "createVectorIndex")]
    #[allow(clippy::too_many_arguments)]
    pub async fn create_vector_index(
        &self,
        label: String,
        property: String,
        dimensions: Option<u32>,
        metric: Option<String>,
        m: Option<u32>,
        ef_construction: Option<u32>,
        quantization: Option<String>,
    ) -> Result<()> {
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            db.create_vector_index(
                &label,
                &property,
                dimensions.map(|d| d as usize),
                metric.as_deref(),
                m.map(|v| v as usize),
                ef_construction.map(|v| v as usize),
                quantization.as_deref(),
            )
            .map_err(NodeGrafeoError::from)
            .map_err(napi::Error::from)
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }

    /// Bulk-insert nodes with vector properties.
    #[napi(js_name = "batchCreateNodes")]
    // reason: f64->f32 is intentional: HNSW index uses f32 vectors
    #[allow(clippy::cast_possible_truncation)]
    pub async fn batch_create_nodes(
        &self,
        label: String,
        property: String,
        vectors: Vec<Vec<f64>>,
    ) -> Result<Vec<f64>> {
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            let vecs_f32: Vec<Vec<f32>> = vectors
                .into_iter()
                .map(|v| v.into_iter().map(|x| x as f32).collect())
                .collect();
            let ids = db
                .batch_create_nodes(&label, &property, vecs_f32)
                .map_err(NodeGrafeoError::from)?;
            Ok(ids
                .into_iter()
                .map(|id| id.as_u64() as f64)
                .collect::<Vec<f64>>())
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }

    /// Remove a property from a node. Returns true if the property existed.
    #[napi(js_name = "removeNodeProperty")]
    pub fn remove_node_property(&self, id: f64, key: String) -> Result<bool> {
        let node_id = validate_node_id(id)?;
        let db = self.inner.read()?;
        Ok(db
            .remove_node_property(node_id, &key)
            .map_err(NodeGrafeoError::from)?)
    }

    /// Remove a property from an edge. Returns true if the property existed.
    #[napi(js_name = "removeEdgeProperty")]
    pub fn remove_edge_property(&self, id: f64, key: String) -> Result<bool> {
        let edge_id = validate_edge_id(id)?;
        let db = self.inner.read()?;
        Ok(db
            .remove_edge_property(edge_id, &key)
            .map_err(NodeGrafeoError::from)?)
    }

    /// Add a label to an existing node. Returns true if the label was added.
    #[napi(js_name = "addNodeLabel")]
    pub fn add_node_label(&self, id: f64, label: String) -> Result<bool> {
        let node_id = validate_node_id(id)?;
        let db = self.inner.read()?;
        Ok(db
            .add_node_label(node_id, &label)
            .map_err(NodeGrafeoError::from)?)
    }

    /// Remove a label from a node. Returns true if the label was removed.
    #[napi(js_name = "removeNodeLabel")]
    pub fn remove_node_label(&self, id: f64, label: String) -> Result<bool> {
        let node_id = validate_node_id(id)?;
        let db = self.inner.read()?;
        Ok(db
            .remove_node_label(node_id, &label)
            .map_err(NodeGrafeoError::from)?)
    }

    /// Get all labels for a node. Returns null if the node doesn't exist.
    #[napi(js_name = "getNodeLabels")]
    pub fn get_node_labels(&self, id: f64) -> Result<Option<Vec<String>>> {
        let node_id = validate_node_id(id)?;
        let db = self.inner.read()?;
        Ok(db.get_node_labels(node_id).map_err(NodeGrafeoError::from)?)
    }

    /// The bytes the database holds, as its accounts count them, and the
    /// limits it holds to: `totalBytes`, `limitBytes` (the memory limit),
    /// `queryLimitBytes` (what one statement may hold), the parts, and
    /// `spill` (`limitBytes` is `null` for no limit).
    ///
    /// # Stability: Experimental
    ///
    /// The call is stable; the keys and what each one counts follow the
    /// storage engine and may change in any release.
    #[napi(js_name = "memoryUsage", ts_return_type = "MemoryUsage")]
    pub fn memory_usage(&self) -> Result<serde_json::Value> {
        let usage = self.inner.read()?.memory_usage();
        let value =
            serde_json::to_value(&usage).map_err(|e| NodeGrafeoError::Database(e.to_string()))?;
        Ok(camel_case_keys(value))
    }

    /// What the open had to say: `{ code, message, context }` for each,
    /// `MEMORY_LIMIT_PASSED` when the file's data and a replayed WAL pass the
    /// memory limit (an open never refuses for memory; what reads load stays
    /// until close),
    /// `MEMORY_DETECTION_FALLBACK`, `GRAPH_TYPE_NOT_BOUND`,
    /// `DELETED_EDGES_LEFT_OUT` (a file of 0.6.3 or earlier held deleted edges
    /// in part, and the open repaired them), `DAMAGED_STATISTICS` (counts or
    /// value ranges in the file are damaged; the data is whole) and
    /// `UNREADABLE_CURSOR` (a salvaging open could not read a cursor of the WAL;
    /// the log moved past it). Empty for a clean open.
    #[napi(js_name = "openWarnings", ts_return_type = "Array<OpenWarning>")]
    pub fn open_warnings(&self) -> Result<serde_json::Value> {
        let warnings = self
            .inner
            .read()?
            .open_warnings()
            .iter()
            .map(|warning| {
                let context = match warning {
                    grafeo_engine::admin::OpenWarning::GraphTypeScope { context, .. } => {
                        context.clone()
                    }
                    _ => None,
                };
                serde_json::json!({
                    "code": warning.code(),
                    "message": warning.to_string(),
                    "context": context,
                })
            })
            .collect();
        Ok(serde_json::Value::Array(warnings))
    }

    /// Returns high-level database information as a JSON object.
    #[napi]
    pub fn info(&self) -> Result<serde_json::Value> {
        let db = self.inner.read()?;
        let info = db.info().map_err(NodeGrafeoError::from)?;
        serde_json::to_value(&info).map_err(|e| NodeGrafeoError::Database(e.to_string()).into())
    }

    /// Returns schema information as a JSON object: `{ mode: 'lpg', labels,
    /// edge_types, property_keys }`, each label and edge type with its count
    /// and properties, each edge type with the labels it connects.
    #[napi]
    pub fn schema(&self) -> Result<serde_json::Value> {
        let db = self.inner.read()?;
        let schema = db.schema().map_err(NodeGrafeoError::from)?;
        serde_json::to_value(&schema).map_err(|e| NodeGrafeoError::Database(e.to_string()).into())
    }

    /// Returns the Grafeo engine version string.
    #[napi]
    pub fn version(&self) -> Result<String> {
        self.inner.check()?;
        Ok(env!("CARGO_PKG_VERSION").to_string())
    }

    /// Clear all cached query plans.
    ///
    /// Forces re-parsing and re-optimization on next execution.
    /// Called automatically after DDL operations, but can be invoked manually.
    #[napi(js_name = "clearPlanCache")]
    pub fn clear_plan_cache(&self) -> Result<()> {
        self.inner.read()?.clear_plan_cache();
        Ok(())
    }

    /// Sets when the database checkpoints by itself: every
    /// `triggers.intervalMs` milliseconds, and once the WAL holds
    /// `triggers.walBytes` bytes since the last checkpoint. Leave both out to
    /// turn automatic checkpoints off. For this open only.
    /// A file database opens with a WAL size of 256 MiB (at least 1 MiB) and no interval.
    /// Throws for a database in memory or opened read-only, and for zero.
    #[napi(js_name = "setCheckpointTriggers")]
    pub fn set_checkpoint_triggers(&self, triggers: CheckpointTriggers) -> Result<()> {
        let mut set = grafeo_engine::admin::CheckpointTriggers::none();
        if let Some(ms) = triggers.interval_ms {
            set = set.with_interval(std::time::Duration::from_millis(whole_count(
                ms,
                "intervalMs",
            )?));
        }
        if let Some(bytes) = triggers.wal_bytes {
            set = set.with_wal_bytes(whole_count(bytes, "walBytes")?);
        }
        let db = self.inner.read()?;
        db.set_checkpoint_triggers(set)
            .map_err(NodeGrafeoError::from)
            .map_err(napi::Error::from)
    }

    /// How the automatic checkpoints fare: the triggers, the last checkpoint,
    /// and the automatic ones that failed since the last that succeeded.
    #[napi(js_name = "checkpointStatus")]
    pub fn checkpoint_status(&self) -> Result<CheckpointStatus> {
        let status = self.inner.read()?.checkpoint_status();
        let number = js_number;
        Ok(CheckpointStatus {
            interval_ms: status
                .triggers
                .interval
                .map(|interval| interval.as_secs_f64() * 1000.0),
            wal_bytes: status.triggers.wal_bytes.map(number),
            last_checkpoint: status.last_checkpoint.map(number),
            failures: number(status.failures),
            last_error: status.last_error,
            last_failure: status.last_failure.map(number),
            stopped: status.stopped,
        })
    }

    /// Forces a WAL checkpoint.
    ///
    /// Flushes all pending WAL records to the main storage.
    #[napi(js_name = "walCheckpoint")]
    pub fn wal_checkpoint(&self) -> Result<()> {
        let db = self.inner.read()?;
        db.wal_checkpoint()
            .map_err(NodeGrafeoError::from)
            .map_err(napi::Error::from)
    }

    /// Close the database.
    #[napi]
    pub fn close(&self) -> Result<()> {
        Ok(self.inner.close()?)
    }

    // ── Schema context ───────────────────────────────────────────────────

    /// Sets the current schema for subsequent `execute()` calls.
    ///
    /// Equivalent to running `SESSION SET SCHEMA <name>` but persists across
    /// calls. Use `resetSchema()` to clear it.
    #[napi(js_name = "setSchema")]
    pub fn set_schema(&self, name: String) -> napi::Result<()> {
        self.inner
            .read()?
            .set_current_schema(Some(&name))
            .map_err(|e| napi::Error::from(NodeGrafeoError::from(e)))
    }

    /// Clears the current schema context.
    ///
    /// Subsequent `execute()` calls will use the default (no-schema) namespace.
    #[napi(js_name = "resetSchema")]
    pub fn reset_schema(&self) -> Result<()> {
        let _ = self.inner.read()?.set_current_schema(None);
        Ok(())
    }

    /// Returns the current schema name, or `null` if no schema is set.
    #[napi(js_name = "currentSchema")]
    pub fn current_schema(&self) -> Result<Option<String>> {
        Ok(self.inner.read()?.current_schema())
    }

    // ── Graph projections ───────────────────────────────────────────────

    /// Creates a named graph projection. Returns `true` if created, `false`
    /// if a projection with that name already exists.
    ///
    /// A projection is a read-only, filtered view of the graph selected when
    /// it is created (the default graph when none is selected). Only nodes
    /// with matching labels and edges with matching types are visible.
    /// Throws if the selected graph no longer exists.
    #[napi(js_name = "createProjection")]
    pub fn create_projection(
        &self,
        name: String,
        node_labels: Option<Vec<String>>,
        edge_types: Option<Vec<String>>,
    ) -> Result<bool> {
        use grafeo_core::graph::ProjectionSpec;

        let mut spec = ProjectionSpec::new();
        if let Some(labels) = node_labels.filter(|l| !l.is_empty()) {
            spec = spec.with_node_labels(labels);
        }
        if let Some(types) = edge_types.filter(|t| !t.is_empty()) {
            spec = spec.with_edge_types(types);
        }
        Ok(self
            .inner
            .read()?
            .create_projection(name, spec)
            .map_err(NodeGrafeoError::from)?)
    }

    /// Drops a named graph projection. Returns `true` if it existed.
    #[napi(js_name = "dropProjection")]
    pub fn drop_projection(&self, name: String) -> Result<bool> {
        Ok(self.inner.read()?.drop_projection(&name))
    }

    /// Returns the names of all graph projections.
    #[napi(js_name = "listProjections")]
    pub fn list_projections(&self) -> Result<Vec<String>> {
        Ok(self.inner.read()?.list_projections())
    }
}

// Vector-index methods live in a separate impl block so the entire block can
// be conditionally compiled.  napi-rs generates callback registrations for
// every method inside a `#[napi]` impl, so a per-method `#[cfg]` doesn't work.
#[cfg(feature = "vector-index")]
#[napi]
impl JsGrafeoDB {
    /// Search for the k nearest neighbors of a query vector.
    ///
    /// Returns an array of [nodeId, distance] pairs sorted by distance
    /// ascending (lower = more similar). The distance scale depends on
    /// the metric configured at index creation.
    ///
    /// Needs the `vector-index` feature (in the default and `full` builds).
    #[napi(js_name = "vectorSearch")]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "f64 to f32 is intended: the HNSW index holds f32 vectors"
    )]
    pub async fn vector_search(
        &self,
        label: String,
        property: String,
        query: Vec<f64>,
        k: u32,
        ef: Option<u32>,
        #[napi(ts_arg_type = "Record<string, any> | undefined | null")] filters: Option<
            types::Properties,
        >,
    ) -> Result<Vec<Vec<f64>>> {
        let filter_map = convert_json_filters(filters)?;
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            let query_f32: Vec<f32> = query.iter().map(|&v| v as f32).collect();
            let results = db
                .vector_search(
                    &label,
                    &property,
                    &query_f32,
                    k as usize,
                    ef.map(|v| v as usize),
                    filter_map.as_ref(),
                )
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)?;
            // Return as [[nodeId, distance], ...] since napi doesn't have tuples
            Ok(results
                .into_iter()
                .map(|(id, dist)| vec![id.as_u64() as f64, dist as f64])
                .collect::<Vec<Vec<f64>>>())
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }

    /// Drop a vector index for the given label and property.
    /// Returns true if the index existed and was removed.
    #[napi(js_name = "dropVectorIndex")]
    pub async fn drop_vector_index(&self, label: String, property: String) -> Result<bool> {
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            db.drop_vector_index(&label, &property)
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }

    /// Rebuild a vector index by rescanning all matching nodes.
    /// Preserves the original index configuration.
    ///
    /// Note: Vector indexes auto-sync when you call setNodeProperty(),
    /// batchCreateNodes(), or batchCreateNodesWithProps() with vector data.
    /// You only need this after non-standard data imports or to compact
    /// the index after many deletions.
    #[napi(js_name = "rebuildVectorIndex")]
    pub async fn rebuild_vector_index(&self, label: String, property: String) -> Result<()> {
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            db.rebuild_vector_index(&label, &property)
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }

    /// Batch search for nearest neighbors of multiple query vectors.
    // reason: f64->f32 is intentional: HNSW index uses f32 vectors
    #[allow(clippy::cast_possible_truncation)]
    #[napi(js_name = "batchVectorSearch")]
    pub async fn batch_vector_search(
        &self,
        label: String,
        property: String,
        queries: Vec<Vec<f64>>,
        k: u32,
        ef: Option<u32>,
        #[napi(ts_arg_type = "Record<string, any> | undefined | null")] filters: Option<
            types::Properties,
        >,
    ) -> Result<Vec<Vec<Vec<f64>>>> {
        let filter_map = convert_json_filters(filters)?;
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            let queries_f32: Vec<Vec<f32>> = queries
                .into_iter()
                .map(|v| v.into_iter().map(|x| x as f32).collect())
                .collect();
            let results = db
                .batch_vector_search(
                    &label,
                    &property,
                    &queries_f32,
                    k as usize,
                    ef.map(|v| v as usize),
                    filter_map.as_ref(),
                )
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)?;
            Ok(results
                .into_iter()
                .map(|inner| {
                    inner
                        .into_iter()
                        .map(|(id, dist)| vec![id.as_u64() as f64, dist as f64])
                        .collect::<Vec<Vec<f64>>>()
                })
                .collect::<Vec<Vec<Vec<f64>>>>())
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }

    /// Search for diverse nearest neighbors using Maximal Marginal Relevance (MMR).
    ///
    /// Returns an array of [nodeId, distance] pairs in MMR selection order.
    /// The distance values match vectorSearch() for the same nodes
    /// (lower = more similar). The ordering reflects relevance-diversity
    /// balance, not distance sorting.
    #[napi(js_name = "mmrSearch")]
    // reason: f64->f32 is intentional: HNSW index uses f32 vectors
    #[allow(clippy::cast_possible_truncation)]
    #[allow(clippy::too_many_arguments)]
    pub async fn mmr_search(
        &self,
        label: String,
        property: String,
        query: Vec<f64>,
        k: u32,
        fetch_k: Option<u32>,
        lambda_mult: Option<f64>,
        ef: Option<u32>,
        #[napi(ts_arg_type = "Record<string, any> | undefined | null")] filters: Option<
            types::Properties,
        >,
    ) -> Result<Vec<Vec<f64>>> {
        let filter_map = convert_json_filters(filters)?;
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            let query_f32: Vec<f32> = query.iter().map(|&v| v as f32).collect();
            let results = db
                .mmr_search(
                    &label,
                    &property,
                    &query_f32,
                    k as usize,
                    fetch_k.map(|v| v as usize),
                    lambda_mult.map(|v| v as f32),
                    ef.map(|v| v as usize),
                    filter_map.as_ref(),
                )
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)?;
            Ok(results
                .into_iter()
                .map(|(id, dist)| vec![id.as_u64() as f64, dist as f64])
                .collect::<Vec<Vec<f64>>>())
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }
}

// Saving, backups and restores need the `storage` feature: a block of its
// own for the same reason.
#[cfg(feature = "storage")]
#[napi]
impl JsGrafeoDB {
    /// Saves the database to a file path.
    ///
    /// If in-memory, creates a new persistent database at the given path.
    /// If file-backed, creates a copy at the new path.
    /// The copy is a single file, whatever the extension; fails if `path`
    /// exists. The original database remains unchanged.
    ///
    /// Needs the `storage` feature (in the default and `full` builds).
    #[napi]
    pub fn save(&self, path: String) -> Result<()> {
        let db = self.inner.read()?;
        db.save(path)
            .map_err(NodeGrafeoError::from)
            .map_err(napi::Error::from)
    }

    /// Create a full backup of the database.
    ///
    /// Needs the `storage` feature (in the default and `full` builds).
    #[napi]
    pub fn backup_full(&self, backup_dir: String) -> Result<()> {
        let db = self.inner.read()?;
        db.backup_full(std::path::Path::new(&backup_dir))
            .map(|_| ())
            .map_err(NodeGrafeoError::from)
            .map_err(napi::Error::from)
    }

    /// Create an incremental backup (WAL records since last backup).
    ///
    /// Needs the `storage` feature (in the default and `full` builds).
    #[napi]
    pub fn backup_incremental(&self, backup_dir: String) -> Result<()> {
        let db = self.inner.read()?;
        db.backup_incremental(std::path::Path::new(&backup_dir))
            .map(|_| ())
            .map_err(NodeGrafeoError::from)
            .map_err(napi::Error::from)
    }

    /// Release the backup cursor: the next backup must be a full one.
    /// Checkpoints then keep only the WAL a reopen needs. Returns whether
    /// there was a cursor to release.
    ///
    /// Needs the `storage` feature (in the default and `full` builds).
    #[napi]
    pub fn release_backup_cursor(&self) -> Result<bool> {
        let db = self.inner.read()?;
        db.release_backup_cursor()
            .map_err(NodeGrafeoError::from)
            .map_err(napi::Error::from)
    }

    /// Restore a database to a specific epoch from a backup chain. An epoch
    /// past the end of the chain restores the latest state the chain holds.
    ///
    /// Needs the `storage` feature (in the default and `full` builds).
    #[napi]
    pub fn restore_to_epoch(backup_dir: String, epoch: f64, output_path: String) -> Result<()> {
        let epoch_id = validate_epoch(epoch)?;
        grafeo_engine::GrafeoDB::restore_to_epoch(
            std::path::Path::new(&backup_dir),
            epoch_id,
            std::path::Path::new(&output_path),
        )
        .map_err(NodeGrafeoError::from)
        .map_err(napi::Error::from)
    }
}

// Text-index methods live in a separate impl block for the same reason.
#[cfg(feature = "text-index")]
#[napi]
impl JsGrafeoDB {
    /// Create a BM25 text index on a node property for full-text search.
    ///
    /// The index is automatically kept in sync as nodes are created,
    /// updated, or deleted. You do not need to call rebuildTextIndex()
    /// after normal write operations. `options` sets the BM25 parameters,
    /// the tokenizer and the stop words (see `TextIndexOptions`); the
    /// database keeps them with the index. Throws for an unknown tokenizer
    /// and for k1 or b out of range.
    #[napi(js_name = "createTextIndex")]
    pub async fn create_text_index(
        &self,
        label: String,
        property: String,
        options: Option<TextIndexOptions>,
    ) -> Result<()> {
        let options = match options {
            Some(options) => grafeo_core::index::text::TextIndexOptions::from_parts(
                options.k1,
                options.b,
                options.tokenizer.as_deref(),
                options.stop_words.as_deref(),
            ),
            None => Ok(grafeo_core::index::text::TextIndexOptions::new()),
        }
        .map_err(NodeGrafeoError::from)
        .map_err(napi::Error::from)?;
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            db.create_text_index_with(&label, &property, options)
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }

    /// Drop a text index for the given label and property.
    #[napi(js_name = "dropTextIndex")]
    pub async fn drop_text_index(&self, label: String, property: String) -> Result<bool> {
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            db.drop_text_index(&label, &property)
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }

    /// Rebuild a text index by rescanning all matching nodes.
    ///
    /// Note: Text indexes auto-sync on normal writes. You only need this
    /// after importing data through non-standard paths.
    #[napi(js_name = "rebuildTextIndex")]
    pub async fn rebuild_text_index(&self, label: String, property: String) -> Result<()> {
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            db.rebuild_text_index(&label, &property)
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }

    /// Search a text index using BM25 scoring.
    ///
    /// Returns an array of [nodeId, score] pairs sorted by descending
    /// relevance (higher score = more relevant). BM25 scores are
    /// unbounded positive floats.
    ///
    /// `filters` takes property filters as vectorSearch does (equality, or
    /// operators such as `{rank: {$gt: 19}}`): only matching nodes are
    /// searched, so up to k of them come back, scored as without filters.
    #[napi(js_name = "textSearch")]
    pub async fn text_search(
        &self,
        label: String,
        property: String,
        query: String,
        k: u32,
        #[napi(ts_arg_type = "Record<string, any> | undefined | null")] filters: Option<
            types::Properties,
        >,
    ) -> Result<Vec<Vec<f64>>> {
        let filter_map = convert_json_filters(filters)?;
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            let results = db
                .text_search(&label, &property, &query, k as usize, filter_map.as_ref())
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)?;
            Ok(results
                .into_iter()
                .map(|(id, score)| vec![id.as_u64() as f64, score])
                .collect::<Vec<Vec<f64>>>())
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }
}

// Hybrid-search methods live in a separate impl block for the same reason.
#[cfg(feature = "hybrid-search")]
#[napi]
impl JsGrafeoDB {
    /// Perform hybrid search combining text (BM25) and vector similarity.
    ///
    /// Requires both a text index (createTextIndex) and a vector index
    /// (createVectorIndex). If either is missing, that source is silently
    /// omitted from fusion.
    ///
    /// Returns an array of [nodeId, score] pairs sorted by fused score
    /// descending (higher = more relevant). These are fusion scores,
    /// NOT distances.
    ///
    /// `filters` takes property filters as vectorSearch does (equality, or
    /// operators such as `{rank: {$gt: 19}}`): both the text and the vector
    /// search keep only matching nodes before fusion, so up to k matching
    /// nodes come back.
    ///
    /// `ef` is the search beam width of the vector half, as for vectorSearch
    /// (default: the index's): higher finds more of the true neighbours and
    /// is slower.
    #[napi(js_name = "hybridSearch")]
    #[allow(clippy::too_many_arguments)]
    // reason: f64->f32 is intentional: HNSW index uses f32 vectors
    #[allow(clippy::cast_possible_truncation)]
    pub async fn hybrid_search(
        &self,
        label: String,
        text_property: String,
        vector_property: String,
        query_text: String,
        k: u32,
        query_vector: Option<Vec<f64>>,
        fusion: Option<String>,
        weights: Option<Vec<f64>>,
        #[napi(ts_arg_type = "Record<string, any> | undefined | null")] filters: Option<
            types::Properties,
        >,
        ef: Option<u32>,
    ) -> Result<Vec<Vec<f64>>> {
        let filter_map = convert_json_filters(filters)?;
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let fusion_method = match fusion.as_deref() {
                Some("weighted") => {
                    let w = weights.unwrap_or_else(|| vec![0.5, 0.5]);
                    Some(grafeo_core::index::text::FusionMethod::Weighted { weights: w })
                }
                _ => None,
            };

            let query_vec_f32: Option<Vec<f32>> =
                query_vector.map(|v| v.iter().map(|&x| x as f32).collect());

            let mut options = grafeo_engine::database::HybridSearchOptions::new();
            options.query_vector = query_vec_f32.as_deref();
            options.ef = ef.map(|ef| ef as usize);
            options.fusion = fusion_method;
            options.filters = filter_map.as_ref();

            let db = db.read()?;
            let results = db
                .hybrid_search_with(
                    &label,
                    &text_property,
                    &vector_property,
                    &query_text,
                    k as usize,
                    &options,
                )
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)?;
            Ok(results
                .into_iter()
                .map(|(id, score)| vec![id.as_u64() as f64, score])
                .collect::<Vec<Vec<f64>>>())
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }
}

// Compact-store methods live in a separate impl block for the same reason.
#[napi]
impl JsGrafeoDB {
    /// Compacts the database: writes a checkpoint of a persistent database
    /// and drops the old versions no open transaction can see any more.
    /// Returns what it did: `{checkpointed, versions_collected, rows_compressed,
    /// duration_ms}`.
    /// The database keeps one store (`compact()` no longer builds a separate
    /// columnar one), and every write after it is logged as before. Throws if
    /// the checkpoint fails, or after `close()`.
    #[napi]
    pub fn compact(&self) -> Result<serde_json::Value> {
        let mut db = self.inner.write()?;
        let report = db
            .compact()
            .map_err(NodeGrafeoError::from)
            .map_err(napi::Error::from)?;
        serde_json::to_value(&report).map_err(|e| NodeGrafeoError::Database(e.to_string()).into())
    }
}

// CDC methods live in a separate impl block for the same reason.
#[cfg(feature = "cdc")]
#[napi]
impl JsGrafeoDB {
    /// Enable CDC for all future sessions, and store the setting with the
    /// database: a reopen has it on. An in-memory database keeps it while it
    /// is open. While the setting is stored on, the database keeps its WAL
    /// for the durable change feed, which only the Rust API reads,
    /// up to the retention limit (1 GiB by default): `<path>.wal` stays after
    /// `close()`. `disableCdc()` releases that WAL at the next checkpoint.
    /// Throws when the setting cannot be stored (a read-only open, a failed
    /// checkpoint); it stays as it was.
    #[napi(js_name = "enableCdc")]
    pub fn enable_cdc(&self) -> Result<()> {
        self.set_cdc(true)
    }

    /// Disable CDC for all future sessions, and store the setting with the
    /// database: a reopen has it off. The WAL kept for the change feed is
    /// released at the next checkpoint. Throws as `enableCdc` does.
    #[napi(js_name = "disableCdc")]
    pub fn disable_cdc(&self) -> Result<()> {
        self.set_cdc(false)
    }

    fn set_cdc(&self, enabled: bool) -> Result<()> {
        self.inner
            .read()?
            .set_cdc(enabled)
            .map_err(NodeGrafeoError::from)
            .map_err(napi::Error::from)
    }

    /// Returns whether CDC is currently enabled for new sessions.
    #[napi(js_name = "isCdcEnabled", getter)]
    pub fn is_cdc_enabled(&self) -> Result<bool> {
        Ok(self.inner.read()?.is_cdc_enabled())
    }

    /// Returns the full change history for a node.
    #[napi(js_name = "nodeHistory", ts_return_type = "Promise<Array<any>>")]
    pub async fn node_history(&self, node_id: f64) -> Result<Vec<crate::types::JsonWithTerms>> {
        let id = validate_node_id(node_id)?;
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            let events = db
                .history(id)
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)?;
            events.iter().map(change_event_to_json).collect()
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }

    /// Returns the full change history for an edge.
    #[napi(js_name = "edgeHistory", ts_return_type = "Promise<Array<any>>")]
    pub async fn edge_history(&self, edge_id: f64) -> Result<Vec<crate::types::JsonWithTerms>> {
        let id = validate_edge_id(edge_id)?;
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            let events = db
                .history(id)
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)?;
            events.iter().map(change_event_to_json).collect()
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }

    /// Returns change events for a node since a given epoch.
    #[napi(js_name = "nodeHistorySince", ts_return_type = "Promise<Array<any>>")]
    pub async fn node_history_since(
        &self,
        node_id: f64,
        since_epoch: f64,
    ) -> Result<Vec<crate::types::JsonWithTerms>> {
        let id = validate_node_id(node_id)?;
        let epoch = validate_epoch(since_epoch)?;
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            let events = db
                .history_since(id, epoch)
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)?;
            events.iter().map(change_event_to_json).collect()
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }

    /// Returns all change events across entities in an epoch range.
    #[napi(js_name = "changesBetween", ts_return_type = "Promise<Array<any>>")]
    pub async fn changes_between(
        &self,
        start_epoch: f64,
        end_epoch: f64,
    ) -> Result<Vec<crate::types::JsonWithTerms>> {
        let start = validate_epoch(start_epoch)?;
        let end = validate_epoch(end_epoch)?;
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            let events = db
                .changes_between(start, end)
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)?;
            events.iter().map(change_event_to_json).collect()
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }
}

// Embed methods live in a separate impl block so the entire block can be
// conditionally compiled.  napi-rs generates callback registrations for every
// method inside a `#[napi]` impl, so a per-method `#[cfg]` doesn't work.
#[cfg(feature = "embed")]
#[napi]
impl JsGrafeoDB {
    /// Register an ONNX embedding model for text-to-vector conversion.
    ///
    /// Once registered, use embedText() and vectorSearchText() with the model name.
    ///
    /// `pooling` is 'mean' or 'cls', as the model's card says: how the vectors of the tokens
    /// become the vector of the text. A model that gives one per token needs it. `normalize`
    /// scales each vector to length 1 (default: false).
    #[napi(js_name = "registerEmbeddingModel")]
    pub async fn register_embedding_model(
        &self,
        name: String,
        model_path: String,
        tokenizer_path: String,
        batch_size: Option<u32>,
        pooling: Option<String>,
        normalize: Option<bool>,
    ) -> Result<()> {
        use grafeo_engine::embedding::{EmbeddingOptions, OnnxEmbeddingModel};

        let db = self.inner.share()?;
        let mut options = EmbeddingOptions::new();
        options.batch_size = batch_size.map_or(options.batch_size, |size| size as usize);
        options.pooling = pooling
            .map(|name| name.parse())
            .transpose()
            .map_err(NodeGrafeoError::from)
            .map_err(napi::Error::from)?;
        options.normalize = normalize;
        tokio::task::spawn_blocking(move || {
            let model = OnnxEmbeddingModel::from_files_with_options(
                &name,
                &model_path,
                &tokenizer_path,
                options,
            )
            .map_err(NodeGrafeoError::from)
            .map_err(napi::Error::from)?;
            let db = db.read()?;
            db.register_embedding_model(&name, std::sync::Arc::new(model));
            Ok(())
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }

    /// Generate embeddings for a list of texts using a registered model.
    ///
    /// Returns an array of float arrays, one per input text.
    #[napi(js_name = "embedText")]
    pub async fn embed_text(
        &self,
        model_name: String,
        texts: Vec<String>,
    ) -> Result<Vec<Vec<f64>>> {
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            let text_refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            let results = db
                .embed_text(&model_name, &text_refs)
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)?;
            // Convert f32 → f64 for JavaScript number compatibility
            Ok(results
                .into_iter()
                .map(|v| v.into_iter().map(f64::from).collect())
                .collect())
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }
}

// This method requires both embed and vector-index, so it gets its own block.
#[cfg(all(feature = "embed", feature = "vector-index"))]
#[napi]
impl JsGrafeoDB {
    /// Search a vector index using a text query, generating the embedding on-the-fly.
    ///
    /// Returns an array of [nodeId, distance] pairs.
    #[napi(js_name = "vectorSearchText")]
    pub async fn vector_search_text(
        &self,
        label: String,
        property: String,
        model_name: String,
        query_text: String,
        k: u32,
        ef: Option<u32>,
    ) -> Result<Vec<Vec<f64>>> {
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            let results = db
                .vector_search_text(
                    &label,
                    &property,
                    &model_name,
                    &query_text,
                    k as usize,
                    ef.map(|e| e as usize),
                )
                .map_err(NodeGrafeoError::from)
                .map_err(napi::Error::from)?;
            Ok(results
                .into_iter()
                .map(|(id, dist)| vec![id.as_u64() as f64, f64::from(dist)])
                .collect::<Vec<Vec<f64>>>())
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }
}

// Language-specific execute methods live in separate impl blocks so the
// `#[napi]` macro only generates C callback symbols when the feature is active.

#[cfg(feature = "cypher")]
#[napi]
impl JsGrafeoDB {
    /// Execute a Cypher query.
    #[napi(js_name = "executeCypher")]
    pub async fn execute_cypher(
        &self,
        query: String,
        #[napi(ts_arg_type = "any | undefined | null")] params: Option<types::Params>,
    ) -> Result<QueryResult> {
        self.execute_language_impl("cypher", query, params).await
    }
}

#[cfg(feature = "sql-pgq")]
#[napi]
impl JsGrafeoDB {
    /// Execute a SQL/PGQ query (SQL:2023 GRAPH_TABLE).
    #[napi(js_name = "executeSql")]
    pub async fn execute_sql(
        &self,
        query: String,
        #[napi(ts_arg_type = "any | undefined | null")] params: Option<types::Params>,
    ) -> Result<QueryResult> {
        self.execute_language_impl("sql", query, params).await
    }
}

#[cfg(feature = "gremlin")]
#[napi]
impl JsGrafeoDB {
    /// Execute a Gremlin query.
    #[napi(js_name = "executeGremlin")]
    pub async fn execute_gremlin(
        &self,
        query: String,
        #[napi(ts_arg_type = "any | undefined | null")] params: Option<types::Params>,
    ) -> Result<QueryResult> {
        self.execute_language_impl("gremlin", query, params).await
    }
}

#[cfg(feature = "graphql")]
#[napi]
impl JsGrafeoDB {
    /// Execute a GraphQL query.
    #[napi(js_name = "executeGraphql")]
    pub async fn execute_graphql(
        &self,
        query: String,
        #[napi(ts_arg_type = "any | undefined | null")] params: Option<types::Params>,
    ) -> Result<QueryResult> {
        self.execute_language_impl("graphql", query, params).await
    }
}

#[cfg(feature = "sparql")]
#[napi]
impl JsGrafeoDB {
    /// Execute a SPARQL query against the RDF triple store.
    #[napi(js_name = "executeSparql")]
    pub async fn execute_sparql(
        &self,
        query: String,
        #[napi(ts_arg_type = "any | undefined | null")] params: Option<types::Params>,
    ) -> Result<QueryResult> {
        self.execute_language_impl("sparql", query, params).await
    }
}

// The general entry point: in every build, whichever languages it has (a
// language it lacks is an error of the call, as in Python).
#[napi]
impl JsGrafeoDB {
    /// Execute a query in a named language (e.g. `"graphql-rdf"`).
    #[napi(js_name = "executeLanguage")]
    pub async fn execute_language(
        &self,
        language: String,
        query: String,
        #[napi(ts_arg_type = "any | undefined | null")] params: Option<types::Params>,
    ) -> Result<QueryResult> {
        let params = params.map(types::Params::into_map).transpose()?;
        let db = self.inner.share()?;
        let result = tokio::task::spawn_blocking(move || {
            let db = db.read()?;
            execute_language_query(&db, &query, &language, params)
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))??;

        Ok(js_result(result))
    }
}

// -- File import methods --------------------------------------------------

#[napi]
impl JsGrafeoDB {
    /// Import a CSV file as graph nodes.
    ///
    /// Each row becomes a node with the given label, and each column a
    /// property named as the header spells it (`home city` stays `home
    /// city`); an empty field sets no property. Without headers the columns
    /// are `column0`, `column1`, and so on. Values are strings. The label is
    /// used as given. Returns the number of nodes created.
    #[napi(js_name = "importCsv")]
    pub async fn import_csv(&self, path: String, options: Option<CsvImportOptions>) -> Result<i64> {
        let opts = options.unwrap_or_default();
        let format = grafeo_engine::import::ImportFormat::Csv {
            headers: opts.headers.unwrap_or(true),
            delimiter: None,
        };
        self.import_nodes(path, opts.label, format).await
    }

    /// Import a JSON Lines file as graph nodes.
    ///
    /// Each line must be a JSON object. Each key becomes a property named as
    /// the file spells it, whichever line it first appears on, and keeps its
    /// JSON type. The label is used as given. Returns the number of nodes
    /// created.
    #[napi(js_name = "importJsonl")]
    pub async fn import_jsonl(
        &self,
        path: String,
        options: Option<JsonlImportOptions>,
    ) -> Result<i64> {
        let label = options.unwrap_or_default().label;
        self.import_nodes(path, label, grafeo_engine::import::ImportFormat::Jsonl)
            .await
    }
}

impl JsGrafeoDB {
    /// [`grafeo_engine::import::import_nodes`] in a session of its own, off
    /// the event loop; the label is "Row" when none is given.
    async fn import_nodes(
        &self,
        path: String,
        label: Option<String>,
        format: grafeo_engine::import::ImportFormat,
    ) -> Result<i64> {
        let db = self.inner.share()?;
        tokio::task::spawn_blocking(move || {
            let label = label.unwrap_or_else(|| "Row".to_string());
            let db = db.read()?;
            let created = grafeo_engine::import::import_nodes(
                &db.session(),
                std::path::Path::new(&path),
                &label,
                format,
            )
            .map_err(NodeGrafeoError::from)?;
            i64::try_from(created)
                .map_err(|_| NodeGrafeoError::Database(format!("{created} nodes created")).into())
        })
        .await
        .map_err(|e| napi::Error::from_reason(e.to_string()))?
    }
}

/// Options for `createTextIndex`: each the default when absent.
#[cfg(feature = "text-index")]
#[napi(object)]
pub struct TextIndexOptions {
    /// BM25 term frequency saturation, a number of at least 0 (default 1.2).
    pub k1: Option<f64>,
    /// BM25 length normalization, from 0 to 1 (default 0.75).
    pub b: Option<f64>,
    /// `"simple"` (default: terms of at least 2 bytes without common English
    /// words), `"standard"` (every word, for languages that separate words)
    /// or `"cjk_bigram"` (also pairs of Chinese, Japanese and Korean
    /// characters).
    pub tokenizer: Option<String>,
    /// Words to leave out of documents and queries, in place of the
    /// tokenizer's own (an empty list leaves none out).
    pub stop_words: Option<Vec<String>>,
}

/// Options for CSV import.
#[derive(Default)]
#[napi(object)]
pub struct CsvImportOptions {
    /// Label to assign to created nodes (default: "Row")
    pub label: Option<String>,
    /// Whether the first row contains headers (default: true)
    pub headers: Option<bool>,
}

/// Options for JSON Lines import.
#[derive(Default)]
#[napi(object)]
pub struct JsonlImportOptions {
    /// Label to assign to created nodes (default: "Row")
    pub label: Option<String>,
}

/// Execute a query in a given language with optional params.
fn execute_language_query(
    db: &GrafeoDB,
    query: &str,
    language: &str,
    params: Option<HashMap<String, Value>>,
) -> std::result::Result<EngineQueryResult, napi::Error> {
    db.execute_language(query, language, params)
        .map_err(NodeGrafeoError::from)
        .map_err(napi::Error::from)
}

/// Fetch a node from the database and wrap it as JsNode.
fn fetch_node(db: &GrafeoDB, id: NodeId) -> Result<JsNode> {
    db.get_node(id)
        .map_err(NodeGrafeoError::from)?
        .map(|node| {
            let labels: Vec<String> = node.labels.iter().map(|s| s.to_string()).collect();
            let properties = node.properties.into_iter().collect();
            JsNode::new(id, labels, properties)
        })
        .ok_or_else(|| NodeGrafeoError::Database("Failed to fetch created node".into()).into())
}

/// Fetch an edge from the database and wrap it as JsEdge.
fn fetch_edge(db: &GrafeoDB, id: EdgeId) -> Result<JsEdge> {
    db.get_edge(id)
        .map_err(NodeGrafeoError::from)?
        .map(|edge| {
            let properties = edge.properties.into_iter().collect();
            JsEdge::new(
                id,
                edge.edge_type.to_string(),
                edge.src,
                edge.dst,
                properties,
            )
        })
        .ok_or_else(|| NodeGrafeoError::Database("Failed to fetch created edge".into()).into())
}

/// The properties of a JavaScript object, as Grafeo values.
fn object_properties(
    env: Env,
    object: &Object<'_>,
) -> Result<Vec<(grafeo_common::types::PropertyKey, Value)>> {
    let keys = object.get_property_names()?;
    let len = keys.get_array_length()?;
    let mut properties = Vec::with_capacity(len as usize);
    for i in 0..len {
        let key: JsString = keys.get_element(i)?;
        let key = key.into_utf8()?.into_owned()?;
        let value: Unknown<'_> = object.get_named_property(&key)?;
        let value = types::js_to_named_value(env, value, "property", &key)?;
        properties.push((grafeo_common::types::PropertyKey::new(key), value));
    }
    Ok(properties)
}

/// A query result for JavaScript: rows, entities, metrics and counters.
pub(crate) fn js_result(mut result: EngineQueryResult) -> QueryResult {
    let (nodes, edges) = entities(&result);
    let columns = std::mem::take(&mut result.columns);
    let exec_time = result.execution_time_ms;
    let scanned = result.rows_scanned;
    let counters = result.counters;
    let profile = result.profile.take();
    let kind = result.kind;
    let warnings = grafeo_bindings_common::warning::of_result(&result);
    let cell_types = result.cell_types();
    QueryResult::with_metrics(
        columns,
        result.into_rows(),
        nodes,
        edges,
        exec_time,
        scanned,
    )
    .with_counters(counters)
    .with_profile(profile)
    .with_kind(kind)
    .with_warnings(warnings)
    .with_cell_types(cell_types)
}

/// A node of the engine as a JavaScript node.
pub(crate) fn js_node(id: NodeId, node: grafeo_core::graph::lpg::Node) -> JsNode {
    let labels: Vec<String> = node.labels.iter().map(|s| s.to_string()).collect();
    JsNode::new(id, labels, node.properties.into_iter().collect())
}

/// An edge of the engine as a JavaScript edge.
pub(crate) fn js_edge(id: EdgeId, edge: grafeo_core::graph::lpg::Edge) -> JsEdge {
    JsEdge::new(
        id,
        edge.edge_type.to_string(),
        edge.src,
        edge.dst,
        edge.properties.into_iter().collect(),
    )
}

/// Extract nodes and edges from query results based on column types.
pub(crate) fn extract_entities(
    result: &EngineQueryResult,
    _db: &GrafeoDB,
) -> (Vec<JsNode>, Vec<JsEdge>) {
    entities(result)
}

/// The nodes and edges of a query result, by column type.
fn entities(result: &EngineQueryResult) -> (Vec<JsNode>, Vec<JsEdge>) {
    grafeo_bindings_common::entity::extract_and_map(
        result,
        |n| JsNode::new(n.id, n.labels, n.properties),
        |e| JsEdge::new(e.id, e.edge_type, e.source_id, e.target_id, e.properties),
    )
}

/// Convert a CDC ChangeEvent to an object of the shape every binding
/// returns, with each RDF term in `before` and `after` an RDF/JS term
/// object, as `execute` gives it.
#[cfg(feature = "cdc")]
fn change_event_to_json(
    event: &grafeo_engine::cdc::ChangeEvent,
) -> napi::Result<crate::types::JsonWithTerms> {
    use crate::types::JsonWithTerms;
    let json = grafeo_bindings_common::cdc::event_to_json(event)
        .map_err(|error| napi::Error::new(napi::Status::GenericFailure, error.to_string()))?;
    let serde_json::Value::Object(fields) = json else {
        return Ok(JsonWithTerms::Json(json));
    };
    let properties = |properties: &Option<HashMap<String, Value>>| -> napi::Result<JsonWithTerms> {
        properties.as_ref().map_or(
            Ok(JsonWithTerms::Json(serde_json::Value::Null)),
            |properties| {
                Ok(JsonWithTerms::Object(
                    properties
                        .iter()
                        .map(|(key, value)| Ok((key.clone(), JsonWithTerms::of(value)?)))
                        .collect::<napi::Result<_>>()?,
                ))
            },
        )
    };
    Ok(JsonWithTerms::Object(
        fields
            .into_iter()
            .map(|(key, value)| {
                let value = match key.as_str() {
                    "before" => properties(&event.before)?,
                    "after" => properties(&event.after)?,
                    _ => JsonWithTerms::Json(value),
                };
                Ok((key, value))
            })
            .collect::<napi::Result<_>>()?,
    ))
}

// After `JsGrafeoDB`: napi-derive records a struct's `js_name` when it expands
// the struct and looks it up when it expands an `impl` block, falling back to
// the Rust name when the struct has not expanded yet. Declared earlier, these
// modules' methods would land on a class named after the Rust struct.
mod batch;
mod graph_handle;
mod upsert;
