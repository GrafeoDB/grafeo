//! WebAssembly bindings for Grafeo graph database.
//!
//! Use Grafeo from JavaScript in the browser, Deno, or Cloudflare Workers.
//!
//! ```js
//! import init, { Database } from '@grafeo-db/wasm';
//!
//! await init();
//! const db = new Database();
//! db.execute("INSERT (:Person {name: 'Alix', age: 30})");
//! const result = db.execute("MATCH (p:Person) RETURN p.name, p.age");
//! console.log(result); // [{name: "Alix", age: 30}]
//! ```

#![forbid(unsafe_code)]
// WASM target uses 32-bit usize, so usize-to-u32 casts are lossless.
// On 64-bit (clippy host), these are flagged but the code only runs on WASM.
#![allow(clippy::cast_possible_truncation)]

#[cfg(feature = "direct-api")]
mod graph_handle;
mod signed_snapshot;
mod time_travel;
mod types;
mod utils;
#[cfg(feature = "direct-api")]
mod writes;

#[cfg(feature = "direct-api")]
pub use graph_handle::GraphHandle;
pub use time_travel::AsOfView;

use std::cell::{Ref, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use js_sys::Array;
use wasm_bindgen::prelude::*;

use grafeo_common::types::{PropertyKey, Value};
use grafeo_engine::GrafeoDB;
use grafeo_engine::session::Session;

/// A JS `Error` with `message`, for an error the binding raises itself.
pub(crate) fn js_error(message: &str) -> JsValue {
    JsError::new(message).into()
}

/// The bytes `options[key]` sets (`memoryLimit`, `pathSearchBudget`, `maxQueryLength`,
/// `maxIdentifierLength`, `snapshotRetentionLimit`, `historyRetentionLimit`): `None` when the
/// options or the key are left out, an error naming the key for a number that is not a positive
/// whole number of bytes.
fn positive_bytes(options: Option<&js_sys::Object>, key: &str) -> Result<Option<usize>, JsValue> {
    let Some(options) = options else {
        return Ok(None);
    };
    let limit = js_sys::Reflect::get(options, &JsValue::from_str(key))?;
    if limit.is_undefined() || limit.is_null() {
        return Ok(None);
    }
    match limit.as_f64() {
        Some(bytes) if bytes >= 1.0 && bytes.fract() == 0.0 && bytes <= usize::MAX as f64 =>
        {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a whole number from 1 to usize::MAX, checked above"
            )]
            Ok(Some(bytes as usize))
        }
        _ => Err(js_error(&format!(
            "{key} must be a positive whole number of bytes"
        ))),
    }
}

/// The count `options[key]` sets (`pathExpansionLimit`): `None` when the options or the key are
/// left out, an error naming the key for a number that is not a positive whole number.
fn positive_count(options: Option<&js_sys::Object>, key: &str) -> Result<Option<u64>, JsValue> {
    let Some(options) = options else {
        return Ok(None);
    };
    let value = js_sys::Reflect::get(options, &JsValue::from_str(key))?;
    if value.is_undefined() || value.is_null() {
        return Ok(None);
    }
    match value.as_f64() {
        // Below 2^64, which an f64 holds exactly
        Some(count)
            if count >= 1.0 && count.fract() == 0.0 && count < 18_446_744_073_709_551_616.0 =>
        {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a whole number from 1 to below 2^64, checked above"
            )]
            Ok(Some(count as u64))
        }
        _ => Err(js_error(&format!("{key} must be a positive whole number"))),
    }
}

/// The plan cache's limit `options.planCacheLimit` sets: 0 keeps no plan, else as
/// [`positive_bytes`].
fn plan_cache_limit(options: Option<&js_sys::Object>) -> Result<Option<usize>, JsValue> {
    const KEY: &str = "planCacheLimit";
    if let Some(options) = options
        && js_sys::Reflect::get(options, &JsValue::from_str(KEY))?.as_f64() == Some(0.0)
    {
        return Ok(Some(0));
    }
    positive_bytes(options, KEY)
        .map_err(|_| js_error(&format!("{KEY} must be a whole number of bytes, 0 or more")))
}

/// The in-memory configuration `options` set (`historyRetention`, `memoryLimit`,
/// `pathSearchBudget`, `pathExpansionLimit`, `maxQueryLength`, `maxIdentifierLength`,
/// `snapshotRetentionLimit`, `historyRetentionLimit`, `planCacheLimit`), the defaults for
/// `None`.
fn in_memory_config(options: Option<&js_sys::Object>) -> Result<grafeo_engine::Config, JsValue> {
    let mut config = grafeo_engine::Config::in_memory();
    if let Some(options) = options
        && let Some(retention) = time_travel::history_retention(options)?
    {
        config = config.with_history_retention(retention);
    }
    if let Some(bytes) = positive_bytes(options, "memoryLimit")? {
        config = config.with_memory_limit(bytes);
    }
    if let Some(bytes) = positive_bytes(options, "pathSearchBudget")? {
        config = config.with_path_search_budget(bytes);
    }
    if let Some(expansions) = positive_count(options, "pathExpansionLimit")? {
        config = config.with_path_expansion_limit(expansions);
    }
    if let Some(bytes) = positive_bytes(options, "maxQueryLength")? {
        config = config.with_max_query_length(bytes);
    }
    if let Some(bytes) = positive_bytes(options, "maxIdentifierLength")? {
        config = config.with_max_identifier_length(bytes);
    }
    if let Some(bytes) = positive_bytes(options, "snapshotRetentionLimit")? {
        config = config.with_snapshot_retention_limit(bytes as u64);
    }
    if let Some(bytes) = positive_bytes(options, "historyRetentionLimit")? {
        config = config.with_history_retention_limit(bytes as u64);
    }
    if let Some(bytes) = plan_cache_limit(options)? {
        config = config.with_plan_cache_limit(bytes);
    }
    Ok(config)
}

/// Refuses, for `call`, a snapshot of `len` bytes past `options.maxSnapshotBytes`, by default
/// the import's memory limit (`memoryLimit`, or its default), before any of it is decoded.
fn check_snapshot_size(
    call: &str,
    len: usize,
    options: Option<&js_sys::Object>,
) -> Result<(), JsValue> {
    let (cap, source) = match positive_bytes(options, "maxSnapshotBytes")? {
        Some(bytes) => (bytes, "maxSnapshotBytes"),
        None => (
            positive_bytes(options, "memoryLimit")?
                .unwrap_or_else(|| grafeo_common::memory::detect_memory().default_budget()),
            "the memory limit, the default for maxSnapshotBytes",
        ),
    };
    if len > cap {
        return Err(js_error(&format!(
            "{call}: the snapshot is {len} bytes, past {source} ({cap} bytes); set the maxSnapshotBytes option to import it"
        )));
    }
    Ok(())
}

/// A JS `Error` with `message` and the GQLSTATUS `status` as `gqlStatus`,
/// for an error the binding raises itself about the state of the database
/// or of the data it is given.
pub(crate) fn js_error_with_status(
    message: &str,
    status: &grafeo_common::utils::GqlStatus,
) -> JsValue {
    let js = js_sys::Error::new(message);
    // Setting a property of a new, ordinary Error object cannot fail.
    let _ = js_sys::Reflect::set(
        &js,
        &JsValue::from_str("gqlStatus"),
        &JsValue::from_str(status.as_str()),
    );
    js.into()
}

/// The error of a call on a closed database (`GRAFEO-T007`, GQLSTATUS 25000).
pub(crate) fn closed_error() -> JsValue {
    database_error(grafeo_common::utils::error::Error::Transaction(
        grafeo_common::utils::error::TransactionError::DatabaseClosed,
    ))
}

/// The database a `Database` shares with the graph handles and views it hands out.
///
/// The only ways to reach it check that it is open, so no call answers from a closed
/// database: each fails with `GRAFEO-T007` after `close()`, a getter as much as a query.
/// Only [`close`](Self::close) reaches a closed one, as a no-op.
pub(crate) struct SharedDb(Rc<RefCell<GrafeoDB>>);

impl SharedDb {
    fn new(db: GrafeoDB) -> Self {
        Self(Rc::new(RefCell::new(db)))
    }

    /// The open database; `GRAFEO-T007` once closed.
    pub(crate) fn borrow(&self) -> Result<Ref<'_, GrafeoDB>, JsValue> {
        let db = self.0.borrow();
        if db.is_closed() {
            return Err(closed_error());
        }
        Ok(db)
    }

    /// The open database, alone; `GRAFEO-T007` once closed.
    fn borrow_mut(&self) -> Result<std::cell::RefMut<'_, GrafeoDB>, JsValue> {
        let db = self.0.borrow_mut();
        if db.is_closed() {
            return Err(closed_error());
        }
        Ok(db)
    }

    /// `GRAFEO-T007` once closed, for a call that reaches the database only later.
    pub(crate) fn check(&self) -> Result<(), JsValue> {
        self.borrow().map(drop)
    }

    /// Another handle on the same database, for a handle or view it hands out;
    /// `GRAFEO-T007` once closed.
    pub(crate) fn share(&self) -> Result<Self, JsValue> {
        self.check()?;
        Ok(Self(Rc::clone(&self.0)))
    }

    /// Closes the database and releases what it holds; a no-op once closed.
    fn close(&self) -> Result<(), JsValue> {
        self.0.borrow().close().map_err(database_error)
    }
}

/// The JS `Error` of a database error: its message, and its GQLSTATUS as
/// `gqlStatus` (`22012` for a division by zero, `42001` for a syntax error).
pub(crate) fn database_error(error: grafeo_common::utils::Error) -> JsValue {
    let js = js_sys::Error::new(&error.to_string());
    let status = grafeo_common::utils::GqlStatus::from(&error);
    // Setting a property of a new, ordinary Error object cannot fail.
    let _ = js_sys::Reflect::set(
        &js,
        &JsValue::from_str("gqlStatus"),
        &JsValue::from_str(status.as_str()),
    );
    js.into()
}

/// A Grafeo graph database instance running in WebAssembly.
///
/// All data is held in memory within the WASM heap. For persistence,
/// use `exportSnapshot()` / `importSnapshot()` with IndexedDB or
/// the higher-level `@grafeo-db/web` package.
#[wasm_bindgen]
pub struct Database {
    inner: SharedDb,
    /// Active transaction session, set by `beginTransaction()` and cleared by
    /// `commitTransaction()` / `rollbackTransaction()` / `close()`.
    /// When present, `execute*` methods route through this session so
    /// uncommitted writes are visible only to the transaction.
    tx: Rc<RefCell<Option<Session>>>,
}

impl Database {
    /// Creates a new in-memory database, as `new Database()` does.
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the database fails to initialise.
    pub fn new() -> Result<Database, JsValue> {
        Self::create(None)
    }
}

#[wasm_bindgen]
impl Database {
    /// Creates a new in-memory database. `options.historyRetention` sets
    /// how much history it keeps for time-travel reads (`asOf`): `'off'`
    /// (the default), `'forever'` or a number of milliseconds.
    /// `options.memoryLimit` sets how many bytes it may hold (768 MiB by
    /// default): a write past it throws `GRAFEO-S001` and changes nothing.
    ///
    /// ```js
    /// const db = new Database({ historyRetention: 60 * 60 * 1000, memoryLimit: 256 * 1024 * 1024 });
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` for another `historyRetention`, a `memoryLimit` that
    /// is not a positive whole number, or if the database fails to
    /// initialise.
    #[wasm_bindgen(constructor)]
    pub fn create(options: Option<js_sys::Object>) -> Result<Database, JsValue> {
        utils::set_panic_hook();
        let config = in_memory_config(options.as_ref())?;
        let db = GrafeoDB::with_config(config).map_err(database_error)?;
        Ok(Database::from_engine(db))
    }

    /// Begins a new transaction.
    ///
    /// Subsequent `execute*` calls see each other's uncommitted writes but
    /// remain invisible to other sessions until `commitTransaction()`. Only
    /// one transaction may be active at a time.
    ///
    /// ```js
    /// db.beginTransaction();
    /// db.execute("INSERT (:Person {name: 'Alix'})");
    /// db.commitTransaction();
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the database is closed, a transaction is already
    /// active, or the engine fails to start one.
    #[wasm_bindgen(js_name = "beginTransaction")]
    pub fn begin_transaction(&self) -> Result<(), JsValue> {
        self.check_open()?;
        if self.tx.borrow().is_some() {
            return Err(js_error_with_status(
                "Transaction already active. Commit or rollback before starting a new one.",
                &grafeo_common::utils::GqlStatus::INVALID_TX_ACTIVE,
            ));
        }
        let mut session = self.db()?.session();
        session.begin_transaction().map_err(database_error)?;
        // It ends with commitTransaction() or rollbackTransaction(), never
        // with a statement.
        session.refuse_transaction_statements();
        *self.tx.borrow_mut() = Some(session);
        Ok(())
    }

    /// Commits the active transaction.
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the database is closed, no transaction is active,
    /// or the commit fails (e.g., a write conflict). A commit that fails ends
    /// the transaction all the same: `isTransactionActive()` is `false` after
    /// it.
    #[wasm_bindgen(js_name = "commitTransaction")]
    pub fn commit_transaction(&self) -> Result<(), JsValue> {
        self.check_open()?;
        let mut session = self.tx.borrow_mut().take().ok_or_else(|| {
            js_error_with_status(
                "No active transaction to commit.",
                &grafeo_common::utils::GqlStatus::INVALID_TX_STATE,
            )
        })?;
        let outcome = session.commit();
        // A commit refused before it began leaves the transaction open: end
        // it, as a failed commit does.
        if outcome.is_err() && session.in_transaction() {
            let _ = session.rollback();
        }
        outcome.map_err(database_error)
    }

    /// Rolls back the active transaction, discarding all pending writes.
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the database is closed, no transaction is active,
    /// or the rollback fails.
    #[wasm_bindgen(js_name = "rollbackTransaction")]
    pub fn rollback_transaction(&self) -> Result<(), JsValue> {
        self.check_open()?;
        let mut tx_slot = self.tx.borrow_mut();
        let session = tx_slot.as_mut().ok_or_else(|| {
            js_error_with_status(
                "No active transaction to roll back.",
                &grafeo_common::utils::GqlStatus::INVALID_TX_STATE,
            )
        })?;
        session.rollback().map_err(database_error)?;
        *tx_slot = None;
        Ok(())
    }

    /// Returns `true` while a transaction started by `beginTransaction()` is
    /// still active (not yet committed or rolled back).
    ///
    /// # Errors
    ///
    /// Returns `JsError` (`GRAFEO-T007`) once the database is closed.
    #[wasm_bindgen(js_name = "isTransactionActive")]
    pub fn is_transaction_active(&self) -> Result<bool, JsValue> {
        self.inner.check()?;
        Ok(self.tx.borrow().is_some())
    }

    /// Closes the database: rolls back an active transaction and releases
    /// what the database holds. Every later call, on the database and on the
    /// graph handles and views it handed out, throws `GRAFEO-T007`. Calling
    /// `close()` more than once is a no-op.
    ///
    /// Because WASM keeps all data in memory, `close()` does not persist
    /// anything: call `exportSnapshot()` first if you need persistence.
    ///
    /// # Errors
    ///
    /// Returns `JsError` if closing the database fails.
    pub fn close(&self) -> Result<(), JsValue> {
        // Closing rolls the transaction back; its emptied session goes after.
        let closed = self.inner.close();
        self.tx.borrow_mut().take();
        closed
    }

    fn check_open(&self) -> Result<(), JsValue> {
        self.inner.check()
    }

    /// Runs a GQL query, routing through the active transaction session when
    /// one exists so uncommitted writes remain visible to the caller.
    fn run_query(&self, query: &str) -> Result<grafeo_engine::database::QueryResult, JsValue> {
        let tx_slot = self.tx.borrow();
        if let Some(session) = tx_slot.as_ref() {
            session.execute(query).map_err(database_error)
        } else {
            drop(tx_slot);
            self.db()?.execute(query).map_err(database_error)
        }
    }

    /// Runs a query with an explicit language, routing through the active
    /// transaction session when one exists.
    fn run_language_query(
        &self,
        query: &str,
        language: &str,
        params: Option<HashMap<String, Value>>,
    ) -> Result<grafeo_engine::database::QueryResult, JsValue> {
        let tx_slot = self.tx.borrow();
        if let Some(session) = tx_slot.as_ref() {
            session
                .execute_language(query, language, params)
                .map_err(database_error)
        } else {
            drop(tx_slot);
            self.db()?
                .execute_language(query, language, params)
                .map_err(database_error)
        }
    }

    /// Executes a GQL query and returns results as an array of objects.
    ///
    /// Each row becomes a JavaScript object with column names as keys.
    ///
    /// ```js
    /// const results = db.execute("MATCH (p:Person) RETURN p.name, p.age");
    /// // [{name: "Alix", age: 30}, {name: "Gus", age: 25}]
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the query fails to parse or execute.
    pub fn execute(&self, query: &str) -> Result<JsValue, JsValue> {
        self.check_open()?;
        let result = self.run_query(query)?;

        rows_to_js(&result)
    }

    /// Executes a GQL query and returns raw columns, rows, and metadata.
    ///
    /// Returns `{ columns: string[], rows: any[][], executionTimeMs?: number,
    /// counters, warnings, profile? }`, `profile` for a `PROFILE` statement
    /// only. `warnings` lists what the statement raised (`{ code, kind,
    /// message }`, ordered by code), empty when nothing. `cellTypes` is the
    /// type each cell was built with, `{ columns: T[], runs: { from, columns:
    /// T[] }[] }`: the rows before the first run have `columns`, a run's rows
    /// its own. `T` is `"node"`, `"edge"`, `"path"`, `{ list: T }`, `{ tuple:
    /// T[] }`, `{ struct: { key: T } }`, `{ map: T }`, `"any"` or another
    /// type's name; an object in a row is a node or an edge exactly where its
    /// type says so (`{_id: 1, _labels: []}` returned as a map is a map).
    ///
    /// # Stability: Experimental
    ///
    /// The `profile` key: new in 0.6.0, its operators and keys may still
    /// change. The `warnings` key: new in 0.6.2, new warnings and kinds may
    /// come. The `cellTypes` key: new in 0.6.4, it may change or be removed.
    /// The rest is stable. See <https://grafeo.dev/stability/>.
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the query fails to parse or execute.
    #[wasm_bindgen(js_name = "executeRaw")]
    pub fn execute_raw(&self, query: &str) -> Result<JsValue, JsValue> {
        self.check_open()?;
        let result = self.run_query(query)?;

        raw_result_to_js(&result)
    }

    /// The edges of a node as `[neighborId, edgeId]` pairs, without a query:
    /// `options.direction` is `"out"` (default), `"in"` or `"both"` (which
    /// lists a self-loop once), and `options.edgeTypes` keeps only those
    /// types. Reads through the open transaction when there is one; a node
    /// that does not exist has none.
    ///
    /// ```js
    /// for (const [neighbor, edge] of db.getNodeEdges(alix, { edgeTypes: ["KNOWS"] })) { }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the database is closed, the ID is not a whole
    /// number, or the options are malformed.
    #[cfg(feature = "lpg-model")]
    #[wasm_bindgen(js_name = "getNodeEdges")]
    pub fn get_node_edges(&self, id: f64, options: JsValue) -> Result<JsValue, JsValue> {
        self.check_open()?;
        let node = node_id(id)?;
        let options: NodeEdgesOptions = if options.is_undefined() || options.is_null() {
            NodeEdgesOptions::default()
        } else {
            serde_wasm_bindgen::from_value(options)
                .map_err(|e| JsError::new(&format!("Invalid options: {e}")))?
        };
        let direction = match options.direction.as_deref() {
            None | Some("out" | "outgoing") => grafeo_engine::Direction::Outgoing,
            Some("in" | "incoming") => grafeo_engine::Direction::Incoming,
            Some("both") => grafeo_engine::Direction::Both,
            Some(other) => {
                return Err(js_error(&format!(
                    "direction must be 'out', 'in' or 'both', not '{other}'"
                )));
            }
        };
        let edge_types = options.edge_types.unwrap_or_default();
        let edge_types: Vec<&str> = edge_types.iter().map(String::as_str).collect();
        let edges = match self.tx.borrow().as_ref() {
            Some(session) => session.get_node_edges(node, direction, &edge_types),
            None => self.db()?.get_node_edges(node, direction, &edge_types),
        }
        .map_err(database_error)?;
        let array = Array::new_with_length(edges.len() as u32);
        for (i, (neighbor, edge)) in edges.iter().enumerate() {
            let pair = Array::new_with_length(2);
            pair.set(0, id_to_js(neighbor.as_u64())?);
            pair.set(1, id_to_js(edge.as_u64())?);
            array.set(i as u32, pair.into());
        }
        Ok(array.into())
    }

    /// Deletes a node and all its incident edges in one operation.
    ///
    /// Uses the active transaction when there is one, so the deletion can
    /// be committed or rolled back. Returns `false` if the node is absent.
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the database is closed, the ID is not a
    /// nonnegative safe integer, or the engine rejects the write.
    #[wasm_bindgen(js_name = "detachDeleteNode")]
    pub fn detach_delete_node(&self, id: f64) -> Result<bool, JsValue> {
        self.check_open()?;
        let id = node_id(id)?;
        let tx_slot = self.tx.borrow();
        if let Some(session) = tx_slot.as_ref() {
            session.detach_delete_node(id).map_err(database_error)
        } else {
            drop(tx_slot);
            self.db()?.detach_delete_node(id).map_err(database_error)
        }
    }

    /// Returns the number of nodes in the database.
    ///
    /// # Errors
    ///
    /// Throws the error of a read the store cannot do.
    #[wasm_bindgen(js_name = "nodeCount")]
    pub fn node_count(&self) -> Result<usize, JsValue> {
        self.db()?.node_count().map_err(database_error)
    }

    /// Returns the number of edges in the database.
    ///
    /// # Errors
    ///
    /// Throws the error of a read the store cannot do.
    #[wasm_bindgen(js_name = "edgeCount")]
    pub fn edge_count(&self) -> Result<usize, JsValue> {
        self.db()?.edge_count().map_err(database_error)
    }

    /// Clears all cached query plans.
    ///
    /// Forces re-parsing and re-optimization on next execution.
    ///
    /// # Errors
    ///
    /// Returns `JsError` (`GRAFEO-T007`) once the database is closed.
    #[wasm_bindgen(js_name = "clearPlanCache")]
    pub fn clear_plan_cache(&self) -> Result<(), JsValue> {
        self.db()?.clear_plan_cache();
        Ok(())
    }

    /// Executes a query using a specific query language.
    ///
    /// Supported languages: `"gql"`, `"cypher"`, `"sparql"`, `"gremlin"`, `"graphql"`, `"graphql-rdf"`, `"sql"`.
    /// Languages require their corresponding feature flag to be enabled.
    ///
    /// ```js
    /// const results = db.executeWithLanguage(
    ///   "MATCH (p:Person) RETURN p.name",
    ///   "cypher"
    /// );
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the language is unsupported or the query fails to parse or execute.
    #[wasm_bindgen(js_name = "executeWithLanguage")]
    pub fn execute_with_language(&self, query: &str, language: &str) -> Result<JsValue, JsValue> {
        self.execute_language_impl(query, language, None)
    }

    /// Exports the database to a binary snapshot.
    ///
    /// Returns a `Uint8Array` that can be stored in IndexedDB, localStorage,
    /// or sent over the network. Restore with `Database.importSnapshot()`.
    ///
    /// ```js
    /// const bytes = db.exportSnapshot();
    /// // Store in IndexedDB, download as file, etc.
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if snapshot serialisation fails.
    #[wasm_bindgen(js_name = "exportSnapshot")]
    pub fn export_snapshot(&self) -> Result<Vec<u8>, JsValue> {
        self.check_open()?;
        self.db()?.export_snapshot().map_err(database_error)
    }

    /// Exports the database to a tamper-evident binary snapshot.
    ///
    /// Prefixes the bytes with a `GSN1` magic header and appends an
    /// HMAC-SHA256 tag keyed by `key`. The same `key` passed to
    /// `importSnapshotSigned()` verifies integrity before deserialisation;
    /// mismatched or truncated snapshots are rejected.
    ///
    /// Use this form whenever snapshots are stored in locations the user
    /// cannot fully trust (IndexedDB, server-side storage, shared URLs).
    /// For ephemeral in-memory snapshots, `exportSnapshot()` is still fine.
    ///
    /// Key management: the browser has no built-in key store, so the caller
    /// owns key generation, storage, and rotation. Derive from a user
    /// password with `PBKDF2`/`HKDF` in JS, or generate a random 32-byte
    /// key and store it in an IndexedDB record the application controls.
    ///
    /// ```js
    /// const key = crypto.getRandomValues(new Uint8Array(32));
    /// const signed = db.exportSnapshotSigned(key);
    /// // ... later
    /// const restored = Database.importSnapshotSigned(signed, key);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the key is empty or snapshot serialisation fails.
    #[wasm_bindgen(js_name = "exportSnapshotSigned")]
    pub fn export_snapshot_signed(&self, key: &[u8]) -> Result<Vec<u8>, JsValue> {
        self.check_open()?;
        if key.is_empty() {
            return Err(js_error(
                "exportSnapshotSigned: key must not be empty (recommended: 32 random bytes)",
            ));
        }
        let payload = self.db()?.export_snapshot().map_err(database_error)?;
        Ok(signed_snapshot::wrap(key, &payload))
    }

    /// Creates a database from a binary snapshot.
    ///
    /// The `data` must have been produced by `exportSnapshot()`. `options`
    /// take the constructor's keys (`historyRetention`, `memoryLimit`): the
    /// database opens with them, or with the defaults, never with the
    /// settings of the database that exported the snapshot. Data past the
    /// memory limit opens and reads; writes that need memory throw
    /// `GRAFEO-S001`. `options.maxSnapshotBytes` caps the snapshot's size,
    /// by default at the memory limit.
    ///
    /// ```js
    /// const db = Database.importSnapshot(bytes, { memoryLimit: 256 * 1024 * 1024 });
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if `data` is past `maxSnapshotBytes`, is not a valid
    /// snapshot or does not decode, or an option is not valid.
    #[wasm_bindgen(js_name = "importSnapshot")]
    pub fn import_snapshot(
        data: &[u8],
        options: Option<js_sys::Object>,
    ) -> Result<Database, JsValue> {
        utils::set_panic_hook();
        let config = in_memory_config(options.as_ref())?;
        check_snapshot_size("importSnapshot", data.len(), options.as_ref())?;
        if signed_snapshot::looks_signed(data) {
            return Err(js_error(
                "importSnapshot: this snapshot was produced by exportSnapshotSigned. \
                 Use importSnapshotSigned(data, key) to verify and restore it.",
            ));
        }
        let inner = GrafeoDB::import_snapshot_with_config(data, config).map_err(database_error)?;
        Ok(Database::from_engine(inner))
    }

    /// Creates a database from a tamper-evident binary snapshot.
    ///
    /// Verifies the HMAC-SHA256 tag produced by `exportSnapshotSigned()` in
    /// constant time before deserialising. Rejects snapshots that are
    /// truncated, tagged with a different key, or missing the `GSN1` header.
    ///
    /// `options` take the constructor's keys and `maxSnapshotBytes`, as
    /// `importSnapshot`'s do.
    ///
    /// ```js
    /// const restored = Database.importSnapshotSigned(signed, key, { memoryLimit: 256 * 1024 * 1024 });
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the key is empty, the data is past
    /// `maxSnapshotBytes`, the header is missing, the MAC does not verify, or
    /// deserialisation fails.
    #[wasm_bindgen(js_name = "importSnapshotSigned")]
    pub fn import_snapshot_signed(
        data: &[u8],
        key: &[u8],
        options: Option<js_sys::Object>,
    ) -> Result<Database, JsValue> {
        utils::set_panic_hook();
        if key.is_empty() {
            return Err(js_error("importSnapshotSigned: key must not be empty"));
        }
        let config = in_memory_config(options.as_ref())?;
        check_snapshot_size("importSnapshotSigned", data.len(), options.as_ref())?;
        // A snapshot that does not verify is data that is not what it should
        // be (GQLSTATUS 22000, as a damaged file is).
        let payload = signed_snapshot::unwrap(key, data).map_err(|message| {
            js_error_with_status(&message, &grafeo_common::utils::GqlStatus::DATA_EXCEPTION)
        })?;
        let inner =
            GrafeoDB::import_snapshot_with_config(payload, config).map_err(database_error)?;
        Ok(Database::from_engine(inner))
    }

    /// Returns schema information: the labels, edge types and property keys
    /// in use, each sorted by name, with each label's and edge type's
    /// properties and the labels each edge type connects.
    ///
    /// ```js
    /// const schema = db.schema();
    /// // { mode: "lpg", labels: [{ name, count, properties }],
    /// //   edge_types: [{ name, count, properties, endpoints }], property_keys: [...] }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the schema info cannot be serialised to a JS value,
    /// and the error of a read the store cannot do.
    pub fn schema(&self) -> Result<JsValue, JsValue> {
        let info = self.db()?.schema().map_err(database_error)?;
        serde_wasm_bindgen::to_value(&info).map_err(|e| js_error(&e.to_string()))
    }

    /// Creates a text index on a label+property pair for full-text (BM25) search.
    ///
    /// Indexes all existing nodes with matching label and string property values.
    /// `options` sets the BM25 parameters `k1` (at least 0, default 1.2) and
    /// `b` (0 to 1, default 0.75), the `tokenizer` (`"simple"`, the default,
    /// `"standard"` or `"cjk_bigram"`) and the `stopWords` in place of the
    /// tokenizer's own.
    ///
    /// ```js
    /// db.createTextIndex("Article", "content");
    /// db.createTextIndex("Note", "body", { tokenizer: "cjk_bigram", k1: 1.5 });
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if `options` cannot be deserialised, names an unknown
    /// tokenizer or k1 or b out of range, or the text index cannot be created.
    #[cfg(feature = "text-index")]
    #[wasm_bindgen(js_name = "createTextIndex")]
    pub fn create_text_index(
        &self,
        label: &str,
        property: &str,
        options: Option<JsValue>,
    ) -> Result<(), JsValue> {
        let opts: TextIndexOptionsJs = match options {
            Some(options) if !options.is_undefined() && !options.is_null() => {
                serde_wasm_bindgen::from_value(options)
                    .map_err(|e| JsError::new(&format!("Invalid options: {e}")))?
            }
            _ => TextIndexOptionsJs::default(),
        };
        let options = grafeo_engine::TextIndexOptions::from_parts(
            opts.k1,
            opts.b,
            opts.tokenizer.as_deref(),
            opts.stop_words.as_deref(),
        )
        .map_err(database_error)?;
        self.db()?
            .create_text_index_with(label, property, options)
            .map_err(database_error)
    }

    /// Drops a text index on a label+property pair.
    ///
    /// Returns `true` if the index existed and was removed.
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the index cannot be dropped.
    #[cfg(feature = "text-index")]
    #[wasm_bindgen(js_name = "dropTextIndex")]
    pub fn drop_text_index(&self, label: &str, property: &str) -> Result<bool, JsValue> {
        self.db()?
            .drop_text_index(label, property)
            .map_err(database_error)
    }

    /// Rebuilds a text index by re-scanning all matching nodes.
    ///
    /// Use after bulk imports to refresh the index.
    ///
    /// # Errors
    ///
    /// Returns `JsError` if no text index exists for the given label and property, or if rebuilding fails.
    #[cfg(feature = "text-index")]
    #[wasm_bindgen(js_name = "rebuildTextIndex")]
    pub fn rebuild_text_index(&self, label: &str, property: &str) -> Result<(), JsValue> {
        self.db()?
            .rebuild_text_index(label, property)
            .map_err(database_error)
    }

    /// Performs full-text search using BM25 ranking.
    ///
    /// Returns an array of `{id, score}` objects, ordered by relevance.
    /// `options.filters` takes property filters as `vectorSearch()` does
    /// (equality, or operators such as `{rank: {$gt: 19}}`): only matching
    /// nodes are searched, so up to `k` of them come back.
    ///
    /// ```js
    /// db.createTextIndex("Article", "content");
    /// const results = db.textSearch("Article", "content", "graph database", 10);
    /// // [{id: 42, score: 2.5}, {id: 17, score: 1.8}]
    /// const berlin = db.textSearch("Article", "content", "graph", 10,
    ///   { filters: { city: "Berlin" } });
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if `options` cannot be deserialised, no text index exists for the
    /// label/property pair, or the search fails.
    #[cfg(feature = "text-index")]
    #[wasm_bindgen(js_name = "textSearch")]
    pub fn text_search(
        &self,
        label: &str,
        property: &str,
        query: &str,
        k: usize,
        options: Option<JsValue>,
    ) -> Result<JsValue, JsValue> {
        let raw_options = options.unwrap_or(JsValue::UNDEFINED);
        let filters = search_filters(&raw_options)?;
        let results = self
            .db()?
            .text_search(label, property, query, k, filters.as_ref())
            .map_err(database_error)?;

        let arr = Array::new_with_length(results.len() as u32);
        for (i, (id, score)) in results.iter().enumerate() {
            let obj = js_sys::Object::new();
            let _ = js_sys::Reflect::set(
                &obj,
                &JsValue::from_str("id"),
                &JsValue::from_f64(id.0 as f64),
            );
            let _ = js_sys::Reflect::set(
                &obj,
                &JsValue::from_str("score"),
                &JsValue::from_f64(*score),
            );
            arr.set(i as u32, obj.into());
        }
        Ok(arr.into())
    }

    /// Performs hybrid search combining text (BM25) and vector similarity.
    /// Returns an array of `{id, score}` objects, best first.
    ///
    /// The options, all optional:
    /// - `queryVector` (a `Float32Array` or an array of numbers): the query
    ///   of the vector half; without it only the text half runs.
    /// - `fusion`: `"rrf"` (Reciprocal Rank Fusion, the default) or
    ///   `"weighted"`, with `weights` as `[text, vector]` (default `[0.5, 0.5]`).
    /// - `ef`: the beam width of the vector half, as for `vectorSearch()`
    ///   (default: the index's).
    /// - `filters`: property filters as `vectorSearch()` takes them (equality,
    ///   or operators such as `{rank: {$gt: 19}}`); the search keeps only
    ///   matching nodes before fusion, so up to `k` matching nodes come back.
    ///
    /// ```js
    /// const results = db.hybridSearch("Article", "content", "embedding", "graph databases", 10,
    ///   { queryVector: new Float32Array([0.1, 0.9, 0.3]), ef: 200, filters: { city: "Berlin" } });
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if `options` cannot be deserialised, `fusion` names
    /// another method, or the search fails.
    #[cfg(feature = "hybrid-search")]
    #[wasm_bindgen(js_name = "hybridSearch")]
    pub fn hybrid_search(
        &self,
        label: &str,
        text_property: &str,
        vector_property: &str,
        query_text: &str,
        k: usize,
        options: Option<JsValue>,
    ) -> Result<JsValue, JsValue> {
        let raw_options = options.unwrap_or(JsValue::UNDEFINED);
        let filters = search_filters(&raw_options)?;
        let opts: HybridSearchOptionsJs = if raw_options.is_undefined() || raw_options.is_null() {
            HybridSearchOptionsJs::default()
        } else {
            serde_wasm_bindgen::from_value(raw_options)
                .map_err(|e| JsError::new(&format!("Invalid options: {e}")))?
        };
        let fusion = match opts.fusion.as_deref() {
            None => None,
            Some("rrf") => Some(grafeo_engine::FusionMethod::Rrf { k: 60 }),
            Some("weighted") => Some(grafeo_engine::FusionMethod::Weighted {
                weights: opts.weights.unwrap_or_else(|| vec![0.5, 0.5]),
            }),
            Some(other) => {
                return Err(js_error(&format!(
                    "fusion must be \"rrf\" or \"weighted\", got \"{other}\""
                )));
            }
        };

        let mut options = grafeo_engine::database::HybridSearchOptions::new();
        options.query_vector = opts.query_vector.as_deref();
        options.ef = opts.ef;
        options.fusion = fusion;
        options.filters = filters.as_ref();

        let results = self
            .db()?
            .hybrid_search_with(
                label,
                text_property,
                vector_property,
                query_text,
                k,
                &options,
            )
            .map_err(database_error)?;

        let arr = Array::new_with_length(results.len() as u32);
        for (i, (id, score)) in results.iter().enumerate() {
            let obj = js_sys::Object::new();
            let _ = js_sys::Reflect::set(
                &obj,
                &JsValue::from_str("id"),
                &JsValue::from_f64(id.0 as f64),
            );
            let _ = js_sys::Reflect::set(
                &obj,
                &JsValue::from_str("score"),
                &JsValue::from_f64(*score),
            );
            arr.set(i as u32, obj.into());
        }
        Ok(arr.into())
    }

    // ── Vector Index ──────────────────────────────────────────────────

    /// Creates a vector (HNSW) index on a label+property pair.
    ///
    /// Indexes all existing nodes whose property value is a float array.
    ///
    /// ```js
    /// db.createVectorIndex("Doc", "embedding", {
    ///   dimensions: 384,
    ///   metric: "cosine",       // "cosine" | "euclidean" | "dot_product" | "manhattan"
    ///   m: 16,                  // HNSW links per node
    ///   efConstruction: 128,    // build beam width
    /// });
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if `options` cannot be deserialised or the vector index cannot be created.
    #[cfg(feature = "vector-index")]
    #[wasm_bindgen(js_name = "createVectorIndex")]
    pub fn create_vector_index(
        &self,
        label: &str,
        property: &str,
        options: JsValue,
    ) -> Result<(), JsValue> {
        let opts: VectorIndexOptions = if options.is_undefined() || options.is_null() {
            VectorIndexOptions::default()
        } else {
            serde_wasm_bindgen::from_value(options)
                .map_err(|e| JsError::new(&format!("Invalid options: {e}")))?
        };

        self.db()?
            .create_vector_index(
                label,
                property,
                opts.dimensions,
                opts.metric.as_deref(),
                opts.m,
                opts.ef_construction,
                opts.quantization.as_deref(),
            )
            .map_err(database_error)
    }

    /// Drops a vector index on a label+property pair.
    ///
    /// Returns `true` if the index existed and was removed.
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the index cannot be dropped.
    #[cfg(feature = "vector-index")]
    #[wasm_bindgen(js_name = "dropVectorIndex")]
    pub fn drop_vector_index(&self, label: &str, property: &str) -> Result<bool, JsValue> {
        self.db()?
            .drop_vector_index(label, property)
            .map_err(database_error)
    }

    /// Rebuilds a vector index by re-scanning all matching nodes.
    ///
    /// Use after bulk imports to refresh the index. Preserves existing
    /// configuration (dimensions, metric, M, ef_construction).
    ///
    /// # Errors
    ///
    /// Returns `JsError` if no vector index exists for the given label and property, or if rebuilding fails.
    #[cfg(feature = "vector-index")]
    #[wasm_bindgen(js_name = "rebuildVectorIndex")]
    pub fn rebuild_vector_index(&self, label: &str, property: &str) -> Result<(), JsValue> {
        self.db()?
            .rebuild_vector_index(label, property)
            .map_err(database_error)
    }

    /// Performs k-nearest-neighbor vector search.
    ///
    /// Returns an array of `{id, distance}` objects, ordered by proximity.
    ///
    /// ```js
    /// db.createVectorIndex("Doc", "embedding");
    /// const results = db.vectorSearch("Doc", "embedding",
    ///   new Float32Array([1.0, 0.0, 0.0]), 10, { ef: 200 });
    /// // [{id: 42, distance: 0.12}, {id: 17, distance: 0.34}]
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if `options` cannot be deserialised, no vector index exists, or the search fails.
    #[cfg(feature = "vector-index")]
    #[wasm_bindgen(js_name = "vectorSearch")]
    pub fn vector_search(
        &self,
        label: &str,
        property: &str,
        query: &[f32],
        k: usize,
        options: JsValue,
    ) -> Result<JsValue, JsValue> {
        let raw_options = options.clone();
        let opts: VectorSearchOptions = if options.is_undefined() || options.is_null() {
            VectorSearchOptions::default()
        } else {
            serde_wasm_bindgen::from_value(options)
                .map_err(|e| JsError::new(&format!("Invalid options: {e}")))?
        };

        let filters = search_filters(&raw_options)?;

        let results = self
            .db()?
            .vector_search(label, property, query, k, opts.ef, filters.as_ref())
            .map_err(database_error)?;

        Ok(vector_results_to_js(&results))
    }

    /// Searches several query vectors of one dimension at once.
    /// `options.ef` sets the search width (default: the index's) and
    /// `options.filters` keeps only nodes whose properties equal the given
    /// values. Returns one `[{id, distance}]` array per query, nearest first.
    ///
    /// ```js
    /// const results = db.batchVectorSearch("Doc", "embedding", [[1, 0], [0, 1]], 5);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the arguments are malformed, no vector index
    /// exists, or the search fails.
    #[cfg(feature = "vector-index")]
    #[wasm_bindgen(js_name = "batchVectorSearch")]
    pub fn batch_vector_search(
        &self,
        label: &str,
        property: &str,
        queries: JsValue,
        k: usize,
        options: JsValue,
    ) -> Result<JsValue, JsValue> {
        self.check_open()?;
        let queries: Vec<Vec<f32>> = serde_wasm_bindgen::from_value(queries).map_err(|e| {
            JsError::new(&format!("queries must be an array of number arrays: {e}"))
        })?;
        let raw_options = options.clone();
        let options: BatchSearchOptions = if options.is_undefined() || options.is_null() {
            BatchSearchOptions::default()
        } else {
            serde_wasm_bindgen::from_value(options)
                .map_err(|e| JsError::new(&format!("Invalid options: {e}")))?
        };
        let filters = search_filters(&raw_options)?;
        let results = self
            .db()?
            .batch_vector_search(label, property, &queries, k, options.ef, filters.as_ref())
            .map_err(database_error)?;
        let array = Array::new_with_length(results.len() as u32);
        for (i, hits) in results.iter().enumerate() {
            array.set(i as u32, vector_results_to_js(hits));
        }
        Ok(array.into())
    }

    /// Performs Maximal Marginal Relevance search for diverse results.
    ///
    /// Balances relevance and diversity via the `lambda` parameter
    /// (1.0 = pure relevance, 0.0 = pure diversity).
    ///
    /// ```js
    /// const results = db.mmrSearch("Doc", "embedding",
    ///   new Float32Array([1.0, 0.0, 0.0]), 5, { fetchK: 20, lambda: 0.7 });
    /// // [{id, distance}]
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if `options` cannot be deserialised, no vector index exists, or the search fails.
    #[cfg(feature = "vector-index")]
    #[wasm_bindgen(js_name = "mmrSearch")]
    pub fn mmr_search(
        &self,
        label: &str,
        property: &str,
        query: &[f32],
        k: usize,
        options: JsValue,
    ) -> Result<JsValue, JsValue> {
        let raw_options = options.clone();
        let opts: MmrSearchOptions = if options.is_undefined() || options.is_null() {
            MmrSearchOptions::default()
        } else {
            serde_wasm_bindgen::from_value(options)
                .map_err(|e| JsError::new(&format!("Invalid options: {e}")))?
        };

        let filters = search_filters(&raw_options)?;

        let results = self
            .db()?
            .mmr_search(
                label,
                property,
                query,
                k,
                opts.fetch_k,
                opts.lambda,
                opts.ef,
                filters.as_ref(),
            )
            .map_err(database_error)?;

        Ok(vector_results_to_js(&results))
    }

    /// Executes a GQL query with parameters and returns results as an array of objects.
    ///
    /// Parameters are passed as a JavaScript object with string keys.
    /// Use `$name` syntax in the query to reference parameters.
    ///
    /// ```js
    /// const results = db.executeWithParams(
    ///   "MATCH (p:Person {name: $name}) RETURN p.name, p.age",
    ///   { name: "Alix" }
    /// );
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if `params` is not a valid object, or if the query fails to parse or execute.
    #[wasm_bindgen(js_name = "executeWithParams")]
    pub fn execute_with_params(&self, query: &str, params: JsValue) -> Result<JsValue, JsValue> {
        self.execute_language_impl(query, "gql", Some(params))
    }

    /// Executes a query using a specific language with parameters.
    ///
    /// Combines language selection with parameterised queries.
    ///
    /// ```js
    /// const results = db.executeWithLanguageAndParams(
    ///   "MATCH (p:Person {name: $name}) RETURN p.name",
    ///   "cypher",
    ///   { name: "Alix" }
    /// );
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if `params` is invalid, the language is unsupported, or the query fails.
    #[wasm_bindgen(js_name = "executeWithLanguageAndParams")]
    pub fn execute_with_language_and_params(
        &self,
        query: &str,
        language: &str,
        params: JsValue,
    ) -> Result<JsValue, JsValue> {
        self.execute_language_impl(query, language, Some(params))
    }

    /// Executes a Cypher query and returns results as an array of objects.
    ///
    /// Requires the `cypher` feature flag.
    ///
    /// ```js
    /// const results = db.executeCypher("MATCH (p:Person) RETURN p.name");
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the Cypher query fails to parse or execute.
    #[cfg(feature = "cypher")]
    #[wasm_bindgen(js_name = "executeCypher")]
    pub fn execute_cypher(&self, query: &str) -> Result<JsValue, JsValue> {
        self.execute_language_impl(query, "cypher", None)
    }

    /// Executes a Gremlin query and returns results as an array of objects.
    ///
    /// Requires the `gremlin` feature flag.
    ///
    /// ```js
    /// const results = db.executeGremlin("g.V().hasLabel('Person').values('name')");
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the Gremlin query fails to parse or execute.
    #[cfg(feature = "gremlin")]
    #[wasm_bindgen(js_name = "executeGremlin")]
    pub fn execute_gremlin(&self, query: &str) -> Result<JsValue, JsValue> {
        self.execute_language_impl(query, "gremlin", None)
    }

    /// Executes a GraphQL query and returns results as an array of objects.
    ///
    /// Requires the `graphql` feature flag.
    ///
    /// ```js
    /// const results = db.executeGraphql("{ Person { name age } }");
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the GraphQL query fails to parse or execute.
    #[cfg(feature = "graphql")]
    #[wasm_bindgen(js_name = "executeGraphql")]
    pub fn execute_graphql(&self, query: &str) -> Result<JsValue, JsValue> {
        self.execute_language_impl(query, "graphql", None)
    }

    /// Executes a SPARQL query and returns results as an array of objects.
    ///
    /// Requires the `sparql` feature flag.
    ///
    /// ```js
    /// const results = db.executeSparql("SELECT ?name WHERE { ?p a :Person ; :name ?name }");
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the SPARQL query fails to parse or execute.
    #[cfg(feature = "sparql")]
    #[wasm_bindgen(js_name = "executeSparql")]
    pub fn execute_sparql(&self, query: &str) -> Result<JsValue, JsValue> {
        self.execute_language_impl(query, "sparql", None)
    }

    /// Executes a SQL/PGQ query and returns results as an array of objects.
    ///
    /// Requires the `sql-pgq` feature flag.
    ///
    /// ```js
    /// const results = db.executeSql("SELECT * FROM GRAPH_TABLE (...)");
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the SQL/PGQ query fails to parse or execute.
    #[cfg(feature = "sql-pgq")]
    #[wasm_bindgen(js_name = "executeSql")]
    pub fn execute_sql(&self, query: &str) -> Result<JsValue, JsValue> {
        self.execute_language_impl(query, "sql", None)
    }

    /// Executes a query in a specific language and returns raw columns, rows, and metadata.
    ///
    /// Returns `{ columns: string[], rows: any[][], executionTimeMs?: number }`.
    ///
    /// ```js
    /// const raw = db.executeRawWithLanguage("MATCH (p:Person) RETURN p.name", "cypher");
    /// // { columns: ["p.name"], rows: [["Alix"], ["Gus"]], executionTimeMs: 0.5 }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the database is closed, the language is unsupported, or the query
    /// fails to parse or execute.
    #[wasm_bindgen(js_name = "executeRawWithLanguage")]
    pub fn execute_raw_with_language(
        &self,
        query: &str,
        language: &str,
    ) -> Result<JsValue, JsValue> {
        self.check_open()?;
        // In the open transaction, if there is one, like the other execute methods.
        let result = self.run_language_query(query, language, None)?;
        raw_result_to_js(&result)
    }

    /// Executes a GQL query with parameters and returns raw columns, rows, and
    /// metadata, like `executeRaw`.
    ///
    /// ```js
    /// const raw = db.executeRawWithParams("RETURN $tags AS tags", { tags: ["a", "b"] });
    /// // { columns: ["tags"], rows: [[["a", "b"]]], executionTimeMs: 0.1 }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if `params` is not a valid object, or if the query fails to parse or execute.
    #[wasm_bindgen(js_name = "executeRawWithParams")]
    pub fn execute_raw_with_params(
        &self,
        query: &str,
        params: JsValue,
    ) -> Result<JsValue, JsValue> {
        self.execute_raw_with_language_and_params(query, "gql", params)
    }

    /// Executes a query in a specific language with parameters and returns raw
    /// columns, rows, and metadata, like `executeRawWithLanguage`.
    ///
    /// ```js
    /// const raw = db.executeRawWithLanguageAndParams(
    ///   "RETURN $city AS city",
    ///   "cypher",
    ///   { city: { name: "Amsterdam" } }
    /// );
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if `params` is invalid, the language is unsupported, or the query fails.
    #[wasm_bindgen(js_name = "executeRawWithLanguageAndParams")]
    pub fn execute_raw_with_language_and_params(
        &self,
        query: &str,
        language: &str,
        params: JsValue,
    ) -> Result<JsValue, JsValue> {
        self.check_open()?;
        let param_map = Self::convert_params(Some(params))?;
        let result = self.run_language_query(query, language, param_map)?;
        raw_result_to_js(&result)
    }

    /// Batch-imports LPG (Labeled Property Graph) data from a structured object.
    ///
    /// Nodes are created first, then edges. Edge `source`/`target` fields are
    /// zero-based indexes into the `nodes` array, so you can reference newly
    /// created nodes without knowing their database IDs.
    ///
    /// Returns `{ nodes: number, edges: number }` with the counts of created
    /// entities.
    ///
    /// ```js
    /// const result = db.importLpg({
    ///   nodes: [
    ///     { labels: ["Person"], properties: { name: "Alix", age: 30 } },
    ///     { labels: ["Person"], properties: { name: "Gus", age: 25 } },
    ///   ],
    ///   edges: [
    ///     { source: 0, target: 1, type: "KNOWS", properties: { since: 2020 } }
    ///   ]
    /// });
    /// // { nodes: 2, edges: 1 }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if `data` cannot be deserialised or if an edge references an out-of-bounds node index.
    /// The import is one transaction: after an error nothing of it is kept.
    #[wasm_bindgen(js_name = "importLpg")]
    pub fn import_lpg(&self, data: JsValue) -> Result<JsValue, JsValue> {
        self.check_open()?;
        let import: LpgImport = serde_wasm_bindgen::from_value(data.clone())
            .map_err(|e| JsError::new(&format!("Invalid LPG data: {e}")))?;
        // The properties straight from the JavaScript value, as a property is
        // (through JSON a BigInt past u64 would not convert).
        let array = |key: &str| {
            let items = types::js_field(&data, key);
            if Array::is_array(&items) {
                Array::from(&items)
            } else {
                Array::new()
            }
        };
        let raw_nodes = array("nodes");
        let raw_edges = array("edges");
        let properties = |items: &Array, i: u32, what: &str| {
            types::js_properties(&types::js_field(&items.get(i), "properties"))
                .map(|entries| {
                    entries
                        .into_iter()
                        .map(|(key, value)| (PropertyKey::new(key), value))
                        .collect::<Vec<_>>()
                })
                .map_err(|error| js_error(&format!("{what}[{i}]: {error}")))
        };

        // One transaction: a node or edge that fails, or an edge index out of
        // bounds, rolls back everything before it (the session's drop rolls
        // back).
        let mut session = self.db()?.session();
        session.begin_transaction().map_err(database_error)?;

        // Phase 1: create all nodes, collecting their IDs
        let mut node_ids = Vec::with_capacity(import.nodes.len());
        for (i, node) in (0..).zip(&import.nodes) {
            let labels: Vec<&str> = node.labels.iter().map(String::as_str).collect();
            let props = properties(&raw_nodes, i, "nodes")?;
            let id = session
                .create_node_with_props(&labels, props)
                .map_err(database_error)?;
            node_ids.push(id);
        }

        // Phase 2: create edges using index-relative source/target
        let mut edge_count: u32 = 0;
        for (i, edge) in (0..).zip(&import.edges) {
            let src = *node_ids.get(edge.source).ok_or_else(|| {
                JsError::new(&format!(
                    "edges[{i}].source index {} out of bounds (0..{})",
                    edge.source,
                    node_ids.len()
                ))
            })?;
            let dst = *node_ids.get(edge.target).ok_or_else(|| {
                JsError::new(&format!(
                    "edges[{i}].target index {} out of bounds (0..{})",
                    edge.target,
                    node_ids.len()
                ))
            })?;
            let props = properties(&raw_edges, i, "edges")?;
            session
                .create_edge_with_props(src, dst, &edge.edge_type, props)
                .map_err(database_error)?;
            edge_count += 1;
        }
        session.commit().map_err(database_error)?;

        let result = js_sys::Object::new();
        let _ = js_sys::Reflect::set(
            &result,
            &JsValue::from_str("nodes"),
            &JsValue::from_f64(f64::from(node_ids.len() as u32)),
        );
        let _ = js_sys::Reflect::set(
            &result,
            &JsValue::from_str("edges"),
            &JsValue::from_f64(f64::from(edge_count)),
        );
        Ok(result.into())
    }

    /// Batch-imports RDF triples from a structured object.
    ///
    /// Each triple has a `subject`, `predicate`, and `object`. Subjects and
    /// predicates are IRI strings (or blank nodes prefixed with `_:`). The
    /// object can be a plain string (treated as IRI) or a structured literal:
    ///
    /// ```js
    /// const result = db.importRdf({
    ///   triples: [
    ///     {
    ///       subject: "http://example.org/Alix",
    ///       predicate: "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
    ///       object: "http://example.org/Person"
    ///     },
    ///     {
    ///       subject: "http://example.org/Alix",
    ///       predicate: "http://example.org/name",
    ///       object: { value: "Alix" }
    ///     },
    ///     {
    ///       subject: "http://example.org/Alix",
    ///       predicate: "http://example.org/age",
    ///       object: { value: "30", datatype: "http://www.w3.org/2001/XMLSchema#integer" }
    ///     }
    ///   ]
    /// });
    /// // { triples: 3 }
    /// ```
    ///
    /// Requires the `rdf-model` feature (in the `rdf`, `sparql` and `full` builds).
    ///
    /// # Errors
    ///
    /// Returns `JsError` if `data` cannot be deserialised as an RDF import payload.
    #[cfg(feature = "rdf-model")]
    #[wasm_bindgen(js_name = "importRdf")]
    pub fn import_rdf(&self, data: JsValue) -> Result<JsValue, JsValue> {
        use grafeo_core::graph::rdf::Term;

        self.check_open()?;
        let import: RdfImport = serde_wasm_bindgen::from_value(data)
            .map_err(|e| JsError::new(&format!("Invalid RDF data: {e}")))?;

        let triples = import.triples.into_iter().map(|t| {
            let subject = string_to_rdf_term(&t.subject);
            let predicate = string_to_rdf_term(&t.predicate);
            let object = match t.object {
                RdfObjectSpec::Iri(ref s) => string_to_rdf_term(s),
                RdfObjectSpec::Literal {
                    ref value,
                    ref datatype,
                    ref language,
                } => {
                    if let Some(lang) = language {
                        Term::lang_literal(value.as_str(), lang.as_str())
                    } else if let Some(dt) = datatype {
                        Term::typed_literal(value.as_str(), dt.as_str())
                    } else {
                        Term::literal(value.as_str())
                    }
                }
            };
            grafeo_core::graph::rdf::Triple::new(subject, predicate, object)
        });

        let inserted = self
            .db()?
            .batch_insert_rdf(triples)
            .map_err(database_error)?;

        let result = js_sys::Object::new();
        let _ = js_sys::Reflect::set(
            &result,
            &JsValue::from_str("triples"),
            &JsValue::from_f64(inserted as f64),
        );
        Ok(result.into())
    }

    /// Returns a hierarchical memory usage breakdown.
    ///
    /// The returned object mirrors the engine's `MemoryUsage` struct, with
    /// its keys as the engine names them: `total_bytes`, `limit_bytes` (the
    /// memory limit), `query_limit_bytes` (what one statement may hold), the
    /// `store`, `indexes`, `mvcc`, `caches`, `string_pool` and
    /// `buffer_manager` sections, `rdf` when it holds anything, and
    /// `spill` (a WebAssembly build has no change log, so no `cdc`).
    ///
    /// ```js
    /// const usage = db.memoryUsage();
    /// console.log(`Total: ${usage.total_bytes} bytes`);
    /// console.log(`Store: ${usage.store.total_bytes} bytes`);
    /// console.log(`Indexes: ${usage.indexes.total_bytes} bytes`);
    /// ```
    ///
    /// # Stability: Experimental
    ///
    /// The call is stable; the keys and what each one counts follow the
    /// storage engine and may change in any release. See <https://grafeo.dev/stability/>.
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the memory usage data cannot be serialised to a JS value.
    #[wasm_bindgen(js_name = "memoryUsage")]
    pub fn memory_usage(&self) -> Result<JsValue, JsValue> {
        let usage = self.db()?.memory_usage();
        serde_wasm_bindgen::to_value(&usage).map_err(|e| js_error(&e.to_string()))
    }

    /// Returns high-level database information (counts, mode, features).
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the info data cannot be serialised to a JS value,
    /// and the error of a read the store cannot do.
    pub fn info(&self) -> Result<JsValue, JsValue> {
        let info = self.db()?.info().map_err(database_error)?;
        serde_wasm_bindgen::to_value(&info).map_err(|e| js_error(&e.to_string()))
    }

    /// Compacts the database: drops the old versions no open transaction can
    /// see any more (a database in memory, as every WASM database is, writes
    /// no checkpoint), and returns what it did:
    /// `{checkpointed, versions_collected, rows_compressed, duration_ms}`. `compact()` no
    /// longer builds a separate columnar store.
    ///
    /// # Errors
    ///
    /// Returns `JsError` after a commit that did not complete.
    pub fn compact(&self) -> Result<JsValue, JsValue> {
        let report = self.inner.borrow_mut()?.compact().map_err(database_error)?;
        serde_wasm_bindgen::to_value(&report).map_err(|e| js_error(&e.to_string()))
    }

    /// Bulk-imports rows (array of objects) as nodes or edges.
    ///
    /// This is the WASM equivalent of Python's `import_df()`: each object
    /// in the array becomes a node or edge, with object keys as property names.
    ///
    /// **Node import** (`mode: "nodes"`): requires `label` (string or string[]).
    /// All object keys become node properties.
    ///
    /// **Edge import** (`mode: "edges"`): requires `edgeType`. The `source`
    /// and `target` keys in each object must contain integer node IDs.
    /// Remaining keys become edge properties. Override column names with
    /// the `source` and `target` options (default `"source"` / `"target"`).
    ///
    /// Returns the number of created entities.
    ///
    /// ```js
    /// // Import nodes
    /// const count = db.importRows(
    ///   [{ name: "Alix", age: 30 }, { name: "Gus", age: 25 }],
    ///   { mode: "nodes", label: "Person" }
    /// );
    ///
    /// // Import edges
    /// const edgeCount = db.importRows(
    ///   [{ source: 0, target: 1, since: 2020 }],
    ///   { mode: "edges", edgeType: "KNOWS" }
    /// );
    ///
    /// // Custom source/target column names
    /// const edgeCount2 = db.importRows(
    ///   [{ from: 0, to: 1 }],
    ///   { mode: "edges", edgeType: "KNOWS", source: "from", target: "to" }
    /// );
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `JsError` if:
    /// - `options` cannot be deserialised or has an invalid `mode`.
    /// - `rows` is not an array of objects.
    /// - A required column (`label`, `edgeType`, `source`, `target`) is missing.
    /// - A source/target value is not a valid non-negative integer.
    ///
    /// The rows go in as one transaction: after an error none of them is kept.
    #[wasm_bindgen(js_name = "importRows")]
    pub fn import_rows(&self, rows: JsValue, options: JsValue) -> Result<u32, JsValue> {
        self.check_open()?;
        let opts: ImportRowsOptions = serde_wasm_bindgen::from_value(options)
            .map_err(|e| JsError::new(&format!("Invalid options: {e}")))?;
        // Each row straight from the JavaScript value, as a property is.
        let data = types::js_rows(&rows).map_err(|error| js_error(&error))?;

        // One transaction: a row that fails rolls back every row before it
        // (the session's drop rolls back).
        let mut session = self.db()?.session();
        session.begin_transaction().map_err(database_error)?;
        let mut count: u32 = 0;

        match opts.mode.as_str() {
            "nodes" => {
                let labels = opts.labels()?;
                let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();

                for row in data {
                    let props: Vec<(PropertyKey, Value)> = row
                        .into_iter()
                        .filter(|(_, v)| !v.is_null())
                        .map(|(k, v)| (PropertyKey::new(k), v))
                        .collect();
                    session
                        .create_node_with_props(&label_refs, props)
                        .map_err(|e| JsError::new(&format!("rows[{count}]: {e}")))?;
                    count += 1;
                }
            }
            "edges" => {
                let edge_type = opts
                    .edge_type
                    .as_deref()
                    .ok_or_else(|| JsError::new("edgeType is required for mode 'edges'"))?;
                let source_col = opts.source.as_deref().unwrap_or("source");
                let target_col = opts.target.as_deref().unwrap_or("target");

                for (i, row) in data.into_iter().enumerate() {
                    let column = |name: &str| {
                        row.iter()
                            .find(|(key, _)| key == name)
                            .map(|(_, value)| value)
                            .ok_or_else(|| {
                                JsError::new(&format!("rows[{i}]: missing '{name}' column"))
                            })
                    };
                    let src_id = value_to_node_id(column(source_col)?, source_col, i)?;
                    let dst_id = value_to_node_id(column(target_col)?, target_col, i)?;

                    let props: Vec<(PropertyKey, Value)> = row
                        .into_iter()
                        .filter(|(k, v)| k != source_col && k != target_col && !v.is_null())
                        .map(|(k, v)| (PropertyKey::new(k), v))
                        .collect();

                    session
                        .create_edge_with_props(src_id, dst_id, edge_type, props)
                        .map_err(|e| JsError::new(&format!("rows[{i}]: {e}")))?;
                    count += 1;
                }
            }
            other => {
                return Err(js_error(&format!(
                    "mode must be 'nodes' or 'edges', got '{other}'"
                )));
            }
        }

        session.commit().map_err(database_error)?;
        Ok(count)
    }

    /// Returns the Grafeo version.
    pub fn version() -> String {
        env!("CARGO_PKG_VERSION").to_string()
    }

    // ── Schema context ───────────────────────────────────────────────────

    /// Sets the current schema for subsequent `execute()` calls.
    ///
    /// Equivalent to `SESSION SET SCHEMA name` but persists across calls.
    /// Call `resetSchema()` to clear it.
    ///
    /// # Errors
    ///
    /// Returns an error if the schema does not exist.
    ///
    /// ```js
    /// db.setSchema("reporting");
    /// const types = db.execute("SHOW GRAPH TYPES"); // only sees 'reporting' types
    /// ```
    #[wasm_bindgen(js_name = "setSchema")]
    pub fn set_schema(&self, name: &str) -> Result<(), JsValue> {
        self.db()?
            .set_current_schema(Some(name))
            .map_err(|e| JsError::new(&e.to_string()).into())
    }

    /// Clears the current schema context.
    ///
    /// Subsequent `execute()` calls will use the default (no-schema) namespace.
    ///
    /// # Errors
    ///
    /// Returns `JsError` (`GRAFEO-T007`) once the database is closed.
    #[wasm_bindgen(js_name = "resetSchema")]
    pub fn reset_schema(&self) -> Result<(), JsValue> {
        let _ = self.db()?.set_current_schema(None);
        Ok(())
    }

    /// Returns the current schema name, or `undefined` if no schema is set.
    ///
    /// # Errors
    ///
    /// Returns `JsError` (`GRAFEO-T007`) once the database is closed.
    #[wasm_bindgen(js_name = "currentSchema")]
    pub fn current_schema(&self) -> Result<Option<String>, JsValue> {
        Ok(self.db()?.current_schema())
    }

    // ── Graph projections ───────────────────────────────────────────────

    /// Creates a named graph projection. Returns `true` if created, `false`
    /// if a projection with that name already exists.
    ///
    /// A projection is a read-only, filtered view of the graph selected when
    /// it is created (the default graph when none is selected). Only nodes
    /// with matching labels and edges with matching types are visible.
    ///
    /// # Errors
    ///
    /// Returns `JsError` if the selected graph no longer exists.
    #[wasm_bindgen(js_name = "createProjection")]
    pub fn create_projection(
        &self,
        name: &str,
        node_labels: Option<Vec<String>>,
        edge_types: Option<Vec<String>>,
    ) -> Result<bool, JsValue> {
        use grafeo_engine::ProjectionSpec;

        let mut spec = ProjectionSpec::new();
        if let Some(labels) = node_labels.filter(|l| !l.is_empty()) {
            spec = spec.with_node_labels(labels);
        }
        if let Some(types) = edge_types.filter(|t| !t.is_empty()) {
            spec = spec.with_edge_types(types);
        }
        self.db()?
            .create_projection(name, spec)
            .map_err(database_error)
    }

    /// Drops a named graph projection. Returns `true` if it existed.
    ///
    /// # Errors
    ///
    /// Returns `JsError` (`GRAFEO-T007`) once the database is closed.
    #[wasm_bindgen(js_name = "dropProjection")]
    pub fn drop_projection(&self, name: &str) -> Result<bool, JsValue> {
        Ok(self.db()?.drop_projection(name))
    }

    /// Returns the names of all graph projections.
    ///
    /// # Errors
    ///
    /// Returns `JsError` (`GRAFEO-T007`) once the database is closed.
    #[wasm_bindgen(js_name = "listProjections")]
    pub fn list_projections(&self) -> Result<Vec<String>, JsValue> {
        Ok(self.db()?.list_projections())
    }
}

// ---------------------------------------------------------------------------
// Private helpers (not exported to JS)
// ---------------------------------------------------------------------------

impl Database {
    /// A database around an engine, with no transaction open.
    fn from_engine(db: GrafeoDB) -> Database {
        Database {
            inner: SharedDb::new(db),
            tx: Rc::new(RefCell::new(None)),
        }
    }

    /// The engine, borrowed for one call; `GRAFEO-T007` once closed.
    fn db(&self) -> Result<Ref<'_, GrafeoDB>, JsValue> {
        self.inner.borrow()
    }

    /// Shared implementation for all language-specific execute methods.
    ///
    /// Converts an optional JS params object to the internal
    /// `HashMap<String, Value>` representation and delegates to
    /// `GrafeoDB::execute_language`.
    fn execute_language_impl(
        &self,
        query: &str,
        language: &str,
        params: Option<JsValue>,
    ) -> Result<JsValue, JsValue> {
        self.check_open()?;
        let param_map = Self::convert_params(params)?;
        let result = self.run_language_query(query, language, param_map)?;

        rows_to_js(&result)
    }

    /// Converts a JS params value (object or null/undefined) to an optional
    /// `HashMap<String, Value>` suitable for `execute_language`.
    fn convert_params(params: Option<JsValue>) -> Result<Option<HashMap<String, Value>>, JsValue> {
        let Some(js_val) = params else {
            return Ok(None);
        };
        if js_val.is_null() || js_val.is_undefined() {
            return Ok(None);
        }
        // Straight from the JavaScript value, as a property is: through JSON a
        // BigInt past 64 bits would not convert and 2^53 would be a float.
        let entries = types::js_entries(&js_val)
            .ok_or_else(|| js_error("params must be an object"))?
            .map_err(|error| js_error(&error))?;
        let mut map = HashMap::with_capacity(entries.len());
        for (name, value) in entries {
            let value = types::js_to_value(&value)
                .map_err(|error| js_error(&format!("parameter '{name}': {error}")))?;
            map.insert(name, value);
        }
        Ok(Some(map))
    }
}

/// The `filters` of a search's options, converted from the JavaScript value
/// as a property is; none when the options or the filters are absent.
#[cfg(any(
    feature = "text-index",
    feature = "hybrid-search",
    feature = "vector-index"
))]
fn search_filters(options: &JsValue) -> Result<Option<HashMap<String, Value>>, JsValue> {
    if options.is_undefined() || options.is_null() {
        return Ok(None);
    }
    let filters = types::js_field(options, "filters");
    if filters.is_undefined() || filters.is_null() {
        return Ok(None);
    }
    types::js_properties(&filters)
        .map(|entries| Some(entries.into_iter().collect()))
        .map_err(|error| js_error(&format!("filters: {error}")))
}

/// A `PROFILE` operator as `{operator, detail, rows, calls, selfTimeMs, timeMs, children}`.
fn operator_profile_to_js(operator: &grafeo_engine::database::OperatorProfile) -> JsValue {
    let obj = js_sys::Object::new();
    let set = |key: &str, value: &JsValue| {
        let _ = js_sys::Reflect::set(&obj, &JsValue::from_str(key), value);
    };
    set("operator", &JsValue::from_str(&operator.operator));
    set("detail", &JsValue::from_str(&operator.detail));
    #[allow(
        clippy::cast_precision_loss,
        reason = "wasm32 memory is at most 4 GiB, so an operator produces fewer than 2^32 rows and calls"
    )]
    {
        set("rows", &JsValue::from_f64(operator.rows as f64));
        set("calls", &JsValue::from_f64(operator.calls as f64));
    }
    set("selfTimeMs", &JsValue::from_f64(operator.self_time_ms));
    set("timeMs", &JsValue::from_f64(operator.time_ms));
    let children = Array::new();
    for child in &operator.children {
        children.push(&operator_profile_to_js(child));
    }
    set("children", &children);
    obj.into()
}

/// A query result's rows as an array of objects keyed by column name, the
/// shape of the `execute*` methods.
///
/// # Errors
///
/// A JS `Error` for an RDF term of a kind this binding does not know.
fn rows_to_js(result: &grafeo_engine::database::QueryResult) -> Result<JsValue, JsValue> {
    let rows = Array::new_with_length(result.rows().len() as u32);
    for (i, row) in result.rows().iter().enumerate() {
        rows.set(i as u32, types::row_to_js_object(&result.columns, row)?);
    }
    Ok(rows.into())
}

/// What a write statement changed, as `{nodesCreated, nodesDeleted,
/// edgesCreated, edgesDeleted, propertiesSet, labelsAdded, labelsRemoved}`.
fn counters_to_js(counters: &grafeo_engine::database::WriteCounters) -> JsValue {
    let obj = js_sys::Object::new();
    for (name, count) in [
        ("nodesCreated", counters.nodes_created),
        ("nodesDeleted", counters.nodes_deleted),
        ("edgesCreated", counters.edges_created),
        ("edgesDeleted", counters.edges_deleted),
        ("propertiesSet", counters.properties_set),
        ("labelsAdded", counters.labels_added),
        ("labelsRemoved", counters.labels_removed),
    ] {
        #[allow(
            clippy::cast_precision_loss,
            reason = "wasm32 memory is at most 4 GiB, so a statement changes fewer than 2^32 entities"
        )]
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str(name),
            &JsValue::from_f64(count as f64),
        );
    }
    obj.into()
}

/// The cell types of a result as `grafeo_bindings_common::entity::cell_types_to_json`
/// writes them, built as JS values directly (JSON text would bring `serde_json`
/// into every build).
fn cell_types_to_js(types: &grafeo_engine::database::CellTypes) -> JsValue {
    let columns = |types: &[grafeo_common::types::LogicalType]| -> JsValue {
        types.iter().map(type_to_js).collect::<Array>().into()
    };
    let runs: Array = types
        .runs()
        .iter()
        .map(|(from, types)| {
            let run = js_sys::Object::new();
            let _ = js_sys::Reflect::set(&run, &"from".into(), &JsValue::from_f64(*from as f64));
            let _ = js_sys::Reflect::set(&run, &"columns".into(), &columns(types));
            JsValue::from(run)
        })
        .collect();
    let obj = js_sys::Object::new();
    let _ = js_sys::Reflect::set(&obj, &"columns".into(), &columns(types.columns()));
    let _ = js_sys::Reflect::set(&obj, &"runs".into(), &runs);
    obj.into()
}

/// A cell type as `grafeo_bindings_common::entity::type_to_json` writes it.
fn type_to_js(ty: &grafeo_common::types::LogicalType) -> JsValue {
    use grafeo_common::types::LogicalType;
    let tagged = |key: &str, value: JsValue| -> JsValue {
        let obj = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&obj, &key.into(), &value);
        obj.into()
    };
    match ty {
        LogicalType::Node => "node".into(),
        LogicalType::Edge => "edge".into(),
        LogicalType::Path => "path".into(),
        LogicalType::Any => "any".into(),
        LogicalType::List(item) => tagged("list", type_to_js(item)),
        LogicalType::Tuple(items) => tagged(
            "tuple",
            items.iter().map(type_to_js).collect::<Array>().into(),
        ),
        LogicalType::Struct(fields) => {
            let obj = js_sys::Object::new();
            for (name, ty) in fields {
                let _ = js_sys::Reflect::set(&obj, &name.as_str().into(), &type_to_js(ty));
            }
            tagged("struct", obj.into())
        }
        LogicalType::Map { value, .. } => tagged("map", type_to_js(value)),
        LogicalType::Records(shape) => type_to_js(shape),
        other => other.to_string().to_lowercase().into(),
    }
}

/// Converts a query result to `{ columns: string[], rows: any[][], cellTypes, kind,
/// boolean?, executionTimeMs?: number, counters, profile? }`, the shape of the
/// `executeRaw*` methods (`kind` `"rows"`, `"boolean"` for a SPARQL ASK with its `boolean`,
/// or `"graph"` for CONSTRUCT and DESCRIBE; `profile` for a `PROFILE` statement only;
/// `cellTypes` as `grafeo_bindings_common::entity::cell_types_to_json` writes it).
///
/// # Errors
///
/// A JS `Error` for an RDF term of a kind this binding does not know.
fn raw_result_to_js(result: &grafeo_engine::database::QueryResult) -> Result<JsValue, JsValue> {
    let obj = js_sys::Object::new();

    // columns: string[]
    let cols = Array::new_with_length(result.columns.len() as u32);
    for (i, col) in result.columns.iter().enumerate() {
        cols.set(i as u32, JsValue::from_str(col));
    }
    let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("columns"), &cols);

    // rows: any[][]
    let rows = Array::new_with_length(result.rows().len() as u32);
    for (i, row) in result.rows().iter().enumerate() {
        let js_row = Array::new_with_length(row.len() as u32);
        for (j, val) in row.iter().enumerate() {
            js_row.set(j as u32, types::value_to_js(val)?);
        }
        rows.set(i as u32, js_row.into());
    }
    let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("rows"), &rows);

    // cellTypes: the type each cell was built with (Experimental, 0.6.4)
    let cell_types = cell_types_to_js(&result.cell_types());
    let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("cellTypes"), &cell_types);

    // kind: "rows" | "boolean" | "graph", and boolean for a SPARQL ASK
    let kind = match result.kind {
        grafeo_engine::database::ResultKind::Boolean => "boolean",
        grafeo_engine::database::ResultKind::Graph => "graph",
        _ => "rows",
    };
    let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("kind"), &JsValue::from_str(kind));
    if result.kind == grafeo_engine::database::ResultKind::Boolean
        && let Some(answer) = result.rows().first().and_then(|row| row.first()?.as_bool())
    {
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("boolean"),
            &JsValue::from_bool(answer),
        );
    }

    // executionTimeMs?: number
    if let Some(ms) = result.execution_time_ms {
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("executionTimeMs"),
            &JsValue::from_f64(ms),
        );
    }

    let _ = js_sys::Reflect::set(
        &obj,
        &JsValue::from_str("counters"),
        &counters_to_js(&result.counters),
    );

    // warnings: {code, kind, message}[], ordered by code
    let warnings = grafeo_bindings_common::warning::of_result(result);
    let js_warnings = Array::new_with_length(warnings.len() as u32);
    for (i, warning) in warnings.iter().enumerate() {
        let js_warning = js_sys::Object::new();
        for (key, value) in [
            ("code", warning.code.as_str()),
            ("kind", warning.kind),
            ("message", warning.message.as_str()),
        ] {
            let _ = js_sys::Reflect::set(
                &js_warning,
                &JsValue::from_str(key),
                &JsValue::from_str(value),
            );
        }
        js_warnings.set(i as u32, js_warning.into());
    }
    let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("warnings"), &js_warnings);

    // profile?: {root, totalTimeMs}, for a PROFILE statement
    if let Some(profile) = result.profile() {
        let js_profile = js_sys::Object::new();
        let _ = js_sys::Reflect::set(
            &js_profile,
            &JsValue::from_str("root"),
            &operator_profile_to_js(&profile.root),
        );
        let _ = js_sys::Reflect::set(
            &js_profile,
            &JsValue::from_str("totalTimeMs"),
            &JsValue::from_f64(profile.total_time_ms),
        );
        let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("profile"), &js_profile);
    }

    Ok(obj.into())
}

// ---------------------------------------------------------------------------
// Vector search option types (serde, not exported to JS)
// ---------------------------------------------------------------------------

/// Options for `createVectorIndex()`.
#[cfg(feature = "vector-index")]
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct VectorIndexOptions {
    dimensions: Option<usize>,
    metric: Option<String>,
    m: Option<usize>,
    ef_construction: Option<usize>,
    quantization: Option<String>,
}

/// Options for `vectorSearch()`.
#[cfg(feature = "vector-index")]
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct VectorSearchOptions {
    ef: Option<usize>,
}

/// Options for `hybridSearch()`; its `filters` are read by `search_filters`.
#[cfg(feature = "hybrid-search")]
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct HybridSearchOptionsJs {
    query_vector: Option<Vec<f32>>,
    fusion: Option<String>,
    weights: Option<Vec<f64>>,
    ef: Option<usize>,
}

/// Options of `batchVectorSearch`.
#[cfg(feature = "vector-index")]
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct BatchSearchOptions {
    ef: Option<usize>,
}

/// Options for `getNodeEdges()`.
#[cfg(feature = "lpg-model")]
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct NodeEdgesOptions {
    direction: Option<String>,
    edge_types: Option<Vec<String>>,
}

/// The largest integer a JS number holds exactly, 2^53 - 1.
#[cfg(feature = "lpg-model")]
const MAX_SAFE_ID: u64 = (1 << 53) - 1;

/// A node ID from a JS number: whole and at least 0.
fn node_id(id: f64) -> Result<grafeo_common::types::NodeId, JsValue> {
    if id.fract() != 0.0 || !(0.0..=9_007_199_254_740_991.0).contains(&id) {
        return Err(js_error(&format!("{id} is not a node ID")));
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "checked above to be a whole number from 0 to 2^53 - 1"
    )]
    Ok(grafeo_common::types::NodeId::new(id as u64))
}

/// An ID as a JS number; an error for one a number cannot hold exactly.
#[cfg(feature = "lpg-model")]
fn id_to_js(id: u64) -> Result<JsValue, JsValue> {
    if id > MAX_SAFE_ID {
        return Err(js_error(&format!(
            "ID {id} is larger than a JS number holds exactly"
        )));
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "checked above to be at most 2^53 - 1, which an f64 holds exactly"
    )]
    Ok(JsValue::from_f64(id as f64))
}

/// Options for `mmrSearch()`.
#[cfg(feature = "vector-index")]
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct MmrSearchOptions {
    fetch_k: Option<usize>,
    lambda: Option<f32>,
    ef: Option<usize>,
}

/// Options for `createTextIndex()`.
#[cfg(feature = "text-index")]
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct TextIndexOptionsJs {
    k1: Option<f64>,
    b: Option<f64>,
    tokenizer: Option<String>,
    stop_words: Option<Vec<String>>,
}

/// Converts a `Vec<(NodeId, f32)>` to a JS array of `{id, distance}` objects.
#[cfg(feature = "vector-index")]
fn vector_results_to_js(results: &[(grafeo_common::types::NodeId, f32)]) -> JsValue {
    let arr = Array::new_with_length(results.len() as u32);
    for (i, (id, distance)) in results.iter().enumerate() {
        let obj = js_sys::Object::new();
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("id"),
            &JsValue::from_f64(id.0 as f64),
        );
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("distance"),
            &JsValue::from_f64(f64::from(*distance)),
        );
        arr.set(i as u32, obj.into());
    }
    arr.into()
}

// ---------------------------------------------------------------------------
// Batch import data types (serde, not exported to JS)
// ---------------------------------------------------------------------------

/// Options for `importRows()`.
#[derive(serde::Deserialize)]
struct ImportRowsOptions {
    mode: String,
    /// Node label(s): a single string or an array of strings.
    #[serde(default)]
    label: Option<ImportLabel>,
    /// Edge type (required for mode "edges").
    #[serde(default, rename = "edgeType")]
    edge_type: Option<String>,
    /// Source column name (default "source").
    #[serde(default)]
    source: Option<String>,
    /// Target column name (default "target").
    #[serde(default)]
    target: Option<String>,
}

/// A label can be a single string or an array of strings.
#[derive(serde::Deserialize)]
#[serde(untagged)]
enum ImportLabel {
    Single(String),
    Multiple(Vec<String>),
}

impl ImportRowsOptions {
    fn labels(&self) -> Result<Vec<String>, JsValue> {
        match &self.label {
            Some(ImportLabel::Single(s)) => Ok(vec![s.clone()]),
            Some(ImportLabel::Multiple(v)) => Ok(v.clone()),
            None => Err(js_error("label is required for mode 'nodes'")),
        }
    }
}

/// A node ID from a row's column: a non-negative whole number, an `Int64`
/// or a whole `Float64` up to 2^53.
pub(crate) fn value_to_node_id(
    value: &Value,
    col_name: &str,
    row_idx: usize,
) -> Result<grafeo_common::types::NodeId, JsValue> {
    let id = match value {
        Value::Int64(n) => u64::try_from(*n).ok(),
        Value::Float64(f) if (0.0..=9_007_199_254_740_991.0).contains(f) && f.fract() == 0.0 =>
        {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "the range check above keeps f whole and in [0, 2^53]"
            )]
            Some(*f as u64)
        }
        _ => None,
    };
    id.map(grafeo_common::types::NodeId::new).ok_or_else(|| {
        JsError::new(&format!(
            "rows[{row_idx}].{col_name}: expected a non-negative integer, got {value:?}"
        ))
        .into()
    })
}

/// LPG batch import payload.
#[derive(serde::Deserialize)]
struct LpgImport {
    nodes: Vec<LpgNodeSpec>,
    #[serde(default)]
    edges: Vec<LpgEdgeSpec>,
}

/// A single node in an LPG import.
#[derive(serde::Deserialize)]
struct LpgNodeSpec {
    labels: Vec<String>,
}

/// A single edge in an LPG import. `source` and `target` are zero-based
/// indexes into the `nodes` array.
#[derive(serde::Deserialize)]
struct LpgEdgeSpec {
    source: usize,
    target: usize,
    #[serde(rename = "type")]
    edge_type: String,
}

/// RDF batch import payload.
#[cfg(feature = "rdf-model")]
#[derive(serde::Deserialize)]
struct RdfImport {
    triples: Vec<RdfTripleSpec>,
}

/// A single RDF triple in an import.
#[cfg(feature = "rdf-model")]
#[derive(serde::Deserialize)]
struct RdfTripleSpec {
    subject: String,
    predicate: String,
    object: RdfObjectSpec,
}

/// The object position of an RDF triple: either a plain IRI string or a
/// structured literal with optional datatype/language.
#[cfg(feature = "rdf-model")]
#[derive(serde::Deserialize)]
#[serde(untagged)]
enum RdfObjectSpec {
    /// Plain string: treated as IRI, or blank node if prefixed with `_:`.
    Iri(String),
    /// Structured literal with optional datatype or language tag.
    Literal {
        value: String,
        #[serde(default)]
        datatype: Option<String>,
        #[serde(default)]
        language: Option<String>,
    },
}

/// Converts a string to an RDF [`Term`]: blank node if prefixed with `_:`,
/// IRI otherwise.
#[cfg(feature = "rdf-model")]
fn string_to_rdf_term(s: &str) -> grafeo_core::graph::rdf::Term {
    if let Some(id) = s.strip_prefix("_:") {
        grafeo_core::graph::rdf::Term::blank(id)
    } else {
        grafeo_core::graph::rdf::Term::iri(s)
    }
}

// ---------------------------------------------------------------------------
// Unit tests (native, no wasm32 requirement)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use grafeo_bindings_common::json::json_to_value;
    use serde_json::json;

    use super::*;

    // === Vector options deserialization tests ===

    #[cfg(feature = "vector-index")]
    mod vector_tests {
        use serde_json::json;

        use super::super::*;

        #[test]
        fn vector_index_options_defaults() {
            let opts: VectorIndexOptions = serde_json::from_value(json!({})).unwrap();
            assert!(opts.dimensions.is_none());
            assert!(opts.metric.is_none());
            assert!(opts.m.is_none());
            assert!(opts.ef_construction.is_none());
        }

        #[test]
        fn vector_index_options_full() {
            let opts: VectorIndexOptions = serde_json::from_value(json!({
                "dimensions": 384,
                "metric": "cosine",
                "m": 16,
                "efConstruction": 128
            }))
            .unwrap();
            assert_eq!(opts.dimensions, Some(384));
            assert_eq!(opts.metric.as_deref(), Some("cosine"));
            assert_eq!(opts.m, Some(16));
            assert_eq!(opts.ef_construction, Some(128));
        }

        #[test]
        fn vector_search_options_with_filters() {
            let opts: VectorSearchOptions = serde_json::from_value(json!({
                "ef": 200,
                "filters": { "category": "science" }
            }))
            .unwrap();
            // The filters are read from the JavaScript value (search_filters).
            assert_eq!(opts.ef, Some(200));
        }

        #[test]
        fn mmr_search_options_partial() {
            let opts: MmrSearchOptions =
                serde_json::from_value(json!({ "fetchK": 20, "lambda": 0.7 })).unwrap();
            assert_eq!(opts.fetch_k, Some(20));
            assert_eq!(opts.lambda, Some(0.7));
            assert!(opts.ef.is_none());
        }

        // vector_results_to_js requires a JS runtime, tested via wasm-bindgen-test

        #[test]
        fn create_vector_index_and_search() {
            use grafeo_common::types::{PropertyKey, Value};

            let db = GrafeoDB::new_in_memory();
            // Create index first, then insert nodes with Value::Vector
            db.create_vector_index(
                "Doc",
                "embedding",
                Some(3),
                Some("cosine"),
                None,
                None,
                None,
            )
            .unwrap();

            let vecs: &[&[f32]] = &[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0], &[0.0, 0.0, 1.0]];
            for (i, v) in vecs.iter().enumerate() {
                let id = db
                    .create_node_with_props(
                        &["Doc"],
                        vec![(PropertyKey::new("title"), Value::from(format!("doc_{i}")))],
                    )
                    .unwrap();
                db.set_node_property(id, "embedding", Value::Vector(v.to_vec().into()))
                    .unwrap();
            }

            let results = db
                .vector_search("Doc", "embedding", &[1.0, 0.0, 0.0], 2, None, None)
                .unwrap();
            assert_eq!(results.len(), 2);
            assert!(
                results[0].1 <= results[1].1,
                "results should be sorted by distance"
            );
        }

        #[test]
        fn mmr_search_returns_diverse_results() {
            use grafeo_common::types::{PropertyKey, Value};

            let db = GrafeoDB::new_in_memory();
            db.create_vector_index(
                "Doc",
                "embedding",
                Some(3),
                Some("cosine"),
                None,
                None,
                None,
            )
            .unwrap();

            for i in 0..5 {
                let x = if i < 3 { 1.0f32 } else { 0.0 };
                let y = if i >= 3 { 1.0f32 } else { 0.0 };
                let id = db
                    .create_node_with_props(
                        &["Doc"],
                        vec![(PropertyKey::new("idx"), Value::Int64(i))],
                    )
                    .unwrap();
                db.set_node_property(id, "embedding", Value::Vector(vec![x, y, 0.0].into()))
                    .unwrap();
            }

            let results = db
                .mmr_search(
                    "Doc",
                    "embedding",
                    &[1.0, 0.0, 0.0],
                    3,
                    Some(5),
                    Some(0.5),
                    None,
                    None,
                )
                .unwrap();
            assert_eq!(results.len(), 3);
        }
    }

    // === LPG deserialization tests ===

    #[test]
    fn lpg_import_nodes_only() {
        let input = json!({
            "nodes": [
                { "labels": ["Person"], "properties": { "name": "Alix", "age": 30 } },
                { "labels": ["Person"], "properties": { "name": "Gus" } }
            ]
        });
        let import: LpgImport = serde_json::from_value(input).unwrap();
        assert_eq!(import.nodes.len(), 2);
        assert!(import.edges.is_empty(), "edges should default to empty");
    }

    #[test]
    fn lpg_import_nodes_and_edges() {
        let input = json!({
            "nodes": [
                { "labels": ["Person"], "properties": { "name": "Alix" } },
                { "labels": ["Person"], "properties": { "name": "Gus" } }
            ],
            "edges": [
                { "source": 0, "target": 1, "type": "KNOWS", "properties": { "since": 2020 } }
            ]
        });
        let import: LpgImport = serde_json::from_value(input).unwrap();
        assert_eq!(import.nodes.len(), 2);
        assert_eq!(import.edges.len(), 1);
        assert_eq!(import.edges[0].source, 0);
        assert_eq!(import.edges[0].target, 1);
        assert_eq!(import.edges[0].edge_type, "KNOWS");
    }

    #[test]
    fn lpg_import_empty() {
        let input = json!({ "nodes": [] });
        let import: LpgImport = serde_json::from_value(input).unwrap();
        assert!(import.nodes.is_empty());
        assert!(import.edges.is_empty());
    }

    #[test]
    fn lpg_import_node_without_properties() {
        let input = json!({
            "nodes": [{ "labels": ["Tag"] }]
        });
        let import: LpgImport = serde_json::from_value(input).unwrap();
        assert_eq!(import.nodes[0].labels, vec!["Tag"]);
    }

    #[test]
    fn lpg_import_multiple_labels() {
        let input = json!({
            "nodes": [{ "labels": ["Person", "Employee", "Developer"] }]
        });
        let import: LpgImport = serde_json::from_value(input).unwrap();
        assert_eq!(
            import.nodes[0].labels,
            vec!["Person", "Employee", "Developer"]
        );
    }

    #[test]
    fn lpg_import_self_loop_edge() {
        let input = json!({
            "nodes": [{ "labels": ["Node"] }],
            "edges": [{ "source": 0, "target": 0, "type": "SELF" }]
        });
        let import: LpgImport = serde_json::from_value(input).unwrap();
        assert_eq!(import.edges[0].source, 0);
        assert_eq!(import.edges[0].target, 0);
    }

    #[test]
    fn lpg_import_edge_without_properties() {
        let input = json!({
            "nodes": [{ "labels": ["A"] }, { "labels": ["B"] }],
            "edges": [{ "source": 0, "target": 1, "type": "LINKED" }]
        });
        let import: LpgImport = serde_json::from_value(input).unwrap();
        assert_eq!(import.edges[0].edge_type, "LINKED");
    }

    #[test]
    fn lpg_import_missing_nodes_field_errors() {
        let input = json!({ "edges": [] });
        let result: Result<LpgImport, _> = serde_json::from_value(input);
        assert!(result.is_err(), "missing 'nodes' field should fail");
    }

    #[test]
    fn lpg_import_missing_edge_type_errors() {
        let input = json!({
            "nodes": [{ "labels": ["A"] }],
            "edges": [{ "source": 0, "target": 0 }]
        });
        let result: Result<LpgImport, _> = serde_json::from_value(input);
        assert!(result.is_err(), "edge without 'type' should fail");
    }

    // === memoryUsage tests ===

    #[test]
    fn memory_usage_returns_hierarchical_breakdown() {
        let db = GrafeoDB::new_in_memory();
        db.create_node_with_props(
            &["Person"],
            vec![
                (PropertyKey::new("name"), Value::from("Alix")),
                (PropertyKey::new("age"), Value::Int64(30)),
            ],
        )
        .unwrap();

        let usage = db.memory_usage();
        assert!(usage.total_bytes > 0, "should report non-zero memory");
        assert!(usage.store.total_bytes > 0, "store should use memory");
        assert!(usage.store.nodes_bytes > 0, "should have node storage");
    }

    #[test]
    fn memory_usage_empty_db() {
        let db = GrafeoDB::new_in_memory();
        let usage = db.memory_usage();
        // Even an empty DB has some baseline allocation
        assert_eq!(usage.store.nodes_bytes, 0);
        assert_eq!(usage.store.edges_bytes, 0);
    }

    #[test]
    fn memory_usage_serializes_to_json() {
        let db = GrafeoDB::new_in_memory();
        let usage = db.memory_usage();
        let json = serde_json::to_value(&usage).unwrap();
        assert!(json.get("total_bytes").is_some());
        assert!(json.get("store").is_some());
        assert!(json.get("indexes").is_some());
        assert!(json.get("mvcc").is_some());
        assert!(json.get("caches").is_some());
        assert!(json.get("string_pool").is_some());
        assert!(json.get("buffer_manager").is_some());
    }

    // === importRows options deserialization tests ===

    #[test]
    fn import_rows_options_single_label() {
        let input = json!({ "mode": "nodes", "label": "Person" });
        let opts: ImportRowsOptions = serde_json::from_value(input).unwrap();
        assert_eq!(opts.mode, "nodes");
        let labels = opts.labels().unwrap();
        assert_eq!(labels, vec!["Person"]);
    }

    #[test]
    fn import_rows_options_multiple_labels() {
        let input = json!({ "mode": "nodes", "label": ["Person", "Employee"] });
        let opts: ImportRowsOptions = serde_json::from_value(input).unwrap();
        let labels = opts.labels().unwrap();
        assert_eq!(labels, vec!["Person", "Employee"]);
    }

    #[test]
    fn import_rows_options_edge_mode() {
        let input = json!({ "mode": "edges", "edgeType": "KNOWS" });
        let opts: ImportRowsOptions = serde_json::from_value(input).unwrap();
        assert_eq!(opts.mode, "edges");
        assert_eq!(opts.edge_type.as_deref(), Some("KNOWS"));
    }

    #[test]
    fn import_rows_options_custom_columns() {
        let input = json!({
            "mode": "edges",
            "edgeType": "LINKED",
            "source": "from",
            "target": "to"
        });
        let opts: ImportRowsOptions = serde_json::from_value(input).unwrap();
        assert_eq!(opts.source.as_deref(), Some("from"));
        assert_eq!(opts.target.as_deref(), Some("to"));
    }

    #[test]
    fn import_rows_options_missing_label_is_none() {
        let input = json!({ "mode": "nodes" });
        let opts: ImportRowsOptions = serde_json::from_value(input).unwrap();
        assert!(opts.label.is_none(), "label should be None when omitted");
    }

    #[test]
    fn value_to_node_id_integer() {
        let val = Value::Int64(42);
        let id = value_to_node_id(&val, "source", 0).unwrap();
        assert_eq!(id, grafeo_common::types::NodeId::new(42));
    }

    #[test]
    fn value_to_node_id_whole_float() {
        let val = Value::Float64(7.0);
        let id = value_to_node_id(&val, "target", 0).unwrap();
        assert_eq!(id, grafeo_common::types::NodeId::new(7));
    }

    // === Engine-level importRows tests ===

    #[test]
    fn import_rows_nodes_basic() {
        let db = GrafeoDB::new_in_memory();
        let rows: Vec<serde_json::Map<String, serde_json::Value>> = serde_json::from_value(json!([
            { "name": "Alix", "age": 30 },
            { "name": "Gus", "age": 25 }
        ]))
        .unwrap();

        let label_refs = vec!["Person"];
        for row in &rows {
            let props: Vec<(PropertyKey, Value)> = row
                .iter()
                .filter(|(_, v)| !v.is_null())
                .map(|(k, v)| (PropertyKey::new(k.as_str()), json_to_value(v).unwrap()))
                .collect();
            db.create_node_with_props(&label_refs, props).unwrap();
        }

        assert_eq!(db.node_count().unwrap(), 2);
        #[cfg(feature = "gql")]
        {
            let session = db.session();
            let result = session
                .execute("MATCH (p:Person) RETURN p.name ORDER BY p.name")
                .unwrap();
            assert_eq!(result.rows().len(), 2);
        }
    }

    #[test]
    fn import_rows_edges_basic() {
        let db = GrafeoDB::new_in_memory();
        let alix = db
            .create_node_with_props(
                &["Person"],
                vec![(PropertyKey::new("name"), Value::from("Alix"))],
            )
            .unwrap();
        let gus = db
            .create_node_with_props(
                &["Person"],
                vec![(PropertyKey::new("name"), Value::from("Gus"))],
            )
            .unwrap();

        let rows: Vec<serde_json::Map<String, serde_json::Value>> = serde_json::from_value(json!([
            { "source": alix.0, "target": gus.0, "since": 2020 }
        ]))
        .unwrap();

        for row in &rows {
            let src =
                value_to_node_id(&json_to_value(&row["source"]).unwrap(), "source", 0).unwrap();
            let dst =
                value_to_node_id(&json_to_value(&row["target"]).unwrap(), "target", 0).unwrap();
            let props: Vec<(PropertyKey, Value)> = row
                .iter()
                .filter(|(k, v)| k.as_str() != "source" && k.as_str() != "target" && !v.is_null())
                .map(|(k, v)| (PropertyKey::new(k.as_str()), json_to_value(v).unwrap()))
                .collect();
            db.create_edge_with_props(src, dst, "KNOWS", props).unwrap();
        }

        assert_eq!(db.edge_count().unwrap(), 1);
    }

    #[test]
    fn import_rows_null_values_filtered() {
        let db = GrafeoDB::new_in_memory();
        let rows: Vec<serde_json::Map<String, serde_json::Value>> = serde_json::from_value(json!([
            { "name": "Alix", "nickname": null, "age": 30 }
        ]))
        .unwrap();

        for row in &rows {
            let props: Vec<(PropertyKey, Value)> = row
                .iter()
                .filter(|(_, v)| !v.is_null())
                .map(|(k, v)| (PropertyKey::new(k.as_str()), json_to_value(v).unwrap()))
                .collect();
            db.create_node_with_props(&["Person"], props).unwrap();
        }

        assert_eq!(db.node_count().unwrap(), 1);
        #[cfg(feature = "gql")]
        {
            let session = db.session();
            let result = session
                .execute("MATCH (p:Person) RETURN p.nickname")
                .unwrap();
            assert_eq!(result.rows()[0][0], Value::Null);
        }
    }

    #[test]
    fn import_rows_large_batch() {
        let db = GrafeoDB::new_in_memory();
        let rows: Vec<serde_json::Map<String, serde_json::Value>> = (0..500)
            .map(|i| {
                let mut map = serde_json::Map::new();
                map.insert("index".to_string(), json!(i));
                map
            })
            .collect();

        for row in &rows {
            let props: Vec<(PropertyKey, Value)> = row
                .iter()
                .map(|(k, v)| (PropertyKey::new(k.as_str()), json_to_value(v).unwrap()))
                .collect();
            db.create_node_with_props(&["Item"], props).unwrap();
        }

        assert_eq!(db.node_count().unwrap(), 500);
    }

    // === Engine-level LPG batch tests ===

    /// The properties of a node or edge of an import's JSON, as the browser
    /// binding reads them from the JavaScript value.
    fn json_properties(item: &serde_json::Value) -> Vec<(PropertyKey, Value)> {
        item.get("properties")
            .and_then(serde_json::Value::as_object)
            .map_or_default(|properties| {
                properties
                    .iter()
                    .map(|(k, v)| (PropertyKey::new(k.as_str()), json_to_value(v).unwrap()))
                    .collect()
            })
    }

    #[test]
    fn import_lpg_creates_nodes_and_edges() {
        let db = GrafeoDB::new_in_memory();
        let raw = json!({
            "nodes": [
                { "labels": ["Person"], "properties": { "name": "Alix", "age": 30 } },
                { "labels": ["Person"], "properties": { "name": "Gus", "age": 25 } },
                { "labels": ["City"], "properties": { "name": "Amsterdam" } }
            ],
            "edges": [
                { "source": 0, "target": 1, "type": "KNOWS" },
                { "source": 0, "target": 2, "type": "LIVES_IN" }
            ]
        });
        let input: LpgImport = serde_json::from_value(raw.clone()).unwrap();

        let mut node_ids = Vec::with_capacity(input.nodes.len());
        for (node, raw_node) in input.nodes.iter().zip(raw["nodes"].as_array().unwrap()) {
            let labels: Vec<&str> = node.labels.iter().map(String::as_str).collect();
            let props = json_properties(raw_node);
            let id = db.create_node_with_props(&labels, props).unwrap();
            node_ids.push(id);
        }

        for edge in &input.edges {
            let src = node_ids[edge.source];
            let dst = node_ids[edge.target];
            db.create_edge_with_props(
                src,
                dst,
                &edge.edge_type,
                std::iter::empty::<(PropertyKey, Value)>(),
            )
            .unwrap();
        }

        assert_eq!(db.node_count().unwrap(), 3);
        assert_eq!(db.edge_count().unwrap(), 2);

        // Verify data via query
        #[cfg(feature = "gql")]
        {
            let session = db.session();
            let result = session
                .execute("MATCH (p:Person) RETURN p.name ORDER BY p.name")
                .unwrap();
            assert_eq!(result.rows().len(), 2);
        }
    }

    #[test]
    fn import_lpg_empty_dataset() {
        let db = GrafeoDB::new_in_memory();
        let input: LpgImport = serde_json::from_value(json!({ "nodes": [] })).unwrap();
        assert!(input.nodes.is_empty());
        assert!(input.edges.is_empty());
        assert_eq!(db.node_count().unwrap(), 0);
    }

    #[test]
    fn import_lpg_nodes_without_properties() {
        let db = GrafeoDB::new_in_memory();
        let node_spec: LpgNodeSpec = serde_json::from_value(json!({ "labels": ["Tag"] })).unwrap();
        let labels: Vec<&str> = node_spec.labels.iter().map(String::as_str).collect();
        db.create_node(&labels).unwrap();
        assert_eq!(db.node_count().unwrap(), 1);
    }

    #[test]
    fn import_lpg_self_loop() {
        let db = GrafeoDB::new_in_memory();
        let id = db.create_node(&["Node"]).unwrap();
        db.create_edge(id, id, "SELF_REF").unwrap();
        assert_eq!(db.edge_count().unwrap(), 1);

        #[cfg(feature = "gql")]
        {
            let session = db.session();
            let result = session
                .execute("MATCH (n)-[e:SELF_REF]->(n) RETURN n")
                .unwrap();
            assert_eq!(result.rows().len(), 1);
        }
    }

    #[test]
    fn import_lpg_multiple_edges_between_same_nodes() {
        let db = GrafeoDB::new_in_memory();
        let alix = db
            .create_node_with_props(
                &["Person"],
                vec![(PropertyKey::new("name"), Value::from("Alix"))],
            )
            .unwrap();
        let gus = db
            .create_node_with_props(
                &["Person"],
                vec![(PropertyKey::new("name"), Value::from("Gus"))],
            )
            .unwrap();
        db.create_edge(alix, gus, "KNOWS").unwrap();
        db.create_edge(alix, gus, "WORKS_WITH").unwrap();
        db.create_edge(gus, alix, "KNOWS").unwrap();

        assert_eq!(db.edge_count().unwrap(), 3);
    }

    #[test]
    fn import_lpg_large_batch() {
        let db = GrafeoDB::new_in_memory();
        let mut nodes = Vec::new();
        for i in 0..500 {
            nodes.push(json!({
                "labels": ["Item"],
                "properties": { "index": i }
            }));
        }
        let raw = json!({ "nodes": nodes });
        let input: LpgImport = serde_json::from_value(raw.clone()).unwrap();

        for (node, raw_node) in input.nodes.iter().zip(raw["nodes"].as_array().unwrap()) {
            let labels: Vec<&str> = node.labels.iter().map(String::as_str).collect();
            let props = json_properties(raw_node);
            db.create_node_with_props(&labels, props).unwrap();
        }

        assert_eq!(db.node_count().unwrap(), 500);
    }

    #[test]
    fn import_lpg_edge_with_properties() {
        let db = GrafeoDB::new_in_memory();
        let a = db.create_node(&["A"]).unwrap();
        let b = db.create_node(&["B"]).unwrap();
        db.create_edge_with_props(
            a,
            b,
            "REL",
            vec![
                (PropertyKey::new("weight"), Value::Float64(0.75)),
                (PropertyKey::new("label"), Value::from("strong")),
            ],
        )
        .unwrap();

        #[cfg(feature = "gql")]
        {
            let session = db.session();
            let result = session
                .execute("MATCH ()-[e:REL]->() RETURN e.weight, e.label")
                .unwrap();
            assert_eq!(result.rows().len(), 1);
        }
    }

    // === RDF deserialization tests ===

    #[cfg(feature = "rdf-model")]
    mod rdf_tests {
        use serde_json::json;

        use super::super::*;

        #[test]
        fn rdf_import_iri_objects() {
            let input = json!({
                "triples": [
                    {
                        "subject": "http://example.org/Alix",
                        "predicate": "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
                        "object": "http://example.org/Person"
                    }
                ]
            });
            let import: RdfImport = serde_json::from_value(input).unwrap();
            assert_eq!(import.triples.len(), 1);
            assert!(matches!(import.triples[0].object, RdfObjectSpec::Iri(_)));
        }

        #[test]
        fn rdf_import_plain_literal() {
            let input = json!({
                "triples": [{
                    "subject": "http://example.org/Alix",
                    "predicate": "http://example.org/name",
                    "object": { "value": "Alix" }
                }]
            });
            let import: RdfImport = serde_json::from_value(input).unwrap();
            match &import.triples[0].object {
                RdfObjectSpec::Literal {
                    value,
                    datatype,
                    language,
                } => {
                    assert_eq!(value, "Alix");
                    assert!(datatype.is_none());
                    assert!(language.is_none());
                }
                RdfObjectSpec::Iri(_) => panic!("expected literal"),
            }
        }

        #[test]
        fn rdf_import_typed_literal() {
            let input = json!({
                "triples": [{
                    "subject": "http://example.org/Alix",
                    "predicate": "http://example.org/age",
                    "object": {
                        "value": "30",
                        "datatype": "http://www.w3.org/2001/XMLSchema#integer"
                    }
                }]
            });
            let import: RdfImport = serde_json::from_value(input).unwrap();
            match &import.triples[0].object {
                RdfObjectSpec::Literal {
                    value, datatype, ..
                } => {
                    assert_eq!(value, "30");
                    assert_eq!(
                        datatype.as_deref(),
                        Some("http://www.w3.org/2001/XMLSchema#integer")
                    );
                }
                RdfObjectSpec::Iri(_) => panic!("expected typed literal"),
            }
        }

        #[test]
        fn rdf_import_language_literal() {
            let input = json!({
                "triples": [{
                    "subject": "http://example.org/Alix",
                    "predicate": "http://example.org/greeting",
                    "object": { "value": "hallo", "language": "nl" }
                }]
            });
            let import: RdfImport = serde_json::from_value(input).unwrap();
            match &import.triples[0].object {
                RdfObjectSpec::Literal { language, .. } => {
                    assert_eq!(language.as_deref(), Some("nl"));
                }
                RdfObjectSpec::Iri(_) => panic!("expected lang literal"),
            }
        }

        #[test]
        fn rdf_import_blank_node_subject() {
            let input = json!({
                "triples": [{
                    "subject": "_:b1",
                    "predicate": "http://example.org/name",
                    "object": { "value": "anonymous" }
                }]
            });
            let import: RdfImport = serde_json::from_value(input).unwrap();
            assert_eq!(import.triples[0].subject, "_:b1");
        }

        #[test]
        fn rdf_import_empty_triples() {
            let input = json!({ "triples": [] });
            let import: RdfImport = serde_json::from_value(input).unwrap();
            assert!(import.triples.is_empty());
        }

        #[test]
        fn rdf_import_missing_triples_field_errors() {
            let input = json!({});
            let result: Result<RdfImport, _> = serde_json::from_value(input);
            assert!(result.is_err());
        }

        #[test]
        fn string_to_rdf_term_iri() {
            let term = string_to_rdf_term("http://example.org/Alix");
            assert!(term.is_iri());
        }

        #[test]
        fn string_to_rdf_term_blank_node() {
            let term = string_to_rdf_term("_:b42");
            assert!(term.is_blank_node());
        }

        // === Engine-level RDF batch tests ===

        #[test]
        fn batch_insert_rdf_basic() {
            use grafeo_core::graph::rdf::{Term, Triple};

            let db = GrafeoDB::new_in_memory();
            let triples = vec![
                Triple::new(
                    Term::iri("http://example.org/Alix"),
                    Term::iri("http://www.w3.org/1999/02/22-rdf-syntax-ns#type"),
                    Term::iri("http://example.org/Person"),
                ),
                Triple::new(
                    Term::iri("http://example.org/Alix"),
                    Term::iri("http://example.org/name"),
                    Term::literal("Alix"),
                ),
            ];

            let inserted = db.batch_insert_rdf(triples).unwrap();
            assert_eq!(inserted, 2);
        }

        #[test]
        fn batch_insert_rdf_deduplicates() {
            use grafeo_core::graph::rdf::{Term, Triple};

            let db = GrafeoDB::new_in_memory();
            let triple = Triple::new(
                Term::iri("http://example.org/Alix"),
                Term::iri("http://example.org/name"),
                Term::literal("Alix"),
            );

            let first = db.batch_insert_rdf(vec![triple.clone()]).unwrap();
            assert_eq!(first, 1);

            let second = db.batch_insert_rdf(vec![triple]).unwrap();
            assert_eq!(second, 0, "duplicate triple should be skipped");
        }

        #[test]
        fn batch_insert_rdf_empty() {
            let db = GrafeoDB::new_in_memory();
            let inserted = db.batch_insert_rdf(Vec::new()).unwrap();
            assert_eq!(inserted, 0);
        }

        #[test]
        fn batch_insert_rdf_blank_nodes() {
            use grafeo_core::graph::rdf::{Term, Triple};

            let db = GrafeoDB::new_in_memory();
            let triples = vec![
                Triple::new(
                    Term::blank("b1"),
                    Term::iri("http://example.org/name"),
                    Term::literal("Anonymous"),
                ),
                Triple::new(
                    Term::blank("b1"),
                    Term::iri("http://example.org/knows"),
                    Term::blank("b2"),
                ),
            ];

            let inserted = db.batch_insert_rdf(triples).unwrap();
            assert_eq!(inserted, 2);
        }

        #[test]
        fn batch_insert_rdf_typed_and_lang_literals() {
            use grafeo_core::graph::rdf::{Term, Triple};

            let db = GrafeoDB::new_in_memory();
            let triples = vec![
                Triple::new(
                    Term::iri("http://example.org/Alix"),
                    Term::iri("http://example.org/age"),
                    Term::typed_literal("30", "http://www.w3.org/2001/XMLSchema#integer"),
                ),
                Triple::new(
                    Term::iri("http://example.org/Alix"),
                    Term::iri("http://example.org/greeting"),
                    Term::lang_literal("hallo", "nl"),
                ),
            ];

            let inserted = db.batch_insert_rdf(triples).unwrap();
            assert_eq!(inserted, 2);
        }

        #[test]
        fn batch_insert_rdf_large_batch() {
            use grafeo_core::graph::rdf::{Term, Triple};

            let db = GrafeoDB::new_in_memory();
            let triples: Vec<Triple> = (0..1000)
                .map(|i| {
                    Triple::new(
                        Term::iri(format!("http://example.org/node/{i}")),
                        Term::iri("http://www.w3.org/1999/02/22-rdf-syntax-ns#type"),
                        Term::iri("http://example.org/Item"),
                    )
                })
                .collect();

            let inserted = db.batch_insert_rdf(triples).unwrap();
            assert_eq!(inserted, 1000);
        }

        #[test]
        fn batch_insert_rdf_mixed_duplicates_in_same_batch() {
            use grafeo_core::graph::rdf::{Term, Triple};

            let db = GrafeoDB::new_in_memory();
            let triple = Triple::new(
                Term::iri("http://example.org/a"),
                Term::iri("http://example.org/b"),
                Term::iri("http://example.org/c"),
            );

            // Same triple 3 times in one batch
            let inserted = db
                .batch_insert_rdf(vec![triple.clone(), triple.clone(), triple])
                .unwrap();
            assert_eq!(
                inserted, 1,
                "duplicates within same batch should be deduped"
            );
        }

        #[cfg(feature = "sparql")]
        #[test]
        fn sparql_query_runs_without_gql() {
            use grafeo_core::graph::rdf::{Term, Triple};
            use grafeo_engine::{Config, GraphModel};

            let db = GrafeoDB::with_config(Config::in_memory().with_graph_model(GraphModel::Rdf))
                .unwrap();
            let triples = vec![Triple::new(
                Term::iri("http://example.org/Alix"),
                Term::iri("http://example.org/name"),
                Term::literal("Alix"),
            )];
            assert_eq!(db.batch_insert_rdf(triples).unwrap(), 1);

            let result = db
                .execute_language(
                    "SELECT ?name WHERE { <http://example.org/Alix> <http://example.org/name> ?name }",
                    "sparql",
                    None,
                )
                .unwrap();
            assert_eq!(result.rows().len(), 1);
            assert_eq!(
                result.rows()[0][0],
                Value::RdfTerm(std::sync::Arc::new(Term::literal("Alix")))
            );
            #[cfg(not(feature = "gql"))]
            assert!(
                db.execute("RETURN 1").is_err(),
                "GQL should not be compiled in without the `gql` feature"
            );
        }
    }
}
