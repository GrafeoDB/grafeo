//! All `#[no_mangle] extern "C"` functions exposed by the Grafeo C API.

use std::cell::RefCell;
use std::ffi::CString;
use std::os::raw::c_char;

use grafeo_common::types::{EdgeId, NodeId};
use grafeo_engine::config::Config;
use grafeo_engine::database::GrafeoDB;

use crate::error::{GrafeoStatus, grafeo_clear_error, set_error, set_last_error, str_from_ptr};
use crate::types::{GrafeoDatabase, GrafeoEdge, GrafeoNode, GrafeoResult, GrafeoTransaction};

// ===== Thread-local storage =====

thread_local! {
    /// Stores the most recent schema name returned by [`grafeo_current_schema`].
    /// The pointer is valid until the next call to `grafeo_current_schema`,
    /// `grafeo_set_schema`, or `grafeo_reset_schema` on this thread.
    static LAST_SCHEMA: RefCell<Option<CString>> = const { RefCell::new(None) };
}

// ===== Helpers =====

/// The value of `$result`; on an error, sets the last error and returns the call's
/// status, or `$fail` for a call that returns something else.
macro_rules! or_fail {
    ($result:expr) => {
        match $result {
            Ok(value) => value,
            Err(e) => return $crate::error::set_error(&e),
        }
    };
    ($result:expr, $fail:expr) => {
        match $result {
            Ok(value) => value,
            Err(e) => {
                $crate::error::set_error(&e);
                return $fail;
            }
        }
    };
}

/// Dereference an opaque database pointer, returning an error status on null.
macro_rules! db_ref {
    ($ptr:expr) => {{
        if $ptr.is_null() {
            set_last_error("Null database pointer");
            return GrafeoStatus::ErrorNullPointer;
        }
        // SAFETY: Caller guarantees ptr from grafeo_open* and not yet freed.
        unsafe { &*$ptr }
    }};
}

/// Same as `db_ref!` but returns `$fail` on error, for the calls without an error
/// return (the neutral value, with the last error set).
macro_rules! db_ref_or {
    ($ptr:expr, $fail:expr) => {{
        if $ptr.is_null() {
            $crate::error::set_last_error("Null database pointer");
            return $fail;
        }
        // SAFETY: Caller guarantees ptr from grafeo_open* and not yet freed.
        unsafe { &*$ptr }
    }};
}

/// Same as `db_ref!` but returns a null pointer on error (for functions that
/// return pointers).
macro_rules! db_ref_or_null {
    ($ptr:expr) => {{
        if $ptr.is_null() {
            set_last_error("Null database pointer");
            return std::ptr::null_mut();
        }
        // SAFETY: Caller guarantees ptr from grafeo_open* and not yet freed.
        unsafe { &*$ptr }
    }};
}

/// Serialize a `QueryResult` into a `GrafeoResult`; NULL, with the last
/// error set, for a value no JSON form holds (an RDF term of a kind this
/// binding does not know).
pub(crate) fn build_result(result: &grafeo_engine::database::QueryResult) -> *mut GrafeoResult {
    build_result_checked(result).unwrap_or(std::ptr::null_mut())
}

fn build_result_checked(
    result: &grafeo_engine::database::QueryResult,
) -> Result<*mut GrafeoResult, GrafeoStatus> {
    let json_rows: Vec<serde_json::Value> = result
        .rows()
        .iter()
        .map(|row| crate::types::json_object(result.columns.iter().cloned().zip(row.iter())))
        .collect::<Result<_, _>>()?;

    let json_str = serde_json::to_string(&json_rows).unwrap_or_default();
    let c_json = CString::new(json_str).unwrap_or_default();

    // Extract typed entities (nodes and edges) from the result.
    let (raw_nodes, raw_edges) = grafeo_bindings_common::entity::extract_entities(result);

    let nodes_json_val: Vec<serde_json::Value> = raw_nodes
        .iter()
        .map(|n| {
            let mut obj = serde_json::Map::new();
            obj.insert(
                "element_type".to_string(),
                serde_json::Value::String("node".to_string()),
            );
            obj.insert("id".to_string(), serde_json::json!(n.id.as_u64()));
            obj.insert(
                "labels".to_string(),
                serde_json::Value::Array(
                    n.labels
                        .iter()
                        .map(|l| serde_json::Value::String(l.clone()))
                        .collect(),
                ),
            );
            let props = crate::types::json_object(
                n.properties
                    .iter()
                    .map(|(k, v)| (k.as_str().to_string(), v)),
            )?;
            obj.insert("properties".to_string(), props);
            Ok(serde_json::Value::Object(obj))
        })
        .collect::<Result<_, GrafeoStatus>>()?;

    let edges_json_val: Vec<serde_json::Value> = raw_edges
        .iter()
        .map(|e| {
            let mut obj = serde_json::Map::new();
            obj.insert(
                "element_type".to_string(),
                serde_json::Value::String("edge".to_string()),
            );
            obj.insert("id".to_string(), serde_json::json!(e.id.as_u64()));
            obj.insert(
                "type".to_string(),
                serde_json::Value::String(e.edge_type.clone()),
            );
            obj.insert(
                "source_id".to_string(),
                serde_json::json!(e.source_id.as_u64()),
            );
            obj.insert(
                "target_id".to_string(),
                serde_json::json!(e.target_id.as_u64()),
            );
            let props = crate::types::json_object(
                e.properties
                    .iter()
                    .map(|(k, v)| (k.as_str().to_string(), v)),
            )?;
            obj.insert("properties".to_string(), props);
            Ok(serde_json::Value::Object(obj))
        })
        .collect::<Result<_, GrafeoStatus>>()?;

    let nodes_str = serde_json::to_string(&nodes_json_val).unwrap_or_default();
    let edges_str = serde_json::to_string(&edges_json_val).unwrap_or_default();
    let types_str =
        grafeo_bindings_common::entity::cell_types_to_json(&result.cell_types()).to_string();
    let columns_str = serde_json::to_string(&result.columns).unwrap_or_default();

    Ok(Box::into_raw(Box::new(GrafeoResult {
        json: c_json,
        row_count: result.rows().len(),
        execution_time_ms: result.execution_time_ms.unwrap_or(0.0),
        rows_scanned: result.rows_scanned.unwrap_or(0),
        nodes_json: CString::new(nodes_str).unwrap_or_default(),
        edges_json: CString::new(edges_str).unwrap_or_default(),
        types_json: CString::new(types_str).unwrap_or_default(),
        columns_json: CString::new(columns_str).unwrap_or_default(),
        counters: result.counters,
        kind: result.kind,
        warnings: crate::warning::c_warnings(&grafeo_bindings_common::warning::of_result(result)),
    })))
}

// =========================================================================
// Lifecycle
// =========================================================================

/// The id of a created node or edge, or `u64::MAX` with the error recorded
/// for `grafeo_last_error`.
pub(crate) fn created_id(result: grafeo_common::utils::error::Result<u64>) -> u64 {
    result.unwrap_or_else(|e| {
        set_last_error(&e.to_string());
        u64::MAX
    })
}

/// `1` or `0` for a yes-or-no result, or `-1` with the error recorded for
/// `grafeo_last_error`.
pub(crate) fn flag(result: grafeo_common::utils::error::Result<bool>) -> i32 {
    match result {
        Ok(done) => i32::from(done),
        Err(e) => {
            set_last_error(&e.to_string());
            -1
        }
    }
}

/// Create a new in-memory database.
///
/// Returns an opaque pointer, or null on error (check `grafeo_last_error()`).
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_open_memory() -> *mut GrafeoDatabase {
    let db = GrafeoDB::new_in_memory();
    Box::into_raw(Box::new(GrafeoDatabase {
        inner: crate::types::SharedDb::new(db),
    }))
}

/// Open or create a persistent database at `path`.
///
/// The database is a single file, whatever the extension of `path`; a
/// database written by 0.5.x (a single file, usually `.grafeo`, or a WAL
/// directory) is migrated to the 0.6 format when it opens.
///
/// Returns an opaque pointer, or null on error.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_open(path: *const c_char) -> *mut GrafeoDatabase {
    let Ok(path_str) = str_from_ptr(path) else {
        return std::ptr::null_mut();
    };
    match GrafeoDB::with_config(Config::persistent(path_str)) {
        Ok(db) => Box::into_raw(Box::new(GrafeoDatabase {
            inner: crate::types::SharedDb::new(db),
        })),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Open an existing database in read-only mode.
///
/// Uses a shared file lock, so multiple processes can read the same
/// database file concurrently. Mutations will return an error. A database
/// written by 0.5.x (a file, or a WAL directory) is read in place and not
/// migrated.
///
/// Returns an opaque pointer, or null on error.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_open_read_only(path: *const c_char) -> *mut GrafeoDatabase {
    let Ok(path_str) = str_from_ptr(path) else {
        return std::ptr::null_mut();
    };
    match GrafeoDB::with_config(Config::read_only(path_str)) {
        Ok(db) => Box::into_raw(Box::new(GrafeoDatabase {
            inner: crate::types::SharedDb::new(db),
        })),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Open or create a persistent database at `path` using single-file format.
///
/// Deprecated since 0.6.0 and removed in 0.7.0: use [`grafeo_open`]. Since
/// 0.6 every database is a single file, whatever the extension of `path`, so
/// this is the same as [`grafeo_open`]. At rest only the file exists; a
/// sidecar `<path>.wal/` directory is used during operation and removed
/// automatically on close.
///
/// Returns an opaque pointer, or null on error (check `grafeo_last_error()`).
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_open_single_file(path: *const c_char) -> *mut GrafeoDatabase {
    let Ok(path_str) = str_from_ptr(path) else {
        return std::ptr::null_mut();
    };
    match GrafeoDB::with_config(Config::persistent(path_str)) {
        Ok(db) => Box::into_raw(Box::new(GrafeoDatabase {
            inner: crate::types::SharedDb::new(db),
        })),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Close the database, flushing pending writes and releasing its file. A
/// second call does nothing and returns `Ok`; the handle stays valid until
/// `grafeo_free_database`, and every other call on it fails.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_close(db: *mut GrafeoDatabase) -> GrafeoStatus {
    if db.is_null() {
        return GrafeoStatus::Ok;
    }
    // SAFETY: Caller guarantees valid pointer from grafeo_open*.
    let db = unsafe { &*db };
    match db.inner.close() {
        Ok(()) => GrafeoStatus::Ok,
        Err(e) => set_error(&e),
    }
}

/// Free a database handle, closing the database first when it is still open
/// (its error is not reported: call `grafeo_close` first to see it); a graph
/// handle keeps the database open until it is freed too. Call it exactly
/// once per handle: a second call is undefined behavior, as with `free()`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_free_database(db: *mut GrafeoDatabase) {
    if !db.is_null() {
        // SAFETY: We take ownership back and drop it.
        unsafe { drop(Box::from_raw(db)) };
    }
}

/// Returns the library version string. The pointer is static and must NOT be freed.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_version() -> *const c_char {
    // Include a trailing NUL in the byte literal.
    static VERSION: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
    VERSION.as_ptr().cast::<c_char>()
}

// =========================================================================
// Change Data Capture
// =========================================================================

/// Turns change data capture on or off for all future sessions, and stores
/// the setting with the database: a reopen has it as it was. An in-memory
/// database keeps it while it is open.
///
/// While the setting is stored on, the database keeps its WAL for the
/// durable change feed, which only the Rust API reads in 0.6.4, up to the
/// retention limit (1 GiB by default): `<path>.wal` stays after
/// `grafeo_close`. Turning it off releases that WAL at the next checkpoint.
///
/// Does not affect sessions that were already created. Returns an error
/// status when the setting cannot be stored (a read-only open, a failed
/// checkpoint); it stays as it was.
#[cfg(feature = "cdc")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_set_cdc(db: *mut GrafeoDatabase, enabled: bool) -> GrafeoStatus {
    let db = db_ref!(db);
    match or_fail!(db.inner.read()).set_cdc(enabled) {
        Ok(()) => GrafeoStatus::Ok,
        Err(e) => set_error(&e),
    }
}

/// Deprecated since 0.6.4, removed in 0.7.0: use [`grafeo_set_cdc`], which
/// stores the setting and returns a status. Enables or disables CDC for all
/// future sessions for as long as the database is open: nothing is stored.
///
/// Does not affect sessions that were already created.
#[cfg(feature = "cdc")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_set_cdc_enabled(db: *mut GrafeoDatabase, enabled: bool) {
    grafeo_clear_error();
    // SAFETY: Caller guarantees ptr from grafeo_open* and not yet freed.
    let Some(db) = (unsafe { db.as_ref() }) else {
        set_last_error("Null database pointer");
        return;
    };
    match db.inner.read() {
        #[expect(
            deprecated,
            reason = "the deprecated C function keeps the deprecated in-memory setter until 0.7.0"
        )]
        Ok(db) => db.set_cdc_enabled(enabled),
        Err(e) => {
            set_error(&e);
        }
    }
}

/// Returns whether CDC is currently enabled for new sessions.
#[cfg(feature = "cdc")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_is_cdc_enabled(db: *mut GrafeoDatabase) -> bool {
    grafeo_clear_error();
    let db = db_ref_or!(db, false);
    or_fail!(db.inner.read(), false).is_cdc_enabled()
}

// =========================================================================
// Query Execution
// =========================================================================

/// Execute a GQL query. Returns a result pointer, or null on error.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_execute(
    db: *mut GrafeoDatabase,
    query: *const c_char,
) -> *mut GrafeoResult {
    let db = db_ref_or_null!(db);
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    let guard = or_fail!(db.inner.read(), std::ptr::null_mut());
    match guard.execute_language(query_str, "gql", None) {
        Ok(result) => build_result(&result),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a GQL query with JSON-encoded parameters.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_execute_with_params(
    db: *mut GrafeoDatabase,
    query: *const c_char,
    params_json: *const c_char,
) -> *mut GrafeoResult {
    let db = db_ref_or_null!(db);
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    let guard = or_fail!(db.inner.read(), std::ptr::null_mut());
    let Ok(params) = crate::types::parse_params(params_json) else {
        return std::ptr::null_mut();
    };
    match guard.execute_language(query_str, "gql", params) {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a Cypher query.
#[cfg(feature = "cypher")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_execute_cypher(
    db: *mut GrafeoDatabase,
    query: *const c_char,
) -> *mut GrafeoResult {
    let db = db_ref_or_null!(db);
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    match or_fail!(db.inner.read(), std::ptr::null_mut())
        .execute_language(query_str, "cypher", None)
    {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a Gremlin query.
#[cfg(feature = "gremlin")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_execute_gremlin(
    db: *mut GrafeoDatabase,
    query: *const c_char,
) -> *mut GrafeoResult {
    let db = db_ref_or_null!(db);
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    match or_fail!(db.inner.read(), std::ptr::null_mut())
        .execute_language(query_str, "gremlin", None)
    {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a GraphQL query.
#[cfg(feature = "graphql")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_execute_graphql(
    db: *mut GrafeoDatabase,
    query: *const c_char,
) -> *mut GrafeoResult {
    let db = db_ref_or_null!(db);
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    match or_fail!(db.inner.read(), std::ptr::null_mut())
        .execute_language(query_str, "graphql", None)
    {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a SPARQL query.
#[cfg(feature = "sparql")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_execute_sparql(
    db: *mut GrafeoDatabase,
    query: *const c_char,
) -> *mut GrafeoResult {
    let db = db_ref_or_null!(db);
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    match or_fail!(db.inner.read(), std::ptr::null_mut())
        .execute_language(query_str, "sparql", None)
    {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a SQL/PGQ query (SQL:2023 GRAPH_TABLE).
#[cfg(feature = "sql-pgq")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_execute_sql(
    db: *mut GrafeoDatabase,
    query: *const c_char,
) -> *mut GrafeoResult {
    let db = db_ref_or_null!(db);
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    match or_fail!(db.inner.read(), std::ptr::null_mut()).execute_language(query_str, "sql", None) {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

// =========================================================================
// Language-specific _with_params variants
// =========================================================================

/// Execute a Cypher query with named parameters (JSON object).
#[cfg(feature = "cypher")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_execute_cypher_with_params(
    db: *mut GrafeoDatabase,
    query: *const c_char,
    params_json: *const c_char,
) -> *mut GrafeoResult {
    let db = db_ref_or_null!(db);
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    let Ok(params) = crate::types::parse_params(params_json) else {
        return std::ptr::null_mut();
    };
    match or_fail!(db.inner.read(), std::ptr::null_mut())
        .execute_language(query_str, "cypher", params)
    {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a Gremlin query with named parameters (JSON object).
#[cfg(feature = "gremlin")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_execute_gremlin_with_params(
    db: *mut GrafeoDatabase,
    query: *const c_char,
    params_json: *const c_char,
) -> *mut GrafeoResult {
    let db = db_ref_or_null!(db);
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    let Ok(params) = crate::types::parse_params(params_json) else {
        return std::ptr::null_mut();
    };
    match or_fail!(db.inner.read(), std::ptr::null_mut())
        .execute_language(query_str, "gremlin", params)
    {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a GraphQL query with named parameters (JSON object).
#[cfg(feature = "graphql")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_execute_graphql_with_params(
    db: *mut GrafeoDatabase,
    query: *const c_char,
    params_json: *const c_char,
) -> *mut GrafeoResult {
    let db = db_ref_or_null!(db);
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    let Ok(params) = crate::types::parse_params(params_json) else {
        return std::ptr::null_mut();
    };
    match or_fail!(db.inner.read(), std::ptr::null_mut())
        .execute_language(query_str, "graphql", params)
    {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a SPARQL query with named parameters (JSON object).
#[cfg(feature = "sparql")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_execute_sparql_with_params(
    db: *mut GrafeoDatabase,
    query: *const c_char,
    params_json: *const c_char,
) -> *mut GrafeoResult {
    let db = db_ref_or_null!(db);
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    let Ok(params) = crate::types::parse_params(params_json) else {
        return std::ptr::null_mut();
    };
    match or_fail!(db.inner.read(), std::ptr::null_mut())
        .execute_language(query_str, "sparql", params)
    {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a SQL/PGQ query with named parameters (JSON object).
#[cfg(feature = "sql-pgq")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_execute_sql_with_params(
    db: *mut GrafeoDatabase,
    query: *const c_char,
    params_json: *const c_char,
) -> *mut GrafeoResult {
    let db = db_ref_or_null!(db);
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    let Ok(params) = crate::types::parse_params(params_json) else {
        return std::ptr::null_mut();
    };
    match or_fail!(db.inner.read(), std::ptr::null_mut()).execute_language(query_str, "sql", params)
    {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

// =========================================================================
// Unified language dispatcher
// =========================================================================

/// Execute a query in the given language with optional parameters.
///
/// `language` is one of: `"gql"`, `"cypher"`, `"gremlin"`, `"graphql"`,
/// `"sparql"`, `"sql"`. `params_json` may be null (no parameters).
///
/// Returns null on error; call `grafeo_last_error()` for details.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_execute_language(
    db: *mut GrafeoDatabase,
    language: *const c_char,
    query: *const c_char,
    params_json: *const c_char,
) -> *mut GrafeoResult {
    let db = db_ref_or_null!(db);
    let Ok(lang_str) = str_from_ptr(language) else {
        return std::ptr::null_mut();
    };
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    let Ok(params) = crate::types::parse_params(params_json) else {
        return std::ptr::null_mut();
    };
    match or_fail!(db.inner.read(), std::ptr::null_mut())
        .execute_language(query_str, lang_str, params)
    {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

// =========================================================================
// Result Access
// =========================================================================

/// Get the JSON-encoded result rows. Returns null if result is null.
/// The pointer is valid until `grafeo_free_result` is called.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_result_json(result: *const GrafeoResult) -> *const c_char {
    if result.is_null() {
        return std::ptr::null();
    }
    // SAFETY: Caller guarantees valid pointer from grafeo_execute*.
    unsafe { &*result }.json.as_ptr()
}

/// Get the number of rows in the result.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_result_row_count(result: *const GrafeoResult) -> usize {
    if result.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { &*result }.row_count
}

/// Get execution time in milliseconds.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_result_execution_time_ms(result: *const GrafeoResult) -> f64 {
    if result.is_null() {
        return 0.0;
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { &*result }.execution_time_ms
}

/// What a result holds: 0 for rows (SPARQL SELECT and updates, and every
/// other language), 1 for one boolean (SPARQL ASK: one row with a
/// `boolean` column), 2 for an RDF graph (SPARQL CONSTRUCT and DESCRIBE:
/// `subject`, `predicate` and `object` columns of RDF terms). 0 for NULL.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_result_kind(result: *const GrafeoResult) -> i32 {
    if result.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointer.
    match unsafe { &*result }.kind {
        grafeo_engine::database::ResultKind::Boolean => 1,
        grafeo_engine::database::ResultKind::Graph => 2,
        _ => 0,
    }
}

/// Get estimated rows scanned.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_result_rows_scanned(result: *const GrafeoResult) -> u64 {
    if result.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { &*result }.rows_scanned
}

/// One write counter of a result: what the statement wrote, 0 for a
/// statement that wrote nothing (a read, a schema command) and for NULL.
macro_rules! result_counter {
    ($(#[$doc:meta])* $name:ident, $field:ident) => {
        $(#[$doc])*
        #[unsafe(no_mangle)]
        pub extern "C" fn $name(result: *const GrafeoResult) -> u64 {
            if result.is_null() {
                return 0;
            }
            // SAFETY: Caller guarantees valid pointer.
            unsafe { &*result }.counters.$field
        }
    };
}

result_counter!(
    /// Nodes the statement created (`INSERT`, `CREATE`, `MERGE`).
    grafeo_result_nodes_created,
    nodes_created
);
result_counter!(
    /// Nodes the statement deleted.
    grafeo_result_nodes_deleted,
    nodes_deleted
);
result_counter!(
    /// Edges the statement created.
    grafeo_result_edges_created,
    edges_created
);
result_counter!(
    /// Edges the statement deleted, also those `DETACH DELETE` removed.
    grafeo_result_edges_deleted,
    edges_deleted
);
result_counter!(
    /// Property values the statement wrote or removed, also those of the
    /// entities it created.
    grafeo_result_properties_set,
    properties_set
);
result_counter!(
    /// Labels the statement added, also those of the nodes it created.
    grafeo_result_labels_added,
    labels_added
);
result_counter!(
    /// Labels the statement removed.
    grafeo_result_labels_removed,
    labels_removed
);

/// Get a JSON array of typed node objects extracted from the result.
///
/// Each node object has the structure:
/// `{"element_type": "node", "id": <u64>, "labels": [...], "properties": {...}}`
///
/// Returns an empty array `"[]"` when the result contains no node entities.
/// The returned pointer is valid until `grafeo_free_result` is called.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_result_nodes_json(result: *const GrafeoResult) -> *const c_char {
    if result.is_null() {
        return std::ptr::null();
    }
    // SAFETY: Caller guarantees valid pointer from grafeo_execute*.
    unsafe { &*result }.nodes_json.as_ptr()
}

/// Get a JSON array of typed edge objects extracted from the result.
///
/// Each edge object has the structure:
/// `{"element_type": "edge", "id": <u64>, "type": "...", "source_id": <u64>, "target_id": <u64>, "properties": {...}}`
///
/// Returns an empty array `"[]"` when the result contains no edge entities.
/// The returned pointer is valid until `grafeo_free_result` is called.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_result_edges_json(result: *const GrafeoResult) -> *const c_char {
    if result.is_null() {
        return std::ptr::null();
    }
    // SAFETY: Caller guarantees valid pointer from grafeo_execute*.
    unsafe { &*result }.edges_json.as_ptr()
}

/// Get the column names of the result as a JSON array of strings, in their
/// order, also for a result without rows (whose `grafeo_result_json` is
/// `[]` and names no column).
///
/// The returned pointer is valid until `grafeo_free_result` is called.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_result_columns_json(result: *const GrafeoResult) -> *const c_char {
    if result.is_null() {
        return std::ptr::null();
    }
    // SAFETY: Caller guarantees valid pointer from grafeo_execute*.
    unsafe { &*result }.columns_json.as_ptr()
}

/// Get the type each cell of the result was built with, as JSON:
/// `{"columns": [T, ...], "runs": [{"from": <row>, "columns": [T, ...]}, ...]}`.
/// The rows before the first run have `columns`, a run's rows (from its
/// `from` row up to the next run) its own. `T` is `"node"`, `"edge"`,
/// `"path"`, `{"list": T}`, `{"tuple": [T, ...]}`, `{"struct": {"key": T}}`,
/// `{"map": T}`, `"any"` or another type's lower-case name (`"int64"`). An
/// object in `grafeo_result_json` is a node or an edge exactly where its
/// type says so: `{"_id": 1, "_labels": []}` returned as a map is a map.
///
/// Experimental, new in 0.6.4: it may change or be removed in any release.
/// The returned pointer is valid until `grafeo_free_result` is called.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_result_types_json(result: *const GrafeoResult) -> *const c_char {
    if result.is_null() {
        return std::ptr::null();
    }
    // SAFETY: Caller guarantees valid pointer from grafeo_execute*.
    unsafe { &*result }.types_json.as_ptr()
}

/// Free a query result.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_free_result(result: *mut GrafeoResult) {
    if !result.is_null() {
        // SAFETY: We take ownership back and drop it.
        unsafe { drop(Box::from_raw(result)) };
    }
}

// =========================================================================
// Schema context
// =========================================================================

/// Sets the current schema for subsequent execute calls.
///
/// Equivalent to `SESSION SET SCHEMA <name>` but persists across calls.
/// Call `grafeo_reset_schema` to clear it.
///
/// # Safety
/// `db` must be a valid pointer returned by `grafeo_open*`. `name` must be a
/// valid null-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_set_schema(db: *mut GrafeoDatabase, name: *const c_char) -> GrafeoStatus {
    if db.is_null() || name.is_null() {
        set_last_error("Null pointer argument");
        return GrafeoStatus::ErrorNullPointer;
    }
    // SAFETY: Caller guarantees valid pointers.
    let db = unsafe { &*db };
    let Ok(name_str) = (unsafe { std::ffi::CStr::from_ptr(name) }).to_str() else {
        set_last_error("Invalid UTF-8 in schema name");
        return GrafeoStatus::ErrorInvalidUtf8;
    };
    if let Err(e) = or_fail!(db.inner.read()).set_current_schema(Some(name_str)) {
        set_last_error(&e.to_string());
        return GrafeoStatus::ErrorQuery;
    }
    GrafeoStatus::Ok
}

/// Clears the current schema context.
///
/// Subsequent execute calls will use the default (no-schema) namespace.
///
/// # Safety
/// `db` must be a valid pointer returned by `grafeo_open*`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_reset_schema(db: *mut GrafeoDatabase) -> GrafeoStatus {
    if db.is_null() {
        set_last_error("Null database pointer");
        return GrafeoStatus::ErrorNullPointer;
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    if let Err(e) = or_fail!(db.inner.read()).set_current_schema(None) {
        set_last_error(&e.to_string());
        return GrafeoStatus::ErrorQuery;
    }
    GrafeoStatus::Ok
}

/// Returns the current schema name, or NULL if no schema is set.
///
/// The returned string is valid until the next call to `grafeo_current_schema`,
/// `grafeo_set_schema`, or `grafeo_reset_schema` on this thread.
/// The caller must NOT free this pointer.
///
/// # Safety
/// `db` must be a valid pointer returned by `grafeo_open*`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_current_schema(db: *const GrafeoDatabase) -> *const c_char {
    grafeo_clear_error();
    let db = db_ref_or!(db, std::ptr::null());
    match or_fail!(db.inner.read(), std::ptr::null()).current_schema() {
        Some(name) => LAST_SCHEMA.with(|cell| {
            *cell.borrow_mut() = CString::new(name).ok();
            cell.borrow()
                .as_ref()
                .map_or(std::ptr::null(), |s| s.as_ptr())
        }),
        None => {
            LAST_SCHEMA.with(|cell| *cell.borrow_mut() = None);
            std::ptr::null()
        }
    }
}

// =========================================================================
// Node CRUD
// =========================================================================

/// Create a node with labels (JSON array) and optional properties (JSON object).
/// Returns the new node ID, or `u64::MAX` on error.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_create_node(
    db: *mut GrafeoDatabase,
    labels_json: *const c_char,
    properties_json: *const c_char,
) -> u64 {
    if db.is_null() {
        set_last_error("Null database pointer");
        return u64::MAX;
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    let labels = crate::types::parse_labels(labels_json).unwrap_or_default();
    let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();

    let Ok(properties) = crate::types::parse_properties(properties_json) else {
        return u64::MAX;
    };
    let guard = or_fail!(db.inner.read(), u64::MAX);
    created_id(
        if let Some(props) = properties {
            guard.create_node_with_props(&label_refs, props)
        } else {
            guard.create_node(&label_refs)
        }
        .map(|id| id.as_u64()),
    )
}

/// Get a node by ID. Writes into `out`: the node, to free with
/// `grafeo_free_node`, or NULL when it does not exist. Returns `Ok`, or an
/// error status for a failure (a read the store cannot do).
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_get_node(
    db: *mut GrafeoDatabase,
    id: u64,
    out: *mut *mut GrafeoNode,
) -> GrafeoStatus {
    let db = db_ref!(db);
    if out.is_null() {
        set_last_error("Null output pointer");
        return GrafeoStatus::ErrorNullPointer;
    }
    let guard = or_fail!(db.inner.read());
    match guard.get_node(NodeId::new(id)) {
        Ok(node) => node_out(node, out),
        Err(err) => set_error(&err),
    }
}

/// Hands `node` to the caller through `out` (checked not null): NULL with
/// `Ok` when the node does not exist (a status is only for a failure).
pub(crate) fn node_out(
    node: Option<grafeo_core::graph::lpg::Node>,
    out: *mut *mut GrafeoNode,
) -> GrafeoStatus {
    match node {
        Some(node) => {
            let labels: Vec<serde_json::Value> = node
                .labels
                .iter()
                .map(|l| serde_json::Value::String(l.to_string()))
                .collect();
            let labels_json = CString::new(serde_json::to_string(&labels).unwrap_or_default())
                .unwrap_or_default();
            let properties_json = match crate::types::properties_to_json(&node.properties) {
                Ok(json) => json,
                Err(status) => return status,
            };

            let gnode = Box::new(GrafeoNode {
                id: node.id.as_u64(),
                labels_json,
                properties_json,
            });
            // SAFETY: the caller checked out is not null.
            unsafe { *out = Box::into_raw(gnode) };
            GrafeoStatus::Ok
        }
        None => {
            // SAFETY: We checked out is not null above.
            unsafe { *out = std::ptr::null_mut() };
            GrafeoStatus::Ok
        }
    }
}

/// Delete a node by ID. Returns 1 if deleted, 0 if not found.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_delete_node(db: *mut GrafeoDatabase, id: u64) -> i32 {
    if db.is_null() {
        set_last_error("Null database pointer");
        return -1;
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    flag(or_fail!(db.inner.read(), -1).delete_node(NodeId::new(id)))
}

/// Delete a node with all its edges, as `DETACH DELETE` does. Returns 1 if
/// deleted, 0 if not found, -1 on error. The node and its edges are one
/// change: they commit and roll back together.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_detach_delete_node(db: *mut GrafeoDatabase, id: u64) -> i32 {
    if db.is_null() {
        set_last_error("Null database pointer");
        return -1;
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    flag(or_fail!(db.inner.read(), -1).detach_delete_node(NodeId::new(id)))
}

/// Set a property on a node. `value_json` is a JSON-encoded value.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_set_node_property(
    db: *mut GrafeoDatabase,
    id: u64,
    key: *const c_char,
    value_json: *const c_char,
) -> GrafeoStatus {
    let db = db_ref!(db);
    let key_str = match str_from_ptr(key) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let value = match crate::types::parse_value(value_json) {
        Ok(value) => value,
        Err(status) => return status,
    };
    match or_fail!(db.inner.read()).set_node_property(NodeId::new(id), key_str, value) {
        Ok(()) => GrafeoStatus::Ok,
        Err(e) => set_error(&e),
    }
}

/// Remove a property from a node. Returns 1 if removed, 0 if not found.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_remove_node_property(
    db: *mut GrafeoDatabase,
    id: u64,
    key: *const c_char,
) -> i32 {
    if db.is_null() {
        set_last_error("Null database pointer");
        return -1;
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    let Ok(key_str) = str_from_ptr(key) else {
        return -1;
    };
    flag(or_fail!(db.inner.read(), -1).remove_node_property(NodeId::new(id), key_str))
}

/// Add a label to a node. Returns 1 if added, 0 if already present.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_add_node_label(
    db: *mut GrafeoDatabase,
    id: u64,
    label: *const c_char,
) -> i32 {
    if db.is_null() {
        set_last_error("Null database pointer");
        return -1;
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    let Ok(label_str) = str_from_ptr(label) else {
        return -1;
    };
    flag(or_fail!(db.inner.read(), -1).add_node_label(NodeId::new(id), label_str))
}

/// Remove a label from a node. Returns 1 if removed, 0 if not present.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_remove_node_label(
    db: *mut GrafeoDatabase,
    id: u64,
    label: *const c_char,
) -> i32 {
    if db.is_null() {
        set_last_error("Null database pointer");
        return -1;
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    let Ok(label_str) = str_from_ptr(label) else {
        return -1;
    };
    flag(or_fail!(db.inner.read(), -1).remove_node_label(NodeId::new(id), label_str))
}

/// Writes to `out_json` the labels of node `id` as a JSON array string, to
/// free with `grafeo_free_string`, or NULL when the node does not exist.
/// Returns `Ok`, or the error status of a read the store cannot do (with
/// `out_json` NULL).
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_get_node_labels(
    db: *mut GrafeoDatabase,
    id: u64,
    out_json: *mut *mut c_char,
) -> GrafeoStatus {
    let db = db_ref!(db);
    if out_json.is_null() {
        set_last_error("Null output pointer");
        return GrafeoStatus::ErrorNullPointer;
    }
    // SAFETY: checked not null above.
    unsafe { *out_json = std::ptr::null_mut() };
    match or_fail!(db.inner.read()).get_node_labels(NodeId::new(id)) {
        Ok(Some(labels)) => {
            let json = serde_json::to_string(&labels).unwrap_or_default();
            let raw = CString::new(json).map_or(std::ptr::null_mut(), CString::into_raw);
            // SAFETY: checked not null above.
            unsafe { *out_json = raw };
            GrafeoStatus::Ok
        }
        Ok(None) => GrafeoStatus::Ok,
        Err(err) => set_error(&err),
    }
}

/// Free a `GrafeoNode` returned by `grafeo_get_node`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_free_node(node: *mut GrafeoNode) {
    if !node.is_null() {
        // SAFETY: We take ownership back.
        unsafe { drop(Box::from_raw(node)) };
    }
}

/// Access the node ID from a `GrafeoNode`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_node_id(node: *const GrafeoNode) -> u64 {
    if node.is_null() {
        return u64::MAX;
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { &*node }.id
}

/// Access labels JSON from a `GrafeoNode`. Valid until `grafeo_free_node`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_node_labels_json(node: *const GrafeoNode) -> *const c_char {
    if node.is_null() {
        return std::ptr::null();
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { &*node }.labels_json.as_ptr()
}

/// Access properties JSON from a `GrafeoNode`. Valid until `grafeo_free_node`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_node_properties_json(node: *const GrafeoNode) -> *const c_char {
    if node.is_null() {
        return std::ptr::null();
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { &*node }.properties_json.as_ptr()
}

// =========================================================================
// Edge CRUD
// =========================================================================

/// Create an edge. `properties_json` may be null for no properties.
/// Returns the new edge ID, or `u64::MAX` on error.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_create_edge(
    db: *mut GrafeoDatabase,
    source_id: u64,
    target_id: u64,
    edge_type: *const c_char,
    properties_json: *const c_char,
) -> u64 {
    if db.is_null() {
        set_last_error("Null database pointer");
        return u64::MAX;
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    let Ok(type_str) = str_from_ptr(edge_type) else {
        return u64::MAX;
    };
    let src = NodeId::new(source_id);
    let dst = NodeId::new(target_id);
    let Ok(properties) = crate::types::parse_properties(properties_json) else {
        return u64::MAX;
    };
    let guard = or_fail!(db.inner.read(), u64::MAX);

    created_id(
        if let Some(props) = properties {
            guard.create_edge_with_props(src, dst, type_str, props)
        } else {
            guard.create_edge(src, dst, type_str)
        }
        .map(|id| id.as_u64()),
    )
}

/// Get an edge by ID. Writes into `out`: the edge, to free with
/// `grafeo_free_edge`, or NULL when it does not exist. Returns `Ok`, or an
/// error status for a failure (a read the store cannot do).
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_get_edge(
    db: *mut GrafeoDatabase,
    id: u64,
    out: *mut *mut GrafeoEdge,
) -> GrafeoStatus {
    let db = db_ref!(db);
    if out.is_null() {
        set_last_error("Null output pointer");
        return GrafeoStatus::ErrorNullPointer;
    }
    let guard = or_fail!(db.inner.read());
    match guard.get_edge(EdgeId(id)) {
        Ok(edge) => edge_out(edge, out),
        Err(err) => set_error(&err),
    }
}

/// Hands `edge` to the caller through `out` (checked not null): NULL with
/// `Ok` when the edge does not exist (a status is only for a failure).
pub(crate) fn edge_out(
    edge: Option<grafeo_core::graph::lpg::Edge>,
    out: *mut *mut GrafeoEdge,
) -> GrafeoStatus {
    match edge {
        Some(edge) => {
            let edge_type = CString::new(edge.edge_type.to_string()).unwrap_or_default();
            let properties_json = match crate::types::properties_to_json(&edge.properties) {
                Ok(json) => json,
                Err(status) => return status,
            };

            let gedge = Box::new(GrafeoEdge {
                id: edge.id.as_u64(),
                source_id: edge.src.as_u64(),
                target_id: edge.dst.as_u64(),
                edge_type,
                properties_json,
            });
            // SAFETY: We checked out is not null above.
            unsafe { *out = Box::into_raw(gedge) };
            GrafeoStatus::Ok
        }
        None => {
            // SAFETY: We checked out is not null above.
            unsafe { *out = std::ptr::null_mut() };
            GrafeoStatus::Ok
        }
    }
}

/// Delete an edge by ID. Returns 1 if deleted, 0 if not found.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_delete_edge(db: *mut GrafeoDatabase, id: u64) -> i32 {
    if db.is_null() {
        set_last_error("Null database pointer");
        return -1;
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    flag(or_fail!(db.inner.read(), -1).delete_edge(EdgeId(id)))
}

/// Set a property on an edge.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_set_edge_property(
    db: *mut GrafeoDatabase,
    id: u64,
    key: *const c_char,
    value_json: *const c_char,
) -> GrafeoStatus {
    let db = db_ref!(db);
    let key_str = match str_from_ptr(key) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let value = match crate::types::parse_value(value_json) {
        Ok(value) => value,
        Err(status) => return status,
    };
    match or_fail!(db.inner.read()).set_edge_property(EdgeId(id), key_str, value) {
        Ok(()) => GrafeoStatus::Ok,
        Err(e) => set_error(&e),
    }
}

/// Remove a property from an edge. Returns 1 if removed, 0 if not found.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_remove_edge_property(
    db: *mut GrafeoDatabase,
    id: u64,
    key: *const c_char,
) -> i32 {
    if db.is_null() {
        set_last_error("Null database pointer");
        return -1;
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    let Ok(key_str) = str_from_ptr(key) else {
        return -1;
    };
    flag(or_fail!(db.inner.read(), -1).remove_edge_property(EdgeId(id), key_str))
}

/// Free a `GrafeoEdge` returned by `grafeo_get_edge`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_free_edge(edge: *mut GrafeoEdge) {
    if !edge.is_null() {
        // SAFETY: We take ownership back.
        unsafe { drop(Box::from_raw(edge)) };
    }
}

/// Access the edge ID.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_edge_id(edge: *const GrafeoEdge) -> u64 {
    if edge.is_null() {
        return u64::MAX;
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { &*edge }.id
}

/// Access source node ID.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_edge_source_id(edge: *const GrafeoEdge) -> u64 {
    if edge.is_null() {
        return u64::MAX;
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { &*edge }.source_id
}

/// Access target node ID.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_edge_target_id(edge: *const GrafeoEdge) -> u64 {
    if edge.is_null() {
        return u64::MAX;
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { &*edge }.target_id
}

/// Access edge type string. Valid until `grafeo_free_edge`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_edge_type(edge: *const GrafeoEdge) -> *const c_char {
    if edge.is_null() {
        return std::ptr::null();
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { &*edge }.edge_type.as_ptr()
}

/// Access edge properties JSON. Valid until `grafeo_free_edge`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_edge_properties_json(edge: *const GrafeoEdge) -> *const c_char {
    if edge.is_null() {
        return std::ptr::null();
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { &*edge }.properties_json.as_ptr()
}

// =========================================================================
// Property Indexes
// =========================================================================

/// Create a property index.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_create_property_index(
    db: *mut GrafeoDatabase,
    property: *const c_char,
) -> GrafeoStatus {
    let db = db_ref!(db);
    let prop_str = match str_from_ptr(property) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match or_fail!(db.inner.read()).create_property_index(prop_str) {
        Ok(()) => GrafeoStatus::Ok,
        Err(e) => set_error(&e),
    }
}

/// Drop a property index. Returns 1 if dropped, 0 if not found, -1 on error
/// (check `grafeo_last_error()`): a null pointer, a name that is not UTF-8, or
/// a database error such as a closed database.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_drop_property_index(
    db: *mut GrafeoDatabase,
    property: *const c_char,
) -> i32 {
    if db.is_null() {
        set_last_error("Null database pointer");
        return -1;
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    let Ok(prop_str) = str_from_ptr(property) else {
        return -1;
    };
    match or_fail!(db.inner.read(), -1).drop_property_index(prop_str) {
        Ok(dropped) => i32::from(dropped),
        Err(e) => {
            set_error(&e);
            -1
        }
    }
}

/// Check if a property index exists. Returns 1 if exists, 0 otherwise. No error return: it
/// clears the last error on entry, and on a closed database returns 0 with `GRAFEO-T007` set.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_has_property_index(
    db: *mut GrafeoDatabase,
    property: *const c_char,
) -> i32 {
    grafeo_clear_error();
    let db = db_ref_or!(db, 0);
    let Ok(prop_str) = str_from_ptr(property) else {
        return 0;
    };
    i32::from(or_fail!(db.inner.read(), 0).has_property_index(prop_str))
}

/// Find nodes by property value. Writes node IDs into `out_ids` and count
/// into `out_count`. Caller must free `*out_ids` with `grafeo_free_node_ids`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_find_nodes_by_property(
    db: *mut GrafeoDatabase,
    property: *const c_char,
    value_json: *const c_char,
    out_ids: *mut *mut u64,
    out_count: *mut usize,
) -> GrafeoStatus {
    let db = db_ref!(db);
    if out_ids.is_null() || out_count.is_null() {
        set_last_error("Null output pointer");
        return GrafeoStatus::ErrorNullPointer;
    }
    // Defensively zero so error paths never leave outputs uninitialized.
    unsafe {
        *out_count = 0;
        *out_ids = std::ptr::null_mut();
    }
    let prop_str = match str_from_ptr(property) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let value = match crate::types::parse_value(value_json) {
        Ok(value) => value,
        Err(status) => return status,
    };
    let ids = match or_fail!(db.inner.read()).find_nodes_by_property(prop_str, &value) {
        Ok(ids) => ids,
        Err(err) => return set_error(&err),
    };
    let count = ids.len();
    let mut raw_ids: Vec<u64> = ids.iter().map(|id| id.as_u64()).collect();
    raw_ids.shrink_to_fit();
    let ptr = raw_ids.as_mut_ptr();
    std::mem::forget(raw_ids);

    // SAFETY: We checked these are non-null above.
    unsafe {
        *out_ids = ptr;
        *out_count = count;
    }
    GrafeoStatus::Ok
}

/// Free a node ID array from `grafeo_find_nodes_by_property`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_free_node_ids(ids: *mut u64, count: usize) {
    if !ids.is_null() && count > 0 {
        // SAFETY: Reconstructs the Vec that was forgotten in find_nodes_by_property.
        unsafe {
            let slice = std::ptr::slice_from_raw_parts_mut(ids, count);
            drop(Box::from_raw(slice));
        }
    }
}

// =========================================================================
// Vector Operations
// =========================================================================

/// Create a vector similarity index on a node property.
/// `dimensions`, `m`, and `ef_construction` use -1 for default.
/// `metric` may be null for default (cosine).
#[cfg(feature = "vector-index")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_create_vector_index(
    db: *mut GrafeoDatabase,
    label: *const c_char,
    property: *const c_char,
    dimensions: i32,
    metric: *const c_char,
    m: i32,
    ef_construction: i32,
) -> GrafeoStatus {
    let db = db_ref!(db);
    let label_str = match str_from_ptr(label) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let prop_str = match str_from_ptr(property) {
        Ok(s) => s,
        Err(e) => return e,
    };
    // reason: C FFI parameters are i32; the > 0 checks guarantee non-negative before widening to usize
    #[allow(clippy::cast_sign_loss)]
    let dims = if dimensions > 0 {
        Some(dimensions as usize)
    } else {
        None
    };
    let metric_str = if metric.is_null() {
        None
    } else {
        str_from_ptr(metric).ok()
    };
    // reason: value is non-negative by preceding guard check
    #[allow(clippy::cast_sign_loss)]
    let m_val = if m > 0 { Some(m as usize) } else { None };
    // reason: value is non-negative by preceding validation
    #[allow(clippy::cast_sign_loss)]
    let ef_val = if ef_construction > 0 {
        Some(ef_construction as usize)
    } else {
        None
    };

    match or_fail!(db.inner.read())
        .create_vector_index(label_str, prop_str, dims, metric_str, m_val, ef_val, None)
    {
        Ok(()) => GrafeoStatus::Ok,
        Err(e) => set_error(&e),
    }
}

/// Drop a vector index for the given label and property.
/// Returns 1 if removed, 0 if not found, -1 on error (check
/// `grafeo_last_error()`): a null pointer, a name that is not UTF-8, or a
/// database error such as a closed database.
#[cfg(feature = "vector-index")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_drop_vector_index(
    db: *mut GrafeoDatabase,
    label: *const c_char,
    property: *const c_char,
) -> i32 {
    if db.is_null() {
        set_last_error("Null database pointer");
        return -1;
    }
    // SAFETY: Caller guarantees valid pointer from grafeo_open*.
    let db = unsafe { &*db };
    let Ok(label_str) = str_from_ptr(label) else {
        return -1;
    };
    let Ok(prop_str) = str_from_ptr(property) else {
        return -1;
    };
    match or_fail!(db.inner.read(), -1).drop_vector_index(label_str, prop_str) {
        Ok(removed) => i32::from(removed),
        Err(e) => {
            set_error(&e);
            -1
        }
    }
}

/// Rebuild a vector index by rescanning all matching nodes.
/// Preserves original configuration.
#[cfg(feature = "vector-index")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_rebuild_vector_index(
    db: *mut GrafeoDatabase,
    label: *const c_char,
    property: *const c_char,
) -> GrafeoStatus {
    let db = db_ref!(db);
    let label_str = match str_from_ptr(label) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let prop_str = match str_from_ptr(property) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match or_fail!(db.inner.read()).rebuild_vector_index(label_str, prop_str) {
        Ok(()) => GrafeoStatus::Ok,
        Err(e) => set_error(&e),
    }
}

/// Search for k nearest neighbors of a query vector.
/// Results written to `out_ids` and `out_distances` arrays of length `*out_count`.
/// Caller must free with `grafeo_free_vector_results`.
/// `ef` uses -1 for default.
#[cfg(feature = "vector-index")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_vector_search(
    db: *mut GrafeoDatabase,
    label: *const c_char,
    property: *const c_char,
    query: *const f32,
    query_len: usize,
    k: usize,
    ef: i32,
    out_ids: *mut *mut u64,
    out_distances: *mut *mut f32,
    out_count: *mut usize,
) -> GrafeoStatus {
    let db = db_ref!(db);
    if query.is_null() || out_ids.is_null() || out_distances.is_null() || out_count.is_null() {
        set_last_error("Null pointer argument");
        return GrafeoStatus::ErrorNullPointer;
    }
    // Defensively zero so error paths never leave outputs uninitialized.
    unsafe {
        *out_count = 0;
        *out_ids = std::ptr::null_mut();
        *out_distances = std::ptr::null_mut();
    }
    let label_str = match str_from_ptr(label) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let prop_str = match str_from_ptr(property) {
        Ok(s) => s,
        Err(e) => return e,
    };
    // SAFETY: Caller guarantees query points to query_len f32s.
    let query_slice = unsafe { std::slice::from_raw_parts(query, query_len) };
    // reason: C FFI: > 0 check guarantees non-negative before widening
    #[allow(clippy::cast_sign_loss)]
    let ef_val = if ef > 0 { Some(ef as usize) } else { None };

    match or_fail!(db.inner.read()).vector_search(label_str, prop_str, query_slice, k, ef_val, None)
    {
        Ok(results) => {
            let count = results.len();
            let mut ids: Vec<u64> = results.iter().map(|(id, _)| id.as_u64()).collect();
            let mut dists: Vec<f32> = results.iter().map(|(_, d)| *d).collect();
            ids.shrink_to_fit();
            dists.shrink_to_fit();
            let ids_ptr = ids.as_mut_ptr();
            let dists_ptr = dists.as_mut_ptr();
            std::mem::forget(ids);
            std::mem::forget(dists);

            // SAFETY: We checked these are non-null above.
            unsafe {
                *out_ids = ids_ptr;
                *out_distances = dists_ptr;
                *out_count = count;
            }
            GrafeoStatus::Ok
        }
        Err(e) => set_error(&e),
    }
}

/// Search for diverse nearest neighbors using Maximal Marginal Relevance (MMR).
/// Results written to `out_ids` and `out_distances` arrays of length `*out_count`.
/// Caller must free with `grafeo_free_vector_results`.
/// `fetch_k` and `ef` use -1 for defaults. `lambda` uses negative for default (0.5).
#[cfg(feature = "vector-index")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_mmr_search(
    db: *mut GrafeoDatabase,
    label: *const c_char,
    property: *const c_char,
    query: *const f32,
    query_len: usize,
    k: usize,
    fetch_k: i32,
    lambda: f32,
    ef: i32,
    out_ids: *mut *mut u64,
    out_distances: *mut *mut f32,
    out_count: *mut usize,
) -> GrafeoStatus {
    let db = db_ref!(db);
    if query.is_null() || out_ids.is_null() || out_distances.is_null() || out_count.is_null() {
        set_last_error("Null pointer argument");
        return GrafeoStatus::ErrorNullPointer;
    }
    // Defensively zero so error paths never leave outputs uninitialized.
    unsafe {
        *out_count = 0;
        *out_ids = std::ptr::null_mut();
        *out_distances = std::ptr::null_mut();
    }
    let label_str = match str_from_ptr(label) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let prop_str = match str_from_ptr(property) {
        Ok(s) => s,
        Err(e) => return e,
    };
    // SAFETY: Caller guarantees query points to query_len f32s.
    let query_slice = unsafe { std::slice::from_raw_parts(query, query_len) };
    // reason: C FFI: > 0 check guarantees non-negative before widening
    #[allow(clippy::cast_sign_loss)]
    let fetch_k_val = if fetch_k > 0 {
        Some(fetch_k as usize)
    } else {
        None
    };
    let lambda_val = if lambda >= 0.0 { Some(lambda) } else { None };
    // reason: value is non-negative by preceding guard check
    #[allow(clippy::cast_sign_loss)]
    let ef_val = if ef > 0 { Some(ef as usize) } else { None };

    match or_fail!(db.inner.read()).mmr_search(
        label_str,
        prop_str,
        query_slice,
        k,
        fetch_k_val,
        lambda_val,
        ef_val,
        None,
    ) {
        Ok(results) => {
            let count = results.len();
            let mut ids: Vec<u64> = results.iter().map(|(id, _)| id.as_u64()).collect();
            let mut dists: Vec<f32> = results.iter().map(|(_, d)| *d).collect();
            ids.shrink_to_fit();
            dists.shrink_to_fit();
            let ids_ptr = ids.as_mut_ptr();
            let dists_ptr = dists.as_mut_ptr();
            std::mem::forget(ids);
            std::mem::forget(dists);

            // SAFETY: We checked these are non-null above.
            unsafe {
                *out_ids = ids_ptr;
                *out_distances = dists_ptr;
                *out_count = count;
            }
            GrafeoStatus::Ok
        }
        Err(e) => set_error(&e),
    }
}

/// Bulk-insert nodes with vector properties. Returns node IDs in `out_ids`
/// and the number of created nodes in `out_count`.
/// `vectors` is a flat array of `vector_count * dimensions` f32 values.
/// Caller must free `*out_ids` with `grafeo_free_node_ids(*out_ids, *out_count)`.
#[cfg(feature = "vector-index")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_batch_create_nodes(
    db: *mut GrafeoDatabase,
    label: *const c_char,
    property: *const c_char,
    vectors: *const f32,
    vector_count: usize,
    dimensions: usize,
    out_ids: *mut *mut u64,
    out_count: *mut usize,
) -> GrafeoStatus {
    let db = db_ref!(db);
    if vectors.is_null() || out_ids.is_null() || out_count.is_null() {
        set_last_error("Null pointer argument");
        return GrafeoStatus::ErrorNullPointer;
    }
    // Defensively zero so error paths never leave outputs uninitialized.
    unsafe {
        *out_count = 0;
        *out_ids = std::ptr::null_mut();
    }
    let label_str = match str_from_ptr(label) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let prop_str = match str_from_ptr(property) {
        Ok(s) => s,
        Err(e) => return e,
    };
    // SAFETY: Caller guarantees vectors points to vector_count * dimensions f32s.
    let flat = unsafe { std::slice::from_raw_parts(vectors, vector_count * dimensions) };
    let vecs: Vec<Vec<f32>> = flat.chunks(dimensions).map(|c| c.to_vec()).collect();

    let node_ids = match or_fail!(db.inner.read()).batch_create_nodes(label_str, prop_str, vecs) {
        Ok(ids) => ids,
        Err(e) => return set_error(&e),
    };
    let mut raw_ids: Vec<u64> = node_ids.iter().map(|id| id.as_u64()).collect();
    raw_ids.shrink_to_fit();
    let count = raw_ids.len();
    let ptr = raw_ids.as_mut_ptr();
    std::mem::forget(raw_ids);

    // SAFETY: We checked out_ids and out_count are not null.
    unsafe {
        *out_ids = ptr;
        *out_count = count;
    }
    GrafeoStatus::Ok
}

/// Free vector search result arrays.
#[cfg(feature = "vector-index")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_free_vector_results(ids: *mut u64, distances: *mut f32, count: usize) {
    if !ids.is_null() && count > 0 {
        // SAFETY: Reconstructs the Vec that was forgotten in vector_search.
        unsafe {
            let slice = std::ptr::slice_from_raw_parts_mut(ids, count);
            drop(Box::from_raw(slice));
        }
    }
    if !distances.is_null() && count > 0 {
        // SAFETY: Reconstructs the Vec that was forgotten in vector_search.
        unsafe {
            let slice = std::ptr::slice_from_raw_parts_mut(distances, count);
            drop(Box::from_raw(slice));
        }
    }
}

// =========================================================================
// Statistics
// =========================================================================

/// Writes `count` to `out_count` (checked not null) and returns `Ok`, or
/// the error status of the read that failed.
fn count_out(
    count: grafeo_common::utils::error::Result<usize>,
    out_count: *mut usize,
) -> GrafeoStatus {
    if out_count.is_null() {
        set_last_error("Null output pointer");
        return GrafeoStatus::ErrorNullPointer;
    }
    match count {
        Ok(count) => {
            // SAFETY: checked not null above.
            unsafe { *out_count = count };
            GrafeoStatus::Ok
        }
        Err(err) => set_error(&err),
    }
}

/// Writes the number of nodes to `out_count`. Returns `Ok`, or the error
/// status of a read the store cannot do.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_node_count(
    db: *mut GrafeoDatabase,
    out_count: *mut usize,
) -> GrafeoStatus {
    let db = db_ref!(db);
    count_out(or_fail!(db.inner.read()).node_count(), out_count)
}

/// Writes the number of edges to `out_count`. Returns `Ok`, or the error
/// status of a read the store cannot do.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_edge_count(
    db: *mut GrafeoDatabase,
    out_count: *mut usize,
) -> GrafeoStatus {
    let db = db_ref!(db);
    count_out(or_fail!(db.inner.read()).edge_count(), out_count)
}

// =========================================================================
// Transactions
// =========================================================================

/// The handle of the transaction `session` began. It ends with
/// `grafeo_commit` or `grafeo_rollback`, never with a statement, so the
/// session refuses `START TRANSACTION`, `COMMIT` and `ROLLBACK`.
pub(crate) fn new_transaction(mut session: grafeo_engine::session::Session) -> GrafeoTransaction {
    session.refuse_transaction_statements();
    GrafeoTransaction {
        session: parking_lot::Mutex::new(Some(session)),
        committed: false,
        rolled_back: false,
        commit_failed: false,
    }
}

/// Begin a transaction with default isolation (snapshot isolation).
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_begin_transaction(db: *mut GrafeoDatabase) -> *mut GrafeoTransaction {
    if db.is_null() {
        set_last_error("Null database pointer");
        return std::ptr::null_mut();
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    let mut session = or_fail!(db.inner.read(), std::ptr::null_mut()).session();
    match session.begin_transaction() {
        Ok(()) => Box::into_raw(Box::new(new_transaction(session))),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Begin a transaction with a specific isolation level.
/// Levels: 0 = ReadCommitted, 1 = SnapshotIsolation, 2 = Serializable. Serializable is
/// refused (NULL, with the error) until queries record their reads.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_begin_transaction_with_isolation(
    db: *mut GrafeoDatabase,
    isolation: i32,
) -> *mut GrafeoTransaction {
    if db.is_null() {
        set_last_error("Null database pointer");
        return std::ptr::null_mut();
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };

    let level = match isolation {
        0 => grafeo_engine::transaction::IsolationLevel::ReadCommitted,
        1 => grafeo_engine::transaction::IsolationLevel::SnapshotIsolation,
        2 => grafeo_engine::transaction::IsolationLevel::Serializable,
        _ => {
            set_last_error("Invalid isolation level (expected 0, 1, or 2)");
            return std::ptr::null_mut();
        }
    };

    let mut session = or_fail!(db.inner.read(), std::ptr::null_mut()).session();
    match session.begin_transaction_with_isolation(level) {
        Ok(()) => Box::into_raw(Box::new(new_transaction(session))),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a query within a transaction.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_transaction_execute(
    tx: *mut GrafeoTransaction,
    query: *const c_char,
) -> *mut GrafeoResult {
    if tx.is_null() {
        set_last_error("Null transaction pointer");
        return std::ptr::null_mut();
    }
    // SAFETY: Caller guarantees valid pointer.
    let tx = unsafe { &*tx };
    if tx.committed || tx.rolled_back {
        set_last_error("Transaction is no longer active");
        return std::ptr::null_mut();
    }
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    let guard = tx.session.lock();
    let Some(session) = guard.as_ref() else {
        set_last_error("Transaction is no longer active");
        return std::ptr::null_mut();
    };
    match session.execute(query_str) {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a query with params within a transaction.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_transaction_execute_with_params(
    tx: *mut GrafeoTransaction,
    query: *const c_char,
    params_json: *const c_char,
) -> *mut GrafeoResult {
    if tx.is_null() {
        set_last_error("Null transaction pointer");
        return std::ptr::null_mut();
    }
    // SAFETY: Caller guarantees valid pointer.
    let tx = unsafe { &*tx };
    if tx.committed || tx.rolled_back {
        set_last_error("Transaction is no longer active");
        return std::ptr::null_mut();
    }
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    let guard = tx.session.lock();
    let Some(session) = guard.as_ref() else {
        set_last_error("Transaction is no longer active");
        return std::ptr::null_mut();
    };
    let Ok(params) = crate::types::parse_params(params_json) else {
        return std::ptr::null_mut();
    };
    let result = if let Some(params) = params {
        session.execute_with_params(query_str, params)
    } else {
        session.execute(query_str)
    };
    match result {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a query in the given language within a transaction.
///
/// `language` is one of: `"gql"`, `"cypher"`, `"gremlin"`, `"graphql"`,
/// `"sparql"`, `"sql"`. `params_json` may be null (no parameters).
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_transaction_execute_language(
    tx: *mut GrafeoTransaction,
    language: *const c_char,
    query: *const c_char,
    params_json: *const c_char,
) -> *mut GrafeoResult {
    if tx.is_null() {
        set_last_error("Null transaction pointer");
        return std::ptr::null_mut();
    }
    // SAFETY: Caller guarantees valid pointer.
    let tx = unsafe { &*tx };
    if tx.committed || tx.rolled_back {
        set_last_error("Transaction is no longer active");
        return std::ptr::null_mut();
    }
    let Ok(lang_str) = str_from_ptr(language) else {
        return std::ptr::null_mut();
    };
    let Ok(query_str) = str_from_ptr(query) else {
        return std::ptr::null_mut();
    };
    let guard = tx.session.lock();
    let Some(session) = guard.as_ref() else {
        set_last_error("Transaction is no longer active");
        return std::ptr::null_mut();
    };
    let Ok(params) = crate::types::parse_params(params_json) else {
        return std::ptr::null_mut();
    };
    match session.execute_language(query_str, lang_str, params) {
        Ok(r) => build_result(&r),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Commit a transaction.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_commit(tx: *mut GrafeoTransaction) -> GrafeoStatus {
    if tx.is_null() {
        set_last_error("Null transaction pointer");
        return GrafeoStatus::ErrorNullPointer;
    }
    // SAFETY: Caller guarantees valid pointer.
    let tx = unsafe { &mut *tx };
    if tx.committed {
        set_last_error("Transaction already committed");
        return GrafeoStatus::ErrorTransaction;
    }
    if tx.rolled_back {
        set_last_error("Transaction already rolled back");
        return GrafeoStatus::ErrorTransaction;
    }
    let mut guard = tx.session.lock();
    if let Some(ref mut session) = *guard {
        match session.commit() {
            Ok(()) => {
                tx.committed = true;
                GrafeoStatus::Ok
            }
            // After close() the session is revoked: keeping it makes every
            // later call on the transaction fail with GRAFEO-T007 as well.
            Err(
                e @ grafeo_common::utils::error::Error::Transaction(
                    grafeo_common::utils::error::TransactionError::DatabaseClosed,
                ),
            ) => set_error(&e),
            Err(e) => {
                // A commit that fails ends the transaction all the same
                // (one refused before it began is rolled back here), so a
                // rollback after it does nothing.
                if session.in_transaction() {
                    let _ = session.rollback();
                }
                *guard = None;
                tx.commit_failed = true;
                set_error(&e)
            }
        }
    } else {
        set_last_error("Transaction is no longer active");
        GrafeoStatus::ErrorTransaction
    }
}

/// Rollback a transaction. After a commit that failed it does nothing and
/// returns `GRAFEO_OK`: that commit ended the transaction. After the database
/// closed it fails with GRAFEO-T007, as every call on the transaction does.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_rollback(tx: *mut GrafeoTransaction) -> GrafeoStatus {
    if tx.is_null() {
        set_last_error("Null transaction pointer");
        return GrafeoStatus::ErrorNullPointer;
    }
    // SAFETY: Caller guarantees valid pointer.
    let tx = unsafe { &mut *tx };
    if tx.commit_failed {
        return GrafeoStatus::Ok;
    }
    if tx.committed {
        set_last_error("Transaction already committed");
        return GrafeoStatus::ErrorTransaction;
    }
    if tx.rolled_back {
        set_last_error("Transaction already rolled back");
        return GrafeoStatus::ErrorTransaction;
    }
    let mut guard = tx.session.lock();
    if let Some(ref mut session) = *guard {
        match session.rollback() {
            Ok(()) => {
                tx.rolled_back = true;
                GrafeoStatus::Ok
            }
            Err(e) => set_error(&e),
        }
    } else {
        set_last_error("Transaction is no longer active");
        GrafeoStatus::ErrorTransaction
    }
}

/// Free a transaction handle.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_free_transaction(tx: *mut GrafeoTransaction) {
    if !tx.is_null() {
        // SAFETY: We take ownership back. Drop impl handles auto-rollback.
        unsafe { drop(Box::from_raw(tx)) };
    }
}

// =========================================================================
// Admin
// =========================================================================

/// Clear all cached query plans.
///
/// Forces re-parsing and re-optimization on next execution.
/// Called automatically after DDL operations, but can be invoked manually.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_clear_plan_cache(db: *mut GrafeoDatabase) -> GrafeoStatus {
    let db = db_ref!(db);
    or_fail!(db.inner.read()).clear_plan_cache();
    GrafeoStatus::Ok
}

/// The database's memory report as a JSON object: `total_bytes`, `limit_bytes` (the memory
/// limit), `query_limit_bytes` (what one statement's operators may hold), the parts (`store`,
/// `indexes`, `mvcc`, `caches`, `string_pool`, `buffer_manager`, `rdf` when it holds anything,
/// and `cdc` in a build with the change log) and `spill` (`total_bytes`, `limit_bytes` or null for no limit, and the bytes
/// per owner). Caller must free with `grafeo_free_string`; NULL for a null database.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_memory_usage_json(db: *mut GrafeoDatabase) -> *mut c_char {
    if db.is_null() {
        set_last_error("Null database pointer");
        return std::ptr::null_mut();
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    let usage = or_fail!(db.inner.read(), std::ptr::null_mut()).memory_usage();
    json_string(&serde_json::to_value(&usage).unwrap_or_default())
}

/// What the open had to say, as a JSON list of `{"code", "message", "context"}` objects (an
/// empty list for a clean open): `MEMORY_LIMIT_PASSED` when what the open holds passes the
/// memory limit (a log it replayed; data it left in the file does not count; reads work, writes that need memory fail with `GRAFEO-S001`),
/// `MEMORY_DETECTION_FALLBACK`, `GRAPH_TYPE_NOT_BOUND`, `DELETED_EDGES_LEFT_OUT` (a file of
/// 0.6.3 or earlier held deleted edges in part, and the open repaired them),
/// `DAMAGED_STATISTICS` (counts or value ranges in the file are damaged; the data is whole)
/// and `UNREADABLE_CURSOR` (a salvaging open could not read a cursor of the WAL; the log
/// moved past it).
/// Caller must free with `grafeo_free_string`; NULL for a null database.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_open_warnings(db: *mut GrafeoDatabase) -> *mut c_char {
    if db.is_null() {
        set_last_error("Null database pointer");
        return std::ptr::null_mut();
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    let warnings: Vec<serde_json::Value> = or_fail!(db.inner.read(), std::ptr::null_mut())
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
    json_string(&serde_json::Value::Array(warnings))
}

/// `value` as a C string the caller frees with `grafeo_free_string`.
fn json_string(value: &serde_json::Value) -> *mut c_char {
    CString::new(value.to_string()).map_or(std::ptr::null_mut(), CString::into_raw)
}

/// Get database info as a JSON string. Caller must free with `grafeo_free_string`.
/// NULL on error (a read the store cannot do), with the error in
/// `grafeo_last_error`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_info(db: *mut GrafeoDatabase) -> *mut c_char {
    if db.is_null() {
        set_last_error("Null database pointer");
        return std::ptr::null_mut();
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    let info = match or_fail!(db.inner.read(), std::ptr::null_mut()).info() {
        Ok(info) => info,
        Err(err) => {
            set_error(&err);
            return std::ptr::null_mut();
        }
    };
    let json = serde_json::json!({
        "node_count": info.node_count,
        "edge_count": info.edge_count,
        "is_persistent": info.is_persistent,
        "path": info.path.as_ref().map(|p| p.to_string_lossy().into_owned()),
        "wal_enabled": info.wal_enabled,
        "version": info.version,
        "features": info.features,
    });
    let s = serde_json::to_string(&json).unwrap_or_default();
    CString::new(s).map_or(std::ptr::null_mut(), CString::into_raw)
}

/// Save database to a path. Caller provides a path string.
///
/// Needs the `storage` feature (in the default and `full` builds).
#[cfg(feature = "storage")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_save(db: *mut GrafeoDatabase, path: *const c_char) -> GrafeoStatus {
    let db = db_ref!(db);
    let path_str = match str_from_ptr(path) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match or_fail!(db.inner.read()).save(path_str) {
        Ok(()) => GrafeoStatus::Ok,
        Err(e) => set_error(&e),
    }
}

/// Create a full backup of the database.
///
/// Needs the `storage` feature (in the default and `full` builds).
#[cfg(feature = "storage")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_backup_full(
    db: *mut GrafeoDatabase,
    backup_dir: *const c_char,
) -> GrafeoStatus {
    let db = db_ref!(db);
    let dir = match str_from_ptr(backup_dir) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match or_fail!(db.inner.read()).backup_full(std::path::Path::new(dir)) {
        Ok(_) => GrafeoStatus::Ok,
        Err(e) => set_error(&e),
    }
}

/// Create an incremental backup (WAL records since last backup).
///
/// Needs the `storage` feature (in the default and `full` builds).
#[cfg(feature = "storage")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_backup_incremental(
    db: *mut GrafeoDatabase,
    backup_dir: *const c_char,
) -> GrafeoStatus {
    let db = db_ref!(db);
    let dir = match str_from_ptr(backup_dir) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match or_fail!(db.inner.read()).backup_incremental(std::path::Path::new(dir)) {
        Ok(_) => GrafeoStatus::Ok,
        Err(e) => set_error(&e),
    }
}

/// Release the backup cursor: the next backup must be a full one, and
/// checkpoints then keep only the WAL a reopen needs. Writes 1 to
/// `out_released` when there was a cursor to release, 0 when there was none
/// (`out_released` may be null).
///
/// Needs the `storage` feature (in the default and `full` builds).
#[cfg(feature = "storage")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_release_backup_cursor(
    db: *mut GrafeoDatabase,
    out_released: *mut i32,
) -> GrafeoStatus {
    let db = db_ref!(db);
    match or_fail!(db.inner.read()).release_backup_cursor() {
        Ok(released) => {
            if !out_released.is_null() {
                // SAFETY: the caller passes null or a valid pointer to an i32.
                unsafe { *out_released = i32::from(released) };
            }
            GrafeoStatus::Ok
        }
        Err(e) => set_error(&e),
    }
}

/// Restore a database to a specific epoch from a backup chain. An epoch past
/// the end of the chain restores the latest state the chain holds.
///
/// Needs the `storage` feature (in the default and `full` builds).
#[cfg(feature = "storage")]
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_restore_to_epoch(
    backup_dir: *const c_char,
    epoch: u64,
    output_path: *const c_char,
) -> GrafeoStatus {
    let dir = match str_from_ptr(backup_dir) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let out = match str_from_ptr(output_path) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match grafeo_engine::GrafeoDB::restore_to_epoch(
        std::path::Path::new(dir),
        grafeo_common::types::EpochId::new(epoch),
        std::path::Path::new(out),
    ) {
        Ok(()) => GrafeoStatus::Ok,
        Err(e) => set_error(&e),
    }
}

/// Set when the database checkpoints by itself: every `interval_ms`
/// milliseconds, and once the WAL holds `wal_bytes` bytes since the last
/// checkpoint. 0 turns a trigger off; both 0 turn automatic checkpoints off
/// (the default). For this open only. Fails for a database in memory or
/// opened read-only.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_set_checkpoint_triggers(
    db: *mut GrafeoDatabase,
    interval_ms: u64,
    wal_bytes: u64,
) -> GrafeoStatus {
    let db = db_ref!(db);
    let mut triggers = grafeo_engine::admin::CheckpointTriggers::none();
    if interval_ms > 0 {
        triggers = triggers.with_interval(std::time::Duration::from_millis(interval_ms));
    }
    if wal_bytes > 0 {
        triggers = triggers.with_wal_bytes(wal_bytes);
    }
    match or_fail!(db.inner.read()).set_checkpoint_triggers(triggers) {
        Ok(()) => GrafeoStatus::Ok,
        Err(e) => set_error(&e),
    }
}

/// How the automatic checkpoints fare, as a JSON string: `interval_ms` and
/// `wal_bytes` (the triggers, null when off), `last_checkpoint` (Unix
/// seconds), `failures` (automatic ones that failed since the last that
/// succeeded), `last_error`, `last_failure` and `stopped`. Caller must free
/// with `grafeo_free_string`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_checkpoint_status(db: *mut GrafeoDatabase) -> *mut c_char {
    if db.is_null() {
        set_last_error("Null database pointer");
        return std::ptr::null_mut();
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    let status = or_fail!(db.inner.read(), std::ptr::null_mut()).checkpoint_status();
    let json = serde_json::json!({
        "interval_ms": status
            .triggers
            .interval
            .map(|interval| u64::try_from(interval.as_millis()).unwrap_or(u64::MAX)),
        "wal_bytes": status.triggers.wal_bytes,
        "last_checkpoint": status.last_checkpoint,
        "failures": status.failures,
        "last_error": status.last_error,
        "last_failure": status.last_failure,
        "stopped": status.stopped,
    });
    let s = serde_json::to_string(&json).unwrap_or_default();
    CString::new(s).map_or(std::ptr::null_mut(), CString::into_raw)
}

/// Trigger a WAL checkpoint.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_wal_checkpoint(db: *mut GrafeoDatabase) -> GrafeoStatus {
    let db = db_ref!(db);
    match or_fail!(db.inner.read()).wal_checkpoint() {
        Ok(()) => GrafeoStatus::Ok,
        Err(e) => set_error(&e),
    }
}

// =========================================================================
// CompactStore
// =========================================================================

/// Compacts the database: writes a checkpoint of a persistent database and
/// drops the old versions no open transaction can see any more. The database
/// keeps one store (`grafeo_compact` no longer builds a separate columnar
/// one), and every write after it is logged as before. Fails (an error
/// status) if the checkpoint fails, or after the database was closed.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_compact(db: *mut GrafeoDatabase) -> GrafeoStatus {
    let db = db_ref!(db);
    let mut guard = or_fail!(db.inner.write());
    match guard.compact() {
        Ok(_) => GrafeoStatus::Ok,
        Err(e) => set_error(&e),
    }
}

// =========================================================================
// Graph Projections
// =========================================================================

/// Creates a named graph projection over the graph selected now (the default
/// graph when none is selected). Returns 1 if created, 0 if a projection with
/// that name already exists, -1 on error (check `grafeo_last_error()`), such as
/// a selected graph that no longer exists or an invalid argument.
///
/// `node_labels` and `edge_types` are arrays of null-terminated UTF-8 strings.
/// Pass null with a count of 0 to include all nodes/edges.
///
/// # Safety
/// `db` must be a valid pointer returned by `grafeo_open*`. `name` must be a
/// valid null-terminated UTF-8 string. `node_labels` (if non-null) must point
/// to `num_labels` valid null-terminated UTF-8 string pointers. Same for
/// `edge_types` / `num_types`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_create_projection(
    db: *mut GrafeoDatabase,
    name: *const c_char,
    node_labels: *const *const c_char,
    num_labels: usize,
    edge_types: *const *const c_char,
    num_types: usize,
) -> i32 {
    use grafeo_core::graph::ProjectionSpec;

    if db.is_null() || name.is_null() {
        set_last_error("Null pointer argument");
        return -1;
    }
    // SAFETY: Caller guarantees valid pointers.
    let db = unsafe { &*db };
    let Ok(name_str) = str_from_ptr(name) else {
        return -1;
    };

    let mut spec = ProjectionSpec::new();

    // Reject null pointer with non-zero count (caller error)
    if node_labels.is_null() && num_labels > 0 {
        set_last_error("Null node_labels with a non-zero count");
        return -1;
    }
    if edge_types.is_null() && num_types > 0 {
        set_last_error("Null edge_types with a non-zero count");
        return -1;
    }

    if !node_labels.is_null() && num_labels > 0 {
        let mut labels = Vec::with_capacity(num_labels);
        for i in 0..num_labels {
            // SAFETY: Caller guarantees node_labels[0..num_labels] are valid.
            let ptr = unsafe { *node_labels.add(i) };
            let Ok(s) = str_from_ptr(ptr) else {
                return -1;
            };
            labels.push(s.to_owned());
        }
        spec = spec.with_node_labels(labels);
    }

    if !edge_types.is_null() && num_types > 0 {
        let mut types = Vec::with_capacity(num_types);
        for i in 0..num_types {
            // SAFETY: Caller guarantees edge_types[0..num_types] are valid.
            let ptr = unsafe { *edge_types.add(i) };
            let Ok(s) = str_from_ptr(ptr) else {
                return -1;
            };
            types.push(s.to_owned());
        }
        spec = spec.with_edge_types(types);
    }

    match or_fail!(db.inner.read(), -1).create_projection(name_str, spec) {
        Ok(created) => i32::from(created),
        Err(e) => {
            set_error(&e);
            -1
        }
    }
}

/// Drops a named graph projection. Returns 1 if it existed, 0 if not, -1 on
/// an invalid argument (check `grafeo_last_error()`).
///
/// # Safety
/// `db` must be a valid pointer returned by `grafeo_open*`. `name` must be a
/// valid null-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_drop_projection(db: *mut GrafeoDatabase, name: *const c_char) -> i32 {
    if db.is_null() || name.is_null() {
        set_last_error("Null pointer argument");
        return -1;
    }
    // SAFETY: Caller guarantees valid pointers.
    let db = unsafe { &*db };
    let Ok(name_str) = str_from_ptr(name) else {
        return -1;
    };
    i32::from(or_fail!(db.inner.read(), -1).drop_projection(name_str))
}

/// Returns the names of all graph projections as a JSON array string.
/// Caller must free with `grafeo_free_string`.
///
/// # Safety
/// `db` must be a valid pointer returned by `grafeo_open*`.
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_list_projections(db: *mut GrafeoDatabase) -> *mut c_char {
    if db.is_null() {
        set_last_error("Null database pointer");
        return std::ptr::null_mut();
    }
    // SAFETY: Caller guarantees valid pointer.
    let db = unsafe { &*db };
    let names = or_fail!(db.inner.read(), std::ptr::null_mut()).list_projections();
    let json = serde_json::to_string(&names).unwrap_or_default();
    CString::new(json).map_or(std::ptr::null_mut(), CString::into_raw)
}

// =========================================================================
// Memory Management
// =========================================================================

/// Free a string returned by any `grafeo_*` function that documents
/// "caller must free with `grafeo_free_string`".
#[unsafe(no_mangle)]
pub extern "C" fn grafeo_free_string(s: *mut c_char) {
    if !s.is_null() {
        // SAFETY: Reconstructs the CString that was turned into a raw pointer.
        unsafe { drop(CString::from_raw(s)) };
    }
}

// =========================================================================
// Tests
// =========================================================================

/// The count `count` writes for `db`, for tests (asserting it succeeds).
#[cfg(test)]
pub(crate) fn counted(
    count: extern "C" fn(*mut GrafeoDatabase, *mut usize) -> GrafeoStatus,
    db: *mut GrafeoDatabase,
) -> usize {
    let mut found = 0;
    assert_eq!(count(db, &raw mut found), GrafeoStatus::Ok);
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    /// A damaged database file fails the open with the storage status, and
    /// the last error starts with its code, `GRAFEO-S002`, and names the
    /// file: the Go, C# and Dart wrappers read both.
    #[test]
    fn a_damaged_file_fails_the_open_with_the_storage_status_and_code() {
        let dir = std::env::temp_dir().join(format!("grafeo-c-damaged-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("prague.grafeo");
        let path = CString::new(file.to_str().unwrap()).unwrap();
        let db = grafeo_open(path.as_ptr());
        assert!(!db.is_null());
        assert_eq!(grafeo_close(db), GrafeoStatus::Ok);
        grafeo_free_database(db);
        // Inside the database id, which the file header checksum covers.
        let mut bytes = std::fs::read(&file).unwrap();
        bytes[20] ^= 0x5A;
        std::fs::write(&file, &bytes).unwrap();

        assert!(
            grafeo_open(path.as_ptr()).is_null(),
            "a damaged file does not open"
        );
        // SAFETY: the pointer is valid until the next call on this thread.
        let message = unsafe { std::ffi::CStr::from_ptr(crate::error::grafeo_last_error()) }
            .to_string_lossy()
            .into_owned();
        assert!(
            message.starts_with("GRAFEO-S002") && message.contains("prague.grafeo"),
            "{message}"
        );
        assert_eq!(
            GrafeoStatus::from(&grafeo_common::utils::error::Error::corruption("Butch")),
            GrafeoStatus::ErrorStorage
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `grafeo_result_kind` tells a SPARQL ASK (1, one boolean) and a
    /// CONSTRUCT (2, a graph) from rows (0: SELECT, an update, GQL), and a
    /// NULL result is 0.
    #[cfg(feature = "sparql")]
    #[test]
    fn the_result_kind_tells_a_boolean_and_a_graph_from_rows() {
        let db = grafeo_open_memory();
        assert!(!db.is_null());
        let kind = |sparql: bool, query: &str| {
            let query = CString::new(query).unwrap();
            let result = if sparql {
                grafeo_execute_sparql(db, query.as_ptr())
            } else {
                grafeo_execute(db, query.as_ptr())
            };
            assert!(!result.is_null(), "{query:?} failed");
            let kind = grafeo_result_kind(result);
            grafeo_free_result(result);
            kind
        };
        assert_eq!(
            kind(
                true,
                "INSERT DATA { <http://ex.org/alix> <http://ex.org/knows> <http://ex.org/gus> }"
            ),
            0
        );
        assert_eq!(kind(true, "ASK { ?s ?p ?o }"), 1);
        assert_eq!(kind(true, "ASK { <http://ex.org/gus> ?p ?o }"), 1);
        assert_eq!(
            kind(
                true,
                "CONSTRUCT { ?o <http://ex.org/known> ?s } WHERE { ?s ?p ?o }"
            ),
            2
        );
        assert_eq!(kind(true, "DESCRIBE <http://ex.org/alix>"), 2);
        assert_eq!(kind(true, "SELECT ?s WHERE { ?s ?p ?o }"), 0);
        assert_eq!(kind(false, "RETURN 1 AS one"), 0);
        assert_eq!(grafeo_result_kind(std::ptr::null()), 0);
        grafeo_free_database(db);
    }

    /// After `grafeo_close` the handle lives on until `grafeo_free_database`:
    /// the index calls on it fail, and a drop returns -1 (not 0, "nothing to
    /// drop"), which the Go, Dart and C# wrappers read as an error.
    #[test]
    fn index_calls_after_close_return_an_error() {
        let dir = std::env::temp_dir().join(format!("grafeo-c-closed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = CString::new(dir.join("amsterdam.grafeo").to_str().unwrap()).unwrap();
        let db = grafeo_open(path.as_ptr());
        assert!(!db.is_null());
        assert_eq!(grafeo_close(db), GrafeoStatus::Ok);

        let last_error = || {
            // SAFETY: the pointer is valid until the next call on this thread.
            unsafe { std::ffi::CStr::from_ptr(crate::error::grafeo_last_error()) }
                .to_string_lossy()
                .into_owned()
        };
        let property = CString::new("name").unwrap();
        assert_eq!(
            grafeo_create_property_index(db, property.as_ptr()),
            GrafeoStatus::ErrorDatabase
        );
        assert!(last_error().contains("GRAFEO-T007"), "{}", last_error());
        assert_eq!(grafeo_drop_property_index(db, property.as_ptr()), -1);
        assert!(last_error().contains("GRAFEO-T007"), "{}", last_error());
        #[cfg(feature = "vector-index")]
        {
            let label = CString::new("Person").unwrap();
            assert_eq!(
                grafeo_drop_vector_index(db, label.as_ptr(), property.as_ptr()),
                -1
            );
            assert!(last_error().contains("GRAFEO-T007"), "{}", last_error());
        }
        grafeo_free_database(db);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `grafeo_compact` keeps a database opened with `grafeo_open_read_only`
    /// read-only: the compaction succeeds, a write after it still fails, and
    /// the data stays as it was.
    #[test]
    fn compact_keeps_a_read_only_database_read_only() {
        let dir =
            std::env::temp_dir().join(format!("grafeo-c-read-only-compact-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = CString::new(dir.join("people.grafeo").to_str().unwrap()).unwrap();
        let db = grafeo_open(path.as_ptr());
        assert!(!db.is_null());
        let insert_alix = CString::new("INSERT (:Person {name: 'Alix'})").unwrap();
        let result = grafeo_execute(db, insert_alix.as_ptr());
        assert!(!result.is_null(), "the write before the read-only open");
        grafeo_free_result(result);
        assert_eq!(grafeo_close(db), GrafeoStatus::Ok);
        grafeo_free_database(db);

        let db = grafeo_open_read_only(path.as_ptr());
        assert!(!db.is_null());
        assert_eq!(grafeo_compact(db), GrafeoStatus::Ok);
        let insert_gus = CString::new("INSERT (:Person {name: 'Gus'})").unwrap();
        let result = grafeo_execute(db, insert_gus.as_ptr());
        assert!(result.is_null(), "a write after grafeo_compact still fails");
        assert_eq!(
            crate::database::counted(grafeo_node_count, db),
            1,
            "Alix alone"
        );
        grafeo_close(db);
        grafeo_free_database(db);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A drop with a null pointer or a name that is not UTF-8 returns -1, as
    /// every other error does, and sets `grafeo_last_error`: 0 means only
    /// "there was nothing to drop".
    #[test]
    fn a_drop_with_a_bad_argument_returns_an_error() {
        let db = grafeo_open_memory();
        let name = CString::new("name").unwrap();
        let not_utf8 = CString::new(vec![b'a', 0xff]).unwrap();

        let mut failures = Vec::new();
        let mut check = |call: &str, drop: &dyn Fn() -> i32| {
            crate::error::grafeo_clear_error();
            let result = drop();
            if result != -1 {
                failures.push(format!("{call}: returned {result}"));
            } else if crate::error::grafeo_last_error().is_null() {
                failures.push(format!("{call}: no last error"));
            }
        };
        check("property: null database", &|| {
            grafeo_drop_property_index(std::ptr::null_mut(), name.as_ptr())
        });
        check("property: null name", &|| {
            grafeo_drop_property_index(db, std::ptr::null())
        });
        check("property: not UTF-8", &|| {
            grafeo_drop_property_index(db, not_utf8.as_ptr())
        });
        #[cfg(feature = "vector-index")]
        {
            let label = CString::new("Person").unwrap();
            for (call, label, property) in [
                ("vector: null label", std::ptr::null(), name.as_ptr()),
                ("vector: null property", label.as_ptr(), std::ptr::null()),
                ("vector: label not UTF-8", not_utf8.as_ptr(), name.as_ptr()),
                (
                    "vector: property not UTF-8",
                    label.as_ptr(),
                    not_utf8.as_ptr(),
                ),
            ] {
                check(call, &|| grafeo_drop_vector_index(db, label, property));
            }
            check("vector: null database", &|| {
                grafeo_drop_vector_index(std::ptr::null_mut(), label.as_ptr(), name.as_ptr())
            });
            assert_eq!(
                grafeo_drop_vector_index(db, label.as_ptr(), name.as_ptr()),
                0,
                "no such index: 0"
            );
        }
        assert!(failures.is_empty(), "{failures:#?}");
        grafeo_close(db);
        grafeo_free_database(db);
    }

    /// `grafeo_create_projection` returns 1 when created, 0 when the name is
    /// taken, -1 with a last error on an invalid argument; `grafeo_drop_projection`
    /// returns 1 when it dropped one, 0 when there was none, -1 on an invalid
    /// argument.
    #[test]
    fn create_projection_returns_a_status() {
        let db = grafeo_open_memory();
        let name = CString::new("people").unwrap();
        let label = CString::new("Person").unwrap();
        let labels = [label.as_ptr()];
        let create = |labels: *const *const c_char, count: usize| {
            grafeo_create_projection(db, name.as_ptr(), labels, count, std::ptr::null(), 0)
        };
        assert_eq!(create(labels.as_ptr(), 1), 1);
        assert_eq!(create(labels.as_ptr(), 1), 0);
        assert_eq!(create(std::ptr::null(), 2), -1);
        // SAFETY: the pointer is valid until the next call on this thread.
        let error = unsafe { std::ffi::CStr::from_ptr(crate::error::grafeo_last_error()) }
            .to_string_lossy()
            .into_owned();
        assert!(error.contains("node_labels"), "{error}");
        assert_eq!(grafeo_drop_projection(db, name.as_ptr()), 1);
        assert_eq!(grafeo_drop_projection(db, name.as_ptr()), 0);
        assert_eq!(grafeo_drop_projection(db, std::ptr::null()), -1);
        grafeo_close(db);
        grafeo_free_database(db);
    }

    /// `grafeo_free_database` closes a database still open, so its writes
    /// are kept without a `grafeo_close` first, and `grafeo_close` twice is
    /// the same as once (#467).
    #[test]
    fn free_without_close_keeps_the_writes_and_a_second_close_is_harmless() {
        let dir = std::env::temp_dir().join(format!("grafeo-c-free-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = CString::new(dir.join("amsterdam.grafeo").to_str().unwrap()).unwrap();
        let labels = CString::new(r#"["Person"]"#).unwrap();
        let props = CString::new(r#"{"name":"Alix"}"#).unwrap();

        let db = grafeo_open(path.as_ptr());
        assert!(!db.is_null());
        assert_ne!(
            grafeo_create_node(db, labels.as_ptr(), props.as_ptr()),
            u64::MAX
        );
        grafeo_free_database(db);

        let db = grafeo_open(path.as_ptr());
        assert!(!db.is_null(), "the file was released by the free");
        assert_eq!(crate::database::counted(grafeo_node_count, db), 1);
        assert_eq!(grafeo_close(db), GrafeoStatus::Ok);
        assert_eq!(grafeo_close(db), GrafeoStatus::Ok, "a second close");
        grafeo_free_database(db);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Serializable (2) is refused until queries record their reads (#671):
    /// NULL, with an error that names snapshot isolation; snapshot (1) begins.
    #[test]
    fn serializable_is_refused_with_an_error() {
        let db = grafeo_open_memory();
        let tx = grafeo_begin_transaction_with_isolation(db, 2);
        assert!(tx.is_null(), "Serializable began");
        // SAFETY: grafeo_last_error returns NULL or a NUL-terminated string.
        let error = unsafe { std::ffi::CStr::from_ptr(crate::error::grafeo_last_error()) }
            .to_string_lossy()
            .into_owned();
        assert!(error.contains("snapshot isolation"), "{error}");
        let tx = grafeo_begin_transaction_with_isolation(db, 1);
        assert!(!tx.is_null());
        assert_eq!(grafeo_rollback(tx), GrafeoStatus::Ok);
        grafeo_free_transaction(tx);
        grafeo_free_database(db);
    }

    #[test]
    fn test_open_memory_and_close() {
        let db = grafeo_open_memory();
        assert!(!db.is_null());
        assert_eq!(crate::database::counted(grafeo_node_count, db), 0);
        assert_eq!(crate::database::counted(grafeo_edge_count, db), 0);
        let status = grafeo_close(db);
        assert_eq!(status, GrafeoStatus::Ok);
        grafeo_free_database(db);
    }

    #[test]
    fn test_create_node_and_get() {
        let db = grafeo_open_memory();
        let labels = CString::new(r#"["Person"]"#).unwrap();
        let props = CString::new(r#"{"name":"Alix","age":30}"#).unwrap();
        let id = grafeo_create_node(db, labels.as_ptr(), props.as_ptr());
        assert_ne!(id, u64::MAX);
        assert_eq!(crate::database::counted(grafeo_node_count, db), 1);

        let mut node_ptr: *mut GrafeoNode = std::ptr::null_mut();
        let status = grafeo_get_node(db, id, &raw mut node_ptr);
        assert_eq!(status, GrafeoStatus::Ok);
        assert!(!node_ptr.is_null());

        // SAFETY: We just verified it's not null.
        let node = unsafe { &*node_ptr };
        assert_eq!(node.id, id);

        grafeo_free_node(node_ptr);
        grafeo_close(db);
        grafeo_free_database(db);
    }

    /// An absent node or edge is no failure: `Ok` with NULL, and the labels
    /// of an absent node are NULL with `Ok`.
    #[test]
    fn an_absent_node_or_edge_is_ok_with_null() {
        let db = grafeo_open_memory();
        let mut node_ptr: *mut GrafeoNode = std::ptr::null_mut();
        assert_eq!(
            grafeo_get_node(db, 4242, &raw mut node_ptr),
            GrafeoStatus::Ok
        );
        assert!(node_ptr.is_null());
        let mut edge_ptr: *mut GrafeoEdge = std::ptr::null_mut();
        assert_eq!(
            grafeo_get_edge(db, 4242, &raw mut edge_ptr),
            GrafeoStatus::Ok
        );
        assert!(edge_ptr.is_null());
        let mut labels = std::ptr::null_mut();
        assert_eq!(
            grafeo_get_node_labels(db, 4242, &raw mut labels),
            GrafeoStatus::Ok
        );
        assert!(labels.is_null());
        let mut count = 7;
        assert_eq!(grafeo_node_count(db, &raw mut count), GrafeoStatus::Ok);
        assert_eq!(count, 0);
        grafeo_close(db);
        grafeo_free_database(db);
    }

    #[test]
    fn test_create_edge_and_get() {
        let db = grafeo_open_memory();
        let labels_a = CString::new(r#"["Person"]"#).unwrap();
        let labels_b = CString::new(r#"["Person"]"#).unwrap();
        let id_a = grafeo_create_node(db, labels_a.as_ptr(), std::ptr::null());
        let id_b = grafeo_create_node(db, labels_b.as_ptr(), std::ptr::null());

        let edge_type = CString::new("KNOWS").unwrap();
        let edge_id = grafeo_create_edge(db, id_a, id_b, edge_type.as_ptr(), std::ptr::null());
        assert_ne!(edge_id, u64::MAX);
        assert_eq!(crate::database::counted(grafeo_edge_count, db), 1);

        let mut edge_ptr: *mut GrafeoEdge = std::ptr::null_mut();
        let status = grafeo_get_edge(db, edge_id, &raw mut edge_ptr);
        assert_eq!(status, GrafeoStatus::Ok);
        assert!(!edge_ptr.is_null());

        // SAFETY: We just verified it's not null.
        let edge = unsafe { &*edge_ptr };
        assert_eq!(edge.source_id, id_a);
        assert_eq!(edge.target_id, id_b);

        grafeo_free_edge(edge_ptr);
        grafeo_close(db);
        grafeo_free_database(db);
    }

    #[test]
    fn test_execute_query() {
        let db = grafeo_open_memory();
        let create = CString::new("CREATE (:Person {name: 'Alix', age: 30})").unwrap();
        let result = grafeo_execute(db, create.as_ptr());
        // CREATE returns a result (possibly empty rows).
        if !result.is_null() {
            grafeo_free_result(result);
        }

        let query = CString::new("MATCH (p:Person) RETURN p.name, p.age").unwrap();
        let result = grafeo_execute(db, query.as_ptr());
        assert!(!result.is_null());
        assert_eq!(grafeo_result_row_count(result), 1);

        let json_ptr = grafeo_result_json(result);
        assert!(!json_ptr.is_null());
        // SAFETY: Valid C string from our API.
        let json_str = unsafe { std::ffi::CStr::from_ptr(json_ptr) }
            .to_str()
            .unwrap();
        assert!(json_str.contains("Alix"));

        grafeo_free_result(result);
        grafeo_close(db);
        grafeo_free_database(db);
    }

    /// The nodes of a result are the values its cell types say are nodes:
    /// a map with the keys of a node is a map, also next to a real node.
    #[test]
    fn a_map_with_the_keys_of_a_node_is_no_node() {
        let text = |ptr: *const c_char| {
            assert!(!ptr.is_null());
            // SAFETY: a non-null C string from our API, valid until the
            // result is freed.
            unsafe { std::ffi::CStr::from_ptr(ptr) }
                .to_str()
                .unwrap()
                .to_string()
        };
        let json = |ptr| serde_json::from_str::<serde_json::Value>(&text(ptr)).unwrap();
        let db = grafeo_open_memory();
        let insert = CString::new("INSERT (:Person {name: 'Alix'})").unwrap();
        grafeo_free_result(grafeo_execute(db, insert.as_ptr()));
        let query =
            CString::new("MATCH (p:Person) RETURN p, {_id: 99, _labels: ['Person']} AS fake")
                .unwrap();
        let result = grafeo_execute(db, query.as_ptr());
        assert!(!result.is_null());
        let nodes = json(grafeo_result_nodes_json(result));
        assert_eq!(nodes.as_array().map(Vec::len), Some(1), "{nodes}");
        assert_eq!(nodes[0]["properties"]["name"], "Alix");
        let types = json(grafeo_result_types_json(result));
        assert_eq!(types["columns"][0], "node", "{types}");
        assert_ne!(types["columns"][1], "node", "{types}");
        assert_eq!(types["runs"], serde_json::json!([]), "{types}");
        assert!(grafeo_result_types_json(std::ptr::null()).is_null());
        assert_eq!(
            json(grafeo_result_columns_json(result)),
            serde_json::json!(["p", "fake"])
        );
        grafeo_free_result(result);
        grafeo_close(db);
        grafeo_free_database(db);
    }

    /// A result without rows still names its columns, in their order: the
    /// rows' JSON is `[]` and names none.
    #[test]
    fn an_empty_result_has_its_columns() {
        let db = grafeo_open_memory();
        let query = CString::new("MATCH (n:Nobody) RETURN n.name AS name, 1 AS one").unwrap();
        let result = grafeo_execute(db, query.as_ptr());
        assert!(!result.is_null());
        // SAFETY: non-null C strings from our API, valid until the result is freed.
        let text = |ptr| {
            unsafe { std::ffi::CStr::from_ptr(ptr) }
                .to_str()
                .unwrap()
                .to_string()
        };
        assert_eq!(text(grafeo_result_json(result)), "[]");
        assert_eq!(
            text(grafeo_result_columns_json(result)),
            r#"["name","one"]"#
        );
        assert!(grafeo_result_columns_json(std::ptr::null()).is_null());
        grafeo_free_result(result);
        grafeo_close(db);
        grafeo_free_database(db);
    }

    /// A GQL statement of one INSERT has no result (#580): no rows and no
    /// nodes. It returned the node it created, which `grafeo_result_json` and
    /// `grafeo_result_nodes_json` listed.
    #[test]
    fn a_lone_insert_has_no_result() {
        let text = |ptr: *const c_char| {
            assert!(!ptr.is_null());
            // SAFETY: a non-null C string from our API, valid until the
            // result is freed.
            unsafe { std::ffi::CStr::from_ptr(ptr) }
                .to_str()
                .unwrap()
                .to_string()
        };
        let db = grafeo_open_memory();
        let insert = CString::new("INSERT (:Person {name: 'Alix'})-[:KNOWS]->(:Person)").unwrap();
        let result = grafeo_execute(db, insert.as_ptr());
        assert!(!result.is_null());
        assert_eq!(grafeo_result_row_count(result), 0);
        assert_eq!(text(grafeo_result_json(result)), "[]");
        assert_eq!(text(grafeo_result_nodes_json(result)), "[]");
        assert_eq!(text(grafeo_result_edges_json(result)), "[]");
        assert_eq!(text(grafeo_result_columns_json(result)), "[]");
        grafeo_free_result(result);
        assert_eq!(
            (
                crate::database::counted(grafeo_node_count, db),
                crate::database::counted(grafeo_edge_count, db)
            ),
            (2, 1)
        );
        grafeo_close(db);
        grafeo_free_database(db);
    }

    #[test]
    fn test_null_pointer_safety() {
        // All functions should handle null gracefully.
        let result = grafeo_execute(std::ptr::null_mut(), std::ptr::null());
        assert!(result.is_null());
        let err = crate::error::grafeo_last_error();
        assert!(!err.is_null());

        let mut count = 7;
        assert_eq!(
            grafeo_node_count(std::ptr::null_mut(), &raw mut count),
            GrafeoStatus::ErrorNullPointer
        );
        assert_eq!(
            grafeo_edge_count(std::ptr::null_mut(), &raw mut count),
            GrafeoStatus::ErrorNullPointer
        );
        assert_eq!(count, 7, "nothing written");
        assert_eq!(grafeo_delete_node(std::ptr::null_mut(), 0), -1);
        assert_eq!(grafeo_delete_edge(std::ptr::null_mut(), 0), -1);
    }

    #[test]
    fn test_transaction_commit() {
        let db = grafeo_open_memory();
        let tx = grafeo_begin_transaction(db);
        assert!(!tx.is_null());

        let query = CString::new("CREATE (:Tx {val: 1})").unwrap();
        let result = grafeo_transaction_execute(tx, query.as_ptr());
        if !result.is_null() {
            grafeo_free_result(result);
        }

        let status = grafeo_commit(tx);
        assert_eq!(status, GrafeoStatus::Ok);
        grafeo_free_transaction(tx);

        // Verify committed data is visible.
        assert_eq!(crate::database::counted(grafeo_node_count, db), 1);

        grafeo_close(db);
        grafeo_free_database(db);
    }

    #[test]
    fn test_transaction_rollback() {
        let db = grafeo_open_memory();

        // Create a baseline node.
        let labels = CString::new(r#"["Base"]"#).unwrap();
        grafeo_create_node(db, labels.as_ptr(), std::ptr::null());
        assert_eq!(crate::database::counted(grafeo_node_count, db), 1);

        let tx = grafeo_begin_transaction(db);
        let query = CString::new("CREATE (:Rolled {val: 2})").unwrap();
        let result = grafeo_transaction_execute(tx, query.as_ptr());
        if !result.is_null() {
            grafeo_free_result(result);
        }

        let status = grafeo_rollback(tx);
        assert_eq!(status, GrafeoStatus::Ok);
        grafeo_free_transaction(tx);

        // Rolled-back node should not be visible.
        assert_eq!(crate::database::counted(grafeo_node_count, db), 1);

        grafeo_close(db);
        grafeo_free_database(db);
    }

    #[test]
    fn test_node_property_crud() {
        let db = grafeo_open_memory();
        let labels = CString::new(r#"["Person"]"#).unwrap();
        let id = grafeo_create_node(db, labels.as_ptr(), std::ptr::null());

        let key = CString::new("city").unwrap();
        let value = CString::new(r#""Berlin""#).unwrap();
        let status = grafeo_set_node_property(db, id, key.as_ptr(), value.as_ptr());
        assert_eq!(status, GrafeoStatus::Ok);

        let removed = grafeo_remove_node_property(db, id, key.as_ptr());
        assert_eq!(removed, 1);

        grafeo_close(db);
        grafeo_free_database(db);
    }

    #[test]
    fn test_version() {
        let v = grafeo_version();
        assert!(!v.is_null());
        // SAFETY: Static string, always valid.
        let version_str = unsafe { std::ffi::CStr::from_ptr(v) }.to_str().unwrap();
        assert!(!version_str.is_empty(), "version_str is empty");
    }

    // ── Edge property CRUD ──

    #[test]
    fn test_edge_property_crud() {
        let db = grafeo_open_memory();
        let labels = CString::new(r#"["N"]"#).unwrap();
        let id_a = grafeo_create_node(db, labels.as_ptr(), std::ptr::null());
        let id_b = grafeo_create_node(db, labels.as_ptr(), std::ptr::null());

        let edge_type = CString::new("R").unwrap();
        let eid = grafeo_create_edge(db, id_a, id_b, edge_type.as_ptr(), std::ptr::null());
        assert_ne!(eid, u64::MAX);

        // Set edge property
        let key = CString::new("weight").unwrap();
        let value = CString::new("1.5").unwrap();
        let status = grafeo_set_edge_property(db, eid, key.as_ptr(), value.as_ptr());
        assert_eq!(status, GrafeoStatus::Ok);

        // Remove edge property
        let removed = grafeo_remove_edge_property(db, eid, key.as_ptr());
        assert_eq!(removed, 1);

        // Removing again returns 0
        let removed2 = grafeo_remove_edge_property(db, eid, key.as_ptr());
        assert_eq!(removed2, 0);

        grafeo_close(db);
        grafeo_free_database(db);
    }

    // ── Delete operations ──

    #[test]
    fn test_delete_node_and_edge() {
        let db = grafeo_open_memory();
        let labels = CString::new(r#"["N"]"#).unwrap();
        let id_a = grafeo_create_node(db, labels.as_ptr(), std::ptr::null());
        let id_b = grafeo_create_node(db, labels.as_ptr(), std::ptr::null());

        let edge_type = CString::new("R").unwrap();
        let eid = grafeo_create_edge(db, id_a, id_b, edge_type.as_ptr(), std::ptr::null());

        assert_eq!(crate::database::counted(grafeo_node_count, db), 2);
        assert_eq!(crate::database::counted(grafeo_edge_count, db), 1);

        // Delete edge
        assert_eq!(grafeo_delete_edge(db, eid), 1);
        assert_eq!(crate::database::counted(grafeo_edge_count, db), 0);
        // Second delete returns 0
        assert_eq!(grafeo_delete_edge(db, eid), 0);

        // Delete node
        assert_eq!(grafeo_delete_node(db, id_a), 1);
        assert_eq!(crate::database::counted(grafeo_node_count, db), 1);
        assert_eq!(grafeo_delete_node(db, id_a), 0);

        grafeo_close(db);
        grafeo_free_database(db);
    }

    // ── Label operations ──

    #[test]
    fn test_label_operations() {
        let db = grafeo_open_memory();
        let labels = CString::new(r#"["Person"]"#).unwrap();
        let id = grafeo_create_node(db, labels.as_ptr(), std::ptr::null());

        // Add label
        let label = CString::new("Employee").unwrap();
        assert_eq!(grafeo_add_node_label(db, id, label.as_ptr()), 1);
        // Adding same label returns 0
        assert_eq!(grafeo_add_node_label(db, id, label.as_ptr()), 0);

        // Get labels
        let mut labels_json = std::ptr::null_mut();
        assert_eq!(
            grafeo_get_node_labels(db, id, &raw mut labels_json),
            GrafeoStatus::Ok
        );
        assert!(!labels_json.is_null());
        // SAFETY: We just verified the pointer is not null.
        let labels_str = unsafe { std::ffi::CStr::from_ptr(labels_json) }
            .to_str()
            .unwrap();
        assert!(labels_str.contains("Person"));
        assert!(labels_str.contains("Employee"));
        grafeo_free_string(labels_json);

        // Remove label
        assert_eq!(grafeo_remove_node_label(db, id, label.as_ptr()), 1);
        assert_eq!(grafeo_remove_node_label(db, id, label.as_ptr()), 0);

        grafeo_close(db);
        grafeo_free_database(db);
    }

    // ── Execute with parameters ──

    #[test]
    fn test_execute_with_params() {
        let db = grafeo_open_memory();

        // Create a node first
        let create = CString::new("CREATE (:Person {name: 'Alix', age: 30})").unwrap();
        let result = grafeo_execute(db, create.as_ptr());
        if !result.is_null() {
            grafeo_free_result(result);
        }

        // Query with parameters
        let query = CString::new("MATCH (n:Person) WHERE n.name = $name RETURN n.age").unwrap();
        let params = CString::new(r#"{"name":"Alix"}"#).unwrap();
        let result = grafeo_execute_with_params(db, query.as_ptr(), params.as_ptr());
        assert!(!result.is_null());
        assert_eq!(grafeo_result_row_count(result), 1);
        grafeo_free_result(result);

        grafeo_close(db);
        grafeo_free_database(db);
    }

    // ── Property index operations ──

    #[test]
    fn test_property_index_lifecycle() {
        let db = grafeo_open_memory();
        let prop = CString::new("name").unwrap();

        // No index initially
        assert_eq!(grafeo_has_property_index(db, prop.as_ptr()), 0);

        // Create index
        let status = grafeo_create_property_index(db, prop.as_ptr());
        assert_eq!(status, GrafeoStatus::Ok);
        assert_eq!(grafeo_has_property_index(db, prop.as_ptr()), 1);

        // Create node with the property
        let labels = CString::new(r#"["Person"]"#).unwrap();
        let props = CString::new(r#"{"name":"Alix"}"#).unwrap();
        grafeo_create_node(db, labels.as_ptr(), props.as_ptr());

        // Find by property
        let value = CString::new(r#""Alix""#).unwrap();
        let mut out_ids: *mut u64 = std::ptr::null_mut();
        let mut out_count: usize = 0;
        let status = grafeo_find_nodes_by_property(
            db,
            prop.as_ptr(),
            value.as_ptr(),
            &raw mut out_ids,
            &raw mut out_count,
        );
        assert_eq!(status, GrafeoStatus::Ok);
        assert_eq!(out_count, 1);
        if !out_ids.is_null() {
            grafeo_free_node_ids(out_ids, out_count);
        }

        // Drop index
        assert_eq!(grafeo_drop_property_index(db, prop.as_ptr()), 1);
        assert_eq!(grafeo_has_property_index(db, prop.as_ptr()), 0);
        assert_eq!(grafeo_drop_property_index(db, prop.as_ptr()), 0);

        grafeo_close(db);
        grafeo_free_database(db);
    }

    // ── Database info ──

    #[test]
    fn test_database_info() {
        let db = grafeo_open_memory();
        let labels = CString::new(r#"["Person"]"#).unwrap();
        let props = CString::new(r#"{"name":"Alix"}"#).unwrap();
        grafeo_create_node(db, labels.as_ptr(), props.as_ptr());

        let info = grafeo_info(db);
        assert!(!info.is_null());
        // SAFETY: We just verified the pointer is not null.
        let info_str = unsafe { std::ffi::CStr::from_ptr(info) }.to_str().unwrap();
        assert!(info_str.contains("node_count"));
        grafeo_free_string(info);

        grafeo_close(db);
        grafeo_free_database(db);
    }

    // ── Result metadata ──

    #[test]
    fn test_result_metadata() {
        let db = grafeo_open_memory();
        let create = CString::new("CREATE (:N {x: 1}), (:N {x: 2}), (:N {x: 3})").unwrap();
        let result = grafeo_execute(db, create.as_ptr());
        if !result.is_null() {
            grafeo_free_result(result);
        }

        let query = CString::new("MATCH (n:N) RETURN n.x").unwrap();
        let result = grafeo_execute(db, query.as_ptr());
        assert!(!result.is_null());

        assert_eq!(grafeo_result_row_count(result), 3);
        let time = grafeo_result_execution_time_ms(result);
        assert!(time >= 0.0);

        grafeo_free_result(result);
        grafeo_close(db);
        grafeo_free_database(db);
    }

    // ── Edge accessor functions ──

    #[test]
    fn test_edge_accessors() {
        let db = grafeo_open_memory();
        let labels = CString::new(r#"["N"]"#).unwrap();
        let id_a = grafeo_create_node(db, labels.as_ptr(), std::ptr::null());
        let id_b = grafeo_create_node(db, labels.as_ptr(), std::ptr::null());

        let edge_type = CString::new("KNOWS").unwrap();
        let edge_props = CString::new(r#"{"since":2020}"#).unwrap();
        let eid = grafeo_create_edge(db, id_a, id_b, edge_type.as_ptr(), edge_props.as_ptr());

        let mut edge_ptr: *mut GrafeoEdge = std::ptr::null_mut();
        let status = grafeo_get_edge(db, eid, &raw mut edge_ptr);
        assert_eq!(status, GrafeoStatus::Ok);
        assert!(!edge_ptr.is_null());

        // Test all accessor functions
        assert_eq!(grafeo_edge_id(edge_ptr), eid);
        assert_eq!(grafeo_edge_source_id(edge_ptr), id_a);
        assert_eq!(grafeo_edge_target_id(edge_ptr), id_b);

        let type_ptr = grafeo_edge_type(edge_ptr);
        assert!(!type_ptr.is_null());
        // SAFETY: We just verified the pointer is not null.
        let type_str = unsafe { std::ffi::CStr::from_ptr(type_ptr) }
            .to_str()
            .unwrap();
        assert_eq!(type_str, "KNOWS");

        let props_ptr = grafeo_edge_properties_json(edge_ptr);
        assert!(!props_ptr.is_null());
        // SAFETY: We just verified the pointer is not null.
        let props_str = unsafe { std::ffi::CStr::from_ptr(props_ptr) }
            .to_str()
            .unwrap();
        assert!(props_str.contains("2020"));

        grafeo_free_edge(edge_ptr);
        grafeo_close(db);
        grafeo_free_database(db);
    }

    /// The rows of `query` with `params` as JSON, asserting the call succeeds.
    fn result_json(db: *mut GrafeoDatabase, query: &str, params: &str) -> serde_json::Value {
        let query = CString::new(query).unwrap();
        let params = CString::new(params).unwrap();
        let result = grafeo_execute_with_params(db, query.as_ptr(), params.as_ptr());
        assert!(!result.is_null(), "{query:?}");
        // SAFETY: the result is valid until grafeo_free_result
        let json = unsafe { std::ffi::CStr::from_ptr(grafeo_result_json(result)) }
            .to_str()
            .unwrap()
            .to_string();
        grafeo_free_result(result);
        serde_json::from_str(&json).unwrap()
    }

    /// An RDF term travels in the `$term` tag both ways, and a map with the
    /// keys of a SPARQL JSON term (`type` and `value`) stays a map.
    #[test]
    fn rdf_terms_travel_in_the_term_tag_and_look_alike_maps_stay_maps() {
        let db = grafeo_open_memory();
        let term = serde_json::json!({
            "$term": {"type": "literal", "value": "Pomme", "xml:lang": "fr"}
        });
        let rows = result_json(
            db,
            "RETURN $t AS t",
            &serde_json::json!({ "t": term }).to_string(),
        );
        assert_eq!(rows, serde_json::json!([{ "t": term }]));
        // A tag with a language tag in capitals reads in lowercase.
        let upper = serde_json::json!({
            "$term": {"type": "literal", "value": "Pomme", "xml:lang": "FR"}
        });
        let rows = result_json(
            db,
            "RETURN $t AS t",
            &serde_json::json!({ "t": upper }).to_string(),
        );
        assert_eq!(rows, serde_json::json!([{ "t": term }]));
        for map in [
            serde_json::json!({"type": "uri", "value": "http://example.org/Paris"}),
            serde_json::json!({"type": "literal", "value": "Pomme", "xml:lang": "fr"}),
            serde_json::json!({"type": "bnode", "value": "b0"}),
        ] {
            let rows = result_json(
                db,
                "RETURN $m AS m, $m.type AS kind",
                &serde_json::json!({ "m": map }).to_string(),
            );
            assert_eq!(rows[0]["m"], map, "{map}");
            assert_eq!(rows[0]["kind"], map["type"], "{map}");
        }
        grafeo_close(db);
        grafeo_free_database(db);
    }

    /// A SPARQL result gives each term in the `$term` tag.
    #[cfg(feature = "sparql")]
    #[test]
    fn sparql_results_give_terms_in_the_term_tag() {
        let db = grafeo_open_memory();
        let insert = CString::new(
            r#"INSERT DATA { <http://ex.org/apple> <http://ex.org/label> "Pomme"@fr ;
                <http://ex.org/price> "1.50"^^<http://www.w3.org/2001/XMLSchema#decimal> . }"#,
        )
        .unwrap();
        let result = grafeo_execute_sparql(db, insert.as_ptr());
        assert!(!result.is_null());
        grafeo_free_result(result);
        let select =
            CString::new("SELECT ?p ?o WHERE { <http://ex.org/apple> ?p ?o } ORDER BY ?p").unwrap();
        let result = grafeo_execute_sparql(db, select.as_ptr());
        assert!(!result.is_null());
        // SAFETY: the result is valid until grafeo_free_result
        let json = unsafe { std::ffi::CStr::from_ptr(grafeo_result_json(result)) }
            .to_str()
            .unwrap()
            .to_string();
        grafeo_free_result(result);
        let rows: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(
            rows,
            serde_json::json!([
                {
                    "p": {"$term": {"type": "uri", "value": "http://ex.org/label"}},
                    "o": {"$term": {"type": "literal", "value": "Pomme", "xml:lang": "fr"}},
                },
                {
                    "p": {"$term": {"type": "uri", "value": "http://ex.org/price"}},
                    "o": {"$term": {
                        "type": "literal", "value": "1.50",
                        "datatype": "http://www.w3.org/2001/XMLSchema#decimal",
                    }},
                },
            ])
        );
        grafeo_close(db);
        grafeo_free_database(db);
    }

    /// Standard base64 with padding (RFC 4648 section 4), written out here
    /// so the test does not read the encoding through the code it tests.
    fn standard_base64(bytes: &[u8]) -> String {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut text = String::new();
        for chunk in bytes.chunks(3) {
            let group = chunk.iter().enumerate().fold(0u32, |group, (i, &byte)| {
                group | (u32::from(byte) << (16 - 8 * i))
            });
            for i in 0..4 {
                if i <= chunk.len() {
                    text.push(char::from(
                        ALPHABET[((group >> (18 - 6 * i)) & 63) as usize],
                    ));
                } else {
                    text.push('=');
                }
            }
        }
        text
    }

    /// Bytes travel in the `$bytes` tag, standard base64 with padding, both
    /// ways (0.6.1; an array of integers before, which came back as a LIST):
    /// a parameter in the tag is BYTES, a stored one comes back in the tag,
    /// the empty array and all 256 byte values too. A string that looks like
    /// base64 stays a STRING, and a tag that is not base64, or not the map's
    /// only key, leaves the map a map.
    #[test]
    fn bytes_travel_in_the_bytes_tag() {
        let db = grafeo_open_memory();
        let all: Vec<u8> = (0..=255).collect();
        let all_base64 = standard_base64(&all);
        for (bytes, text) in [
            (vec![0u8, 1, 2, 255], "AAEC/w==".to_string()),
            (vec![], String::new()),
            (all.clone(), all_base64),
        ] {
            let tag = serde_json::json!({ "$bytes": text });
            let rows = result_json(
                db,
                "RETURN $b AS b, $b IS TYPED BYTES AS bytes",
                &serde_json::json!({ "b": tag }).to_string(),
            );
            assert_eq!(
                rows,
                serde_json::json!([{ "b": tag, "bytes": true }]),
                "{bytes:?}"
            );
        }
        // Stored and read back: in the tag, every byte equal.
        let tag = serde_json::json!({ "$bytes": "AAEC/w==" });
        result_json(
            db,
            "INSERT (:Blob {name: 'Mia', data: $b})",
            &serde_json::json!({ "b": tag }).to_string(),
        );
        let rows = result_json(db, "MATCH (n:Blob) RETURN n.data AS data", "{}");
        assert_eq!(rows, serde_json::json!([{ "data": tag }]));
        // Inside a list and a map, and in a result's list.
        let rows = result_json(
            db,
            "RETURN $l[0] IS TYPED BYTES AS first, $m.k IS TYPED BYTES AS inner, $l AS l",
            &serde_json::json!({ "l": [tag], "m": { "k": tag } }).to_string(),
        );
        assert_eq!(
            rows,
            serde_json::json!([{ "first": true, "inner": true, "l": [tag] }])
        );
        // A string that looks like base64 is a string.
        let rows = result_json(
            db,
            "RETURN $s AS s, $s IS TYPED STRING AS string",
            r#"{"s": "AAEC/w=="}"#,
        );
        assert_eq!(
            rows,
            serde_json::json!([{ "s": "AAEC/w==", "string": true }])
        );
        // Not base64 as the standard alphabet with padding writes it (a stray
        // character, no padding, the URL-safe alphabet, trailing bits that
        // are not zero, a space or a line break inside), or a second key:
        // the map stays a map.
        for map in [
            serde_json::json!({ "$bytes": "not base64!" }),
            serde_json::json!({ "$bytes": "AAEC/w" }),
            serde_json::json!({ "$bytes": "AAEC_w==" }),
            serde_json::json!({ "$bytes": "AAEC/x==" }),
            serde_json::json!({ "$bytes": "AAEC /w==" }),
            serde_json::json!({ "$bytes": "AAEC\n/w==" }),
            serde_json::json!({ "$bytes": 7 }),
            serde_json::json!({ "$bytes": "AAEC/w==", "name": "Gus" }),
        ] {
            let rows = result_json(
                db,
                "RETURN $m AS m, $m IS TYPED BYTES AS bytes",
                &serde_json::json!({ "m": map }).to_string(),
            );
            assert_eq!(
                rows,
                serde_json::json!([{ "m": map, "bytes": false }]),
                "{map}"
            );
        }
        grafeo_close(db);
        grafeo_free_database(db);
    }
}
