//! WASM binding integration tests.
//!
//! Run via: `wasm-pack test crates/bindings/wasm --node`

#![cfg(target_arch = "wasm32")]

use wasm_bindgen_test::*;

use grafeo_wasm::Database;

/// A JS value as JavaScript code writes it: `JSON.parse` of its JSON text, so
/// objects are plain objects and numbers JS numbers (serializing a
/// `serde_json::Value` with `serde_wasm_bindgen` gives `Map`s, and, with the
/// `arbitrary_precision` numbers the workspace reads JSON with, wrapped
/// numbers, neither of which a caller passes).
fn to_js<T: serde::Serialize>(value: &T) -> Result<wasm_bindgen::JsValue, wasm_bindgen::JsValue> {
    let text = serde_json::to_string(value).map_err(|e| e.to_string())?;
    js_sys::JSON::parse(&text)
}

#[wasm_bindgen_test]
fn test_database_creation() {
    let db = Database::new().expect("should create in-memory database");
    assert_eq!(db.node_count().unwrap(), 0);
    assert_eq!(db.edge_count().unwrap(), 0);
}

/// A decimal parameter `{ "$decimal": "0.10" }` comes back from arithmetic as
/// a tagged object with its scale.
#[wasm_bindgen_test]
fn test_decimals_round_trip_as_tagged_objects() {
    let db = Database::new().expect("create db");
    let params = to_js(&serde_json::json!({
        "a": { "$decimal": "0.10" },
        "b": { "$decimal": "0.2" },
    }))
    .unwrap();
    let rows = db
        .execute_with_params("RETURN $a + $b AS total", params)
        .expect("query");
    let rows: serde_json::Value = serde_wasm_bindgen::from_value(rows).unwrap();
    assert_eq!(
        rows,
        serde_json::json!([{ "total": { "$decimal": "0.30" } }])
    );
}

#[wasm_bindgen_test]
fn test_insert_and_query() {
    let db = Database::new().expect("create db");

    db.execute("CREATE (:Person {name: 'Alix', age: 30})")
        .expect("create node");
    assert_eq!(db.node_count().unwrap(), 1);

    let result = db
        .execute("MATCH (n:Person) RETURN n.name, n.age")
        .expect("query");

    // Result is a JsValue (array of objects)
    assert!(!result.is_null());
    assert!(!result.is_undefined());
}

#[wasm_bindgen_test]
fn test_execute_raw_structure() {
    let db = Database::new().expect("create db");

    db.execute("CREATE (:N {x: 1}), (:N {x: 2})")
        .expect("create");

    let raw = db.execute_raw("MATCH (n:N) RETURN n.x").expect("raw query");

    // execute_raw returns { columns, rows, executionTimeMs }
    assert!(!raw.is_null());
    assert!(!raw.is_undefined());
}

#[wasm_bindgen_test]
fn test_execute_with_language_gql() {
    let db = Database::new().expect("create db");

    db.execute("CREATE (:Person {name: 'Alix'})")
        .expect("create");

    let result = db
        .execute_with_language("MATCH (n:Person) RETURN n.name", "gql")
        .expect("gql query");

    assert!(!result.is_null());
}

#[wasm_bindgen_test]
fn test_execute_with_unknown_language_error() {
    let db = Database::new().expect("create db");

    let result = db.execute_with_language("SELECT 1", "unknown_lang");
    assert!(result.is_err(), "unknown language should error");
}

#[wasm_bindgen_test]
fn test_snapshot_roundtrip() {
    let db = Database::new().expect("create db");

    db.execute("CREATE (:Person {name: 'Alix'})")
        .expect("create");
    assert_eq!(db.node_count().unwrap(), 1);

    // Export snapshot
    let snapshot = db.export_snapshot().expect("export");
    assert!(!snapshot.is_empty(), "a snapshot holds the node");

    // Import into new database
    let restored = Database::import_snapshot(&snapshot, None).expect("import");
    assert_eq!(restored.node_count().unwrap(), 1);
}

#[wasm_bindgen_test]
fn test_schema() {
    let db = Database::new().expect("create db");

    db.execute("CREATE (:Person {name: 'Alix'})-[:KNOWS]->(:Person {name: 'Gus'})")
        .expect("create");

    let schema = db.schema().expect("schema");
    assert!(!schema.is_null());
    assert!(!schema.is_undefined());
}

#[wasm_bindgen_test]
fn test_version() {
    let v = Database::version();
    assert!(!v.is_empty(), "the version is set");
}

// ---------------------------------------------------------------------------
// importLpg tests
// ---------------------------------------------------------------------------

fn lpg_result_counts(result: &wasm_bindgen::JsValue) -> (u32, u32) {
    let count = |key: &str| -> u32 {
        let value = js_sys::Reflect::get(result, &wasm_bindgen::JsValue::from_str(key)).unwrap();
        serde_wasm_bindgen::from_value(value).expect("a count is a whole number")
    };
    (count("nodes"), count("edges"))
}

#[wasm_bindgen_test]
fn test_import_lpg_basic() {
    let db = Database::new().expect("create db");

    let data = to_js(&serde_json::json!({
        "nodes": [
            { "labels": ["Person"], "properties": { "name": "Alix", "age": 30 } },
            { "labels": ["Person"], "properties": { "name": "Gus", "age": 25 } }
        ],
        "edges": [
            { "source": 0, "target": 1, "type": "KNOWS", "properties": { "since": 2020 } }
        ]
    }))
    .unwrap();

    let result = db.import_lpg(data).expect("import");
    let (nodes, edges) = lpg_result_counts(&result);
    assert_eq!(nodes, 2);
    assert_eq!(edges, 1);
    assert_eq!(db.node_count().unwrap(), 2);
    assert_eq!(db.edge_count().unwrap(), 1);
}

#[wasm_bindgen_test]
fn test_import_lpg_nodes_only() {
    let db = Database::new().expect("create db");

    let data = to_js(&serde_json::json!({
        "nodes": [
            { "labels": ["Tag"], "properties": { "name": "rust" } },
            { "labels": ["Tag"], "properties": { "name": "wasm" } },
            { "labels": ["Tag"], "properties": { "name": "graph" } }
        ]
    }))
    .unwrap();

    let result = db.import_lpg(data).expect("import");
    let (nodes, edges) = lpg_result_counts(&result);
    assert_eq!(nodes, 3);
    assert_eq!(edges, 0);
    assert_eq!(db.node_count().unwrap(), 3);
}

#[wasm_bindgen_test]
fn test_import_lpg_empty() {
    let db = Database::new().expect("create db");

    let data = to_js(&serde_json::json!({
        "nodes": []
    }))
    .unwrap();

    let result = db.import_lpg(data).expect("import");
    let (nodes, edges) = lpg_result_counts(&result);
    assert_eq!(nodes, 0);
    assert_eq!(edges, 0);
}

#[wasm_bindgen_test]
fn test_import_lpg_no_properties() {
    let db = Database::new().expect("create db");

    let data = to_js(&serde_json::json!({
        "nodes": [
            { "labels": ["A"] },
            { "labels": ["B"] }
        ],
        "edges": [
            { "source": 0, "target": 1, "type": "LINKED" }
        ]
    }))
    .unwrap();

    let result = db.import_lpg(data).expect("import");
    let (nodes, edges) = lpg_result_counts(&result);
    assert_eq!(nodes, 2);
    assert_eq!(edges, 1);
}

#[wasm_bindgen_test]
fn test_import_lpg_multiple_labels() {
    let db = Database::new().expect("create db");

    let data = to_js(&serde_json::json!({
        "nodes": [
            { "labels": ["Person", "Employee", "Developer"], "properties": { "name": "Alix" } }
        ]
    }))
    .unwrap();

    let result = db.import_lpg(data).expect("import");
    let (nodes, _) = lpg_result_counts(&result);
    assert_eq!(nodes, 1);
    assert_eq!(db.node_count().unwrap(), 1);
}

#[wasm_bindgen_test]
fn test_import_lpg_self_loop() {
    let db = Database::new().expect("create db");

    let data = to_js(&serde_json::json!({
        "nodes": [{ "labels": ["Node"] }],
        "edges": [{ "source": 0, "target": 0, "type": "SELF" }]
    }))
    .unwrap();

    let result = db.import_lpg(data).expect("import");
    let (nodes, edges) = lpg_result_counts(&result);
    assert_eq!(nodes, 1);
    assert_eq!(edges, 1);
}

#[wasm_bindgen_test]
fn test_import_lpg_multiple_edges_same_pair() {
    let db = Database::new().expect("create db");

    let data = to_js(&serde_json::json!({
        "nodes": [
            { "labels": ["Person"], "properties": { "name": "Alix" } },
            { "labels": ["Person"], "properties": { "name": "Gus" } }
        ],
        "edges": [
            { "source": 0, "target": 1, "type": "KNOWS" },
            { "source": 0, "target": 1, "type": "WORKS_WITH" },
            { "source": 1, "target": 0, "type": "KNOWS" }
        ]
    }))
    .unwrap();

    let result = db.import_lpg(data).expect("import");
    let (_, edges) = lpg_result_counts(&result);
    assert_eq!(edges, 3);
    assert_eq!(db.edge_count().unwrap(), 3);
}

#[wasm_bindgen_test]
fn test_import_lpg_edge_source_out_of_bounds() {
    let db = Database::new().expect("create db");

    let data = to_js(&serde_json::json!({
        "nodes": [{ "labels": ["A"] }],
        "edges": [{ "source": 5, "target": 0, "type": "BAD" }]
    }))
    .unwrap();

    let err = db.import_lpg(data).unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.contains("source index 5 out of bounds"),
        "unexpected error: {msg}"
    );
}

#[wasm_bindgen_test]
fn test_import_lpg_edge_target_out_of_bounds() {
    let db = Database::new().expect("create db");

    let data = to_js(&serde_json::json!({
        "nodes": [{ "labels": ["A"] }],
        "edges": [{ "source": 0, "target": 99, "type": "BAD" }]
    }))
    .unwrap();

    let err = db.import_lpg(data).unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.contains("target index 99 out of bounds"),
        "unexpected error: {msg}"
    );
}

#[wasm_bindgen_test]
fn test_import_lpg_invalid_shape() {
    let db = Database::new().expect("create db");

    // Missing required 'nodes' field
    let data = to_js(&serde_json::json!({
        "edges": []
    }))
    .unwrap();

    let err = db.import_lpg(data).unwrap_err();
    let msg = format!("{err:?}");
    assert!(msg.contains("Invalid LPG data"), "unexpected error: {msg}");
}

#[wasm_bindgen_test]
fn test_import_lpg_queryable_after_import() {
    let db = Database::new().expect("create db");

    let data = to_js(&serde_json::json!({
        "nodes": [
            { "labels": ["City"], "properties": { "name": "Amsterdam", "population": 905234 } },
            { "labels": ["City"], "properties": { "name": "Berlin", "population": 3748148 } }
        ],
        "edges": [
            { "source": 0, "target": 1, "type": "CONNECTED_TO", "properties": { "distance_km": 577 } }
        ]
    }))
    .unwrap();

    db.import_lpg(data).expect("import");

    // Verify nodes are queryable
    let result = db
        .execute("MATCH (c:City) RETURN c.name ORDER BY c.name")
        .expect("query cities");
    assert!(!result.is_null());

    // Verify edges are queryable
    let result = db
        .execute("MATCH (:City)-[e:CONNECTED_TO]->(:City) RETURN e.distance_km")
        .expect("query edges");
    assert!(!result.is_null());
}

#[wasm_bindgen_test]
fn test_import_lpg_mixed_property_types() {
    let db = Database::new().expect("create db");

    let data = to_js(&serde_json::json!({
        "nodes": [{
            "labels": ["Thing"],
            "properties": {
                "str_val": "hello",
                "int_val": 42,
                "float_val": 2.5,
                "bool_val": true,
                "null_val": null,
                "list_val": [1, 2, 3]
            }
        }]
    }))
    .unwrap();

    let result = db.import_lpg(data).expect("import");
    let (nodes, _) = lpg_result_counts(&result);
    assert_eq!(nodes, 1);
}

#[wasm_bindgen_test]
fn test_import_lpg_incremental() {
    let db = Database::new().expect("create db");

    // First batch
    let data1 = to_js(&serde_json::json!({
        "nodes": [
            { "labels": ["Person"], "properties": { "name": "Alix" } }
        ]
    }))
    .unwrap();
    db.import_lpg(data1).expect("import 1");
    assert_eq!(db.node_count().unwrap(), 1);

    // Second batch
    let data2 = to_js(&serde_json::json!({
        "nodes": [
            { "labels": ["Person"], "properties": { "name": "Gus" } }
        ]
    }))
    .unwrap();
    db.import_lpg(data2).expect("import 2");
    assert_eq!(db.node_count().unwrap(), 2);
}

#[wasm_bindgen_test]
fn test_import_lpg_snapshot_roundtrip() {
    let db = Database::new().expect("create db");

    let data = to_js(&serde_json::json!({
        "nodes": [
            { "labels": ["Person"], "properties": { "name": "Alix" } },
            { "labels": ["Person"], "properties": { "name": "Gus" } }
        ],
        "edges": [
            { "source": 0, "target": 1, "type": "KNOWS" }
        ]
    }))
    .unwrap();

    db.import_lpg(data).expect("import");

    // Export and re-import
    let snapshot = db.export_snapshot().expect("export");
    let restored = Database::import_snapshot(&snapshot, None).expect("restore");

    assert_eq!(restored.node_count().unwrap(), 2);
    assert_eq!(restored.edge_count().unwrap(), 1);
}

// ==========================================================================
// L25: transactions + close()
// ==========================================================================

#[wasm_bindgen_test]
fn test_begin_commit_transaction_persists_writes() {
    let db = Database::new().expect("create db");
    db.begin_transaction().expect("begin");
    assert!(db.is_transaction_active().unwrap());

    db.execute("CREATE (:T {x: 1})").expect("insert in tx");
    assert_eq!(
        db.node_count().unwrap(),
        0,
        "commit not yet called: count should be 0"
    );

    db.commit_transaction().expect("commit");
    assert!(!db.is_transaction_active().unwrap());
    assert_eq!(db.node_count().unwrap(), 1, "writes visible after commit");
}

/// With no `beginTransaction()` a call has no lasting session: a transaction statement is refused,
/// holds nothing open, and leaves the writes around it alone.
#[wasm_bindgen_test]
fn test_transaction_statements_with_no_transaction_are_refused() {
    let db = Database::new().expect("create db");
    for statement in ["START TRANSACTION", "COMMIT", "ROLLBACK"] {
        assert!(db.execute(statement).is_err(), "{statement} was accepted");
        assert!(
            !db.is_transaction_active().unwrap(),
            "{statement} left one open"
        );
    }
    db.execute("INSERT (:T {x: 1})").expect("insert");
    assert!(db.execute("ROLLBACK").is_err());
    assert_eq!(
        db.node_count().unwrap(),
        1,
        "the refused rollback undid nothing"
    );
}

/// Within `beginTransaction()` the session lasts, and the transaction ends only with
/// `commitTransaction()` or `rollbackTransaction()`: the statements are refused and it goes on.
#[wasm_bindgen_test]
fn test_transaction_statements_in_a_transaction_are_refused_and_it_goes_on() {
    let db = Database::new().expect("create db");
    db.begin_transaction().expect("begin");
    db.execute("INSERT (:T {x: 1})").expect("insert");
    for statement in ["START TRANSACTION", "COMMIT", "ROLLBACK"] {
        assert!(db.execute(statement).is_err(), "{statement} was accepted");
        assert!(db.is_transaction_active().unwrap(), "{statement} ended it");
    }
    assert_eq!(db.node_count().unwrap(), 0, "not committed");
    db.commit_transaction().expect("commit");
    assert_eq!(db.node_count().unwrap(), 1);
}

#[wasm_bindgen_test]
fn test_rollback_transaction_discards_writes() {
    let db = Database::new().expect("create db");
    db.begin_transaction().expect("begin");
    db.execute("CREATE (:T {x: 1})").expect("insert in tx");

    db.rollback_transaction().expect("rollback");
    assert!(!db.is_transaction_active().unwrap());
    assert_eq!(db.node_count().unwrap(), 0, "rollback discards writes");
}

#[wasm_bindgen_test]
fn test_double_begin_errors() {
    let db = Database::new().expect("create db");
    db.begin_transaction().expect("first begin");
    assert!(db.begin_transaction().is_err(), "second begin should error");
    db.rollback_transaction().expect("cleanup rollback");
}

#[wasm_bindgen_test]
fn test_commit_without_active_errors() {
    let db = Database::new().expect("create db");
    assert!(db.commit_transaction().is_err());
    assert!(db.rollback_transaction().is_err());
}

#[wasm_bindgen_test]
fn test_close_blocks_subsequent_operations() {
    let db = Database::new().expect("create db");
    db.execute("CREATE (:T)").expect("insert");
    db.close().expect("close");

    assert!(db.execute("CREATE (:T)").is_err(), "execute after close");
    assert!(db.export_snapshot().is_err(), "export after close");
    assert!(db.begin_transaction().is_err(), "begin after close");
}

/// The first cell of an `executeRaw*` result (`rows[0][0]`) as a number.
fn first_raw_number(raw: &wasm_bindgen::JsValue) -> f64 {
    let rows = js_sys::Reflect::get(raw, &"rows".into()).expect("rows");
    let row = js_sys::Array::from(&rows).get(0);
    js_sys::Array::from(&row)
        .get(0)
        .as_f64()
        .expect("a number in rows[0][0]")
}

/// `executeRawWithLanguage` refuses a closed database, like `executeRaw`.
#[wasm_bindgen_test]
fn test_execute_raw_with_language_after_close_errors() {
    let db = Database::new().expect("create db");
    db.close().expect("close");
    assert!(
        db.execute_raw_with_language("MATCH (n) RETURN count(n) AS c", "gql")
            .is_err(),
        "executeRawWithLanguage after close"
    );
}

/// `executeRawWithLanguage` runs in the open transaction: it sees the
/// transaction's own writes before the commit.
#[wasm_bindgen_test]
fn test_execute_raw_with_language_runs_in_the_open_transaction() {
    let db = Database::new().expect("create db");
    db.begin_transaction().expect("begin");
    db.execute("CREATE (:T {x: 1})").expect("insert in tx");
    let raw = db
        .execute_raw_with_language("MATCH (n:T) RETURN count(n) AS c", "gql")
        .expect("raw query in tx");
    assert_eq!(first_raw_number(&raw), 1.0, "the transaction's own write");
    db.rollback_transaction().expect("rollback");
}

#[wasm_bindgen_test]
fn test_close_rolls_back_active_transaction() {
    let db = Database::new().expect("create db");
    db.begin_transaction().expect("begin");
    db.execute("CREATE (:T)").expect("insert in tx");
    db.close().expect("close");
    // Second close is a no-op.
    db.close().expect("close");
}

// ==========================================================================
// M7: signed-snapshot integrity
// ==========================================================================

#[wasm_bindgen_test]
fn test_signed_snapshot_roundtrip() {
    let db = Database::new().expect("create db");
    db.execute("CREATE (:Doc {title: 'A'})").expect("insert");
    db.execute("CREATE (:Doc {title: 'B'})").expect("insert");

    let key = b"0123456789abcdef0123456789abcdef";
    let signed = db.export_snapshot_signed(key).expect("export signed");

    // Signed format is distinguishable from raw-unsigned.
    assert_eq!(&signed[..4], b"GSN1");

    let restored = Database::import_snapshot_signed(&signed, key, None).expect("restore");
    assert_eq!(restored.node_count().unwrap(), 2);
}

#[wasm_bindgen_test]
fn test_wasm_import_tampered_snapshot() {
    let db = Database::new().expect("create db");
    db.execute("CREATE (:T)").expect("insert");
    let key = b"secret-key";
    let mut signed = db.export_snapshot_signed(key).expect("export signed");

    // Flip a byte in the middle of the payload.
    let mid = signed.len() / 2;
    signed[mid] ^= 0x01;

    assert!(Database::import_snapshot_signed(&signed, key, None).is_err());
}

#[wasm_bindgen_test]
fn test_wasm_import_wrong_key_rejected() {
    let db = Database::new().expect("create db");
    db.execute("CREATE (:T)").expect("insert");
    let signed = db.export_snapshot_signed(b"key-a").expect("export signed");

    assert!(
        Database::import_snapshot_signed(&signed, b"key-b", None).is_err(),
        "wrong key must not verify"
    );
}

#[wasm_bindgen_test]
fn test_wasm_import_empty_snapshot() {
    assert!(Database::import_snapshot(b"", None).is_err());
    assert!(Database::import_snapshot_signed(b"", b"k", None).is_err());
}

#[wasm_bindgen_test]
fn test_signed_snapshot_rejected_by_unsigned_import() {
    let db = Database::new().expect("create db");
    db.execute("CREATE (:T)").expect("insert");
    let signed = db.export_snapshot_signed(b"k").expect("export signed");

    assert!(Database::import_snapshot(&signed, None).is_err());
}

#[wasm_bindgen_test]
fn test_export_signed_requires_key() {
    let db = Database::new().expect("create db");
    assert!(db.export_snapshot_signed(b"").is_err());
}

// ==========================================================================
// The snapshot size an import takes, `maxSnapshotBytes`
// ==========================================================================

const MIB: usize = 1024 * 1024;

/// Import options with the given keys and numbers.
fn import_options(entries: &[(&str, f64)]) -> js_sys::Object {
    let options = js_sys::Object::new();
    for (key, value) in entries {
        js_sys::Reflect::set(&options, &(*key).into(), &(*value).into()).unwrap();
    }
    options
}

/// A database of `nodes` nodes, each with a distinct text of `bytes` bytes.
fn database_of_texts(nodes: usize, bytes: usize) -> Database {
    let db = Database::new().expect("create db");
    for index in 0..nodes {
        let text = format!("{index:08}{}", "x".repeat(bytes - 8));
        db.execute(&format!("INSERT (:Blob {{text: '{text}'}})"))
            .expect("insert");
    }
    db
}

/// A snapshot past the old fixed cap of 128 MiB imports with the defaults,
/// signed or not, and comes back whole.
#[wasm_bindgen_test]
fn test_a_snapshot_past_128_mib_round_trips_with_the_defaults() {
    let source = database_of_texts(136, MIB);
    let snapshot = source.export_snapshot().expect("export");
    let signed = source
        .export_snapshot_signed(b"Pied Piper")
        .expect("export signed");
    drop(source);
    assert!(snapshot.len() > 128 * MIB, "{} bytes", snapshot.len());

    let restored = Database::import_snapshot(&snapshot, None).expect("import");
    assert_eq!(restored.node_count().unwrap(), 136);
    drop(restored);
    let restored =
        Database::import_snapshot_signed(&signed, b"Pied Piper", None).expect("import signed");
    assert_eq!(restored.node_count().unwrap(), 136);
}

/// By default the cap is the import's memory limit: a snapshot past a small
/// `memoryLimit` is refused naming the option and the cap, and imports once
/// `maxSnapshotBytes` lets it, signed or not; a lower `maxSnapshotBytes` is
/// refused under its own name.
#[wasm_bindgen_test]
fn test_the_snapshot_cap_follows_the_memory_limit() {
    let source = database_of_texts(3, MIB);
    let snapshot = source.export_snapshot().expect("export");
    let signed = source
        .export_snapshot_signed(b"Hooli")
        .expect("export signed");
    let small = import_options(&[("memoryLimit", 2.0 * MIB as f64)]);
    let raised = import_options(&[
        ("memoryLimit", 2.0 * MIB as f64),
        ("maxSnapshotBytes", 8.0 * MIB as f64),
    ]);

    let refused = error_message(
        Database::import_snapshot(&snapshot, Some(small.clone()))
            .err()
            .unwrap(),
    );
    assert!(
        refused.contains("past the memory limit, the default for maxSnapshotBytes (2097152 bytes)"),
        "{refused}"
    );
    let refused = error_message(
        Database::import_snapshot_signed(&signed, b"Hooli", Some(small))
            .err()
            .unwrap(),
    );
    assert!(
        refused.contains("past the memory limit, the default for maxSnapshotBytes (2097152 bytes)"),
        "{refused}"
    );

    let lowered = import_options(&[("maxSnapshotBytes", MIB as f64)]);
    let refused = error_message(
        Database::import_snapshot(&snapshot, Some(lowered))
            .err()
            .unwrap(),
    );
    assert!(
        refused.contains("past maxSnapshotBytes (1048576 bytes)") && !refused.contains("default"),
        "{refused}"
    );

    let db = Database::import_snapshot(&snapshot, Some(raised.clone())).expect("import");
    assert_eq!(db.node_count().unwrap(), 3);
    let db = Database::import_snapshot_signed(&signed, b"Hooli", Some(raised)).expect("signed");
    assert_eq!(db.node_count().unwrap(), 3);
}

/// With no options the cap is the default memory limit, 768 MiB. The
/// boundary is taken at a 64 KiB `memoryLimit` instead, without allocating
/// 768 MiB: data of the cap passes it (and fails as no snapshot), a byte more
/// is refused before it is read.
#[wasm_bindgen_test]
fn test_the_default_snapshot_cap_is_the_memory_limit() {
    assert_eq!(
        grafeo_common::memory::detect_memory().default_budget(),
        768 * MIB
    );
    let message = error_message(Database::import_snapshot(&[0; 16], None).err().unwrap());
    assert!(!message.contains("maxSnapshotBytes"), "{message}");

    let capped = import_options(&[("memoryLimit", 65_536.0)]);
    let mut data = vec![0; 65_536];
    let message = error_message(
        Database::import_snapshot(&data, Some(capped.clone()))
            .err()
            .unwrap(),
    );
    assert!(!message.contains("maxSnapshotBytes"), "{message}");
    data.push(0);
    let message = error_message(
        Database::import_snapshot(&data, Some(capped.clone()))
            .err()
            .unwrap(),
    );
    assert!(message.contains("65537 bytes"), "{message}");
    let message = error_message(
        Database::import_snapshot_signed(&data, b"k", Some(capped))
            .err()
            .unwrap(),
    );
    assert!(message.contains("65537 bytes"), "{message}");
}

/// A `maxSnapshotBytes` that is not a positive whole number of bytes is
/// refused, as the constructor's sizes are.
#[wasm_bindgen_test]
fn test_a_bad_snapshot_cap_is_refused() {
    let source = database_of_texts(1, 16);
    let snapshot = source.export_snapshot().expect("export");
    let signed = source.export_snapshot_signed(b"k").expect("export signed");
    let options = |value: wasm_bindgen::JsValue| {
        let options = js_sys::Object::new();
        js_sys::Reflect::set(&options, &"maxSnapshotBytes".into(), &value).unwrap();
        options
    };
    for value in [
        wasm_bindgen::JsValue::from(0.0),
        wasm_bindgen::JsValue::from(-1.0),
        wasm_bindgen::JsValue::from(0.5),
        wasm_bindgen::JsValue::from(f64::NAN),
        wasm_bindgen::JsValue::from("8 MiB"),
    ] {
        let message = error_message(
            Database::import_snapshot(&snapshot, Some(options(value.clone())))
                .err()
                .unwrap(),
        );
        assert!(
            message.contains("maxSnapshotBytes must be a positive whole number of bytes"),
            "{value:?}: {message}"
        );
        let message = error_message(
            Database::import_snapshot_signed(&signed, b"k", Some(options(value)))
                .err()
                .unwrap(),
        );
        assert!(
            message.contains("maxSnapshotBytes must be a positive whole number of bytes"),
            "signed: {message}"
        );
    }
}

/// The message of an error a database method returned.
fn error_message(error: impl Into<wasm_bindgen::JsValue>) -> String {
    js_sys::Error::from(error.into()).message().into()
}

/// The statements of #573: a stack overflow used to trap the module, and
/// every later call (`new Database()` too) trapped after it. A long INSERT
/// and a long OR chain run; a statement nested beyond the limits fails with
/// an error that names the limit, and the module keeps working.
#[wasm_bindgen_test]
fn test_very_large_statements_run_or_fail_with_the_limit_and_the_module_keeps_working() {
    let db = Database::new().expect("create db");
    let insert = format!(
        "INSERT {}",
        (0..10_000)
            .map(|i| format!("(:Person {{v: {i}}})"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    db.execute(&insert)
        .expect("an INSERT of 10,000 patterns runs");
    assert_eq!(db.node_count().unwrap(), 10_000);
    let or_chain = format!(
        "MATCH (n:Person) WHERE {} RETURN n.v",
        (0..10_000)
            .map(|i| format!("n.v = {}", i * 3))
            .collect::<Vec<_>>()
            .join(" OR ")
    );
    let rows = db.execute(&or_chain).expect("a 10,000-term OR runs");
    assert_eq!(
        js_sys::Array::from(&rows).length(),
        3_334,
        "v = 0, 3, ..., 9999"
    );

    let parentheses = format!("RETURN {}1{} AS v", "(".repeat(10_000), ")".repeat(10_000));
    let message = error_message(
        db.execute(&parentheses)
            .expect_err("beyond the nesting limit"),
    );
    assert!(message.contains("nesting depth of 64"), "{message}");

    db.execute("INSERT (:Person {name: 'Alix'})")
        .expect("the database still works");
    assert!(Database::new().is_ok(), "the module still works");
}

/// `key` of a JS object.
fn field(value: &wasm_bindgen::JsValue, key: &str) -> wasm_bindgen::JsValue {
    js_sys::Reflect::get(value, &key.into()).expect(key)
}

/// A node or edge in a list literal, a returned path and `startNode` give
/// node and edge objects (`_id`, `_labels` or `_type`, the properties), as
/// `RETURN n` does; they used to give bare IDs. A path keeps its object
/// shape, `{ nodes, edges, _type: "path" }`.
#[wasm_bindgen_test]
fn test_lists_maps_and_paths_hold_nodes_and_edges() {
    let db = Database::new().expect("create db");
    db.execute(
        "INSERT (:Person {name: 'Alix', age: 19})-[:KNOWS {w: 3}]->(:Person {name: 'Gus', age: 88})",
    )
    .expect("insert");
    let rows = js_sys::Array::from(
        &db.execute(
            "MATCH p = (:Person {name: 'Alix'})-[r:KNOWS]->(b) \
             RETURN p, [b, 3] AS l, {k: b} AS m, startNode(r) AS s",
        )
        .expect("query"),
    );
    let row = rows.get(0);
    let text = |value: wasm_bindgen::JsValue| value.as_string().expect("a string");

    let path = field(&row, "p");
    assert_eq!(text(field(&path, "_type")), "path");
    let nodes = js_sys::Array::from(&field(&path, "nodes"));
    let names: Vec<String> = nodes
        .iter()
        .map(|node| text(field(&node, "name")))
        .collect();
    assert_eq!(names, ["Alix", "Gus"]);
    let labels = js_sys::Array::from(&field(&nodes.get(0), "_labels"));
    assert_eq!(text(labels.get(0)), "Person");
    let knows = js_sys::Array::from(&field(&path, "edges")).get(0);
    assert_eq!(text(field(&knows, "_type")), "KNOWS");
    assert_eq!(field(&knows, "w").as_f64(), Some(3.0));

    let list = js_sys::Array::from(&field(&row, "l"));
    assert_eq!(text(field(&list.get(0), "name")), "Gus");
    assert_eq!(field(&list.get(0), "age").as_f64(), Some(88.0));
    assert_eq!(list.get(1).as_f64(), Some(3.0));
    assert_eq!(text(field(&field(&field(&row, "m"), "k"), "name")), "Gus");
    assert_eq!(text(field(&field(&row, "s"), "name")), "Alix");
}

/// `executeRaw` says the type each cell was built with (`cellTypes`): a node
/// where the type says `"node"`, and a map built with the keys of a node is
/// no node. A union whose branches return nodes, then edges, starts a run.
#[wasm_bindgen_test]
fn test_execute_raw_gives_the_cell_types() {
    let db = Database::new().expect("create db");
    db.execute("INSERT (:Person {name: 'Alix'})-[:KNOWS]->(:Person {name: 'Gus'})")
        .expect("insert");
    let json = |value: &wasm_bindgen::JsValue| -> serde_json::Value {
        let text = js_sys::JSON::stringify(value).expect("stringify");
        serde_json::from_str(&String::from(text)).expect("json")
    };

    let raw = db
        .execute_raw(
            "MATCH (a:Person {name: 'Alix'}) \
             RETURN a, {_id: 9, _labels: []} AS fake, [a, 1] AS l",
        )
        .expect("query");
    let types = json(&field(&raw, "cellTypes"));
    assert_eq!(types["columns"][0], "node", "{types}");
    assert!(!types["columns"][1].to_string().contains("node"), "{types}");
    assert_eq!(types["columns"][2]["tuple"][0], "node", "{types}");
    assert_eq!(types["runs"], serde_json::json!([]), "{types}");

    let union = db
        .execute_raw("MATCH (a:Person) RETURN a AS x UNION ALL MATCH ()-[r]->() RETURN r AS x")
        .expect("union");
    let types = json(&field(&union, "cellTypes"));
    assert_eq!(types["columns"], serde_json::json!(["node"]));
    assert_eq!(
        types["runs"],
        serde_json::json!([{"from": 2, "columns": ["edge"]}])
    );
}

/// `cellTypes` says what the C binding's `grafeo_result_types_json` says
/// (`cell_types_to_json`), for every kind of type: scalars, entities, a
/// path, lists, tuples, maps and runs.
#[wasm_bindgen_test]
fn test_cell_types_match_the_shared_json() {
    let insert =
        "INSERT (:Person {name: 'Alix', age: 19})-[:KNOWS {w: 3}]->(:Person {name: 'Gus'})";
    let queries = [
        "MATCH p = (a:Person {name: 'Alix'})-[r:KNOWS]->(b) \
         RETURN a, r, p, 1 AS i, 1.5 AS f, 'x' AS s, true AS t, null AS n, \
         date('2024-01-02') AS d, [a, b] AS nodes, [a, 1] AS tuple, [[1], [2]] AS nested, \
         {k: a, v: 1} AS st, properties(a) AS props, collect(b) AS bs",
        "MATCH (a:Person) RETURN a AS x UNION ALL MATCH ()-[r]->() RETURN r AS x \
         UNION ALL RETURN 1 AS x",
    ];
    let db = Database::new().expect("create db");
    db.execute(insert).expect("insert");
    let native = grafeo_engine::GrafeoDB::new_in_memory();
    native.execute(insert).expect("insert");
    for query in queries {
        let raw = db.execute_raw(query).expect("query");
        let text = js_sys::JSON::stringify(&field(&raw, "cellTypes")).expect("stringify");
        let js: serde_json::Value = serde_json::from_str(&String::from(text)).expect("json");
        let expected = grafeo_bindings_common::entity::cell_types_to_json(
            &native.execute(query).expect("native").cell_types(),
        );
        assert_eq!(js, expected, "{query}");
    }
}

/// `hybridSearch` keeps only the nodes its `filters` option matches, and
/// still returns up to `k` of them (#397). Without options it searches as
/// before.
#[cfg(feature = "hybrid-search")]
#[wasm_bindgen_test]
fn hybrid_search_keeps_the_nodes_its_filters_match() {
    let db = Database::new().expect("create db");
    db.execute(
        "INSERT (:Doc {owner: 'Alix', city: 'Amsterdam', text: 'Alix rides along canals, canals and canals'}), \
         (:Doc {owner: 'Vincent', city: 'Berlin', text: 'Vincent paints canals'}), \
         (:Doc {owner: 'Jules', city: 'Berlin', text: 'Jules swims past the old canals of Berlin at dawn'}), \
         (:Doc {owner: 'Mia', city: 'Berlin', text: 'Mia dances in Berlin clubs'})",
    )
    .expect("insert");
    db.create_text_index("Doc", "text", None)
        .expect("text index");

    let ids = |results: &wasm_bindgen::JsValue| -> Vec<f64> {
        js_sys::Array::from(results)
            .iter()
            .map(|row| field(&row, "id").as_f64().expect("a numeric id"))
            .collect()
    };
    let id_of = |owner: &str| -> f64 {
        let rows = db
            .execute(&format!(
                "MATCH (d:Doc {{owner: '{owner}'}}) RETURN id(d) AS id"
            ))
            .expect("query");
        ids(&rows)[0]
    };

    let unfiltered = db
        .hybrid_search("Doc", "text", "emb", "canals", 1, None)
        .expect("hybrid search without options");
    assert_eq!(ids(&unfiltered), [id_of("Alix")], "Alix says canals most");

    let options = js_sys::JSON::parse(r#"{"filters": {"city": "Berlin"}}"#).expect("options");
    let berlin = db
        .hybrid_search("Doc", "text", "emb", "canals", 1, Some(options))
        .expect("hybrid search with filters");
    assert_eq!(ids(&berlin), [id_of("Vincent")], "the best match of Berlin");

    let invalid = js_sys::JSON::parse(r#"{"filters": 3}"#).expect("options");
    assert!(
        db.hybrid_search("Doc", "text", "emb", "canals", 1, Some(invalid))
            .is_err(),
        "filters that are not an object are refused"
    );
}

/// `hybridSearch` runs its vector half with `queryVector` (a `Float32Array`
/// or an array of numbers) and fuses as `fusion` and `weights` say; without
/// `queryVector` it searches the text only, as before. It used to read no
/// query vector at all.
#[cfg(feature = "hybrid-search")]
#[wasm_bindgen_test]
fn hybrid_search_runs_its_vector_half() {
    let db = Database::new().expect("create db");
    db.execute(
        "INSERT (:Doc {owner: 'Alix', text: 'Alix rides along canals, canals and canals', emb: vector([0.0, 1.0])}), \
         (:Doc {owner: 'Gus', text: 'Gus buys museum tickets', emb: vector([1.0, 0.0])}), \
         (:Doc {owner: 'Vincent', text: 'Vincent paints canals', emb: vector([0.8, 0.6])})",
    )
    .expect("insert");
    db.create_text_index("Doc", "text", None)
        .expect("text index");
    db.create_vector_index(
        "Doc",
        "emb",
        js(serde_json::json!({ "dimensions": 2, "metric": "cosine" })),
    )
    .expect("vector index");
    let owners = |results: wasm_bindgen::JsValue| -> Vec<String> {
        json(&results)
            .as_array()
            .expect("an array")
            .iter()
            .map(|hit| {
                let rows = db
                    .execute_with_params(
                        "MATCH (d:Doc) WHERE id(d) = $id RETURN d.owner AS owner",
                        js(serde_json::json!({ "id": hit["id"] })),
                    )
                    .expect("owner");
                json(&rows)[0]["owner"].as_str().expect("a name").to_owned()
            })
            .collect()
    };
    let with_vector = |extra: serde_json::Value| {
        let options = js(extra);
        let vector = js_sys::Float32Array::from(&[1.0_f32, 0.0][..]);
        js_sys::Reflect::set(&options, &"queryVector".into(), &vector).expect("set");
        Some(options)
    };

    let text_only = db
        .hybrid_search("Doc", "text", "emb", "canals", 3, None)
        .expect("text only");
    assert!(
        !owners(text_only).contains(&"Gus".to_owned()),
        "Gus has no canals"
    );

    let both = db
        .hybrid_search(
            "Doc",
            "text",
            "emb",
            "canals",
            3,
            with_vector(serde_json::json!({})),
        )
        .expect("both halves");
    assert!(
        owners(both).contains(&"Gus".to_owned()),
        "Gus is the nearest vector"
    );

    let array = db
        .hybrid_search(
            "Doc",
            "text",
            "emb",
            "canals",
            1,
            Some(js(serde_json::json!({ "queryVector": [1.0, 0.0], "fusion": "weighted", "weights": [0.0, 1.0] }))),
        )
        .expect("weighted, an array vector");
    assert_eq!(owners(array), ["Gus"], "all weight on the vector half");

    for (fusion, extra) in [
        ("rrf", serde_json::json!({ "fusion": "rrf", "ef": 50 })),
        ("weighted", serde_json::json!({ "fusion": "weighted" })),
    ] {
        db.hybrid_search("Doc", "text", "emb", "canals", 3, with_vector(extra))
            .unwrap_or_else(|_| panic!("fusion {fusion}"));
    }
    let unknown = db.hybrid_search(
        "Doc",
        "text",
        "emb",
        "canals",
        3,
        with_vector(serde_json::json!({ "fusion": "borda" })),
    );
    let message = error_text(unknown);
    assert!(
        message.contains("rrf") && message.contains("borda"),
        "{message}"
    );
}

/// `hybridSearch`'s `ef` is the vector half's beam: with no text match the
/// result is the first `k` of `vectorSearch`'s `2k` at the same `ef`, and a
/// narrow beam misses neighbours a wide one finds.
#[cfg(feature = "hybrid-search")]
#[wasm_bindgen_test]
fn hybrid_search_takes_the_vector_beam() {
    let db = Database::new().expect("create db");
    let mut seed: u64 = 19;
    let mut vector = || -> Vec<f32> {
        (0..24)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                f32::from(u16::try_from(seed >> 48).expect("16 bits")) / 65_536.0 - 0.5
            })
            .collect()
    };
    for number in 0..1500 {
        db.execute_with_params(
            "INSERT (:Doc {text: $text, emb: vector($emb)})",
            js(serde_json::json!({ "text": format!("page {number}"), "emb": vector() })),
        )
        .expect("insert");
    }
    db.create_text_index("Doc", "text", None)
        .expect("text index");
    db.create_vector_index(
        "Doc",
        "emb",
        js(serde_json::json!({ "dimensions": 24, "metric": "cosine", "m": 4, "efConstruction": 16 })),
    )
    .expect("vector index");

    let k = 5;
    let ids = |results: &wasm_bindgen::JsValue| -> Vec<f64> {
        js_sys::Array::from(results)
            .iter()
            .map(|row| field(&row, "id").as_f64().expect("a numeric id"))
            .collect()
    };
    let (mut narrow, mut wide) = (Vec::new(), Vec::new());
    for _ in 0..20 {
        let query = vector();
        for (ef, found) in [(2 * k, &mut narrow), (1500, &mut wide)] {
            let hybrid = db
                .hybrid_search(
                    "Doc",
                    "text",
                    "emb",
                    "Reykjavik",
                    k,
                    Some(js(serde_json::json!({ "queryVector": &query, "ef": ef }))),
                )
                .expect("hybrid search");
            let nearest = db
                .vector_search(
                    "Doc",
                    "emb",
                    &query,
                    2 * k,
                    js(serde_json::json!({ "ef": ef })),
                )
                .expect("vector search");
            assert_eq!(ids(&hybrid), ids(&nearest)[..k].to_vec(), "ef {ef}");
            found.push(ids(&hybrid));
        }
    }
    assert_ne!(narrow, wide, "a beam of {} misses neighbours", 2 * k);
}

/// `createTextIndex` takes the BM25 parameters, the tokenizer and the stop
/// words, and `textSearch` property filters (#351, #397).
#[cfg(feature = "text-index")]
#[wasm_bindgen_test]
fn text_index_options_and_text_search_filters() {
    let db = Database::new().expect("create db");
    db.execute(
        "INSERT (:Note {owner: 'Alix', city: 'Berlin', body: '阿利克斯住在柏林'}), \
         (:Note {owner: 'Gus', city: 'Amsterdam', body: '古斯住在阿姆斯特丹'})",
    )
    .expect("insert");
    let ids = |results: &wasm_bindgen::JsValue| -> Vec<f64> {
        js_sys::Array::from(results)
            .iter()
            .map(|row| field(&row, "id").as_f64().expect("a numeric id"))
            .collect()
    };
    let id_of = |owner: &str| -> f64 {
        let rows = db
            .execute(&format!(
                "MATCH (n:Note {{owner: '{owner}'}}) RETURN id(n) AS id"
            ))
            .expect("query");
        ids(&rows)[0]
    };
    let options = js_sys::JSON::parse(r#"{"tokenizer": "cjk_bigram", "stopWords": ["阿姆"]}"#)
        .expect("options");
    db.create_text_index("Note", "body", Some(options))
        .expect("text index with options");

    let berlin = db
        .text_search("Note", "body", "柏林", 10, None)
        .expect("text search");
    assert_eq!(ids(&berlin), [id_of("Alix")], "a word inside a sentence");
    assert_eq!(
        ids(&db.text_search("Note", "body", "阿姆", 10, None).unwrap()),
        Vec::<f64>::new(),
        "a stop word"
    );
    let filters = js_sys::JSON::parse(r#"{"filters": {"city": "Amsterdam"}}"#).expect("filters");
    assert_eq!(
        ids(&db
            .text_search("Note", "body", "住在", 10, Some(filters))
            .unwrap()),
        [id_of("Gus")],
        "only the notes of Amsterdam"
    );

    for invalid in [r#"{"k1": -3}"#, r#"{"b": 19}"#, r#"{"tokenizer": "jieba"}"#] {
        let options = js_sys::JSON::parse(invalid).expect("options");
        assert!(
            db.create_text_index("Note", "body", Some(options)).is_err(),
            "{invalid} is refused"
        );
    }
}

// ---------------------------------------------------------------------------
// Batches, upserts, write counters and graph handles
// ---------------------------------------------------------------------------

#[cfg(any(feature = "direct-api", feature = "vector-index"))]
fn js(value: serde_json::Value) -> wasm_bindgen::JsValue {
    to_js(&value).unwrap()
}

fn json(value: &wasm_bindgen::JsValue) -> serde_json::Value {
    serde_wasm_bindgen::from_value(value.clone()).unwrap()
}

#[cfg(any(feature = "direct-api", feature = "hybrid-search"))]
fn error_text<E: Into<wasm_bindgen::JsValue>>(result: Result<wasm_bindgen::JsValue, E>) -> String {
    let error: wasm_bindgen::JsValue = result.expect_err("expected an error").into();
    js_sys::Error::from(error).message().into()
}

#[cfg(feature = "direct-api")]
#[wasm_bindgen_test]
fn test_batch_create_nodes_and_edges() {
    let db = Database::new().unwrap();
    let ids = db
        .batch_create_nodes_with_props(
            js(serde_json::json!(["Person", "Employee"])),
            js(serde_json::json!([{ "name": "Alix" }, { "name": "Gus" }])),
        )
        .unwrap();
    let ids: Vec<u64> = serde_wasm_bindgen::from_value(ids).unwrap();
    assert_eq!(ids.len(), 2);
    let edge_ids = db
        .batch_create_edges(js(serde_json::json!([
            { "src": ids[0], "dst": ids[1], "type": "KNOWS", "properties": { "since": 2020 } },
            { "src": ids[1], "dst": ids[0], "type": "KNOWS" }
        ])))
        .unwrap();
    assert_eq!(json(&edge_ids).as_array().unwrap().len(), 2);
    let rows = db
        .execute(
            "MATCH (a:Employee {name: 'Alix'})-[k:KNOWS]->(b) RETURN b.name AS b, k.since AS since",
        )
        .unwrap();
    assert_eq!(
        json(&rows),
        serde_json::json!([{ "b": "Gus", "since": 2020 }])
    );

    let missing = db.batch_create_edges(js(serde_json::json!([
        { "src": ids[0], "dst": 88888, "type": "KNOWS" }
    ])));
    assert!(missing.is_err());
    assert_eq!(db.edge_count().unwrap(), 2);
    let fractional = db.batch_create_edges(js(serde_json::json!([
        { "src": 0.5, "dst": 1, "type": "KNOWS" }
    ])));
    assert!(fractional.is_err());
}

#[cfg(feature = "direct-api")]
#[wasm_bindgen_test]
fn test_batches_refuse_an_open_transaction_and_upserts_join_it() {
    let db = Database::new().unwrap();
    db.begin_transaction().unwrap();
    let message = error_text(db.batch_create_nodes_with_props(
        js(serde_json::json!("Person")),
        js(serde_json::json!([{ "name": "Vincent" }])),
    ));
    assert!(message.contains("commit or roll back"), "{message}");

    let summary = db
        .upsert_nodes(
            js(serde_json::json!(["Person"])),
            js(serde_json::json!([{ "id": "v", "name": "Vincent" }])),
            wasm_bindgen::JsValue::UNDEFINED,
        )
        .unwrap();
    assert_eq!(json(&summary)["created"], 1);
    db.rollback_transaction().unwrap();
    assert_eq!(db.node_count().unwrap(), 0);
}

#[cfg(feature = "direct-api")]
#[wasm_bindgen_test]
fn test_upserts_create_update_and_skip() {
    let db = Database::new().unwrap();
    let created = db
        .upsert_nodes(
            js(serde_json::json!(["File"])),
            js(serde_json::json!([{ "path": "a.rs", "size": 3 }, { "path": "b.rs" }, { "size": 1 }])),
            js(serde_json::json!({ "key": "path" })),
        )
        .unwrap();
    assert_eq!(
        json(&created),
        serde_json::json!({ "created": 2, "updated": 0, "skipped": 1, "skippedRows": [2] })
    );
    let updated = db
        .upsert_nodes(
            js(serde_json::json!("File")),
            js(serde_json::json!([{ "path": "a.rs", "size": 19 }])),
            js(serde_json::json!({ "key": "path" })),
        )
        .unwrap();
    assert_eq!(json(&updated)["updated"], 1);
    assert_eq!(db.node_count().unwrap(), 2);

    let edges = db
        .upsert_edges(
            "IMPORTS",
            js(serde_json::json!([
                { "id": "a-b", "from": "a.rs", "to": "b.rs" },
                { "id": "a-x", "from": "a.rs", "to": "x.rs" }
            ])),
            js(serde_json::json!({
                "endpointKey": "path", "endpointLabels": ["File"], "srcField": "from", "dstField": "to"
            })),
        )
        .unwrap();
    assert_eq!(json(&edges)["created"], 1);
    assert_eq!(json(&edges)["skippedRows"], serde_json::json!([1]));
    assert_eq!(db.edge_count().unwrap(), 1);
}

#[wasm_bindgen_test]
fn test_raw_results_count_writes() {
    let db = Database::new().unwrap();
    let write = db
        .execute_raw("INSERT (:Person {name: 'Mia'})-[:KNOWS]->(:Person {name: 'Jules'})")
        .unwrap();
    assert_eq!(
        json(&write)["counters"],
        serde_json::json!({
            "nodesCreated": 2, "nodesDeleted": 0, "edgesCreated": 1, "edgesDeleted": 0,
            "propertiesSet": 2, "labelsAdded": 2, "labelsRemoved": 0
        })
    );
    let read = db.execute_raw("MATCH (p:Person) RETURN p.name").unwrap();
    assert_eq!(json(&read)["counters"]["nodesCreated"], 0);
}

#[cfg(feature = "direct-api")]
#[wasm_bindgen_test]
fn test_graph_handle_works_in_its_graph() {
    let db = Database::new().unwrap();
    db.execute("CREATE GRAPH trips").unwrap();
    assert!(db.graph("nowhere").is_err());

    let trips = db.graph("trips").unwrap();
    assert_eq!(trips.name().unwrap(), "trips");
    trips
        .execute("INSERT (:City {name: 'Prague'})-[:ROUTE {km: 350}]->(:City {name: 'Berlin'})")
        .unwrap();
    let rows = trips
        .execute_with_params(
            "MATCH (c:City {name: $name})-[r:ROUTE]->(d) RETURN d.name AS d, r.km AS km",
            js(serde_json::json!({ "name": "Prague" })),
        )
        .unwrap();
    assert_eq!(
        json(&rows),
        serde_json::json!([{ "d": "Berlin", "km": 350 }])
    );
    assert_eq!(db.node_count().unwrap(), 0);

    let ids = trips
        .batch_create_nodes_with_props(
            js(serde_json::json!("City")),
            js(serde_json::json!([{ "name": "Paris" }, { "name": "Amsterdam" }])),
        )
        .unwrap();
    let ids: Vec<u64> = serde_wasm_bindgen::from_value(ids).unwrap();
    trips
        .batch_create_edges(js(
            serde_json::json!([{ "src": ids[0], "dst": ids[1], "type": "ROUTE" }]),
        ))
        .unwrap();
    let upsert = trips
        .upsert_nodes(
            js(serde_json::json!(["City"])),
            js(serde_json::json!([{ "name": "Prague", "country": "CZ" }])),
            js(serde_json::json!({ "key": "name" })),
        )
        .unwrap();
    assert_eq!(json(&upsert)["updated"], 1);
    let raw = trips
        .execute_raw("MATCH (c:City) RETURN count(c) AS n")
        .unwrap();
    assert_eq!(json(&raw)["rows"], serde_json::json!([[4]]));

    db.begin_transaction().unwrap();
    let message = error_text(trips.execute("MATCH (c:City) RETURN c"));
    assert!(message.contains("commit or roll back"), "{message}");
    db.rollback_transaction().unwrap();

    db.execute("DROP GRAPH trips").unwrap();
    assert!(trips.execute("RETURN 1").is_err());
    db.close().expect("close");
    let message = error_text(trips.execute("RETURN 1"));
    assert!(message.contains("closed"), "{message}");
}

#[cfg(feature = "vector-index")]
#[wasm_bindgen_test]
fn test_batch_vector_search_answers_each_query() {
    let db = Database::new().unwrap();
    db.execute("INSERT (:Doc {topic: 'a', e: vector([1.0, 0.0])}), (:Doc {topic: 'b', e: vector([0.0, 1.0])})")
        .unwrap();
    db.create_vector_index(
        "Doc",
        "e",
        js(serde_json::json!({ "dimensions": 2, "metric": "cosine" })),
    )
    .unwrap();
    let topic = |hit: &serde_json::Value| {
        let rows = db
            .execute_with_params(
                "MATCH (d:Doc) WHERE id(d) = $id RETURN d.topic AS t",
                js(serde_json::json!({ "id": hit["id"] })),
            )
            .unwrap();
        json(&rows)[0]["t"].clone()
    };

    let results = db
        .batch_vector_search(
            "Doc",
            "e",
            js(serde_json::json!([[1.0, 0.0], [0.0, 1.0]])),
            1,
            wasm_bindgen::JsValue::UNDEFINED,
        )
        .unwrap();
    let results = json(&results);
    assert_eq!(results.as_array().unwrap().len(), 2);
    assert_eq!(topic(&results[0][0]), "a");
    assert_eq!(topic(&results[1][0]), "b");

    let filtered = db
        .batch_vector_search(
            "Doc",
            "e",
            js(serde_json::json!([[1.0, 0.0]])),
            2,
            js(serde_json::json!({ "filters": { "topic": "b" } })),
        )
        .unwrap();
    let filtered = json(&filtered);
    assert_eq!(filtered[0].as_array().unwrap().len(), 1);
    assert_eq!(topic(&filtered[0][0]), "b");
}

#[cfg(feature = "lpg-model")]
#[wasm_bindgen_test]
fn test_get_node_edges_by_direction_type_and_transaction() {
    let db = Database::new().unwrap();
    db.execute(
        "INSERT (a:Person {name: 'Alix'})-[:KNOWS]->(g:Person {name: 'Gus'}), \
         (g)-[:WORKS_WITH]->(a), (a)-[:NOTE]->(a)",
    )
    .unwrap();
    let id_of = |name: &str| {
        let rows = db
            .execute(&format!(
                "MATCH (p:Person {{name: '{name}'}}) RETURN id(p) AS id"
            ))
            .unwrap();
        json(&rows)[0]["id"].as_u64().unwrap()
    };
    let (alix, gus) = (id_of("Alix"), id_of("Gus"));
    let neighbors = |id: u64, options: serde_json::Value| -> Vec<u64> {
        let mut found: Vec<u64> = json(
            &db.get_node_edges(id as f64, to_js(&options).unwrap())
                .unwrap(),
        )
        .as_array()
        .unwrap()
        .iter()
        .map(|pair| pair[0].as_u64().unwrap())
        .collect();
        found.sort_unstable();
        found
    };

    assert_eq!(neighbors(alix, serde_json::json!(null)), {
        let mut v = vec![gus, alix];
        v.sort_unstable();
        v
    });
    assert_eq!(neighbors(alix, serde_json::json!({ "direction": "in" })), {
        let mut v = vec![gus, alix];
        v.sort_unstable();
        v
    });
    // Both directions list the self-loop once.
    assert_eq!(
        neighbors(alix, serde_json::json!({ "direction": "both" })).len(),
        3
    );
    assert_eq!(
        neighbors(
            alix,
            serde_json::json!({ "direction": "both", "edgeTypes": ["KNOWS"] })
        ),
        vec![gus]
    );
    assert!(
        db.get_node_edges(
            alix as f64,
            to_js(&serde_json::json!({ "direction": "up" })).unwrap()
        )
        .is_err()
    );
    assert!(
        db.get_node_edges(0.5, wasm_bindgen::JsValue::UNDEFINED)
            .is_err()
    );

    db.begin_transaction().unwrap();
    db.execute("MATCH (g:Person {name: 'Gus'}) INSERT (g)-[:KNOWS]->(:Person {name: 'Mia'})")
        .unwrap();
    assert_eq!(
        neighbors(gus, serde_json::json!({ "edgeTypes": ["KNOWS"] })).len(),
        1
    );
    db.rollback_transaction().unwrap();
    assert_eq!(
        neighbors(gus, serde_json::json!({ "edgeTypes": ["KNOWS"] })),
        Vec::<u64>::new()
    );
}

/// A database error carries its GQLSTATUS as `gqlStatus` next to its message
/// (#639): `22012` for a division by zero, `22003` for a value out of range,
/// `42001` for a syntax error.
#[wasm_bindgen_test]
fn test_errors_carry_their_gql_status() {
    use wasm_bindgen::JsCast;

    let db = Database::new().expect("create db");
    for (query, status, message) in [
        ("RETURN 1 / 0 AS x", "22012", "division by zero: 1 / 0"),
        (
            "RETURN 9223372036854775807 + 1 AS x",
            "22003",
            "numeric value out of range: 9223372036854775807 + 1",
        ),
        (
            "UNWIND [9223372036854775807, 1] AS x RETURN sum(x) AS s",
            "22003",
            "numeric value out of range: sum",
        ),
        ("MATCH (n RETURN n", "42001", "GRAFEO-Q001"),
    ] {
        let error = db.execute(query).unwrap_err();
        let get = |name: &str| {
            js_sys::Reflect::get(&error, &wasm_bindgen::JsValue::from_str(name))
                .unwrap()
                .as_string()
        };
        assert_eq!(get("gqlStatus").as_deref(), Some(status), "{query}");
        let text = get("message").unwrap_or_default();
        assert!(text.contains(message), "{query}: {text}");
        assert!(error.is_instance_of::<js_sys::Error>(), "{query}");
    }
}

/// `executeRaw` of a `PROFILE` statement has `profile`, the operator tree
/// (#461); other statements have none.
#[wasm_bindgen_test]
fn test_execute_raw_profile_tree() {
    let db = Database::new().expect("create db");
    db.execute("INSERT (:Person {age: 30}), (:Person {age: 25}), (:Person {age: 35})")
        .expect("insert");

    let raw = db
        .execute_raw("PROFILE MATCH (p:Person) WHERE p.age > 28 RETURN p.age")
        .expect("profile");
    let profile = field(&raw, "profile");
    assert!(profile.is_object(), "PROFILE has a profile");
    assert!(field(&profile, "totalTimeMs").as_f64().is_some());
    let root = field(&profile, "root");
    assert_eq!(field(&root, "rows").as_f64(), Some(2.0));
    assert!(
        field(&root, "operator")
            .as_string()
            .is_some_and(|op| !op.is_empty())
    );
    for key in ["detail", "calls", "selfTimeMs", "timeMs"] {
        assert!(!field(&root, key).is_undefined(), "{key}");
    }
    assert!(js_sys::Array::is_array(&field(&root, "children")));

    let plain = db
        .execute_raw("MATCH (p:Person) RETURN p.age")
        .expect("query");
    assert!(field(&plain, "profile").is_undefined());
}

/// The engine has no clock on wasm32: the binding times every raw call (#461).
#[wasm_bindgen_test]
fn test_execute_raw_has_a_time() {
    let db = Database::new().expect("create db");
    db.execute("INSERT (:Person {age: 30})").expect("insert");
    let raw = db
        .execute_raw("MATCH (p:Person) RETURN p.age")
        .expect("gql");
    assert!(
        field(&raw, "executionTimeMs")
            .as_f64()
            .is_some_and(|ms| ms >= 0.0)
    );
    let raw = db
        .execute_raw_with_language("MATCH (p:Person) RETURN p.age", "gql")
        .expect("with language");
    assert!(
        field(&raw, "executionTimeMs")
            .as_f64()
            .is_some_and(|ms| ms >= 0.0)
    );
}

/// An import is one transaction: an edge whose index is out of bounds fails
/// the call, and none of the nodes before it is kept.
#[wasm_bindgen_test]
fn test_import_lpg_failure_keeps_nothing() {
    let db = Database::new().expect("create db");
    let data = to_js(&serde_json::json!({
        "nodes": [
            { "labels": ["Person"], "properties": { "name": "Alix" } },
            { "labels": ["Person"], "properties": { "name": "Gus" } }
        ],
        "edges": [
            { "source": 0, "target": 1, "type": "KNOWS" },
            { "source": 0, "target": 7, "type": "KNOWS" }
        ]
    }))
    .unwrap();
    assert!(db.import_lpg(data).is_err());
    assert_eq!((db.node_count().unwrap(), db.edge_count().unwrap()), (0, 0));
}

/// The same for `importRows`: a row without its target column fails the
/// call, and the rows before it are not kept.
#[wasm_bindgen_test]
fn test_import_rows_failure_keeps_nothing() {
    let db = Database::new().expect("create db");
    let nodes = to_js(&serde_json::json!([{ "name": "Alix" }, { "name": "Gus" }])).unwrap();
    let options = to_js(&serde_json::json!({ "mode": "nodes", "label": "Person" })).unwrap();
    assert_eq!(db.import_rows(nodes, options).expect("nodes"), 2);
    let edges = to_js(&serde_json::json!([
        { "source": 0, "target": 1 },
        { "source": 1 }
    ]))
    .unwrap();
    let options = to_js(&serde_json::json!({ "mode": "edges", "edgeType": "KNOWS" })).unwrap();
    assert!(db.import_rows(edges, options).is_err());
    assert_eq!((db.node_count().unwrap(), db.edge_count().unwrap()), (2, 0));
}

/// setSchema makes the check a query makes (#245): a schema that does not
/// exist is refused, and the current schema stays as it was.
#[wasm_bindgen_test]
fn test_set_schema_of_a_missing_schema_fails_and_keeps_the_schema() {
    let db = Database::new().expect("create db");
    let error = db.set_schema("missing").expect_err("a missing schema");
    let message = String::from(js_sys::Error::from(error).message());
    assert!(
        message.contains("Schema 'missing' does not exist"),
        "{message}"
    );
    assert_eq!(db.current_schema().unwrap(), None);
}

/// A `BigInt` from its decimal text.
fn bigint(text: &str) -> wasm_bindgen::JsValue {
    js_sys::BigInt::new(&wasm_bindgen::JsValue::from_str(text))
        .expect("a BigInt")
        .into()
}

/// A plain object of `entries`.
fn object(entries: &[(&str, wasm_bindgen::JsValue)]) -> wasm_bindgen::JsValue {
    let object = js_sys::Object::new();
    for (key, value) in entries {
        js_sys::Reflect::set(&object, &(*key).into(), value).unwrap();
    }
    object.into()
}

/// The INT64, DECIMAL and FLOAT64 type tests of `$x`, and `$x`.
fn typed(db: &Database, x: wasm_bindgen::JsValue) -> serde_json::Value {
    let rows = db
        .execute_with_params(
            "RETURN $x AS x, $x IS TYPED INT64 AS int, $x IS TYPED DECIMAL AS decimal, \
             $x IS TYPED FLOAT64 AS float",
            object(&[("x", x)]),
        )
        .expect("query");
    json(&rows)[0].clone()
}

/// A `BigInt` parameter past 64 bits is an exact DECIMAL up to 38 digits (it
/// used to be an error past u64 and a float within it), one that fits 64 bits
/// an INT64, and one past 38 digits an error naming the parameter.
#[wasm_bindgen_test]
fn test_a_bigint_parameter_follows_the_integer_rule() {
    let db = Database::new().expect("create db");
    let largest = "9".repeat(38);
    for text in [
        "9223372036854775808",
        "18446744073709551616",
        "-9223372036854775809",
        largest.as_str(),
    ] {
        assert_eq!(
            typed(&db, bigint(text)),
            serde_json::json!({ "x": { "$decimal": text }, "int": false, "decimal": true, "float": false }),
            "{text}"
        );
    }
    let fits = typed(&db, bigint("9223372036854775807"));
    assert_eq!(
        (&fits["int"], &fits["decimal"]),
        (&serde_json::json!(true), &serde_json::json!(false))
    );
    let too_wide = format!("1{}", "0".repeat(38));
    let error = db
        .execute_with_params("RETURN $x AS x", object(&[("x", bigint(&too_wide))]))
        .expect_err("past 38 digits");
    let message = js_sys::Reflect::get(&error, &"message".into())
        .ok()
        .and_then(|m| m.as_string())
        .or_else(|| error.as_string())
        .unwrap_or_default();
    assert!(
        message.contains("parameter 'x'")
            && message.contains(&too_wide)
            && message.contains("38 digits"),
        "{message}"
    );
}

/// A whole number is an INT64 and any other a FLOAT64 with its value, and a
/// tagged object, a `Date`, a list and a `Map` keep their types.
#[wasm_bindgen_test]
fn test_parameters_convert_from_the_javascript_value() {
    let db = Database::new().expect("create db");
    for whole in [3.0, 5_000_000_000.0, -5_000_000_000.0] {
        assert_eq!(
            typed(&db, whole.into())["int"],
            serde_json::json!(true),
            "{whole}"
        );
    }
    for float in [1.5, -0.25, 1e300] {
        let row = typed(&db, float.into());
        assert_eq!(
            (row["x"].as_f64(), &row["float"]),
            (Some(float), &serde_json::json!(true))
        );
    }
    let list = js_sys::Array::of2(&3.0.into(), &bigint("18446744073709551616"));
    let rows = db
        .execute_with_params(
            "UNWIND $xs AS v RETURN v IS TYPED DECIMAL AS decimal",
            object(&[("xs", list.into())]),
        )
        .unwrap();
    assert_eq!(
        json(&rows),
        serde_json::json!([{ "decimal": false }, { "decimal": true }])
    );
    let rows = db
        .execute_with_params(
            "RETURN $d IS TYPED DATE AS date, $t IS TYPED TIMESTAMP AS ts, $n AS n",
            object(&[
                ("d", object(&[("$date", "2024-01-15".into())])),
                ("t", js_sys::Date::new(&1_700_000_000_000.0.into()).into()),
                ("n", object(&[("$decimal", "1.50".into())])),
            ]),
        )
        .unwrap();
    assert_eq!(
        json(&rows),
        serde_json::json!([{ "date": true, "ts": true, "n": { "$decimal": "1.50" } }])
    );
    let map = js_sys::Map::new();
    map.set(&"x".into(), &bigint("18446744073709551616"));
    let rows = db
        .execute_with_params("RETURN $x IS TYPED DECIMAL AS decimal", map.into())
        .unwrap();
    assert_eq!(json(&rows), serde_json::json!([{ "decimal": true }]));
    assert!(
        db.execute_with_params("RETURN 1", js_sys::Array::new().into())
            .is_err()
    );
}

/// An offset with seconds, as openCypher has them, goes in and comes back whole.
#[wasm_bindgen_test]
fn test_an_offset_with_seconds_is_kept() {
    let db = Database::new().expect("create db");
    let rows = db
        .execute_with_params(
            "RETURN $t IS TYPED TIME AS typed, $t AS t, $z AS z",
            object(&[
                ("t", object(&[("$time", "12:34:56+02:05:59".into())])),
                (
                    "z",
                    object(&[("$zoned_datetime", "2024-03-15T12:34:56-02:05:07".into())]),
                ),
            ]),
        )
        .unwrap();
    assert_eq!(
        json(&rows),
        serde_json::json!([{
            "typed": true,
            "t": "12:34:56+02:05:59",
            "z": "2024-03-15T12:34:56-02:05:07",
        }])
    );
}

/// An invalid `Date` (its time is NaN) is refused, never read as the epoch.
#[wasm_bindgen_test]
fn test_an_invalid_date_parameter_is_refused() {
    let db = Database::new().expect("create db");
    let invalid = js_sys::Date::new(&f64::NAN.into());
    let error = db
        .execute_with_params("RETURN $t AS t", object(&[("t", invalid.into())]))
        .expect_err("an invalid Date");
    assert!(
        format!("{error:?}").contains("an invalid Date"),
        "{error:?}"
    );
}

/// The INT64 and DECIMAL type tests of `n.v` over the `:N` nodes, by `n.i`.
fn kinds_of_v(db: &Database) -> serde_json::Value {
    let rows = db
        .execute(
            "MATCH (n:N) RETURN n.v IS TYPED INT64 AS int, n.v IS TYPED DECIMAL AS decimal \
             ORDER BY n.i",
        )
        .expect("query");
    json(&rows)
}

/// `importRows` and `importLpg` read their rows and properties from the
/// JavaScript value, as a property is: a `BigInt` follows the integer rule
/// (through JSON one past u64 was an error) and an error names the row, the
/// node or edge, and the property.
#[wasm_bindgen_test]
fn test_imports_follow_the_integer_rule() {
    let db = Database::new().expect("create db");
    let rows = js_sys::Array::of2(
        &object(&[("i", 1.0.into()), ("v", bigint("18446744073709551616"))]),
        &object(&[("i", 2.0.into()), ("v", 5_000_000_000.0.into())]),
    );
    let options = object(&[("mode", "nodes".into()), ("label", "N".into())]);
    assert_eq!(
        db.import_rows(rows.into(), options).expect("import rows"),
        2
    );
    let edges = js_sys::Array::of1(&object(&[
        ("source", bigint("0")),
        ("target", 1.0.into()),
        ("w", bigint("-9223372036854775809")),
    ]));
    let options = object(&[("mode", "edges".into()), ("edgeType", "R".into())]);
    assert_eq!(
        db.import_rows(edges.into(), options).expect("import edges"),
        1
    );
    let lpg = object(&[(
        "nodes",
        js_sys::Array::of1(&object(&[
            ("labels", js_sys::Array::of1(&"N".into()).into()),
            (
                "properties",
                object(&[("i", 3.0.into()), ("v", bigint(&"9".repeat(38)))]),
            ),
        ]))
        .into(),
    )]);
    db.import_lpg(lpg).expect("import lpg");
    assert_eq!(
        kinds_of_v(&db),
        serde_json::json!([
            { "int": false, "decimal": true },
            { "int": true, "decimal": false },
            { "int": false, "decimal": true }
        ])
    );
    let rows = db.execute("MATCH ()-[r:R]->() RETURN r.w AS w").unwrap();
    assert_eq!(
        json(&rows),
        serde_json::json!([{ "w": { "$decimal": "-9223372036854775809" } }])
    );

    let too_wide = format!("1{}", "0".repeat(38));
    let rows = js_sys::Array::of2(
        &object(&[("v", 1.0.into())]),
        &object(&[("v", bigint(&too_wide))]),
    );
    let options = object(&[("mode", "nodes".into()), ("label", "N".into())]);
    let message = error_message(db.import_rows(rows.into(), options).expect_err("too wide"));
    assert!(
        message.contains("rows[1]: property 'v'") && message.contains(&too_wide),
        "{message}"
    );
    let lpg = object(&[(
        "nodes",
        js_sys::Array::of2(
            &object(&[("labels", js_sys::Array::new().into())]),
            &object(&[
                ("labels", js_sys::Array::new().into()),
                ("properties", object(&[("v", bigint(&too_wide))])),
            ]),
        )
        .into(),
    )]);
    let message = error_message(db.import_lpg(lpg).expect_err("too wide"));
    assert!(
        message.contains("nodes[1]: property 'v'") && message.contains("38 digits"),
        "{message}"
    );
    assert_eq!(db.node_count().unwrap(), 3, "a failed import keeps nothing");
}

/// Batch writes and upserts read their rows and edge properties from the
/// JavaScript value too, with the row in the error.
#[cfg(feature = "direct-api")]
#[wasm_bindgen_test]
fn test_batches_and_upserts_follow_the_integer_rule() {
    let db = Database::new().unwrap();
    let rows = js_sys::Array::of2(
        &object(&[("i", 1.0.into()), ("v", bigint("18446744073709551616"))]),
        &object(&[("i", 2.0.into()), ("v", 5_000_000_000.0.into())]),
    );
    let ids = db
        .batch_create_nodes_with_props("N".into(), rows.into())
        .unwrap();
    let ids = js_sys::Array::from(&ids);
    let edges = js_sys::Array::of1(&object(&[
        ("src", ids.get(0)),
        ("dst", ids.get(1)),
        ("type", "R".into()),
        ("properties", object(&[("w", bigint(&"9".repeat(38)))])),
    ]));
    db.batch_create_edges(edges.into()).unwrap();
    let upsert = js_sys::Array::of1(&object(&[
        ("i", 3.0.into()),
        ("v", bigint("9223372036854775808")),
    ]));
    db.upsert_nodes(
        js_sys::Array::of1(&"N".into()).into(),
        upsert.into(),
        object(&[("key", "i".into())]),
    )
    .unwrap();
    assert_eq!(
        kinds_of_v(&db),
        serde_json::json!([
            { "int": false, "decimal": true },
            { "int": true, "decimal": false },
            { "int": false, "decimal": true }
        ])
    );
    let rows = db.execute("MATCH ()-[r:R]->() RETURN r.w AS w").unwrap();
    assert_eq!(
        json(&rows),
        serde_json::json!([{ "w": { "$decimal": "9".repeat(38) } }])
    );

    let too_wide = format!("1{}", "0".repeat(38));
    let rows = js_sys::Array::of2(
        &object(&[("v", 1.0.into())]),
        &object(&[("v", bigint(&too_wide))]),
    );
    let message = error_text(db.batch_create_nodes_with_props("N".into(), rows.into()));
    assert!(
        message.contains("rows[1]: property 'v'") && message.contains(&too_wide),
        "{message}"
    );
    assert_eq!(db.node_count().unwrap(), 3, "a failed batch keeps nothing");
}

/// A search's `filters` are read from the JavaScript value: a `BigInt`
/// filter finds the node whose property is that exact decimal.
#[cfg(feature = "text-index")]
#[wasm_bindgen_test]
fn test_a_search_filter_follows_the_integer_rule() {
    let db = Database::new().unwrap();
    db.execute(
        "INSERT (:Doc {body: 'graph canals', v: 1}), (:Doc {body: 'graph canals', v: 5000000000})",
    )
    .unwrap();
    let rows = js_sys::Array::of1(&object(&[
        ("body", "graph canals".into()),
        ("v", bigint("18446744073709551616")),
    ]));
    let options = object(&[("mode", "nodes".into()), ("label", "Doc".into())]);
    db.import_rows(rows.into(), options).unwrap();
    db.create_text_index("Doc", "body", None).unwrap();
    for v in [5_000_000_000.0.into(), bigint("18446744073709551616")] {
        let options = object(&[("filters", object(&[("v", v)]))]);
        let hits = db
            .text_search("Doc", "body", "canals", 10, Some(options))
            .unwrap();
        assert_eq!(js_sys::Array::from(&hits).length(), 1);
    }
}

/// A statement called again with other values answers for those values: the
/// engine optimizes it once with its parameters in and fills a copy of that
/// plan with each call's values, here through the WASM binding.
#[wasm_bindgen_test]
fn test_a_prepared_statement_takes_each_calls_values() {
    let db = Database::new().expect("create db");
    for (name, age) in [("Alix", 30), ("Gus", 25), ("Vincent", 41), ("Mia", 25)] {
        let params = to_js(&serde_json::json!({ "name": name, "age": age })).unwrap();
        db.execute_with_params("INSERT (:Person {name: $name, age: $age})", params)
            .expect("insert");
    }
    let rows = |query: &str, params: serde_json::Value| -> serde_json::Value {
        let result = db
            .execute_with_params(query, to_js(&params).unwrap())
            .expect("query");
        serde_wasm_bindgen::from_value(result).unwrap()
    };
    let lookup = "MATCH (p:Person) WHERE p.name = $name RETURN p.age AS age";
    for (name, expected) in [
        ("Gus", serde_json::json!([{ "age": 25 }])),
        ("Alix", serde_json::json!([{ "age": 30 }])),
        ("Nobody", serde_json::json!([])),
        ("Gus", serde_json::json!([{ "age": 25 }])),
    ] {
        assert_eq!(
            rows(lookup, serde_json::json!({ "name": name })),
            expected,
            "{name}"
        );
    }
    let page = "MATCH (p:Person) RETURN p.name AS name ORDER BY p.name SKIP $skip LIMIT $limit";
    let names = ["Alix", "Gus", "Mia", "Vincent"];
    for (skip, limit) in [(0_usize, 1_usize), (1, 2), (3, 5), (0, 4)] {
        let expected: Vec<serde_json::Value> = names
            .iter()
            .skip(skip)
            .take(limit)
            .map(|name| serde_json::json!({ "name": name }))
            .collect();
        assert_eq!(
            rows(page, serde_json::json!({ "skip": skip, "limit": limit })),
            serde_json::Value::Array(expected),
            "skip {skip} limit {limit}"
        );
    }
}

/// A `Float32Array` or `Float64Array` parameter is a VECTOR (#586): it comes
/// back as a `Float32Array`, not an array, with its elements.
#[wasm_bindgen_test]
fn test_typed_array_parameters_are_vectors() {
    use wasm_bindgen::JsCast;

    let db = Database::new().expect("create db");
    // 0.1 is not exact in either width: a Float64Array element becomes the
    // nearest 32-bit float, the same one a Float32Array holds.
    let arrays: [(&str, wasm_bindgen::JsValue); 2] = [
        (
            "Float32Array",
            js_sys::Float32Array::from(&[0.5_f32, 0.1, 2.0][..]).into(),
        ),
        (
            "Float64Array",
            js_sys::Float64Array::from(&[0.5_f64, 0.1, 2.0][..]).into(),
        ),
    ];
    for (kind, array) in arrays {
        let params = js_sys::Object::new();
        js_sys::Reflect::set(&params, &"v".into(), &array).unwrap();
        let rows = db
            .execute_with_params("RETURN $v AS v, size($v) AS n", params.into())
            .unwrap_or_else(|e| panic!("{kind}: query failed: {e:?}"));
        let row = js_sys::Array::from(&rows).get(0);
        let v = js_sys::Reflect::get(&row, &"v".into()).unwrap();
        let vector = v
            .dyn_ref::<js_sys::Float32Array>()
            .unwrap_or_else(|| panic!("{kind}: the parameter comes back as a vector, got {v:?}"));
        assert_eq!(vector.to_vec(), vec![0.5_f32, 0.1, 2.0], "{kind}");
        let n = js_sys::Reflect::get(&row, &"n".into()).unwrap();
        assert_eq!(n.as_f64(), Some(3.0), "{kind}");
    }
}

/// Every build with the RDF model exports `importRdf`, `full` included: the binding gates it on
/// the capability (`rdf-model`), not on the `rdf` profile, which `full` does not hold.
#[cfg(feature = "rdf-model")]
#[wasm_bindgen_test]
fn a_build_with_the_rdf_model_imports_rdf() {
    let db = Database::new().unwrap();
    let data = to_js(&serde_json::json!({
        "triples": [
            {
                "subject": "http://example.org/Alix",
                "predicate": "http://example.org/knows",
                "object": "http://example.org/Gus"
            }
        ]
    }))
    .unwrap();
    let report = db.import_rdf(data).unwrap();
    let triples = js_sys::Reflect::get(&report, &"triples".into()).unwrap();
    assert_eq!(triples.as_f64(), Some(1.0), "one triple imported");
    #[cfg(feature = "sparql")]
    {
        let rows = db
            .execute_sparql(
                "SELECT ?o WHERE { <http://example.org/Alix> <http://example.org/knows> ?o }",
            )
            .unwrap();
        assert_eq!(
            js_sys::Array::from(&rows).length(),
            1,
            "the triple reads back"
        );
    }
}

// ==========================================================================
// Every call on a closed database fails with GRAFEO-T007
// ==========================================================================

/// The rows whose call did not fail with `GRAFEO-T007`.
fn calls_that_answered(rows: Vec<(&str, Result<(), wasm_bindgen::JsValue>)>) -> Vec<String> {
    rows.into_iter()
        .filter_map(|(name, result)| match result {
            Ok(()) => Some(format!("{name}: answered")),
            Err(error) => {
                let message: String = js_sys::Error::from(error).message().into();
                (!message.contains("GRAFEO-T007")).then(|| format!("{name}: {message}"))
            }
        })
        .collect()
}

/// `close()` releases the database: every method of `Database` fails with
/// `GRAFEO-T007` after it, getters and `memoryUsage()` included, and a
/// second `close()` does nothing.
#[wasm_bindgen_test]
fn test_every_method_after_close_fails_with_t007() {
    use wasm_bindgen::JsValue;
    let db = Database::new().unwrap();
    db.execute("INSERT (:Person {name: 'Alix'})-[:KNOWS]->(:Person {name: 'Gus'})")
        .unwrap();
    db.close().expect("close");
    db.close().expect("a second close does nothing");

    let query = "MATCH (p:Person) RETURN p.name";
    let undefined = || JsValue::UNDEFINED;
    let mut rows: Vec<(&str, Result<(), JsValue>)> = vec![
        ("begin_transaction", db.begin_transaction()),
        ("commit_transaction", db.commit_transaction()),
        ("rollback_transaction", db.rollback_transaction()),
        (
            "is_transaction_active",
            db.is_transaction_active().map(drop),
        ),
        ("execute", db.execute(query).map(drop)),
        ("execute_raw", db.execute_raw(query).map(drop)),
        ("detach_delete_node", db.detach_delete_node(0.0).map(drop)),
        ("node_count", db.node_count().map(drop)),
        ("edge_count", db.edge_count().map(drop)),
        ("clear_plan_cache", db.clear_plan_cache()),
        (
            "execute_with_language",
            db.execute_with_language(query, "gql").map(drop),
        ),
        ("export_snapshot", db.export_snapshot().map(drop)),
        (
            "export_snapshot_signed",
            db.export_snapshot_signed(&[7; 32]).map(drop),
        ),
        ("schema", db.schema().map(drop)),
        (
            "execute_with_params",
            db.execute_with_params(query, undefined()).map(drop),
        ),
        (
            "execute_with_language_and_params",
            db.execute_with_language_and_params(query, "gql", undefined())
                .map(drop),
        ),
        (
            "execute_raw_with_language",
            db.execute_raw_with_language(query, "gql").map(drop),
        ),
        (
            "execute_raw_with_params",
            db.execute_raw_with_params(query, undefined()).map(drop),
        ),
        (
            "execute_raw_with_language_and_params",
            db.execute_raw_with_language_and_params(query, "gql", undefined())
                .map(drop),
        ),
        ("import_lpg", db.import_lpg(undefined()).map(drop)),
        ("memory_usage", db.memory_usage().map(drop)),
        ("info", db.info().map(drop)),
        ("compact", db.compact().map(drop)),
        (
            "import_rows",
            db.import_rows(undefined(), undefined()).map(drop),
        ),
        ("set_schema", db.set_schema("berlin")),
        ("reset_schema", db.reset_schema()),
        ("current_schema", db.current_schema().map(drop)),
        (
            "create_projection",
            db.create_projection("people", None, None).map(drop),
        ),
        ("drop_projection", db.drop_projection("people").map(drop)),
        ("list_projections", db.list_projections().map(drop)),
        ("current_epoch", db.current_epoch().map(drop)),
        (
            "epoch_as_of",
            db.epoch_as_of(JsValue::from(0_u64)).map(drop),
        ),
        ("as_of", db.as_of(JsValue::from(0_u64)).map(drop)),
    ];
    #[cfg(feature = "lpg-model")]
    rows.push((
        "get_node_edges",
        db.get_node_edges(0.0, undefined()).map(drop),
    ));
    #[cfg(feature = "text-index")]
    rows.extend([
        (
            "create_text_index",
            db.create_text_index("Person", "name", None),
        ),
        (
            "drop_text_index",
            db.drop_text_index("Person", "name").map(drop),
        ),
        (
            "rebuild_text_index",
            db.rebuild_text_index("Person", "name"),
        ),
        (
            "text_search",
            db.text_search("Person", "name", "Alix", 1, None).map(drop),
        ),
    ]);
    #[cfg(feature = "hybrid-search")]
    rows.push((
        "hybrid_search",
        db.hybrid_search("Item", "name", "embedding", "Alix", 1, None)
            .map(drop),
    ));
    #[cfg(feature = "vector-index")]
    rows.extend([
        (
            "create_vector_index",
            db.create_vector_index("Item", "embedding", undefined()),
        ),
        (
            "drop_vector_index",
            db.drop_vector_index("Item", "embedding").map(drop),
        ),
        (
            "rebuild_vector_index",
            db.rebuild_vector_index("Item", "embedding"),
        ),
        (
            "vector_search",
            db.vector_search("Item", "embedding", &[0.1, 0.2], 1, undefined())
                .map(drop),
        ),
        (
            "batch_vector_search",
            db.batch_vector_search("Item", "embedding", undefined(), 1, undefined())
                .map(drop),
        ),
        (
            "mmr_search",
            db.mmr_search("Item", "embedding", &[0.1, 0.2], 1, undefined())
                .map(drop),
        ),
    ]);
    #[cfg(feature = "cypher")]
    rows.push(("execute_cypher", db.execute_cypher(query).map(drop)));
    #[cfg(feature = "gremlin")]
    rows.push(("execute_gremlin", db.execute_gremlin("g.V()").map(drop)));
    #[cfg(feature = "graphql")]
    rows.push((
        "execute_graphql",
        db.execute_graphql("{ Person { name } }").map(drop),
    ));
    #[cfg(feature = "sparql")]
    rows.push((
        "execute_sparql",
        db.execute_sparql("SELECT ?s WHERE { ?s ?p ?o }").map(drop),
    ));
    #[cfg(feature = "sql-pgq")]
    rows.push((
        "execute_sql",
        db.execute_sql("SELECT * FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.name AS name))")
            .map(drop),
    ));
    #[cfg(feature = "rdf-model")]
    rows.push(("import_rdf", db.import_rdf(undefined()).map(drop)));
    #[cfg(feature = "direct-api")]
    rows.extend([
        ("graph", db.graph("berlin").map(drop)),
        (
            "batch_create_nodes_with_props",
            db.batch_create_nodes_with_props(undefined(), undefined())
                .map(drop),
        ),
        (
            "batch_create_edges",
            db.batch_create_edges(undefined()).map(drop),
        ),
        (
            "upsert_nodes",
            db.upsert_nodes(undefined(), undefined(), undefined())
                .map(drop),
        ),
        (
            "upsert_edges",
            db.upsert_edges("KNOWS", undefined(), undefined()).map(drop),
        ),
    ]);
    assert_eq!(calls_that_answered(rows), Vec::<String>::new());
}

/// `executeAsOf` takes its parameters as an optional last argument: without
/// them it runs the query as is, with them it binds them, both at the past
/// epoch.
#[cfg(feature = "gql")]
#[wasm_bindgen_test]
fn test_execute_as_of_takes_optional_params() {
    use wasm_bindgen::{JsCast, JsValue};
    let options = to_js(&serde_json::json!({ "historyRetention": "forever" })).unwrap();
    let db = Database::create(Some(options.unchecked_into())).unwrap();
    db.execute("INSERT (:Person {name: 'Alix'})").unwrap();
    let before_gus = JsValue::from(db.current_epoch().unwrap());
    db.execute("INSERT (:Person {name: 'Gus'})").unwrap();

    let names =
        |rows: JsValue| -> serde_json::Value { serde_wasm_bindgen::from_value(rows).unwrap() };
    let all = db
        .execute_as_of(
            "MATCH (p:Person) RETURN p.name AS name",
            before_gus.clone(),
            None,
        )
        .unwrap();
    assert_eq!(names(all), serde_json::json!([{ "name": "Alix" }]));

    let params = to_js(&serde_json::json!({ "name": "Gus" })).unwrap();
    let gus = db
        .execute_as_of(
            "MATCH (p:Person {name: $name}) RETURN p.name AS name",
            before_gus,
            Some(params),
        )
        .unwrap();
    assert_eq!(names(gus), serde_json::json!([]));
}

/// A view held across `close()` fails every call with `GRAFEO-T007`, its
/// epoch included; so does a graph handle.
#[cfg(feature = "gql")]
#[wasm_bindgen_test]
fn test_what_the_database_handed_out_fails_after_close() {
    use wasm_bindgen::JsValue;
    let db = Database::new().unwrap();
    db.execute("INSERT (:Person {name: 'Alix'})").unwrap();
    let epoch = db.current_epoch().unwrap();
    let view = db.as_of(JsValue::from(epoch)).unwrap();
    #[cfg(feature = "direct-api")]
    let graph = {
        db.execute("CREATE GRAPH berlin").unwrap();
        db.graph("berlin").unwrap()
    };
    db.close().expect("close");

    let query = "MATCH (p:Person) RETURN p.name";
    #[cfg_attr(
        not(feature = "direct-api"),
        expect(
            unused_mut,
            reason = "the graph rows join only in a build with the direct API"
        )
    )]
    let mut rows: Vec<(&str, Result<(), JsValue>)> = vec![
        ("view.epoch", view.epoch().map(drop)),
        ("view.execute", view.execute(query).map(drop)),
        ("view.execute_raw", view.execute_raw(query).map(drop)),
    ];
    #[cfg(feature = "direct-api")]
    rows.extend([
        ("graph.name", graph.name().map(drop)),
        ("graph.execute", graph.execute(query).map(drop)),
        ("graph.execute_raw", graph.execute_raw(query).map(drop)),
    ]);
    assert_eq!(calls_that_answered(rows), Vec::<String>::new());
}
