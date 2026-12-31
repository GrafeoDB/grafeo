---
title: C API
description: API reference for the grafeo-c FFI bindings.
---

# C API

C-compatible FFI layer for embedding Grafeo in any language. Used by the Go bindings via CGO, the C# bindings via P/Invoke, and the Dart bindings via dart:ffi.

## Prebuilt Libraries

Every [GitHub release](https://github.com/GrafeoDB/grafeo/releases) has the `grafeo-c` library for each platform in two feature variants:

| Variant | Contents |
| --- | --- |
| `default` | The default features: GQL, vector, text and hybrid search, change data capture, graph algorithms, persistence |
| `all` | Every profile of the C binding (`lpg`, `rdf`, `analytics`, `ai`): adds Cypher, Gremlin, SQL/PGQ, SPARQL, GraphQL, the RDF triple store and JSON Lines and Parquet import |

The assets are named `grafeo-c-<tag>-<target>-<variant>.<ext>`:

| Platform | Default | All features |
| --- | --- | --- |
| Linux x64 | `grafeo-c-<tag>-x86_64-unknown-linux-gnu-default.tar.gz` | `grafeo-c-<tag>-x86_64-unknown-linux-gnu-all.tar.gz` |
| Linux arm64 | `grafeo-c-<tag>-aarch64-unknown-linux-gnu-default.tar.gz` | `grafeo-c-<tag>-aarch64-unknown-linux-gnu-all.tar.gz` |
| macOS x64 | `grafeo-c-<tag>-x86_64-apple-darwin-default.tar.gz` | `grafeo-c-<tag>-x86_64-apple-darwin-all.tar.gz` |
| macOS arm64 | `grafeo-c-<tag>-aarch64-apple-darwin-default.tar.gz` | `grafeo-c-<tag>-aarch64-apple-darwin-all.tar.gz` |
| Windows x64 | `grafeo-c-<tag>-x86_64-pc-windows-msvc-default.zip` | `grafeo-c-<tag>-x86_64-pc-windows-msvc-all.zip` |

`<tag>` is the release tag, for example `v0.6.0`. Each archive holds the shared library (`libgrafeo_c.so`, `libgrafeo_c.dylib`, or `grafeo_c.dll` with its import library `grafeo_c.dll.lib`), `grafeo.h`, the README, the license and `FEATURES.txt`, which lists the features the library was built with. `grafeo.h` declares every function, and the `all` library exports all of them. The `default` library lacks the Cypher, Gremlin, SQL/PGQ, SPARQL and GraphQL calls (`grafeo_execute_cypher` and the like, with their `_with_params` forms), so linking a program that calls them against it fails. Use the `all` variant when in doubt. `checksums.txt` in the release lists the SHA-256 of every archive.

The `grafeo-<tag>-<target>` archives in the same release hold the CLI, `grafeo.h` and the `default` library. The C# NuGet package bundles the `all` library. No variant has in-process embedding generation (`embed`), which stays opt-in.

## Building

```bash
# All profiles of the C binding, like the `all` release variant
cargo build --release -p grafeo-c --features lpg,rdf,analytics,ai
```

Without `--features` the build has the default features, like the `default` variant.

Output:

- `target/release/libgrafeo_c.so` (Linux)
- `target/release/libgrafeo_c.dylib` (macOS)
- `target/release/grafeo_c.dll` (Windows)

Header: `crates/bindings/c/grafeo.h`

## Quick Start

```c
#include "grafeo.h"
#include <stdio.h>

int main(void) {
    /* Open an in-memory database (returns NULL on error) */
    GrafeoDatabase *db = grafeo_open_memory();
    if (!db) {
        fprintf(stderr, "Error: %s\n", grafeo_last_error());
        return 1;
    }

    /* Create nodes with labels (JSON array) and properties (JSON object) */
    uint64_t alix = grafeo_create_node(db, "[\"Person\"]", "{\"name\":\"Alix\",\"age\":30}");
    uint64_t gus  = grafeo_create_node(db, "[\"Person\"]", "{\"name\":\"Gus\",\"age\":25}");

    /* Create an edge between them */
    grafeo_create_edge(db, alix, gus, "KNOWS", "{\"since\":2020}");

    /* Execute a GQL query */
    GrafeoResult *r = grafeo_execute(db, "MATCH (p:Person) RETURN p.name, p.age");
    if (r) {
        printf("Rows: %zu\n", grafeo_result_row_count(r));
        printf("JSON: %s\n", grafeo_result_json(r));
        grafeo_free_result(r);
    } else {
        fprintf(stderr, "Query error: %s\n", grafeo_last_error());
    }

    grafeo_close(db);
    grafeo_free_database(db);
    return 0;
}
```

Compile:

```bash
gcc -o example example.c -lgrafeo_c -L/path/to/target/release
```

## Error Handling

Functions that return pointers (`GrafeoDatabase*`, `GrafeoResult*`, `GrafeoTransaction*`) return `NULL` on error. Functions that return `GrafeoStatus` return `GRAFEO_OK` (0) on success. In both cases, call `grafeo_last_error()` on failure for a human-readable message:

```c
GrafeoResult *r = grafeo_execute(db, query);
if (!r) {
    fprintf(stderr, "Error: %s\n", grafeo_last_error());
}
```

### Status Codes

```c
typedef enum {
    GRAFEO_OK                  = 0,
    GRAFEO_ERROR_DATABASE      = 1,
    GRAFEO_ERROR_QUERY         = 2,
    GRAFEO_ERROR_TRANSACTION   = 3,
    GRAFEO_ERROR_STORAGE       = 4,
    GRAFEO_ERROR_IO            = 5,
    GRAFEO_ERROR_SERIALIZATION = 6,
    GRAFEO_ERROR_INTERNAL      = 7,
    GRAFEO_ERROR_NULL_POINTER  = 8,
    GRAFEO_ERROR_INVALID_UTF8  = 9
} GrafeoStatus;
```

### Error Functions

```c
const char* grafeo_last_error(void);             /* thread-local error message, or NULL */
const char* grafeo_last_error_gql_status(void);  /* its GQLSTATUS, such as "22012", or NULL */
void        grafeo_clear_error(void);            /* clear the last error */
```

The pointers from `grafeo_last_error()` and `grafeo_last_error_gql_status()` are valid until the next FFI call on the same thread. Do NOT free them. The GQLSTATUS is the five-character ISO GQL status of the condition (see [Error Codes](../../operate/error-codes.md#gqlstatus)); an error the binding raises itself, such as a null pointer, has `22000`.

## Lifecycle

```c
GrafeoDatabase* grafeo_open_memory(void);                    /* in-memory */
GrafeoDatabase* grafeo_open(const char* path);               /* persistent (a single file) */
GrafeoDatabase* grafeo_open_read_only(const char* path);     /* read-only (shared lock) */
GrafeoDatabase* grafeo_open_single_file(const char* path);   /* deprecated: same as grafeo_open, removed in 0.7.0 */
GrafeoStatus    grafeo_close(GrafeoDatabase* db);            /* flush and close */
void            grafeo_free_database(GrafeoDatabase* db);    /* free handle */
const char*     grafeo_version(void);                        /* library version (static) */
```

A persistent database is a single file at rest, whatever the extension of its path. While it is open for writing it also has a WAL, the `<path>.wal/` directory next to it, which a successful `grafeo_close` writes into the file and removes. A close that fails (a checkpoint error, or after a commit that did not complete) keeps the WAL, and the next open recovers from it. A database written by 0.5.x is migrated on its first read-write open (see [Upgrading from 0.5](../../operate/persistence/persistent.md#upgrading-from-05)).

All `grafeo_open*` functions return `NULL` on error. A handle lives until `grafeo_free_database`:

- `grafeo_close` flushes pending writes and releases the file, and reports a failure through its status and `grafeo_last_error()`. A second call does nothing and returns `GRAFEO_OK`; every other call on the handle afterwards returns `GRAFEO_ERROR_DATABASE`.
- `grafeo_free_database` frees the handle and closes the database first if it is still open, without reporting an error there: call `grafeo_close` first to see one. A graph handle (`grafeo_graph`) keeps the database open until it is freed too.
- Call `grafeo_free_database` exactly once per handle and use no handle after it: as with `free()`, a second call is undefined behavior. Both accept `NULL` and ignore it.

## Thread Stack Size

A statement at the nesting limits needs up to about 768 KiB of stack while it is parsed, planned and run. Call Grafeo from a thread with at least 1 MiB: some platforms give a thread the application creates less by default. In the `all` library, a Gremlin condition of about 60 steps needs up to about 1280 KiB, more than the main thread of a Windows program has by default: run those on a thread with 2 MiB. On a smaller stack a deeply nested statement can overflow the stack instead of failing with the limit's error. The same holds for the Go, Dart and C# packages, which call this library.

## Query Execution

All query functions return a `GrafeoResult*` pointer, or `NULL` on error.

### GQL (default)

```c
GrafeoResult* grafeo_execute(GrafeoDatabase* db, const char* query);
GrafeoResult* grafeo_execute_with_params(GrafeoDatabase* db, const char* query, const char* params_json);
```

### Other Languages

Each language has a base function and a `_with_params` variant. Parameters are passed as a JSON object string.

```c
/* Cypher (requires cypher feature) */
GrafeoResult* grafeo_execute_cypher(GrafeoDatabase* db, const char* query);
GrafeoResult* grafeo_execute_cypher_with_params(GrafeoDatabase* db, const char* query, const char* params_json);

/* Gremlin (requires gremlin feature) */
GrafeoResult* grafeo_execute_gremlin(GrafeoDatabase* db, const char* query);
GrafeoResult* grafeo_execute_gremlin_with_params(GrafeoDatabase* db, const char* query, const char* params_json);

/* GraphQL (requires graphql feature) */
GrafeoResult* grafeo_execute_graphql(GrafeoDatabase* db, const char* query);
GrafeoResult* grafeo_execute_graphql_with_params(GrafeoDatabase* db, const char* query, const char* params_json);

/* SPARQL (requires sparql feature) */
GrafeoResult* grafeo_execute_sparql(GrafeoDatabase* db, const char* query);
GrafeoResult* grafeo_execute_sparql_with_params(GrafeoDatabase* db, const char* query, const char* params_json);

/* SQL/PGQ (requires sql-pgq feature) */
GrafeoResult* grafeo_execute_sql(GrafeoDatabase* db, const char* query);
GrafeoResult* grafeo_execute_sql_with_params(GrafeoDatabase* db, const char* query, const char* params_json);
```

### Unified Language Dispatcher

Execute a query in any supported language. `params_json` may be `NULL`.

```c
GrafeoResult* grafeo_execute_language(GrafeoDatabase* db, const char* language, const char* query, const char* params_json);
```

The `language` parameter accepts: `"gql"`, `"cypher"`, `"gremlin"`, `"graphql"`, `"sparql"`, or `"sql"`.

## Result Access

```c
const char* grafeo_result_json(const GrafeoResult* r);              /* JSON array of row objects */
size_t      grafeo_result_row_count(const GrafeoResult* r);         /* number of rows */
double      grafeo_result_execution_time_ms(const GrafeoResult* r); /* execution time in ms */
uint64_t    grafeo_result_rows_scanned(const GrafeoResult* r);      /* estimated rows scanned */
int32_t     grafeo_result_kind(const GrafeoResult* r);              /* 0 rows, 1 boolean (SPARQL ASK), 2 graph */
const char* grafeo_result_nodes_json(const GrafeoResult* r);        /* JSON array of node objects */
const char* grafeo_result_edges_json(const GrafeoResult* r);        /* JSON array of edge objects */
void        grafeo_free_result(GrafeoResult* r);                    /* free the result */

/* What the statement wrote; 0 for a read */
uint64_t    grafeo_result_nodes_created(const GrafeoResult* r);
uint64_t    grafeo_result_nodes_deleted(const GrafeoResult* r);
uint64_t    grafeo_result_edges_created(const GrafeoResult* r);
uint64_t    grafeo_result_edges_deleted(const GrafeoResult* r);      /* also those DETACH DELETE removed */
uint64_t    grafeo_result_properties_set(const GrafeoResult* r);
uint64_t    grafeo_result_labels_added(const GrafeoResult* r);
uint64_t    grafeo_result_labels_removed(const GrafeoResult* r);
```

All `const char*` pointers from result accessors are valid until `grafeo_free_result` is called. Do NOT free them separately.

The `grafeo_result_nodes_json` and `grafeo_result_edges_json` functions return deduplicated, typed entities extracted from the result. Node objects have the shape `{"element_type": "node", "id": ..., "labels": [...], "properties": {...}}`. Edge objects have the shape `{"element_type": "edge", "id": ..., "type": "...", "source_id": ..., "target_id": ..., "properties": {...}}`.

Values JSON has no literal for travel as tagged objects, the tag as the object's only key, in results and in params
and properties JSON alike: `{"$timestamp_us": 1700000000000000}`, `{"$date": "2024-01-15"}`, `{"$time": ...}`,
`{"$duration": ...}`, `{"$zoned_datetime": ...}`, `{"$decimal": "1.50"}`, bytes as `{"$bytes": "AQID/w=="}` (standard
base64 with padding), and an RDF term as `{"$term": {...}}`. JSON has no NaN or infinities either, so they travel as
`{"$float": "NaN"}`, `{"$float": "Infinity"}` and `{"$float": "-Infinity"}`; the strings `"NaN"` and `"Infinity"` stay
strings. `{"$float": 3}` in params makes a float of a number the sender's JSON writes as an integer. The Go, C# and
Dart wrappers turn these tags into native byte arrays and floats. A value read from a result goes back in params as
the same type. The temporal tags:

| Tag | GQL type | Value |
|-----|----------|-------|
| `$timestamp_us` | `TIMESTAMP` (`LOCAL DATETIME`) | Microseconds since 1970-01-01T00:00:00 UTC, an integer |
| `$zoned_datetime` | `ZONED DATETIME` | `2024-01-15T14:30:00.5+01:00`: up to six fraction digits, then `Z` or `+HH:MM` |
| `$date` | `DATE` | `2024-01-15`, with a leading minus for a year before year 0 |
| `$time` | `TIME` | `14:30:00`, `14:30:00.123456789`, and for a time with an offset `Z` or `+HH:MM` after it |
| `$duration` | `DURATION` | ISO 8601: `P1Y2M3DT4H5M6.5S`, `-P1D`, `PT0S`; months, days and the rest are kept apart |

A point (Experimental, new in 0.6.4) travels as `{"$point": {"crs": "wgs-84", "longitude": 4.9041, "latitude":
52.3676}}`. Its `crs` is `wgs-84`, `wgs-84-3d` (with a `height`), `cartesian` (with `x` and `y`) or `cartesian-3d`
(with `x`, `y` and `z`). A `$point` tag whose content makes no point, such as a latitude of 91, is a map.

A SPARQL result's JSON holds each IRI, blank node and literal in the `$term` tag, around the term form of the SPARQL
1.1 Query Results JSON format: `{"$term": {"type": "uri", "value": "http://ex.org/apple"}}`, `{"$term": {"type":
"bnode", "value": "b0"}}` (the label, without `_:`), or `{"$term": {"type": "literal", "value": "Pomme", "xml:lang":
"fr"}}` and `{"$term": {"type": "literal", "value": "1.50", "datatype":
"http://www.w3.org/2001/XMLSchema#decimal"}}` (no `datatype` for a simple literal, of `xsd:string`). The language tag
is in lowercase, and one read from params is made lowercase. A `$term` tag in params or properties JSON is that term;
a plain object with `type` and `value` keys is a map, as is a `$term` tag with other keys or content. An ASK result
(kind 1) is one row `{"boolean": true}`; CONSTRUCT and DESCRIBE (kind 2) give rows of `subject`, `predicate` and
`object`.

## Node CRUD

### Create and Delete Nodes

```c
/* Returns new node ID, or UINT64_MAX on error */
uint64_t grafeo_create_node(GrafeoDatabase* db, const char* labels_json, const char* properties_json);

/* Returns 1 if deleted, 0 if not found, -1 on null pointer */
int32_t grafeo_delete_node(GrafeoDatabase* db, uint64_t id);
/* Deletes the node with all its edges, as DETACH DELETE does; same returns */
int32_t grafeo_detach_delete_node(GrafeoDatabase* db, uint64_t id);
```

`labels_json` is a JSON array of strings (e.g. `"[\"Person\",\"Employee\"]"`). `properties_json` is a JSON object (e.g. `"{\"name\":\"Alix\"}"`), or `NULL` for no properties.

### Get Node

A read returns a status only for a failure: `GRAFEO_OK` with `*out` NULL when the node does not exist, so check the
pointer after `GRAFEO_OK`. `grafeo_get_edge` and the graph and as-of forms do the same.

```c
GrafeoStatus grafeo_get_node(GrafeoDatabase* db, uint64_t id, GrafeoNode** out);
```

On success, `*out` must be freed with `grafeo_free_node`. Access fields with:

```c
uint64_t    grafeo_node_id(const GrafeoNode* node);
const char* grafeo_node_labels_json(const GrafeoNode* node);
const char* grafeo_node_properties_json(const GrafeoNode* node);
void        grafeo_free_node(GrafeoNode* node);
```

### Node Properties and Labels

```c
GrafeoStatus grafeo_set_node_property(GrafeoDatabase* db, uint64_t id, const char* key, const char* value_json);
int32_t      grafeo_remove_node_property(GrafeoDatabase* db, uint64_t id, const char* key);
int32_t      grafeo_add_node_label(GrafeoDatabase* db, uint64_t id, const char* label);
int32_t      grafeo_remove_node_label(GrafeoDatabase* db, uint64_t id, const char* label);
/* *out_json: a JSON array to free with grafeo_free_string, NULL when the node does not exist */
GrafeoStatus grafeo_get_node_labels(GrafeoDatabase* db, uint64_t id, char** out_json);
```

## Edge CRUD

### Create and Delete Edges

```c
/* Returns new edge ID, or UINT64_MAX on error */
uint64_t grafeo_create_edge(GrafeoDatabase* db, uint64_t source_id, uint64_t target_id, const char* edge_type, const char* properties_json);

/* Returns 1 if deleted, 0 if not found, -1 on null pointer */
int32_t grafeo_delete_edge(GrafeoDatabase* db, uint64_t id);
```

### Get Edge

```c
GrafeoStatus grafeo_get_edge(GrafeoDatabase* db, uint64_t id, GrafeoEdge** out);
```

On success, `*out` must be freed with `grafeo_free_edge`. Access fields with:

```c
uint64_t    grafeo_edge_id(const GrafeoEdge* edge);
uint64_t    grafeo_edge_source_id(const GrafeoEdge* edge);
uint64_t    grafeo_edge_target_id(const GrafeoEdge* edge);
const char* grafeo_edge_type(const GrafeoEdge* edge);
const char* grafeo_edge_properties_json(const GrafeoEdge* edge);
void        grafeo_free_edge(GrafeoEdge* edge);
```

### A Node's Edges

```c
GrafeoStatus grafeo_get_node_edges(GrafeoDatabase* db, uint64_t node_id, GrafeoDirection direction,
                                   const char* edge_types_json, uint64_t** out_neighbors, uint64_t** out_edges,
                                   size_t* out_count);
```

The edges of a node without a query, as two id arrays of the same length: neighbor `i` is reached
through edge `i`. `direction` is `GRAFEO_DIRECTION_OUT`, `GRAFEO_DIRECTION_IN` or
`GRAFEO_DIRECTION_BOTH` (which lists a self-loop once); `edge_types_json` is `NULL` for every type,
else a JSON array of strings. Free each array with `grafeo_free_node_ids(ptr, count)`; both are
`NULL` when there are none, and a node that does not exist has none.

```c
uint64_t *neighbors, *edges;
size_t count;
if (grafeo_get_node_edges(db, alix, GRAFEO_DIRECTION_OUT, "[\"KNOWS\"]", &neighbors, &edges, &count) == GRAFEO_OK) {
    for (size_t i = 0; i < count; i++) printf("%llu via %llu
", neighbors[i], edges[i]);
    grafeo_free_node_ids(neighbors, count);
    grafeo_free_node_ids(edges, count);
}
```

### Edge Properties

```c
GrafeoStatus grafeo_set_edge_property(GrafeoDatabase* db, uint64_t id, const char* key, const char* value_json);
int32_t      grafeo_remove_edge_property(GrafeoDatabase* db, uint64_t id, const char* key);
```

## Transactions

Transactions use snapshot isolation by default. A transaction that is neither committed nor rolled back is automatically rolled back when freed.

```c
GrafeoTransaction* grafeo_begin_transaction(GrafeoDatabase* db);
GrafeoTransaction* grafeo_begin_transaction_with_isolation(GrafeoDatabase* db, GrafeoIsolationLevel isolation);
```

Isolation levels: `GRAFEO_ISOLATION_READ_COMMITTED` (0), `GRAFEO_ISOLATION_SNAPSHOT` (1), `GRAFEO_ISOLATION_SERIALIZABLE` (2, refused for now: snapshot isolation is the strongest level until queries record their reads: the call returns `NULL` with the error).

### Execute Within a Transaction

```c
GrafeoResult* grafeo_transaction_execute(GrafeoTransaction* tx, const char* query);
GrafeoResult* grafeo_transaction_execute_with_params(GrafeoTransaction* tx, const char* query, const char* params_json);
GrafeoResult* grafeo_transaction_execute_language(GrafeoTransaction* tx, const char* language, const char* query, const char* params_json);
```

### Commit, Rollback, and Free

```c
GrafeoStatus grafeo_commit(GrafeoTransaction* tx);
GrafeoStatus grafeo_rollback(GrafeoTransaction* tx);
void         grafeo_free_transaction(GrafeoTransaction* tx);
```

A commit that fails ends the transaction: `grafeo_rollback` after it does nothing and returns `GRAFEO_OK`, and another
`grafeo_commit` fails. After a commit that succeeded, `grafeo_rollback` returns `GRAFEO_ERROR_TRANSACTION`.

### Transaction Example

```c
GrafeoTransaction *tx = grafeo_begin_transaction(db);
if (!tx) {
    fprintf(stderr, "Error: %s\n", grafeo_last_error());
    return;
}

GrafeoResult *r = grafeo_transaction_execute(tx, "INSERT (:Person {name: 'Alix'})");
if (r) grafeo_free_result(r);

if (grafeo_commit(tx) != GRAFEO_OK) {
    fprintf(stderr, "Commit failed: %s\n", grafeo_last_error());
}
grafeo_free_transaction(tx);
```

## Schema Context

```c
GrafeoStatus grafeo_set_schema(GrafeoDatabase* db, const char* name);
GrafeoStatus grafeo_reset_schema(GrafeoDatabase* db);
const char*  grafeo_current_schema(const GrafeoDatabase* db);  /* NULL if no schema set */
```

The pointer from `grafeo_current_schema` is valid until the next call to `grafeo_current_schema`, `grafeo_set_schema`, or `grafeo_reset_schema` on the same thread.

## Property Indexes

```c
GrafeoStatus grafeo_create_property_index(GrafeoDatabase* db, const char* property);
int32_t      grafeo_drop_property_index(GrafeoDatabase* db, const char* property);
int32_t      grafeo_has_property_index(GrafeoDatabase* db, const char* property);
```

`grafeo_drop_property_index` returns 1 if the index was dropped, 0 if there was none, and -1 on an error (see `grafeo_last_error`), such as a database whose `grafeo_close` ran.

### Find Nodes by Property

```c
GrafeoStatus grafeo_find_nodes_by_property(GrafeoDatabase* db, const char* property, const char* value_json, uint64_t** out_ids, size_t* out_count);
void         grafeo_free_node_ids(uint64_t* ids, size_t count);
```

Example:

```c
uint64_t *ids = NULL;
size_t count = 0;
if (grafeo_find_nodes_by_property(db, "name", "\"Alix\"", &ids, &count) == GRAFEO_OK) {
    for (size_t i = 0; i < count; i++) {
        printf("Node ID: %llu\n", (unsigned long long)ids[i]);
    }
    grafeo_free_node_ids(ids, count);
}
```

## Vector Search

A node whose property holds no vector (a string such as `'pending'`, a number, a map, null) is left out of the index and of search results; a list with an element that is not a number is refused. See [What the Index Takes](../../model-and-query/search/hnsw-index.md#what-the-index-takes).

Requires the `vector-index` feature.

### Index Management

```c
GrafeoStatus grafeo_create_vector_index(GrafeoDatabase* db, const char* label, const char* property, int32_t dimensions, const char* metric, int32_t m, int32_t ef_construction);
int32_t      grafeo_drop_vector_index(GrafeoDatabase* db, const char* label, const char* property);
GrafeoStatus grafeo_rebuild_vector_index(GrafeoDatabase* db, const char* label, const char* property);
```

Pass `-1` for `dimensions`, `m`, or `ef_construction` to use defaults. Pass `NULL` for `metric` to default to cosine similarity. `grafeo_drop_vector_index` returns 1 if the index was dropped, 0 if there was none, and -1 on an error (see `grafeo_last_error`): a null pointer, a name that is not UTF-8, or a database error such as a closed database.

### Nearest Neighbor Search

```c
GrafeoStatus grafeo_vector_search(GrafeoDatabase* db, const char* label, const char* property, const float* query, size_t query_len, size_t k, int32_t ef, uint64_t** out_ids, float** out_distances, size_t* out_count);
```

### MMR Search (Maximal Marginal Relevance)

```c
GrafeoStatus grafeo_mmr_search(GrafeoDatabase* db, const char* label, const char* property, const float* query, size_t query_len, size_t k, int32_t fetch_k, float lambda, int32_t ef, uint64_t** out_ids, float** out_distances, size_t* out_count);
```

### Batch Node Creation

```c
GrafeoStatus grafeo_batch_create_nodes(GrafeoDatabase* db, const char* label, const char* property, const float* vectors, size_t vector_count, size_t dimensions, uint64_t** out_ids, size_t* out_count);
```

### Batch Writes

Each call is one transaction: a row the schema refuses (or an edge naming a node that does not exist) fails the call and writes nothing. Rows go in as JSON; the ids come back in input order, freed with `grafeo_free_node_ids`.

```c
GrafeoStatus grafeo_batch_create_nodes_with_props(GrafeoDatabase* db, const char* labels_json, const char* rows_json, uint64_t** out_ids, size_t* out_count);
GrafeoStatus grafeo_batch_create_edges(GrafeoDatabase* db, const char* edges_json, uint64_t** out_ids, size_t* out_count);
```

```c
uint64_t* ids; size_t count;
grafeo_batch_create_nodes_with_props(db, "[\"Person\"]", "[{\"name\": \"Alix\"}, {\"name\": \"Gus\"}]", &ids, &count);
char edges[128];
snprintf(edges, sizeof edges, "[{\"src\": %llu, \"dst\": %llu, \"type\": \"KNOWS\", \"properties\": {\"since\": 2020}}]",
         (unsigned long long)ids[0], (unsigned long long)ids[1]);
uint64_t* edge_ids; size_t edge_count;
grafeo_batch_create_edges(db, edges, &edge_ids, &edge_count);
grafeo_free_node_ids(edge_ids, edge_count);
grafeo_free_node_ids(ids, count);
```

### Batch Vector Search

`queries` holds `query_count * dimensions` floats; `ef` 0 uses the index's default; `filters_json` is NULL or a JSON object of property equalities. The result is a JSON array with one array per query of `{"id": ..., "distance": ...}` objects, nearest first.

```c
GrafeoStatus grafeo_batch_vector_search(GrafeoDatabase* db, const char* label, const char* property, const float* queries, size_t query_count, size_t dimensions, size_t k, size_t ef, const char* filters_json, char** out_json);
```

### Freeing Vector Results

```c
void grafeo_free_vector_results(uint64_t* ids, float* distances, size_t count);
void grafeo_free_node_ids(uint64_t* ids, size_t count);  /* for batch_create_nodes */
```

### Vector Search Example

```c
/* Create a vector index */
grafeo_create_vector_index(db, "Document", "embedding", 384, "cosine", 16, 200);

/* Search for 5 nearest neighbors */
float query_vec[384] = { /* ... */ };
uint64_t *ids = NULL;
float *distances = NULL;
size_t count = 0;

if (grafeo_vector_search(db, "Document", "embedding", query_vec, 384, 5, -1, &ids, &distances, &count) == GRAFEO_OK) {
    for (size_t i = 0; i < count; i++) {
        printf("Node %llu, distance: %f\n", (unsigned long long)ids[i], distances[i]);
    }
    grafeo_free_vector_results(ids, distances, count);
}
```

## Upserts

Create or update nodes and edges by a key property, in one statement each (a row the schema refuses fails the call and writes nothing). Rows go in as a JSON array of objects; the summary comes back as `{"created", "updated", "skipped", "skipped_rows"}` (free with `grafeo_free_string`).

```c
GrafeoStatus grafeo_upsert_nodes(GrafeoDatabase* db, const char* labels_json, const char* rows_json, const char* options_json, char** out_json);
GrafeoStatus grafeo_upsert_edges(GrafeoDatabase* db, const char* edge_type, const char* rows_json, const char* options_json, char** out_json);
```

For nodes, `options_json` is NULL or `{"key": "id", "replace": false}`: a node is matched by the key and all labels; with `replace` its properties become exactly the row's, without the row's are merged in. A row without the key is skipped. For edges, each row names its endpoints in the source and target fields (`src` and `dst`) and holds the edge key; `options_json` sets `key`, `endpoint_key` (the node property the endpoint fields hold, `id`), `endpoint_labels`, `src_field`, `dst_field` and `replace`. A row whose endpoint matches no node or several is skipped; endpoints are never created.

```c
char* summary;
grafeo_upsert_nodes(db, "[\"File\"]", "[{\"path\": \"a.rs\", \"size\": 3}]", "{\"key\": \"path\"}", &summary);
grafeo_free_string(summary);
```

## Graph Handles

A handle works in one named graph without switching the database's current graph, as `db.graph(name)` does in Python and Rust. `grafeo_graph` returns NULL when the graph does not exist; once it is dropped, every call through the handle fails. The functions work as their database counterparts.

```c
GrafeoGraph*  grafeo_graph(GrafeoDatabase* db, const char* name);
void          grafeo_free_graph(GrafeoGraph* graph);
GrafeoResult* grafeo_graph_execute(GrafeoGraph* graph, const char* query);
GrafeoResult* grafeo_graph_execute_with_params(GrafeoGraph* graph, const char* query, const char* params_json);
GrafeoResult* grafeo_graph_execute_language(GrafeoGraph* graph, const char* language, const char* query, const char* params_json);
uint64_t      grafeo_graph_create_node(GrafeoGraph* graph, const char* labels_json, const char* properties_json);
uint64_t      grafeo_graph_create_edge(GrafeoGraph* graph, uint64_t source_id, uint64_t target_id, const char* edge_type, const char* properties_json);
GrafeoStatus  grafeo_graph_get_node(GrafeoGraph* graph, uint64_t id, GrafeoNode** out);
GrafeoStatus  grafeo_graph_get_edge(GrafeoGraph* graph, uint64_t id, GrafeoEdge** out);
GrafeoStatus  grafeo_graph_get_node_edges(GrafeoGraph* graph, uint64_t node_id, GrafeoDirection direction, const char* edge_types_json, uint64_t** out_neighbors, uint64_t** out_edges, size_t* out_count);
GrafeoStatus  grafeo_graph_set_node_property(GrafeoGraph* graph, uint64_t id, const char* key, const char* value_json);
GrafeoStatus  grafeo_graph_set_edge_property(GrafeoGraph* graph, uint64_t id, const char* key, const char* value_json);
int32_t       grafeo_graph_remove_node_property(GrafeoGraph* graph, uint64_t id, const char* key);
int32_t       grafeo_graph_remove_edge_property(GrafeoGraph* graph, uint64_t id, const char* key);
int32_t       grafeo_graph_add_node_label(GrafeoGraph* graph, uint64_t id, const char* label);
int32_t       grafeo_graph_remove_node_label(GrafeoGraph* graph, uint64_t id, const char* label);
int32_t       grafeo_graph_delete_node(GrafeoGraph* graph, uint64_t id);
int32_t       grafeo_graph_detach_delete_node(GrafeoGraph* graph, uint64_t id);
int32_t       grafeo_graph_delete_edge(GrafeoGraph* graph, uint64_t id);
GrafeoStatus  grafeo_graph_batch_create_nodes_with_props(GrafeoGraph* graph, const char* labels_json, const char* rows_json, uint64_t** out_ids, size_t* out_count);
GrafeoStatus  grafeo_graph_batch_create_edges(GrafeoGraph* graph, const char* edges_json, uint64_t** out_ids, size_t* out_count);
GrafeoStatus  grafeo_graph_upsert_nodes(GrafeoGraph* graph, const char* labels_json, const char* rows_json, const char* options_json, char** out_json);
GrafeoStatus  grafeo_graph_upsert_edges(GrafeoGraph* graph, const char* edge_type, const char* rows_json, const char* options_json, char** out_json);
```

```c
GrafeoGraph* trips = grafeo_graph(db, "trips");
uint64_t prague = grafeo_graph_create_node(trips, "[\"City\"]", "{\"name\": \"Prague\"}");
GrafeoResult* r = grafeo_graph_execute(trips, "MATCH (c:City) RETURN c.name");
grafeo_free_result(r);
grafeo_free_graph(trips);
```

## Time Travel

Reads of the database as it was at an earlier epoch or time. A point is a kind and a value: `GRAFEO_POINT_EPOCH`
with an epoch, `GRAFEO_POINT_TIME` with milliseconds since 1970 (UTC), or `GRAFEO_POINT_AGO` with milliseconds before
now. An unknown kind or a negative epoch or duration fails, as does a point before the history the database keeps
("not retained"). `grafeo_open_with_history` sets how much history it keeps: `GRAFEO_HISTORY_OFF`,
`GRAFEO_HISTORY_FOREVER` or `GRAFEO_HISTORY_DURATION` with `duration_ms`; a NULL path opens an in-memory database,
and a database file stores the setting. A view keeps the history it reads until `grafeo_free_as_of`; a query that
writes through it fails. `params_json` may be NULL. `grafeo_as_of_get_node` and `grafeo_as_of_get_edge` give a node
or edge as it was (`GRAFEO_OK` with a NULL node or edge when it did not exist then), and
`grafeo_as_of_get_node_property` a value as JSON (`GRAFEO_OK` with NULL when there was none; free with
`grafeo_free_string`).

```c
GrafeoDatabase* grafeo_open_with_history(const char* path, int32_t history_kind, uint64_t duration_ms);
uint64_t        grafeo_current_epoch(GrafeoDatabase* db);
GrafeoStatus    grafeo_epoch_as_of(GrafeoDatabase* db, int32_t point_kind, int64_t point_value, uint64_t* epoch_out);
GrafeoResult*   grafeo_execute_as_of(GrafeoDatabase* db, const char* query, const char* params_json, int32_t point_kind, int64_t point_value);
GrafeoAsOf*     grafeo_as_of(GrafeoDatabase* db, int32_t point_kind, int64_t point_value);
uint64_t        grafeo_as_of_epoch(const GrafeoAsOf* view);
GrafeoResult*   grafeo_as_of_execute(const GrafeoAsOf* view, const char* query, const char* params_json);
GrafeoStatus    grafeo_as_of_get_node(const GrafeoAsOf* view, uint64_t id, GrafeoNode** out);
GrafeoStatus    grafeo_as_of_get_edge(const GrafeoAsOf* view, uint64_t id, GrafeoEdge** out);
GrafeoStatus    grafeo_as_of_get_node_property(const GrafeoAsOf* view, uint64_t id, const char* key, char** out_json);
void            grafeo_free_as_of(GrafeoAsOf* view);
```

```c
GrafeoDatabase* db = grafeo_open_with_history(NULL, GRAFEO_HISTORY_FOREVER, 0);
grafeo_free_result(grafeo_execute(db, "INSERT (:Person {name: 'Alix'})"));
uint64_t then = grafeo_current_epoch(db);
grafeo_free_result(grafeo_execute(db, "INSERT (:Person {name: 'Gus'})"));

GrafeoAsOf* view = grafeo_as_of(db, GRAFEO_POINT_EPOCH, (int64_t)then);
GrafeoResult* r = grafeo_as_of_execute(view, "MATCH (p:Person) RETURN count(p)", NULL);  /* 1 */
grafeo_free_result(r);
grafeo_free_as_of(view);

/* One query as the database was five minutes ago. */
r = grafeo_execute_as_of(db, "MATCH (p:Person) RETURN count(p)", NULL, GRAFEO_POINT_AGO, 5 * 60 * 1000);
```

## CDC (Change Data Capture)

Requires the `cdc` feature.

```c
/* Stores the setting with the database: a reopen has it as it was. Stored on,
 * it keeps the WAL for the durable change feed (read by the Rust API only)
 * up to the retention limit; turned off, the next checkpoint drops
 * that WAL unless a backup cursor still keeps it (up to the same limit). */
GrafeoStatus grafeo_set_cdc(GrafeoDatabase* db, bool enabled);
bool grafeo_is_cdc_enabled(GrafeoDatabase* db);
/* Deprecated since 0.6.4, removed in 0.7.0: changes the setting for this open only. */
void grafeo_set_cdc_enabled(GrafeoDatabase* db, bool enabled);

/* JSON arrays of events, NULL on error; free with grafeo_free_string */
char* grafeo_node_history(GrafeoDatabase* db, uint64_t id);
char* grafeo_edge_history(GrafeoDatabase* db, uint64_t id);
char* grafeo_node_history_since(GrafeoDatabase* db, uint64_t id, uint64_t since_epoch);
char* grafeo_changes_between(GrafeoDatabase* db, uint64_t start_epoch, uint64_t end_epoch);  /* in commit order */
```

Each event is an object with `entity_id`, `entity_type` (`"node"` or `"edge"`), `graph` (null for the default graph), `kind` (`"create"`, `"update"` or `"delete"`), `epoch`, `timestamp`, `before` and `after` (property objects or null), `labels`, `before_labels`, `edge_type`, `src_id`, `dst_id` and `deleted_with` (on an edge a detach delete removed, the node it removed it with), the same shape the Node.js binding returns.

## Statistics

A count writes to `out_count` and returns `GRAFEO_OK`, or the error status of a read the store cannot do.

```c
GrafeoStatus grafeo_node_count(GrafeoDatabase* db, size_t* out_count);
GrafeoStatus grafeo_edge_count(GrafeoDatabase* db, size_t* out_count);
```

## Admin

```c
char*        grafeo_info(GrafeoDatabase* db);             /* JSON string, free with grafeo_free_string */
GrafeoStatus grafeo_save(GrafeoDatabase* db, const char* path);
GrafeoStatus grafeo_wal_checkpoint(GrafeoDatabase* db);
/* Automatic checkpoints every interval_ms and once the WAL holds wal_bytes; 0 turns one off */
GrafeoStatus grafeo_set_checkpoint_triggers(GrafeoDatabase* db, uint64_t interval_ms, uint64_t wal_bytes);
char*        grafeo_checkpoint_status(GrafeoDatabase* db); /* JSON string, free with grafeo_free_string */
```

`grafeo_checkpoint_status` returns `interval_ms` and `wal_bytes` (the triggers, `null` when off), `last_checkpoint` (Unix seconds), `failures` (automatic checkpoints that failed since the last that succeeded), `last_error`, `last_failure` and `stopped`.

### Compact Store

Compacts the database: writes a checkpoint of a persistent database (an in-memory or read-only one writes none) and drops the old versions no open transaction can see any more.

```c
GrafeoStatus grafeo_compact(GrafeoDatabase* db);
```

Since 0.6.0 the database keeps one store: `grafeo_compact` no longer builds a separate columnar one (see [Compact Store](../../operate/persistence/compact-store.md)). Fails if the checkpoint fails.

## Memory Management

- Opaque pointers (`GrafeoDatabase*`, `GrafeoResult*`, `GrafeoTransaction*`, `GrafeoNode*`, `GrafeoEdge*`) must be freed with their `grafeo_free_*` function
- `const char*` pointers from accessor functions (e.g. `grafeo_result_json`, `grafeo_node_labels_json`) are valid until the parent object is freed: do NOT free them
- `char*` pointers from functions like `grafeo_info` and `grafeo_get_node_labels` are caller-owned: free with `grafeo_free_string`
- Array results from vector search and property lookups must be freed with `grafeo_free_vector_results` or `grafeo_free_node_ids`

```c
void grafeo_free_database(GrafeoDatabase* db);
void grafeo_free_result(GrafeoResult* r);
void grafeo_free_transaction(GrafeoTransaction* tx);
void grafeo_free_node(GrafeoNode* node);
void grafeo_free_edge(GrafeoEdge* edge);
void grafeo_free_string(char* s);
void grafeo_free_node_ids(uint64_t* ids, size_t count);
void grafeo_free_vector_results(uint64_t* ids, float* distances, size_t count);
```

## Links

- [GitHub](https://github.com/GrafeoDB/grafeo/tree/main/crates/bindings/c)
- [Go bindings](https://github.com/GrafeoDB/grafeo/tree/main/crates/bindings/go) (built on this library)
- [C# bindings](https://github.com/GrafeoDB/grafeo/tree/main/crates/bindings/csharp) (uses this library via P/Invoke)
- [Dart bindings](https://github.com/GrafeoDB/grafeo/tree/main/crates/bindings/dart) (uses this library via dart:ffi)
