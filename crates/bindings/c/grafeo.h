/* Grafeo C API
 *
 * Link against libgrafeo_c.so (Linux), libgrafeo_c.dylib (macOS),
 * or grafeo_c.dll (Windows).
 *
 * Memory management:
 *   - Opaque pointers must be freed with their grafeo_free_* function.
 *   - Strings documented as "free with grafeo_free_string" are caller-owned.
 *   - Pointers documented as "valid until free" must NOT be freed separately.
 *
 * Error handling:
 *   - Functions return GrafeoStatus (0 = success).
 *   - On error, call grafeo_last_error() for a human-readable message.
 *   - After grafeo_close, every call on the database and on the graphs,
 *     sessions, transactions, streams and views it handed out fails with
 *     GRAFEO-T007 (the database is closed); only grafeo_close and
 *     grafeo_session_close (no-ops) and the frees answer.
 *   - The calls without an error return (grafeo_set_cdc_enabled,
 *     grafeo_is_cdc_enabled, grafeo_current_epoch, grafeo_current_schema,
 *     grafeo_as_of_epoch, grafeo_has_property_index and the
 *     grafeo_stream_warning_* accessors) clear the
 *     last error when they start. On a closed database they return their
 *     neutral value (nothing changed, false, 0, NULL) with the last error set
 *     to GRAFEO-T007, so a non-NULL grafeo_last_error() after one means closed.
 */

#ifndef GRAFEO_H
#define GRAFEO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Status codes -------------------------------------------------------- */

/* GRAFEO_ERROR_TRANSACTION covers errors a retry of the transaction can
   fix (conflicts) and invalid transaction states. A write to a closed
   database (GRAFEO-T007 in the message), and after a commit that did not
   complete every later commit and every call that persists or copies the
   store (GRAFEO-T008: reopen the database; transactions still begin and
   reads still work), return GRAFEO_ERROR_DATABASE: no retry fixes them. */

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

/* ---- Transaction isolation levels ---------------------------------------- */

typedef enum {
    GRAFEO_ISOLATION_READ_COMMITTED = 0,
    GRAFEO_ISOLATION_SNAPSHOT       = 1,
    GRAFEO_ISOLATION_SERIALIZABLE   = 2  /* refused for now: snapshot isolation is the strongest level */
} GrafeoIsolationLevel;

typedef enum {
    GRAFEO_DIRECTION_OUT  = 0,
    GRAFEO_DIRECTION_IN   = 1,
    GRAFEO_DIRECTION_BOTH = 2
} GrafeoDirection;

/* ---- Opaque types -------------------------------------------------------- */

typedef struct GrafeoDatabase    GrafeoDatabase;
typedef struct GrafeoTransaction GrafeoTransaction;
typedef struct GrafeoResult      GrafeoResult;
typedef struct GrafeoGraph       GrafeoGraph;
typedef struct GrafeoNode        GrafeoNode;
typedef struct GrafeoEdge        GrafeoEdge;
typedef struct GrafeoStream      GrafeoStream;
typedef struct GrafeoAsOf       GrafeoAsOf;
typedef struct GrafeoSession    GrafeoSession;
typedef struct GrafeoOptions    GrafeoOptions;

/* ---- Error handling ------------------------------------------------------ */

const char* grafeo_last_error(void);
/* The GQLSTATUS of the last error, five characters such as "22012" (division
 * by zero) or "42001" (syntax error); NULL if no error. Valid until the next
 * call on this thread; do not free. */
const char* grafeo_last_error_gql_status(void);
void        grafeo_clear_error(void);

/* Marks a function that a later release removes; compilers warn on its use. */
#if defined(__GNUC__) || defined(__clang__)
#  define GRAFEO_DEPRECATED(message) __attribute__((deprecated(message)))
#elif defined(_MSC_VER)
#  define GRAFEO_DEPRECATED(message) __declspec(deprecated(message))
#else
#  define GRAFEO_DEPRECATED(message)
#endif

/* ---- Lifecycle ----------------------------------------------------------- */

/* A database handle lives from grafeo_open* to grafeo_free_database:
     - grafeo_close flushes pending writes and releases the file, and
       reports a failure through its status and grafeo_last_error(). Calling
       it again does nothing and returns GRAFEO_OK; every other call on the
       handle afterwards returns GRAFEO_ERROR_DATABASE.
     - grafeo_free_database frees the handle, closing the database first if
       it is still open (an error there is not reported: call grafeo_close
       first to see it). A graph handle (grafeo_graph) keeps the database
       open until it is freed too.
     - Call grafeo_free_database exactly once per handle, and use no handle
       after it: the memory is gone, so a second call, or any call after
       it, is undefined behavior, as with free(). NULL is accepted and
       ignored by both. */

GrafeoDatabase* grafeo_open_memory(void);
GrafeoDatabase* grafeo_open(const char* path);
GrafeoDatabase* grafeo_open_read_only(const char* path);
GRAFEO_DEPRECATED("same as grafeo_open since 0.6.0; removed in 0.7.0")
GrafeoDatabase* grafeo_open_single_file(const char* path);
GrafeoStatus    grafeo_close(GrafeoDatabase* db);
void            grafeo_free_database(GrafeoDatabase* db);
const char*     grafeo_version(void);

/* ---- Open options -------------------------------------------------------- */

/* The memory and spill settings a database opens with. Unset means the default:
   75% of the memory the process may use for the memory limit, the memory limit
   for the query memory limit, a quarter of the memory limit (at most 256 MiB)
   for the path search budget, a quarter of the memory limit (at least 1 MiB)
   for the snapshot retention limit, half the spill volume's free space for the
   spill limit. A write past the memory limit fails with GRAFEO-S001, and so
   does a path search over its budget.
     - grafeo_options_new returns an object to free with grafeo_options_free
       (NULL is ignored); it may open several databases and be freed once the
       open returns.
     - The path search budget counts everything one path search holds at
       once (a variable-length, shortest-path or RDF property path search):
       the nodes it visits, its queues and the paths it keeps. The same
       bytes count against the query memory limit and the memory limit.
     - The snapshot retention limit is how many bytes of replaced data an
       open transaction's snapshot may keep; past it the transaction's next
       call fails with the retryable GRAFEO-T012 and rolls it back. Below
       1 MiB grafeo_open_with_options fails.
     - The history retention limit is how many bytes of replaced data the
       history window may keep; past it the window's start moves forward.
       No limit by default; zero fails the open. Not stored with the file.
     - The path expansion limit is how many path expansions one statement's
       variable-length and shortest-path searches may make together: each
       edge they read to extend a path, and each node and edge they copy out
       of a path into a row. 100 million by default; past it GRAFEO-Q009.
     - The query length limit is how many bytes a statement's text may have
       (16 MiB by default; parameter values do not count), the identifier
       length limit how many bytes one name in it may have (16 KiB by
       default); a statement over either fails with GRAFEO-Q002.
     - The CDC memory limit bounds the bytes the in-memory change log holds:
       past it the oldest commits go. A sixteenth of the memory limit by
       default, never above it.
     - The memory, query memory and CDC memory limits, the path search
       budget, the path expansion limit and the query and identifier lengths
       must be above zero (another status otherwise); a spill limit of 0 means
       nothing spills, and unlimited spill, once set, wins over a spill limit.
       An in-memory database spills nothing whatever the settings.
     - The plan cache limit is how many bytes of plans the database keeps
       for repeated statements; 0 keeps none. By default a sixty-fourth of
       the memory limit, from 4 MiB to 64 MiB, and never more than the
       memory limit.
     - grafeo_open_with_options opens in memory when path is NULL, else the
       file at path; NULL options are the defaults. */
GrafeoOptions*  grafeo_options_new(void);
void            grafeo_options_free(GrafeoOptions* options);
GrafeoStatus    grafeo_options_set_memory_limit(GrafeoOptions* options, uint64_t bytes);
GrafeoStatus    grafeo_options_set_query_memory_limit(GrafeoOptions* options, uint64_t bytes);
GrafeoStatus    grafeo_options_set_cdc_memory_limit(GrafeoOptions* options, uint64_t bytes);
GrafeoStatus    grafeo_options_set_path_search_budget(GrafeoOptions* options, uint64_t bytes);
GrafeoStatus    grafeo_options_set_path_expansion_limit(GrafeoOptions* options, uint64_t expansions);
GrafeoStatus    grafeo_options_set_max_query_length(GrafeoOptions* options, uint64_t bytes);
GrafeoStatus    grafeo_options_set_max_identifier_length(GrafeoOptions* options, uint64_t bytes);
GrafeoStatus    grafeo_options_set_snapshot_retention_limit(GrafeoOptions* options, uint64_t bytes);
GrafeoStatus    grafeo_options_set_history_retention_limit(GrafeoOptions* options, uint64_t bytes);
GrafeoStatus    grafeo_options_set_spill_limit(GrafeoOptions* options, uint64_t bytes);
GrafeoStatus    grafeo_options_set_unlimited_spill(GrafeoOptions* options);
GrafeoStatus    grafeo_options_set_plan_cache_limit(GrafeoOptions* options, uint64_t bytes);
GrafeoDatabase* grafeo_open_with_options(const char* path, const GrafeoOptions* options);

/* ---- Change Data Capture ------------------------------------------------- */

/* Stores the setting with the database (an in-memory one keeps it while open).
 * Stored on, it keeps the WAL for the durable change feed, which only the Rust
 * API reads in 0.6.4, up to the retention limit (1 GiB by default): <path>.wal
 * stays after grafeo_close. Turned off, that WAL goes at the next checkpoint. */
GrafeoStatus grafeo_set_cdc(GrafeoDatabase* db, bool enabled);
/* No error return: see "Error handling" above (closed: no change, false). */
GRAFEO_DEPRECATED("changes the setting for this open only; use grafeo_set_cdc, which stores it and returns a status; removed in 0.7.0")
void grafeo_set_cdc_enabled(GrafeoDatabase* db, bool enabled);
bool grafeo_is_cdc_enabled(GrafeoDatabase* db);

/* ---- Query execution ----------------------------------------------------- */

GrafeoResult* grafeo_execute(GrafeoDatabase* db, const char* query);
GrafeoResult* grafeo_execute_with_params(GrafeoDatabase* db, const char* query, const char* params_json);
GrafeoResult* grafeo_execute_cypher(GrafeoDatabase* db, const char* query);
GrafeoResult* grafeo_execute_cypher_with_params(GrafeoDatabase* db, const char* query, const char* params_json);
GrafeoResult* grafeo_execute_gremlin(GrafeoDatabase* db, const char* query);
GrafeoResult* grafeo_execute_gremlin_with_params(GrafeoDatabase* db, const char* query, const char* params_json);
GrafeoResult* grafeo_execute_graphql(GrafeoDatabase* db, const char* query);
GrafeoResult* grafeo_execute_graphql_with_params(GrafeoDatabase* db, const char* query, const char* params_json);
GrafeoResult* grafeo_execute_sparql(GrafeoDatabase* db, const char* query);
GrafeoResult* grafeo_execute_sparql_with_params(GrafeoDatabase* db, const char* query, const char* params_json);

/* Requires sql-pgq feature. */
GrafeoResult* grafeo_execute_sql(GrafeoDatabase* db, const char* query);
GrafeoResult* grafeo_execute_sql_with_params(GrafeoDatabase* db, const char* query, const char* params_json);

/* Unified language dispatcher: language is "gql", "cypher", "gremlin", "graphql", "sparql", or "sql".
 * params_json may be NULL. */
GrafeoResult* grafeo_execute_language(GrafeoDatabase* db, const char* language, const char* query, const char* params_json);

/* ---- Result access ------------------------------------------------------- */

/* The rows as a JSON array of objects. Values JSON has no literal for are tagged
 * objects, each tag the object's only key, both here and in params and properties
 * JSON: {"$timestamp_us": 1700000000000000}, {"$date": "2024-01-15"}, {"$time": ...},
 * {"$duration": ...}, {"$zoned_datetime": ...}, {"$decimal": "1.50"}, a point
 * {"$point": {"crs": "wgs-84", "longitude": 4.9041, "latitude": 52.3676}}, and an RDF term
 * {"$term": {"type": "uri" | "bnode" | "literal", "value": ...}}, a literal with
 * "xml:lang" (a lowercase language tag) or "datatype" (any but xsd:string). A tagged
 * object with other keys, or one whose content does not read, is a map. */
const char* grafeo_result_json(const GrafeoResult* result);
size_t      grafeo_result_row_count(const GrafeoResult* result);
double      grafeo_result_execution_time_ms(const GrafeoResult* result);
uint64_t    grafeo_result_rows_scanned(const GrafeoResult* result);
/* What the result holds: 0 rows (SPARQL SELECT and updates, every other
   language), 1 one boolean (SPARQL ASK), 2 an RDF graph (SPARQL CONSTRUCT and
   DESCRIBE); 0 for NULL. */
int32_t     grafeo_result_kind(const GrafeoResult* result);
/* What the statement wrote; 0 for a read and for NULL. */
uint64_t    grafeo_result_nodes_created(const GrafeoResult* result);
uint64_t    grafeo_result_nodes_deleted(const GrafeoResult* result);
uint64_t    grafeo_result_edges_created(const GrafeoResult* result);
uint64_t    grafeo_result_edges_deleted(const GrafeoResult* result);
uint64_t    grafeo_result_properties_set(const GrafeoResult* result);
uint64_t    grafeo_result_labels_added(const GrafeoResult* result);
uint64_t    grafeo_result_labels_removed(const GrafeoResult* result);
const char* grafeo_result_nodes_json(const GrafeoResult* result);
const char* grafeo_result_edges_json(const GrafeoResult* result);
/* The column names as a JSON array of strings, also for a result without rows. */
const char* grafeo_result_columns_json(const GrafeoResult* result);
/* The type each cell was built with, as JSON (experimental, 0.6.4+):
 * {"columns": [T...], "runs": [{"from": row, "columns": [T...]}...]}. An
 * object in the rows is a node or an edge exactly where its type says
 * "node" or "edge"; see the function's documentation for T. */
const char* grafeo_result_types_json(const GrafeoResult* result);
/* The warnings the statement raised, ordered by code: a deprecated form it
 * wrote or ran, or a notice (experimental, 0.6.2+). The code is a GQLSTATUS of
 * class 01 (for example "01X01"), the kind "deprecation" or "notice", and the
 * message describes the deprecated form or the notice, and for a deprecation
 * names its replacement. The strings belong to
 * the result (valid until grafeo_free_result); NULL past the last warning. */
size_t      grafeo_result_warning_count(const GrafeoResult* result);
const char* grafeo_result_warning_code(const GrafeoResult* result, size_t index);
const char* grafeo_result_warning_kind(const GrafeoResult* result, size_t index);
const char* grafeo_result_warning_message(const GrafeoResult* result, size_t index);
void        grafeo_free_result(GrafeoResult* result);

/* ---- Streaming (experimental, 0.5.40+) ---------------------------------- */
/* Lazy cursor-based results: bounded memory regardless of result size.
 * Read-only, pull-only: rejects mutations, ORDER BY, aggregate, DISTINCT,
 * EXPLAIN, PROFILE, and session/schema commands. Use grafeo_execute for
 * those. */

/* Opens a streaming query. Returns NULL on error (check grafeo_last_error). */
GrafeoStream* grafeo_stream_open(GrafeoDatabase* db, const char* query);

/* Returns the column names as a JSON array. Caller frees with grafeo_free_string. */
char* grafeo_stream_columns_json(const GrafeoStream* stream);

/* Pulls the next row into *out_json as a JSON object.
 * On success (GRAFEO_OK) with non-NULL *out_json: caller frees the
 * string with grafeo_free_string. On success with NULL *out_json: stream
 * exhausted, stop iterating. On any other status, grafeo_last_error has
 * details. */
GrafeoStatus grafeo_stream_next_row_json(GrafeoStream* stream, char** out_json);

/* Frees a stream handle. Safe to call on NULL. */
void grafeo_stream_free(GrafeoStream* stream);

/* The warnings the stream's statement raised so far (experimental, 0.6.2+):
 * its translation's from the open, its run's as the rows that raise them are
 * pulled, all of them once the stream is exhausted. grafeo_stream_warning_count
 * takes them for the accessors, which read what it took; the strings are valid
 * until the next count or grafeo_stream_free. NULL past the last warning.
 * No error return: see "Error handling" above (closed: 0, NULL). */
size_t      grafeo_stream_warning_count(const GrafeoStream* stream);
const char* grafeo_stream_warning_code(const GrafeoStream* stream, size_t index);
const char* grafeo_stream_warning_kind(const GrafeoStream* stream, size_t index);
const char* grafeo_stream_warning_message(const GrafeoStream* stream, size_t index);

/* ---- Schema context ------------------------------------------------------ */

GrafeoStatus    grafeo_set_schema(GrafeoDatabase* db, const char* name);
GrafeoStatus    grafeo_reset_schema(GrafeoDatabase* db);
/* NULL when no schema is set; no error return: see "Error handling" above (closed: NULL). */
const char*     grafeo_current_schema(const GrafeoDatabase* db);

/* ---- Node CRUD ----------------------------------------------------------- */
/* A read returns a status only for a failure: GRAFEO_OK with *out NULL when the node or edge does not exist. */

uint64_t     grafeo_create_node(GrafeoDatabase* db, const char* labels_json, const char* properties_json);
GrafeoStatus grafeo_get_node(GrafeoDatabase* db, uint64_t id, GrafeoNode** out);
int32_t      grafeo_delete_node(GrafeoDatabase* db, uint64_t id);
int32_t      grafeo_detach_delete_node(GrafeoDatabase* db, uint64_t id);
GrafeoStatus grafeo_set_node_property(GrafeoDatabase* db, uint64_t id, const char* key, const char* value_json);
int32_t      grafeo_remove_node_property(GrafeoDatabase* db, uint64_t id, const char* key);
int32_t      grafeo_add_node_label(GrafeoDatabase* db, uint64_t id, const char* label);
int32_t      grafeo_remove_node_label(GrafeoDatabase* db, uint64_t id, const char* label);
/* *out_json: a JSON array to free with grafeo_free_string, NULL when the node does not exist. */
GrafeoStatus grafeo_get_node_labels(GrafeoDatabase* db, uint64_t id, char** out_json);

uint64_t    grafeo_node_id(const GrafeoNode* node);
const char* grafeo_node_labels_json(const GrafeoNode* node);
const char* grafeo_node_properties_json(const GrafeoNode* node);
void        grafeo_free_node(GrafeoNode* node);

/* ---- Edge CRUD ----------------------------------------------------------- */

uint64_t     grafeo_create_edge(GrafeoDatabase* db, uint64_t source_id, uint64_t target_id, const char* edge_type, const char* properties_json);
GrafeoStatus grafeo_get_edge(GrafeoDatabase* db, uint64_t id, GrafeoEdge** out);
int32_t      grafeo_delete_edge(GrafeoDatabase* db, uint64_t id);
GrafeoStatus grafeo_set_edge_property(GrafeoDatabase* db, uint64_t id, const char* key, const char* value_json);
int32_t      grafeo_remove_edge_property(GrafeoDatabase* db, uint64_t id, const char* key);

uint64_t    grafeo_edge_id(const GrafeoEdge* edge);
uint64_t    grafeo_edge_source_id(const GrafeoEdge* edge);
uint64_t    grafeo_edge_target_id(const GrafeoEdge* edge);
const char* grafeo_edge_type(const GrafeoEdge* edge);
const char* grafeo_edge_properties_json(const GrafeoEdge* edge);
void        grafeo_free_edge(GrafeoEdge* edge);

/* A node's edges without a query: neighbor i is reached through edge i. edge_types_json is NULL for every type,
 * else a JSON array of strings; GRAFEO_DIRECTION_BOTH lists a self-loop once. *out_neighbors and *out_edges hold
 * *out_count ids each (NULL when none); free each with grafeo_free_node_ids(ptr, *out_count). */
GrafeoStatus grafeo_get_node_edges(GrafeoDatabase* db, uint64_t node_id, GrafeoDirection direction,
                                   const char* edge_types_json, uint64_t** out_neighbors, uint64_t** out_edges,
                                   size_t* out_count);

/* ---- Property indexes ---------------------------------------------------- */

GrafeoStatus grafeo_create_property_index(GrafeoDatabase* db, const char* property);
int32_t      grafeo_drop_property_index(GrafeoDatabase* db, const char* property);
/* 1 if the index exists, 0 otherwise; no error return: see "Error handling" above (closed: 0). */
int32_t      grafeo_has_property_index(GrafeoDatabase* db, const char* property);
GrafeoStatus grafeo_find_nodes_by_property(GrafeoDatabase* db, const char* property, const char* value_json, uint64_t** out_ids, size_t* out_count);

/* ---- Graph projections ---------------------------------------------------- */

/* Return 1 (created / dropped), 0 (name taken / no such projection), -1 on error (grafeo_last_error). */
int32_t      grafeo_create_projection(GrafeoDatabase* db, const char* name, const char* const* node_labels, size_t num_labels, const char* const* edge_types, size_t num_types);
int32_t      grafeo_drop_projection(GrafeoDatabase* db, const char* name);
char*        grafeo_list_projections(GrafeoDatabase* db);   /* JSON array of names, NULL on error; free with grafeo_free_string */
void         grafeo_free_node_ids(uint64_t* ids, size_t count);

/* ---- Vector operations --------------------------------------------------- */

GrafeoStatus grafeo_create_vector_index(GrafeoDatabase* db, const char* label, const char* property, int32_t dimensions, const char* metric, int32_t m, int32_t ef_construction);
int32_t      grafeo_drop_vector_index(GrafeoDatabase* db, const char* label, const char* property);
GrafeoStatus grafeo_rebuild_vector_index(GrafeoDatabase* db, const char* label, const char* property);
GrafeoStatus grafeo_vector_search(GrafeoDatabase* db, const char* label, const char* property, const float* query, size_t query_len, size_t k, int32_t ef, uint64_t** out_ids, float** out_distances, size_t* out_count);
GrafeoStatus grafeo_mmr_search(GrafeoDatabase* db, const char* label, const char* property, const float* query, size_t query_len, size_t k, int32_t fetch_k, float lambda, int32_t ef, uint64_t** out_ids, float** out_distances, size_t* out_count);
/* Requires vector-index feature. *out_ids has *out_count entries; free with grafeo_free_node_ids(*out_ids, *out_count). */
GrafeoStatus grafeo_batch_create_nodes(GrafeoDatabase* db, const char* label, const char* property, const float* vectors, size_t vector_count, size_t dimensions, uint64_t** out_ids, size_t* out_count);
void         grafeo_free_vector_results(uint64_t* ids, float* distances, size_t count);

/* ---- Batch writes (one transaction each) ---- */

/* One node per object of rows_json (a JSON array of property objects), each with the labels of labels_json (a
 * JSON array of strings). Node ids in row order; free *out_ids with grafeo_free_node_ids(*out_ids, *out_count). */
GrafeoStatus grafeo_batch_create_nodes_with_props(GrafeoDatabase* db, const char* labels_json, const char* rows_json,
                                                  uint64_t** out_ids, size_t* out_count);
/* edges_json: JSON array of {"src": id, "dst": id, "type": "KNOWS", "properties": {...}} ("properties" optional).
 * Edge ids in input order; free *out_ids with grafeo_free_node_ids(*out_ids, *out_count). */
GrafeoStatus grafeo_batch_create_edges(GrafeoDatabase* db, const char* edges_json,
                                       uint64_t** out_ids, size_t* out_count);
/* Requires vector-index. queries: query_count * dimensions floats; ef 0 for the index default; filters_json NULL or
 * a JSON object of property equalities. *out_json: JSON array with one array per query of {"id", "distance"}
 * objects, nearest first; free with grafeo_free_string. */
GrafeoStatus grafeo_batch_vector_search(GrafeoDatabase* db, const char* label, const char* property,
                                        const float* queries, size_t query_count, size_t dimensions,
                                        size_t k, size_t ef, const char* filters_json, char** out_json);

/* ---- Upserts (one statement each; *out_json: {"created", "updated", "skipped", "skipped_rows"}, free with
 * grafeo_free_string) ----
 * Nodes: rows_json is a JSON array of property objects matched by the key and all labels of labels_json;
 * options_json NULL or {"key": "id", "replace": false}. Edges: rows name their endpoints in the source and target
 * fields; options_json NULL or {"key", "endpoint_key", "endpoint_labels", "src_field", "dst_field", "replace"}. */
GrafeoStatus grafeo_upsert_nodes(GrafeoDatabase* db, const char* labels_json, const char* rows_json,
                                 const char* options_json, char** out_json);
GrafeoStatus grafeo_upsert_edges(GrafeoDatabase* db, const char* edge_type, const char* rows_json,
                                 const char* options_json, char** out_json);

/* ---- Graph handles: one named graph without switching the current graph ----
 * grafeo_graph returns NULL when the graph does not exist; each call fails once it was dropped. The functions
 * work as their database counterparts. */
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

/* ---- Time travel: reads of the database as it was at an earlier epoch or time ----
 * A point is a kind and a value: GRAFEO_POINT_EPOCH with an epoch, GRAFEO_POINT_TIME with milliseconds since 1970
 * (UTC), GRAFEO_POINT_AGO with milliseconds before now. A point before the history the database keeps fails ("not
 * retained"); grafeo_open_with_history sets how much it keeps (GRAFEO_HISTORY_DURATION: duration_ms before now; a
 * NULL path opens an in-memory database; a database file stores the setting). A view keeps the history it reads
 * until grafeo_free_as_of; a query that writes through it is refused. grafeo_as_of_get_node and _get_edge give
 * the node or edge as it was (GRAFEO_OK with *out NULL when it did not exist then), and _get_node_property a value
 * as JSON (*out_json NULL when there was none; free with grafeo_free_string). */
#define GRAFEO_POINT_EPOCH 0
#define GRAFEO_POINT_TIME  1
#define GRAFEO_POINT_AGO   2
#define GRAFEO_HISTORY_OFF      0
#define GRAFEO_HISTORY_FOREVER  1
#define GRAFEO_HISTORY_DURATION 2
GrafeoDatabase* grafeo_open_with_history(const char* path, int32_t history_kind, uint64_t duration_ms);
/* No error return: see "Error handling" above (closed: 0). */
uint64_t        grafeo_current_epoch(GrafeoDatabase* db);
GrafeoStatus    grafeo_epoch_as_of(GrafeoDatabase* db, int32_t point_kind, int64_t point_value, uint64_t* epoch_out);
GrafeoResult*   grafeo_execute_as_of(GrafeoDatabase* db, const char* query, const char* params_json, int32_t point_kind, int64_t point_value);
GrafeoAsOf*     grafeo_as_of(GrafeoDatabase* db, int32_t point_kind, int64_t point_value);
/* No error return: see "Error handling" above (closed: 0). */
uint64_t        grafeo_as_of_epoch(const GrafeoAsOf* view);
GrafeoResult*   grafeo_as_of_execute(const GrafeoAsOf* view, const char* query, const char* params_json);
GrafeoStatus    grafeo_as_of_get_node(const GrafeoAsOf* view, uint64_t id, GrafeoNode** out);
GrafeoStatus    grafeo_as_of_get_edge(const GrafeoAsOf* view, uint64_t id, GrafeoEdge** out);
/* *out_json: the value as JSON to free with grafeo_free_string, NULL when the node or property did not exist then. */
GrafeoStatus    grafeo_as_of_get_node_property(const GrafeoAsOf* view, uint64_t id, const char* key, char** out_json);
void            grafeo_free_as_of(GrafeoAsOf* view);

/* ---- Change data capture (requires cdc; JSON arrays of events, NULL on error, free with grafeo_free_string) ----
 * Each event: entity_id, entity_type ("node"/"edge"), graph, kind ("create"/"update"/"delete"), epoch, timestamp,
 * before, after, labels, before_labels, edge_type, src_id, dst_id, deleted_with. */
char*        grafeo_node_history(GrafeoDatabase* db, uint64_t id);
char*        grafeo_edge_history(GrafeoDatabase* db, uint64_t id);
char*        grafeo_node_history_since(GrafeoDatabase* db, uint64_t id, uint64_t since_epoch);
char*        grafeo_changes_between(GrafeoDatabase* db, uint64_t start_epoch, uint64_t end_epoch);

/* ---- Statistics ---------------------------------------------------------- */

GrafeoStatus grafeo_node_count(GrafeoDatabase* db, size_t* out_count);
GrafeoStatus grafeo_edge_count(GrafeoDatabase* db, size_t* out_count);

/* ---- Sessions (0.6.2+) --------------------------------------------------- */
/* A session's flags bind every statement run through it: auto-commit ones,
 * its transactions (used and freed as those of grafeo_begin_transaction) and
 * its streams. The flags are independent: a read-only session keeps file
 * access unless GRAFEO_SESSION_NO_EXTERNAL_ACCESS is set too. 0 runs as
 * grafeo_execute does. An external-access refusal is the permission-denied
 * error (GQLSTATUS class 42) and names external access. */

#define GRAFEO_SESSION_READ_ONLY           1u  /* refuses writes */
#define GRAFEO_SESSION_NO_EXTERNAL_ACCESS  2u  /* refuses LOAD DATA, LOAD CSV, the load procedures, SPARQL LOAD */

/* Opens a session. NULL, with the error set, for a NULL database or a flag
 * bit no GRAFEO_SESSION_* names (never ignored). Free with grafeo_free_session. */
GrafeoSession*     grafeo_session_open(GrafeoDatabase* db, uint32_t flags);
GrafeoResult*      grafeo_session_execute(GrafeoSession* session, const char* query);
GrafeoResult*      grafeo_session_execute_with_params(GrafeoSession* session, const char* query, const char* params_json);
/* Execute in a specific language on the session; params_json may be NULL. */
GrafeoResult*      grafeo_session_execute_language(GrafeoSession* session, const char* language, const char* query, const char* params_json);
GrafeoTransaction* grafeo_session_begin_transaction(GrafeoSession* session);
GrafeoStream*      grafeo_session_stream_open(GrafeoSession* session, const char* query);
/* Closes the session: its statements fail from now on; other sessions and the
 * database are unaffected. GRAFEO_ERROR_NULL_POINTER for NULL. */
GrafeoStatus       grafeo_session_close(GrafeoSession* session);
/* Frees a session (closing it first). Safe to call on NULL. */
void               grafeo_free_session(GrafeoSession* session);

/* ---- Transactions -------------------------------------------------------- */

GrafeoTransaction* grafeo_begin_transaction(GrafeoDatabase* db);
GrafeoTransaction* grafeo_begin_transaction_with_isolation(GrafeoDatabase* db, GrafeoIsolationLevel isolation);
GrafeoResult*      grafeo_transaction_execute(GrafeoTransaction* tx, const char* query);
GrafeoResult*      grafeo_transaction_execute_with_params(GrafeoTransaction* tx, const char* query, const char* params_json);
/* Execute in a specific language within a transaction; params_json may be NULL. */
GrafeoResult*      grafeo_transaction_execute_language(GrafeoTransaction* tx, const char* language, const char* query, const char* params_json);
GrafeoStatus       grafeo_commit(GrafeoTransaction* tx);
GrafeoStatus       grafeo_rollback(GrafeoTransaction* tx);
void               grafeo_free_transaction(GrafeoTransaction* tx);

/* ---- Admin --------------------------------------------------------------- */

char*        grafeo_info(GrafeoDatabase* db);
/* The memory report as JSON: total_bytes, limit_bytes, query_limit_bytes, the
   parts, and spill (limit_bytes null for no limit). Free with grafeo_free_string. */
char*        grafeo_memory_usage_json(GrafeoDatabase* db);
/* What the open had to say, as a JSON list of {code, message, context}:
   MEMORY_LIMIT_PASSED (the file's data and a replayed WAL pass the memory
   limit; what reads load stays until close), MEMORY_DETECTION_FALLBACK, GRAPH_TYPE_NOT_BOUND,
   DELETED_EDGES_LEFT_OUT (a file of 0.6.3 or earlier held deleted edges in
   part, and the open repaired them), DAMAGED_STATISTICS (counts or value
   ranges in the file are damaged; the data is whole), UNREADABLE_CURSOR (a
   salvaging open could not read a cursor of the WAL; the log moved past
   it). Free with grafeo_free_string. */
char*        grafeo_open_warnings(GrafeoDatabase* db);
/* Needs the `storage` feature (in the default and `full` builds). */
GrafeoStatus grafeo_save(GrafeoDatabase* db, const char* path);
GrafeoStatus grafeo_wal_checkpoint(GrafeoDatabase* db);
/* Automatic checkpoints: every interval_ms milliseconds and once the WAL holds
 * wal_bytes bytes since the last checkpoint; 0 turns a trigger off. */
GrafeoStatus grafeo_set_checkpoint_triggers(GrafeoDatabase* db, uint64_t interval_ms, uint64_t wal_bytes);
/* How the automatic checkpoints fare, as JSON. Free with grafeo_free_string. */
char*        grafeo_checkpoint_status(GrafeoDatabase* db);
GrafeoStatus grafeo_compact(GrafeoDatabase* db);
/* Clear all cached query plans: the next statements are parsed and planned
 * again. DDL clears them by itself. */
GrafeoStatus grafeo_clear_plan_cache(GrafeoDatabase* db);

/* ---- Backup and restore -------------------------------------------------- */
/* Need the `storage` feature (in the default and `full` builds). */

/* A full backup of the database into backup_dir. */
GrafeoStatus grafeo_backup_full(GrafeoDatabase* db, const char* backup_dir);
/* An incremental backup into backup_dir: the WAL records since the last backup. */
GrafeoStatus grafeo_backup_incremental(GrafeoDatabase* db, const char* backup_dir);
/* Release the backup cursor: the next backup must be a full one, and
 * checkpoints then keep only the WAL a reopen needs. Writes 1 to
 * *out_released when there was a cursor to release, 0 when there was none
 * (out_released may be NULL). */
GrafeoStatus grafeo_release_backup_cursor(GrafeoDatabase* db, int32_t* out_released);
/* Restore the database at epoch from the backup chain in backup_dir into a new
 * database file at output_path. An epoch past the end of the chain restores
 * the latest state the chain holds. */
GrafeoStatus grafeo_restore_to_epoch(const char* backup_dir, uint64_t epoch, const char* output_path);

/* ---- Memory management --------------------------------------------------- */

void grafeo_free_string(char* s);

#ifdef __cplusplus
}
#endif

#endif /* GRAFEO_H */
