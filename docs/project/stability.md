---
title: API Stability
description: Which Grafeo APIs are stable, which are experimental, and what each level promises.
tags:
  - reference
---

# API Stability

Every public API of Grafeo is at one of two levels: **Stable** or **Experimental**. Stable is the default. An API
is experimental only when its documentation says so.

| Level | What may change | When | How you hear about it |
| --- | --- | --- | --- |
| **Stable** | Nothing that breaks code written against it: a signature, a behavior, a result shape | Only in a minor release (`0.6` to `0.7`), and a removal or rename only after a deprecation in an earlier release | A **Breaking** entry in the [CHANGELOG](changelog.md), the [upgrade guide](../get-started/upgrading/index.md) of that release, and `#[deprecated]` (or the binding's own deprecation warning) from the release that deprecates it |
| **Experimental** | Anything, including removal | In any release, patch releases included | An entry under **Changed** in the [CHANGELOG](changelog.md) |

A stable API still grows within a minor version: a patch release can add a setting, a field to a result type, or a
key to a dict or object a binding returns (see [Versioning](versioning.md#the-stable-surface)).

If you depend on an experimental API, pin the exact version (`grafeo = "=0.6.4"`, `grafeo==0.6.4`) and read the
CHANGELOG before you upgrade.

## Where the Levels Are Marked

The table under [Experimental APIs](#experimental-apis) is the list: a check in CI compares it with the
`# Stability: Experimental` sections of the Rust code both ways, so neither can name an item the other lacks.

- **Rust**: the documentation of the `grafeo` crate and of each module it re-exports says *Stable unless marked*.
  An experimental item has a `# Stability: Experimental` section in its documentation. A deprecated item carries
  `#[deprecated]`, which names its replacement, so the compiler warns where you use it.
- **Bindings** (Python, Node.js, WebAssembly, C, C#, Dart, Go): a binding call has the level of the Rust call it
  wraps. A call that only a binding has is stable once released. An experimental call says so in its docstring,
  JSDoc or header comment.
- **The command line tool and the database file format** are stable. The file format changes only in a minor
  release, which migrates a database on its first read-write open (see
  [Versioning](versioning.md#database-files)).

The implementation crates (`grafeo-common`, `grafeo-core`, `grafeo-storage`, `grafeo-adapters` and
`grafeo-engine`) have no levels: their APIs may change in any release. Depend on `grafeo` instead.

## Experimental APIs

| API | Why it is experimental |
| --- | --- |
| Streaming results: `Session::execute_streaming`, `Session::execute_streaming_owned` and `GrafeoDB::execute_streaming` with `ResultStream`, `OwnedResultStream`, `RowIterator` and `OwnedRowIterator`; Python `execute_lazy()` and `ResultStream`; Node.js `executeStream()` and `ResultStream` | New in 0.5.40 (`execute_streaming_owned` in 0.6.2); the iterator and its lifetime rules may still change |
| The numbers `memory_usage()` reports: the fields of `MemoryUsage` and its parts (the `grafeo::memory_usage` module), and what each one counts | Memory accounting follows the storage engine, which changes within 0.6. The types are `#[non_exhaustive]`, so a field can be added; what a field counts can change too. The call `memory_usage()` itself is stable |
| `Session::statement_writes`: whether a statement writes, without running it | New in 0.6.0; which statements count as writes may be refined |
| File import from Rust: `import::import_nodes` and `ImportFormat` (the Python `import_csv` and `import_jsonl`, the Node.js `importCsv` and `importJsonl` and the CLI `grafeo import csv` and `grafeo import jsonl` that run it are stable) | New in 0.6.0; formats and options may be added |
| The RDF loader: `GrafeoDB::load_rdf`, `GrafeoDB::load_rdf_into`, `GrafeoDB::load_rdf_text`, `grafeo::database::RdfFormat` and the Python `load_rdf` and `load_rdf_text` | New in 0.6.1; formats (N-Quads, RDF/XML) and options may be added |
| RDF triples by value: `Session::insert_triples`, `Session::delete_triples`, `Session::insert_rdf_quads`, `Session::contains_rdf_quad` and the types of `grafeo::rdf` | New in 0.6.4 (`insert_rdf_quads` and `contains_rdf_quad` in 0.6.6); the term and triple types may change with the RDF store |
| Procedures of one's own: `Config::with_procedure`, the `Procedure` trait and the module `grafeo::procedures` | New in 0.6.4; the registration and the types may change in a 0.6.x release |
| The native loader: the module `grafeo::loader` (its load descriptions and report), `GrafeoDB::load_nodes_csv`, `GrafeoDB::load_edges_csv`, `Session::load_nodes_csv` and `Session::load_edges_csv`, the Python `load_nodes_csv` and `load_edges_csv`, and the `grafeo.load_nodes_csv` and `grafeo.load_edges_csv` procedures | New in 0.6.1; formats (Parquet, JSON Lines), sources (bytes) and options may be added |
| Query warnings: `QueryResult::warnings` and the warnings it holds, the streams' `warnings()`, the Python, Node.js, C#, Dart and Go `warnings`, the WASM `warnings` key, the C `grafeo_result_warning_*` and `grafeo_stream_warning_*` calls and the CLI's `warning <code>:` lines | New in 0.6.2; new warnings and kinds may be added in any release, and a warning's message may change. Its code never changes, and a removed warning's code is never reused |
| Cell types: `QueryResult::cell_type`, `QueryResult::cell_types` and `CellTypes`, the Python `cell_type`, the Node.js `cellType`, the WASM `cellTypes` key and the C `grafeo_result_types_json` | New in 0.6.4: they say where the nodes and edges of a result are until node and edge values have types of their own; the names of the types may still change |
| The Python temporal types `grafeo.Time`, `grafeo.Duration`, `grafeo.Date`, `grafeo.Timestamp` and `grafeo.ZonedDateTime`, returned where Python's own type would lose data | New in 0.6.4: their names and attributes may change; values that Python's own types hold exactly keep those types |
| Points: the Rust types `Point`, `Crs` and `PointError` (what a value's point variant holds), `grafeo.Point` in Python and Go, the C# and Dart point types, and the `$point` object in C, Node.js and WebAssembly | New in 0.6.4: the names and attributes may change |
| The point functions `point`, `distance` and `withinBBox` (in Cypher also `point.distance` and `point.withinBBox`) and the components of a point (`p.latitude`) | New in 0.6.4: ISO GQL has no points, so the names, the rules and the sphere the distance is computed on may change |
| The operator tree of a `PROFILE` statement: `QueryResult::profile`, `QueryProfile` and `OperatorProfile`, the Python and Node.js `profile` and the WASM `profile` key | New in 0.6.0; its operators and fields may still change |
| A store of one's own: `GrafeoDB::with_store` and `GrafeoDB::with_read_store`, implementing `GraphStore` or `GraphBackend`, and the `store::conformance` suite that checks an implementation | The write contract is new in 0.6.0, and no backend outside Grafeo has run it yet: a required method may be added within 0.6.x. Calling the traits is stable |
| The durable change feed: `GrafeoDB::read_cdc_feed`, `GrafeoDB::acknowledge_cdc_feed`, `CdcPosition` and `CdcBatch` | New in 0.6.4; the calls and the position's token may change in a patch release until the feed is stable |
| `GrafeoDB::store()`: the built-in row-group store itself | For admin work; the row-group store's own methods follow the storage engine. Deprecated since 0.6.1 and removed in 0.7.0: write through a session or the direct API, read through `snapshot()` |

## Stable APIs

Everything else on the public surface is stable, among others:

- `GrafeoDB` and `Session`: opening and creating databases, queries in every supported language, parameters,
  transactions, the direct read and write API, batches, upserts, graph handles, schemas and named graphs
- `Config` with its constructors and `with_*` methods, and the option types it takes
- `QueryResult`, `Value`, `NodeId` and `EdgeId`
- `Error` and its codes (`GRAFEO-...` codes and GQLSTATUS values)
- indexes and search (property, vector, text and hybrid), backup and restore, checkpoints, `compact()`
- the `auth`, `admin` and `cdc` modules: identities and roles, statistics and validation, change data capture
  events
- reading through the store contract: calling the `GraphStore` and `GraphBackend` traits (`grafeo::store`), and
  `Snapshot` with the methods that give one (`GrafeoDB::snapshot()`, `GraphHandle::snapshot()`,
  `AsOfView::snapshot()`, `GrafeoDB::projection()`)

## The Promise for 0.7 and 1.0

**0.7** is the next release that may break stable APIs. It removes what 0.6.x deprecated (each deprecation names its
replacement and says "removed in 0.7.0"), and it no longer opens 0.5.x databases: open each one for writing with
0.6 first, which migrates it. It also changes the database file format once: a 0.6 database is migrated the first
time 0.7 opens it for writing, with a copy of the old file kept. Its upgrade guide lists every breaking change with
the code to change.

**1.0** keeps these two levels and moves the rules up one level: stable APIs then break only in a major release
(`1.x` to `2.0`), and a minor release (`1.1`) only adds and deprecates. Experimental APIs stay exempt until they are
promoted, which the CHANGELOG announces.
