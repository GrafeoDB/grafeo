---
title: Memory Management
description: Memory allocation and management.
tags:
  - architecture
  - memory
---

# Memory Management

Grafeo manages memory through a unified buffer manager, arena allocators for query execution and transparent spill-to-disk for large operations.

## Buffer Manager

The buffer manager controls a single memory budget shared across all operations. By default it claims 75% of the memory the process may use: the smaller of the machine's memory and any limit set on the process from outside (a cgroup level on Linux, at the process's own cgroup or any parent; a job object on Windows). When neither can be read the figure is 1 GiB, a 768 MiB budget, and the open logs a warning. In the browser (WebAssembly) the figure is a fixed 1 GiB by design, a 768 MiB budget, with no warning: a tab's real ceiling depends on the browser and the device. `Config::with_memory_fraction` takes another share of the same figure, detected at each open and never stored in the file. `Config::with_memory_limit` sets bytes: a database file stores the limit given when it is created, or later through `set_stored_config`; a limit given at a later open applies to that open only.

### What the limit counts

The memory limit bounds what the database's own structures hold: the store's tables, columns and versions, its indexes, the RDF store, the change data capture log, open transactions' change sets and conflict sets, and the queries' operator buffers. Each counts the capacity it allocates, as it grows. The process uses more than that: the allocator's own bookkeeping and the free space it keeps, whole pages where the structures use part of one, and memory the database does not account for (thread stacks, the plan and query caches, the language runtime of a binding). Measured on Linux against the process's private memory (`Private_Clean + Private_Dirty` in `/proc/self/smaps_rollup`), the counted bytes were 72% of the growth for 100,000 nodes with eight integer properties, and 76% for 10,000 nodes with a 384-dimension vector and its index. So a process holding a database at a limit L grows to about 1.4 times L (1 / 0.72; 1.3 times in the vector case), roughly 40% more than the limit: leave that margin when choosing it. To keep the process under 4 GiB, for example, set a limit of about 2.5 GiB, which keeps some room beside that margin.

Two short peaks come on top of that. In a database with a write-ahead log or change data capture, a bulk write (the CSV loads `load_nodes_csv` and `load_edges_csv`, and the batch calls such as `batch_create_nodes_with_props` and `batch_create_edges`) keeps the rows of each call for them until its transaction ends; they count against the memory limit as the call writes, and a call that does not fit with them fails with `GRAFEO-S001` and changes nothing. Loading a social network dataset that takes 42.7 MiB once loaded peaked 40.5 MiB higher with a database file than the same load in memory. That peak grows with the rows of one call, so loading a large file in parts lowers it (16.2 MiB higher with each file loaded in two calls). A checkpoint's working memory is not counted against the memory limit: for that dataset, a checkpoint needed about 0.7 times the live data (29.5 MiB) while it wrote the row groups, and freed it at the end. On Linux, glibc's allocator keeps the pages it frees: after the load and the first checkpoint the process stayed about twice as large as with the same data in memory (104 MiB against 59 MiB, and 983 MiB against 457 MiB with ten times the data), until `malloc_trim` gave most of it back. On Windows it ended about 6% larger for that dataset.

The versions that commits replace stay while an open transaction can still read them. The [snapshot retention limit](../../operate/transactions.md#the-snapshot-retention-limit) bounds how many bytes one transaction's snapshot keeps: a quarter of the memory limit by default, after which the transaction fails with `GRAFEO-T012` and is rolled back.

At the limit, a statement that needs more memory than the database can free (by evicting or spilling what it can) fails with `GRAFEO-S001` and changes nothing; reads keep working, apart from the reads of a file larger than the limit (see below). A database whose data passes the limit at the open still opens, and `open_warnings()` reports `MEMORY_LIMIT_PASSED`: one that holds the limit or more once open (a write-ahead log to replay, or a file it had to read whole, such as one last written before 0.6.4), and one whose file holds more than the limit leaves room for (what memory holds and the parts still on disk together pass it). Writes that need memory fail until the limit is raised.

### What memory holds of the file

An open does not read a database file whole: each part of the graph is read by the first query that needs it (see [Persistent Storage](../../operate/persistence/persistent.md)). What a query reads from the file stays in memory until the database closes. A file larger than the memory limit can therefore be read only until memory reaches the limit; from then on, statements that need memory fail with `GRAFEO-S001`, reads among them, until the limit is raised or the database is closed and opened again. `memory_usage()` reports the store's part in two figures. `store.clean_bytes` counts the rows, columns, labels and adjacency in memory that the file holds too; `store.pinned_bytes` counts those only memory holds: changed since the last checkpoint, or kept for a running reader, and all of them in a database without a file. Indexes, names and the tables of row groups are in neither, so the two do not add up to the total. With a database file, `memory_usage()` takes longer the larger the database is: about 3 µs at 2 million nodes.

Memory is tracked across four regions that share the unified budget:

| Region | Contents |
| ------ | -------- |
| GraphStorage | Nodes, edges, properties, adjacency lists |
| IndexBuffers | Hash, trie, text and vector indexes |
| ExecutionBuffers | DataChunks, hash tables, sort buffers |
| SpillStaging | Staging area for operators under memory pressure |

### Pressure Levels

The buffer manager responds to memory pressure in stages:

| Level | Threshold | Action |
| ----- | --------- | ------ |
| Normal | < 70% | No action |
| Moderate | 70-85% | Proactive eviction of cold data |
| High | 85-<100% | Aggressive eviction, trigger spilling |
| Critical | 100% | Refuse what does not fit after eviction (`GRAFEO-S001`) |

Eviction follows LRU (Least Recently Used) with priority hints: cached results are evicted first, then intermediate results, then active operator state.

## Arena Allocators

Query execution allocates many short-lived objects (intermediate tuples, hash table entries, sort buffers) that all share the same lifetime: the query. Arenas let these allocate with a simple pointer bump and deallocate in one bulk reset at query end, avoiding per-object free overhead and heap fragmentation.

```text
Arena:
├── Chunk 1 (1MB): [allocated][allocated][free...]
├── Chunk 2 (1MB): [allocated][free.............]
└── Chunk 3 (1MB): [free......................]

Allocation: Bump pointer in current chunk
Deallocation: Reset entire arena at once
```

```rust
use grafeo_common::memory::Arena;
use grafeo_common::types::EpochId;

let arena = Arena::new(EpochId::INITIAL).unwrap();

// Allocate within arena
let data = arena.alloc_value(node).unwrap();
let more = arena.alloc_slice(&values).unwrap();
```

## Spill to Disk

Large operations can spill to disk when memory is exhausted. Spilling is triggered automatically when the buffer manager reaches High or Critical pressure levels.

| Operator | Spill Strategy |
| -------- | -------------- |
| Aggregate | Partition by group key, spill the largest partitions |
| Sort | Write each full buffer to disk as a sorted run, then merge the runs a chunk at a time within the statement's memory: up to 16 runs at once, more in extra passes, fewer when the cap is tight |

### Per-statement memory

One statement's operators share one cap, the query memory limit (`Config::with_query_memory_limit`, never above the memory limit, which it is by default). Every operator that reads its whole input before it returns rows takes its memory from that cap and from the memory limit, a chunk or a hash table resize at a time: sorts and groupings, hash joins' build sides, distincts, set operations (`EXCEPT`, `INTERSECT`) and the operators that read a write's input whole. The result counts too, while the statement produces it: its rows take a grant as they are added, and the grant goes back when the query returns, so results a program holds count against no limit. A result larger than the query memory limit (the memory limit when none is set) fails with `GRAFEO-S001`; a read of a database at its limit answers whenever its result fits, and a streamed result (`execute_streaming`, GQL) holds no rows, so its rows count against neither, while its operators take their memory from the same cap. A SPARQL result has no stream, so a higher limit is the only way to read one larger than the limit. At the cap a sort (GQL or SPARQL) spills first (with a spill path) and merges its runs within the same cap; a grouping (whose spilled groups count too) and the others fail with `GRAFEO-S001` naming the bound that refused (the query memory limit, or the memory limit, which is also the cap when no query memory limit is set), and the statement changes nothing. A SPARQL `ORDER BY ... LIMIT` keeps only its top rows. Path searches also have their own budget, `Config::with_path_search_budget`: by default a quarter of the memory limit and at most 256 MiB, never above the memory limit. A search counts everything it holds (the nodes it visits, its queues and the paths it keeps) against that budget and, as a grant, against the query memory limit and the memory limit, so whichever it reaches first fails it with `GRAFEO-S001` naming that bound (before 0.6.4 a shortest-path search counted only the paths it kept). The work of a statement's path searches is bounded apart from their memory: together they may make at most `Config::with_path_expansion_limit` path expansions (100 million by default; an edge read to extend a path, or a node or edge copied out of one into a row), and past it the statement fails with `GRAFEO-Q009`. Builds without spilling (the `edge` profile and WebAssembly) take the same grants: nothing spills there, so a sort refuses at the cap too (before 0.6.4 they took none, and the query memory limit was not enforced there).

The in-memory change log of change data capture has a bound of its own,
`Config::with_cdc_memory_limit`: by default a sixteenth of the memory limit,
never above it. When the log passes the bound, its oldest whole commits are
dropped until it is at or below three quarters of the bound; the newest commit
is always kept. The eviction cycle still prunes it first under pressure, before
the indexes and the graph data, and may take the newest commit then.

Under memory pressure, embedding columns spill by row group, and each graph's newest row group keeps its column in memory, since new rows go there. After an explicit spill (`TierOverride::ForceDisk` through `Config::with_section_tier`, or a spill asked for by name) the newest group is on disk too, and a write into it reads its column back into memory first, so at the memory limit it can be refused until a later release, which writes such rows without reading the spilled part back ([#713](https://github.com/GrafeoDB/grafeo/issues/713)).

### Configuration

```rust
use grafeo_engine::Config;

let config = Config::default()
    .with_memory_limit(4 * 1024 * 1024 * 1024)  // 4 GB explicit limit
    .with_spill_path("/tmp/grafeo-spill");       // Directory for spill files

let db = GrafeoDB::with_config(config);
```
