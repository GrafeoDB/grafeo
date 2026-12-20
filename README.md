<picture>
  <source media="(max-width: 556px) and (prefers-color-scheme: dark), (min-width: 768px) and (max-width: 844px) and (prefers-color-scheme: dark)" srcset=".github/readme/header-narrow-dark.svg">
  <source media="(max-width: 556px), (min-width: 768px) and (max-width: 844px)" srcset=".github/readme/header-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/header-dark.svg">
  <img alt="Grafeo: The embeddable graph database, written in Rust." src=".github/readme/header-light.svg" width="100%">
</picture>

[![CI](https://github.com/GrafeoDB/grafeo/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/GrafeoDB/grafeo/actions/workflows/ci.yml?query=branch%3Amain+event%3Apush)
[![docs](https://github.com/GrafeoDB/grafeo/actions/workflows/docs.yml/badge.svg?branch=main&event=push)](https://docs.grafeo.dev/)
[![codecov](https://codecov.io/gh/GrafeoDB/grafeo/graph/badge.svg)](https://codecov.io/gh/GrafeoDB/grafeo)
[![CodSpeed Badge](https://img.shields.io/endpoint?url=https://codspeed.io/badge.json)](https://codspeed.io/GrafeoDB/grafeo?utm_source=badge)
[![Crates.io](https://img.shields.io/crates/v/grafeo.svg?color=00ADD8)](https://crates.io/crates/grafeo)
[![PyPI](https://img.shields.io/pypi/v/grafeo.svg?color=00ADD8)](https://pypi.org/project/grafeo/)
[![npm](https://img.shields.io/npm/v/@grafeo-db/js.svg?color=00ADD8)](https://www.npmjs.com/package/@grafeo-db/js)
[![wasm](https://img.shields.io/npm/v/@grafeo-db/wasm.svg?label=wasm&color=00ADD8)](https://www.npmjs.com/package/@grafeo-db/wasm)
[![NuGet](https://img.shields.io/nuget/v/Grafeo.svg?color=00ADD8)](https://www.nuget.org/packages/Grafeo)
[![pub.dev](https://img.shields.io/pub/v/grafeo.svg?color=00ADD8)](https://pub.dev/packages/grafeo)
[![Go](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fproxy.golang.org%2Fgithub.com%2F!grafe!o!d!b%2Fgrafeo%2Fcrates%2Fbindings%2Fgo%2F%40latest&query=%24.Version&label=go&color=00ADD8&logo=go&logoColor=white)](https://pkg.go.dev/github.com/GrafeoDB/grafeo/crates/bindings/go)
[![Web](https://img.shields.io/npm/v/@grafeo-db/web.svg?label=web&color=7c4dff)](https://www.npmjs.com/package/@grafeo-db/web)
[![Server](https://img.shields.io/github/v/release/GrafeoDB/grafeo-server?label=server&color=7c4dff)](https://github.com/GrafeoDB/grafeo-server)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![MSRV](https://img.shields.io/badge/MSRV-1.100.0-blue)](https://www.rust-lang.org)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org)
[![Discord](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white)](https://discord.gg/nqU6RUVaxW)

Grafeo is a graph database built in Rust from the ground up for speed and efficient memory use. It runs embedded as a library or as a standalone server, with in-memory or persistent storage and full ACID transactions.

In [graph-bench](https://github.com/GrafeoDB/graph-bench) (which includes workloads inspired by the [LDBC Social Network Benchmark](https://ldbcouncil.org/benchmarks/snb/)), Grafeo answers every benchmark it supports correctly and is among the fastest embedded graph databases; see the [per-category results](https://github.com/GrafeoDB/graph-bench/blob/main/docs/results.md).

[![The Grafeo Playground: a social network graph next to the GQL query that returns it](docs/assets/playground.png)](https://playground.grafeo.dev)

Grafeo supports both **Labeled Property Graph (LPG)** and **Resource Description Framework (RDF)** data models and all major query languages.

<details>
<summary><strong>Features</strong></summary>

### Core Capabilities

- **Dual data model support**: LPG and RDF with optimized storage for each
- **Multi-language queries**: GQL, Cypher, Gremlin, GraphQL, SPARQL and SQL/PGQ
- Embeddable with zero external dependencies: no JVM, no Docker, no external processes
- **Multi-language bindings**: Python (PyO3), Node.js/TypeScript (napi-rs), Go (CGO), C (FFI), C# (.NET 10 P/Invoke), Dart (dart:ffi), WebAssembly (wasm-bindgen)
- In-memory and persistent storage modes
- MVCC transactions with snapshot isolation

### Query Languages

- **GQL** (ISO/IEC 39075) with Unicode identifiers per spec
- **Cypher** (openCypher 9.0)
- **Gremlin** (Apache TinkerPop)
- **GraphQL**
- **SPARQL** (W3C 1.1) with SHACL validation and Ring Index WCOJ planner
- **SQL/PGQ** (SQL:2023)
- **EXPLAIN / EXPLAIN ANALYZE** across all six languages

### Vector Search & AI

- **Vector as a first-class type**: `Value::Vector(Arc<[f32]>)` stored alongside graph data
- **HNSW index**: O(log n) approximate nearest neighbor search with tunable recall
- **Distance functions**: Cosine, Euclidean, Dot Product, Manhattan (SIMD-accelerated: AVX2, SSE, NEON)
- **Vector quantization**: Scalar (f32 to u8), Binary (1-bit) and Product Quantization (8-32x compression)
- **BM25 text search**: Full-text inverted index with Unicode tokenizer and stop word removal
- **Hybrid search**: Combined text + vector search with Reciprocal Rank Fusion (RRF) or weighted fusion
- **Change data capture**: Before/after property snapshots for audit trails and history tracking
- **Hybrid graph+vector queries**: Combine graph traversals with vector similarity in GQL and SPARQL
- **Memory-mapped storage**: Disk-backed vectors with LRU cache for large datasets
- **Batch operations**: Parallel multi-query search via rayon

### Performance Features

- **Push-based vectorized execution** with adaptive chunk sizing; each query runs on one thread (parallel query execution is planned)
- **Columnar storage** with dictionary, delta and RLE compression
- **Cost-based optimizer** with DPccp join ordering and histograms
- **Zone maps** for intelligent data skipping (including vector zone maps)
- **Transparent spilling** for out-of-core processing
- **Streaming execution** for large result sets without buffering
- **Bloom filters** for efficient membership tests
- **Writable layered compact store**: columnar base with mutable overlay, `recompact()` to merge

### Security

- **Encryption at rest** (`encryption` feature): AES-256-GCM for WAL records and `.grafeo` sections, password-based (Argon2id) or raw-key setup
- **Role-based access control**: `Admin`, `ReadWrite`, `ReadOnly` roles enforced across all six query languages
- **Per-graph access grants**: scope an identity's access to specific named graphs
- **SHACL validation** (`shacl` feature): W3C Shapes Constraint Language with all 28 Core constraint types and SHACL-SPARQL
- **Resource limits**: query timeouts, property size caps, HNSW `max_elements` bound

### Operations & Observability

- **Incremental backup and point-in-time recovery**: `backup_full`, `backup_incremental`, `restore_to_epoch`
- **Prometheus metrics** (`metrics` feature): query, transaction, session, cache, and GC counters with text export
- **Change data capture**: before/after property snapshots with epoch-bounded retention
- **Tracing** (`tracing` feature): opt-in observability spans and events
- **Bulk export**: Arrow IPC, Polars, pandas, GEXF (Gephi), GraphML (Cytoscape, yEd, NetworkX)
- **Bulk import**: CSV, JSONL, TSV, Matrix Market (MMIO), Turtle, N-Triples with streaming loaders

</details>

<details>
<summary><strong>Benchmarks</strong></summary>

Measured with [graph-bench](https://github.com/GrafeoDB/graph-bench), which includes workloads inspired by the [LDBC Social Network Benchmark](https://ldbcouncil.org/benchmarks/snb/). These are not official LDBC Benchmark results (see [disclaimer](https://github.com/GrafeoDB/graph-bench#ldbc-disclaimer)).

<!-- graph-bench:start -->
**graph-bench** · Grafeo 0.6.4 (69c0dba) · AMD Ryzen 7 7800X3D 8-Core Processor, 8 cores, 16 threads, Windows-11-10.0.26200-SP0 · 2026-12-19 · 10 embedded databases

| Category | DBs | Grafeo fastest | Grafeo median rank |
|---|---|---|---|
| Startup | 8 | 0 / 1 | 2 |
| Load | 9 | 0 / 3 | 2 |
| Scans | 8 | 6 / 15 | 2 |
| Hops | 7 | 6 / 9 | 1 |
| Pattern matching | 7 | 13 / 17 | 1 |
| Complex queries | 7 | 1 / 9 | 2 |
| Algorithms | 7 | 2 / 3 | 1 |
| RDF/SPARQL | 2 | 0 / 3 | 2 |

Single-threaded, medium scale; answers checked; wrong answers not ranked.

⊘ not available · ✗ failing · ≠ wrong answer · ⏱ beyond 10x the top-3 average, over 60 s, load over 5 min or not started by the run deadline: 48 min

Full results, with every database named: https://github.com/GrafeoDB/graph-bench#results

Every database's version, source and run: https://github.com/GrafeoDB/graph-bench/blob/main/docs/results.md
<!-- graph-bench:end -->

</details>

### Data Models

- **LPG (Labeled Property Graph)**: Nodes with labels and properties, edges with types and properties. Ideal for social networks, knowledge graphs and application data.
- **RDF (Resource Description Framework)**: Triple-based storage (subject-predicate-object) with SPO/POS/OSP indexes. Ideal for semantic web, linked data and ontology-based applications.

### Data Models

- **LPG (Labeled Property Graph)**: Nodes with labels and properties, edges with types and properties. Ideal for social networks, knowledge graphs and application data.
- **RDF (Resource Description Framework)**: Triple-based storage (subject-predicate-object) with SPO/POS/OSP indexes. Ideal for semantic web, linked data and ontology-based applications.
 Query Language & Data Model Support

| Query Language | LPG | RDF |
|----------------|-----|-----|
| GQL | ✅ | - |
| Cypher | ✅ | - |
| GraphQL | ✅ | ✅ | 
| Gremlin | ✅ | - |
| SPARQL | - | ✅ |
| SQL/PGQ | ✅ | - |

Grafeo uses a modular translator architecture where query languages are parsed into ASTs, then translated to a unified logical plan that executes against the appropriate storage backend (LPG or RDF).

## Installation

### Rust

```bash
cargo add grafeo
```

Grafeo uses persona-based feature profiles that describe use cases. Compose them freely:

```bash
# Default: the deprecated `embedded` profile (see the table)
cargo add grafeo

# Persona profiles
cargo add grafeo --no-default-features --features lpg,ai   # LPG application with search
cargo add grafeo --features rdf                            # Add RDF, SPARQL and SHACL
cargo add grafeo --features analytics                      # Add algorithms, search and bulk import
cargo add grafeo --features enterprise                     # Add metrics and tracing
cargo add grafeo --no-default-features --features lpg,rdf,analytics,ai  # Every language and model

# Or use individual flags
cargo add grafeo --no-default-features --features gql        # Minimal: GQL only
cargo add grafeo --no-default-features --features languages  # All query languages
cargo add grafeo --features embed                            # ONNX embeddings (opt-in, about 17 MB)
```

| Profile | Contents | Use case |
|---------|----------|----------|
| `lpg` | GQL, Cypher, Gremlin, SQL/PGQ, storage (write-ahead log, database file, spill, mmap) | Graph applications |
| `rdf` | RDF triple store, GQL, SPARQL, GraphQL, SHACL, storage | Knowledge graphs, linked data |
| `analytics` | Graph algorithms, vector, text and hybrid search, JSON Lines and Parquet import | Graph analytics pipelines |
| `ai` | Vector, text and hybrid search, change data capture | RAG, semantic search, agent memory |
| `edge` | GQL, lightweight regex | WebAssembly, resource-constrained |
| `enterprise` | Metrics, tracing, async storage (deprecated) | Platform operators, observability |
| `embedded` | GQL, vector, text and hybrid search, change data capture, algorithms, parallel execution, storage (write-ahead log, database file, spill, mmap), Arrow export | The default; deprecated, removed in 0.7.0 |

The default build includes the write-ahead log (since 0.6.4), so a commit survives a crash, as in the Python, Node.js, C, C#, Dart and Go packages. See [Installation](https://docs.grafeo.dev/get-started/install/).

### Python

```bash
uv add grafeo
# or with pip
pip install grafeo
```

With CLI support:

```bash
uv add grafeo[cli]
# or with pip
pip install grafeo[cli]
```

### Node.js / TypeScript

```bash
npm install @grafeo-db/js
```

### Go

```bash
go get github.com/GrafeoDB/grafeo/crates/bindings/go
```

### WebAssembly

```bash
npm install @grafeo-db/wasm
```

### C# / .NET

```bash
dotnet add package Grafeo
```

### Dart

```yaml
# pubspec.yaml
dependencies:
  grafeo: ^0.6.4
```

## Quick Start

### Node.js / TypeScript

As an ES module, with top-level `await` (CommonJS: `const { GrafeoDB } = require('@grafeo-db/js')`):

```js
import { GrafeoDB } from '@grafeo-db/js';

// Create an in-memory database
const db = GrafeoDB.create();

// Or open a persistent database
// const db = GrafeoDB.create('./my-graph');

// Create nodes and relationships
await db.execute("INSERT (:Person {name: 'Alix', age: 30})");
await db.execute("INSERT (:Person {name: 'Gus', age: 25})");
await db.execute(`
    MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'})
    INSERT (a)-[:KNOWS {since: 2020}]->(b)
`);

// Query the graph
const result = await db.execute(`
    MATCH (p:Person)-[:KNOWS]->(friend)
    RETURN p.name, friend.name
`);
console.log(result.toArray()); // [ { 'p.name': 'Alix', 'friend.name': 'Gus' } ]

db.close();
```

### Python

```python
import grafeo

# Create an in-memory database
db = grafeo.GrafeoDB()

# Or open/create a persistent database
# db = grafeo.GrafeoDB("/path/to/database")

# Create nodes using GQL
db.execute("INSERT (:Person {name: 'Alix', age: 30})")
db.execute("INSERT (:Person {name: 'Gus', age: 25})")

# Create a relationship
db.execute("""
    MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'})
    INSERT (a)-[:KNOWS {since: 2020}]->(b)
""")

# Query the graph
result = db.execute("""
    MATCH (p:Person)-[:KNOWS]->(friend)
    RETURN p.name, friend.name
""")

for row in result:
    print(row)

# Or use the direct API
node = db.create_node(["Person"], {"name": "Harm"})
print(f"Created node with ID: {node.id}")

# Manage labels
db.add_node_label(node.id, "Employee")     # Add a label
db.remove_node_label(node.id, "Contractor") # Remove a label
labels = db.get_node_labels(node.id)        # Get all labels
```

### Admin APIs (Python)

```python
# Database inspection
db.info()           # Overview: mode, counts, persistence
db.detailed_stats() # Memory usage, index counts
db.schema()         # Labels, edge types, property keys
db.validate()       # Integrity check

# Named graphs and schemas
db.create_graph("social")
db.set_graph("social")
db.list_graphs()               # ['social']
db.set_schema("v1")
db.current_schema()            # 'v1'

# Graph projections (filtered virtual views)
db.create_projection("people", node_labels=["Person"], edge_types=["KNOWS"])
db.list_projections()          # ['people']
db.drop_projection("people")

# Data import
db.import_csv("users.csv", "Person", headers=True)
db.import_jsonl("events.jsonl", "Event")

# Backup and restore
db.backup_full("/backups/full")
db.backup_incremental("/backups/incr")
GrafeoDB.restore_to_epoch("/backups/full", epoch=100, output_path="./restored")

# Persistence control
db.save("/path/to/backup")    # Save to disk
db.to_memory()                # Create in-memory copy
GrafeoDB.open_in_memory(path) # Load as in-memory

# WAL management
db.wal_status()      # WAL info
db.wal_checkpoint()  # Force checkpoint
```

### Rust

```rust
use grafeo::GrafeoDB;

fn main() {
    // Create an in-memory database
    let db = GrafeoDB::new_in_memory();

    // Or open a persistent database
    // let db = GrafeoDB::open("./my_database").unwrap();

    // Execute GQL queries
    db.execute("INSERT (:Person {name: 'Alix'})").unwrap();

    let result = db.execute("MATCH (p:Person) RETURN p.name").unwrap();
    for row in result.rows() {
        println!("{:?}", row);
    }
}
```

### Vector Search

```python
import grafeo

db = grafeo.GrafeoDB()

# Store documents with embeddings
db.execute("""INSERT (:Document {
    title: 'Graph Databases',
    embedding: vector([0.1, 0.8, 0.3, 0.5])
})""")
db.execute("""INSERT (:Document {
    title: 'Vector Search',
    embedding: vector([0.2, 0.7, 0.4, 0.6])
})""")
db.execute("""INSERT (:Document {
    title: 'Cooking Recipes',
    embedding: vector([0.9, 0.1, 0.2, 0.1])
})""")

# Create an HNSW index for fast approximate search
db.execute("""
    CREATE VECTOR INDEX doc_idx ON :Document(embedding)
    DIMENSION 4 METRIC 'cosine'
""")

# Find similar documents using cosine similarity
query = [0.15, 0.75, 0.35, 0.55]
result = db.execute(f"""
    MATCH (d:Document)
    WHERE cosine_similarity(d.embedding, vector({query})) > 0.9
    RETURN d.title, cosine_similarity(d.embedding, vector({query})) AS score
    ORDER BY score DESC
""")
for row in result:
    print(row)  # Graph Databases, Vector Search (Cooking Recipes filtered out)
```

## Command-Line Interface

Optional admin CLI for operators and DevOps:

```bash
# Install with CLI support
uv add grafeo[cli]

# Inspection
grafeo info ./mydb              # Overview: counts, size, mode
grafeo stats ./mydb             # Detailed statistics
grafeo schema ./mydb            # Labels, edge types, property keys
grafeo validate ./mydb          # Integrity check

# Data import
grafeo import csv data.csv --path ./mydb --label Person
grafeo import jsonl events.jsonl --path ./mydb --label Event

# Backup & restore
grafeo backup create ./mydb -o backup
grafeo backup full ./mydb -o /backups/full
grafeo backup incremental ./mydb -o /backups/incr
grafeo backup restore-to-epoch /backups/full --epoch 100 -o ./restored
grafeo backup status /backups/full

# Data export
grafeo data dump ./mydb -o ./export/
grafeo data dump ./mydb -o graph.gexf --export-format gexf
grafeo data dump ./mydb -o graph.graphml --export-format graphml

# WAL management
grafeo wal status ./mydb
grafeo wal checkpoint ./mydb

# Output formats
grafeo info ./mydb --format json  # Machine-readable JSON
grafeo info ./mydb --format table # Human-readable table (default)
```

## Ecosystem

| Project | Description |
|---------|-------------|
| [**grafeo-server**](https://github.com/GrafeoDB/grafeo-server) | HTTP server & web UI: REST API, transactions, single binary (about 48 MB Docker image) |
| [**grafeo-web**](https://github.com/GrafeoDB/grafeo-web) | Browser-based Grafeo via WebAssembly with IndexedDB persistence |
| [**gwp**](https://github.com/GrafeoDB/gwp) | GQL Wire Protocol: gRPC wire protocol for GQL (ISO/IEC 39075) with client bindings in Python, JavaScript, Go and Java |
| [**boltr**](https://github.com/GrafeoDB/boltr) | Bolt Wire Protocol: pure Rust Bolt v5.x implementation, so Bolt drivers connect to Grafeo |
| [**grafeo-langchain**](https://github.com/GrafeoDB/grafeo-langchain) | LangChain integration: graph store, vector store, Graph RAG retrieval |
| [**grafeo-llamaindex**](https://github.com/GrafeoDB/grafeo-llamaindex) | LlamaIndex integration: PropertyGraphStore, vector search, knowledge graphs |
| [**grafeo-mcp**](https://github.com/GrafeoDB/grafeo-mcp) | Model Context Protocol server: expose Grafeo as tools for LLM agents |
| [**grafeo-memory**](https://github.com/GrafeoDB/grafeo-memory) | AI memory layer for LLM applications: fact extraction, deduplication, semantic search |
| [**anywidget-graph**](https://github.com/GrafeoDB/anywidget-graph) | Interactive graph visualization for Python notebooks (Marimo, Jupyter, VS Code, Colab) |
| [**anywidget-vector**](https://github.com/GrafeoDB/anywidget-vector) | 3D vector/embedding visualization for Python notebooks |
| [**grafeo-ui**](https://github.com/GrafeoDB/grafeo-ui) | `@grafeo-db/ui`: the Grafeo apps' React parts: the workbench, the query editor and the graph in 2D and 3D |
| [**kosmeo**](https://github.com/GrafeoDB/kosmeo) | Force-directed graph layout for node-link views in 2D, 2.5D and 3D, in Rust, WebAssembly and Python; kosmeo-view draws it in React in 2D and 3D, with a legend and controls |
| [**grafeo-cuda**](https://github.com/GrafeoDB/grafeo-cuda) | GPU graph algorithms for Grafeo on NVIDIA GPUs (PageRank, BFS, triangle counting, k-truss), in Rust with Python bindings |
| [**playground**](https://playground.grafeo.dev/) | Interactive browser playground: query in 6 languages, visualize graphs, explore schemas |
| [**IDE**](https://ide.grafeo.dev/) | Graph database IDE in the browser: query tabs, transactions, vector search and 3D views; the data stays on the machine |
| [**Grafeo AI**](https://grafeo.ai) | Agent memory, MCP tools and LangChain and LlamaIndex stores on Grafeo, in one file |
| [**graph-bench**](https://github.com/GrafeoDB/graph-bench) | Head-to-head benchmark of embedded graph databases: the same data, one process each, every answer checked before it is timed |

## Documentation

Full documentation is available at [docs.grafeo.dev](https://docs.grafeo.dev/). [API Stability](https://docs.grafeo.dev/project/stability/) says which APIs are stable and which are experimental, and the [upgrade guides](https://docs.grafeo.dev/get-started/upgrading/) list what to change between versions.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and guidelines.

## Sponsors

Thank you to the people who supported Grafeo's development:

- [**Thibaut Mélen**](https://github.com/ThibautMelen)
- [**Mintactus**](https://github.com/Mintactus)

[CodSpeed](https://codspeed.io/?utm_source=oss-sponsorship&utm_medium=grafeodb) sponsors Grafeo's performance testing through its open source program:

<a href="https://codspeed.io/?utm_source=oss-sponsorship&utm_medium=grafeodb">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://codspeed.io/codspeed-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://codspeed.io/codspeed-logo-light.svg">
    <img alt="CodSpeed logo" src="https://codspeed.io/codspeed-logo-light.svg" width="400">
  </picture>
</a>

## Acknowledgments

Grafeo's execution engine draws inspiration from:

- [DuckDB](https://duckdb.org/), vectorized push-based execution, morsel-driven parallelism
- [Kuzu](https://github.com/kuzudb/kuzu), CSR-based adjacency indexing, factorized query processing

## License

Apache-2.0
