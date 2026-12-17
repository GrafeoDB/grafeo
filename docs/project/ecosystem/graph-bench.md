# graph-bench

A head-to-head benchmark of embedded graph databases, Grafeo among them.

[:octicons-mark-github-16: GitHub](https://github.com/GrafeoDB/graph-bench){ .md-button }

## How it measures

- Every database runs in its own process, on the same generated data, single-threaded.
- Every query answer is checked against a reference before any time counts. A wrong answer is shown as wrong and
  never ranked.
- Algorithms use each database's own implementation; a database without one is marked as not available.
- The rules every database is measured under are in the repository's `FAIRNESS.md`.

## What it covers

The results are a matrix with one column per database and one table per category, never one combined score.
Each benchmark belongs to one data model (property graph, SQL/PGQ or RDF), which decides the databases that take
part. The categories:

| Category | What it runs |
| --- | --- |
| Load | bulk loads of the LDBC SNB and Graphalytics datasets, and of SNB as RDF triples |
| Scans | label scans, property filters, aggregation, order plus limit |
| Hops | 1 and 2 hop expansion, variable length paths, shortest path |
| Pattern matching | triangles, 4-cycles, common friends, multi-pattern joins |
| Complex queries | LDBC SNB Interactive short reads and complex reads |
| Algorithms | Graphalytics BFS, WCC and PageRank, with more to come |
| RDF/SPARQL | SNB queries in SPARQL |
| SQL/PGQ | SNB queries in SQL/PGQ |

Memory and disk use are recorded beside the matrix: the resident memory of each load at its peak, and the size of
the store's files after the database has closed. Batch writes, vector and hybrid search, crash and restore, and
more are planned; the repository's README has the current status of each category.

## Running it

```bash
git clone https://github.com/GrafeoDB/graph-bench
cd graph-bench
uv sync --extra embedded --extra bench --extra dev

# Generate the datasets and reference answers, then run and report
uv run --no-sync graph-bench data prepare --selection push
uv run --no-sync graph-bench bench --selection push --out out
uv run --no-sync graph-bench report --format readme --in out/results.json
```

`uv sync` installs Grafeo from PyPI; `graph-bench setup --grafeo path/to/grafeo` measures another build, such as a
local checkout. The `push` selection runs the core categories at small scale, and `full` runs every category at
medium scale. graph-bench runs in its own CI on [CodSpeed](https://codspeed.io/) on every push.
