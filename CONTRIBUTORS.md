# Join the GrafeoDB Community

We're building a modern graph database ecosystem in Rust, and we'd love your help.

## Why Contribute?

**Learn by doing**: Work with cutting-edge tech including Rust, WebAssembly, Arrow/Polars vectorization, MVCC transactions and multiple query language parsers.

**Shape the project**: We're early-stage and open to ideas. Your contributions can influence the direction of the entire ecosystem.

**Build your portfolio**: Graph databases are in demand. Contributing here gives you real experience with database internals, query optimization and systems programming.

## Ways to Get Involved

### Code Contributions

| Area | Skills | Projects |
|------|--------|----------|
| **Core Database** | Rust, database internals | [grafeo](https://github.com/GrafeoDB/grafeo) |
| **Query Languages** | Parsing, compilers | GQL, Cypher, SPARQL, Gremlin, GraphQL support |
| **Graph Algorithms** | Algorithms, math | PageRank, community detection, centrality |
| **Python Bindings** | Rust + Python, PyO3 | [grafeo](https://github.com/GrafeoDB/grafeo) |
| **Browser Runtime** | TypeScript, WebAssembly | [grafeo-web](https://github.com/GrafeoDB/grafeo-web) |
| **Visualization** | Three.js, Sigma.js | [anywidget-graph](https://github.com/GrafeoDB/anywidget-graph), [anywidget-vector](https://github.com/GrafeoDB/anywidget-vector) |
| **Server** | Rust, Axum, REST APIs | [grafeo-server](https://github.com/GrafeoDB/grafeo-server) |
| **Benchmarking** | Python, data analysis | [graph-bench](https://github.com/GrafeoDB/graph-bench) |

### Non-Code Contributions

- **Documentation**: Tutorials, examples, API docs
- **Testing**: Bug reports, edge cases, stress testing
- **Design**: Logo, diagrams, UI/UX for widgets
- **Community**: Answer questions, write blog posts, give talks

## Getting Started

1. **Pick a project** that matches your interests
2. **Read the README** and try running it locally
3. **Browse issues** labeled `good first issue` or `help wanted`
4. **Ask questions** by opening a discussion or issue

### Good First Issues

Look for issues tagged with:
- `good first issue`: Beginner-friendly tasks
- `help wanted`: We'd appreciate help here
- `documentation`: Docs improvements needed
- `testing`: Test coverage improvements

## Development Setup

Most projects use similar tooling:

```bash
# Rust projects
cargo build --workspace
cargo test --workspace

# Python projects
uv sync
uv run pytest
```

See each project's CONTRIBUTING.md for specific instructions.

## Our Stack

| Layer | Technology |
|-------|------------|
| Core | Rust (custom columnar storage, MVCC) |
| Python | PyO3, maturin |
| Server | Axum, Tower, Docker |
| Browser | WebAssembly, IndexedDB |
| Visualization | Three.js, Sigma.js, anywidget |
| Build | Cargo, uv, hatch |
| CI | GitHub Actions |

## Communication

- **Issues**: Bug reports and feature requests
- **Discussions**: Questions and ideas
- **Pull Requests**: Code contributions

We aim to respond within a few days. Be patient with us, and we'll be patient with you.

## Contributors

Thank you to everyone who has contributed to Grafeo!

- **CorvusYe** ([@CorvusYe](https://github.com/CorvusYe)): Dart bindings ([#138](https://github.com/GrafeoDB/grafeo/pull/138)), single-file `.grafeo` format feature request ([#139](https://github.com/GrafeoDB/grafeo/issues/139))
- **temporaryfix** ([@temporaryfix](https://github.com/temporaryfix)):
  - **0.5.x**: CompactStore columnar read-optimized store, RFC ([#199](https://github.com/GrafeoDB/grafeo/issues/199)), implementation ([#204](https://github.com/GrafeoDB/grafeo/pull/204)); native codec property scans ([#216](https://github.com/GrafeoDB/grafeo/pull/216)); Float32Vector codec and post-compact index fix ([#286](https://github.com/GrafeoDB/grafeo/pull/286)); unified hybrid queries proposal, BM25 `TextScanOperator`, planner pushdown for vector + text predicates, top-K rewrite, cost model ([#287](https://github.com/GrafeoDB/grafeo/pull/287)); layered scan lock fix ([#278](https://github.com/GrafeoDB/grafeo/pull/278)); VectorScan `k` bound ([#299](https://github.com/GrafeoDB/grafeo/pull/299)); Cypher `CASE` aggregate fix ([#300](https://github.com/GrafeoDB/grafeo/pull/300)); `compact()` property-based test suite ([#303](https://github.com/GrafeoDB/grafeo/pull/303)) and the compact-store fixes it surfaced ([#306](https://github.com/GrafeoDB/grafeo/pull/306), [#307](https://github.com/GrafeoDB/grafeo/pull/307)); CodSpeed benchmark CI ([#304](https://github.com/GrafeoDB/grafeo/pull/304)); wasm32 simd128 distance kernels ([#305](https://github.com/GrafeoDB/grafeo/pull/305)); search on file-backed databases ([#309](https://github.com/GrafeoDB/grafeo/pull/309)); SIMD slice length check ([#312](https://github.com/GrafeoDB/grafeo/pull/312)); streaming top-K operator, `IN`-list index fast path and `OPTIONAL MATCH` filter pushdown ([#326](https://github.com/GrafeoDB/grafeo/pull/326)); `ORDER BY ... LIMIT` result and column naming fixes ([#337](https://github.com/GrafeoDB/grafeo/pull/337), [#349](https://github.com/GrafeoDB/grafeo/pull/349), [#350](https://github.com/GrafeoDB/grafeo/pull/350)); edges lost after `compact()` ([#346](https://github.com/GrafeoDB/grafeo/pull/346))
  - **0.6.0**: compact bases kept across concurrent spills ([#601](https://github.com/GrafeoDB/grafeo/pull/601)) and aggregation that resumes after a spill ([#603](https://github.com/GrafeoDB/grafeo/pull/603)); value identity tests for `GROUP BY` and `DISTINCT` ([#613](https://github.com/GrafeoDB/grafeo/pull/613)); WAL failure tests ([#614](https://github.com/GrafeoDB/grafeo/pull/614)); native unbounded SPARQL property paths ([#615](https://github.com/GrafeoDB/grafeo/pull/615)); atomic buffer reservation ([#616](https://github.com/GrafeoDB/grafeo/pull/616)); native version check in the Node binding ([#627](https://github.com/GrafeoDB/grafeo/pull/627)); cold scalar columns read in place ([#644](https://github.com/GrafeoDB/grafeo/pull/644)); decimal grouping across scales ([#646](https://github.com/GrafeoDB/grafeo/pull/646)); feature profiles without the LPG store ([#650](https://github.com/GrafeoDB/grafeo/pull/650))
  - **0.6.1**: crash-safe backups and restores ([#684](https://github.com/GrafeoDB/grafeo/pull/684), [#685](https://github.com/GrafeoDB/grafeo/pull/685), [#687](https://github.com/GrafeoDB/grafeo/pull/687), [#689](https://github.com/GrafeoDB/grafeo/pull/689), [#690](https://github.com/GrafeoDB/grafeo/pull/690)); transaction, rollback and time-travel fixes ([#686](https://github.com/GrafeoDB/grafeo/pull/686), [#693](https://github.com/GrafeoDB/grafeo/pull/693), [#695](https://github.com/GrafeoDB/grafeo/pull/695), [#696](https://github.com/GrafeoDB/grafeo/pull/696)); RDF commit failure test ([#683](https://github.com/GrafeoDB/grafeo/pull/683)); decimal fixes ([#681](https://github.com/GrafeoDB/grafeo/pull/681), [#691](https://github.com/GrafeoDB/grafeo/pull/691)); aggregates inside other expressions ([#682](https://github.com/GrafeoDB/grafeo/pull/682)); CSV fields with line breaks ([#692](https://github.com/GrafeoDB/grafeo/pull/692)); spill test fixtures ([#694](https://github.com/GrafeoDB/grafeo/pull/694)); `OPTIONAL MATCH`, `OPTIONAL CALL` and stored procedure fixes ([#698](https://github.com/GrafeoDB/grafeo/pull/698), [#699](https://github.com/GrafeoDB/grafeo/pull/699), [#700](https://github.com/GrafeoDB/grafeo/pull/700)); index lists that include API-made indexes ([#704](https://github.com/GrafeoDB/grafeo/pull/704)); SQL/PGQ path values ([#705](https://github.com/GrafeoDB/grafeo/pull/705)); compound types in Cypher DDL ([#706](https://github.com/GrafeoDB/grafeo/pull/706)); `detachDeleteNode` in WASM ([#708](https://github.com/GrafeoDB/grafeo/pull/708))
  - **0.6.4**: SPARQL-only WebAssembly build ([#830](https://github.com/GrafeoDB/grafeo/pull/830)); graph model and features in `db.info()` ([#831](https://github.com/GrafeoDB/grafeo/pull/831)); faster SPARQL joins inside named graphs ([#832](https://github.com/GrafeoDB/grafeo/pull/832)); property filters read per chunk ([#833](https://github.com/GrafeoDB/grafeo/pull/833))
- **Imaclean74** ([@Imaclean74](https://github.com/Imaclean74)): CompactStore multi-label-pair edge type fix ([#225](https://github.com/GrafeoDB/grafeo/pull/225)), `cli` optional extra for the Python package ([#228](https://github.com/GrafeoDB/grafeo/pull/228))
- **Michaelzag** ([@Michaelzag](https://github.com/Michaelzag)): `cypher` feature `gql` dependency fix ([#233](https://github.com/GrafeoDB/grafeo/pull/233)), schema type extraction proposal ([#234](https://github.com/GrafeoDB/grafeo/issues/234)), Python named graph management ([#243](https://github.com/GrafeoDB/grafeo/pull/243)), Python per-transaction CDC ([#244](https://github.com/GrafeoDB/grafeo/pull/244)), graph/schema context validation ([#246](https://github.com/GrafeoDB/grafeo/pull/246)). **grafeo-server**: backup/restore endpoints with ArcSwap database handle ([server#53](https://github.com/GrafeoDB/grafeo-server/pull/53)), sync pull CDC error handling and test fixes ([server#55](https://github.com/GrafeoDB/grafeo-server/pull/55)), backup chain API adoption and database file rename ([server#60](https://github.com/GrafeoDB/grafeo-server/pull/60)), admin UI redesign with backup labels, studio auth, restore-to-epoch, cross-database restore, and graph view fix ([server#63](https://github.com/GrafeoDB/grafeo-server/pull/63)), per-database token scoping ([server#52](https://github.com/GrafeoDB/grafeo-server/issues/52)). **grafeo-memory**: `graph_name` scoping and support for an existing `GrafeoDB` instance ([memory#24](https://github.com/GrafeoDB/grafeo-memory/pull/24))
- **teipsum** ([@teipsum](https://github.com/teipsum)): v2 snapshot read fix, from a production report ([#323](https://github.com/GrafeoDB/grafeo/issues/323), [#324](https://github.com/GrafeoDB/grafeo/pull/324)); `restore_to_epoch()` overwrite guard ([#363](https://github.com/GrafeoDB/grafeo/pull/363)); sidecar WAL docs fix ([#364](https://github.com/GrafeoDB/grafeo/pull/364)); `UNION` with differing branches ([#365](https://github.com/GrafeoDB/grafeo/issues/365), [#366](https://github.com/GrafeoDB/grafeo/pull/366)); SPARQL named-graph `DELETE`/`INSERT ... WHERE` ([#367](https://github.com/GrafeoDB/grafeo/issues/367), [#368](https://github.com/GrafeoDB/grafeo/pull/368)); SPARQL `path+` transitive closure ([#369](https://github.com/GrafeoDB/grafeo/issues/369), [#370](https://github.com/GrafeoDB/grafeo/pull/370)); duplicate result column names ([#371](https://github.com/GrafeoDB/grafeo/issues/371), [#372](https://github.com/GrafeoDB/grafeo/pull/372)); SPARQL `OPTIONAL`, `MINUS` and `BIND` reports with measurements and spec references ([#701](https://github.com/GrafeoDB/grafeo/issues/701), [#702](https://github.com/GrafeoDB/grafeo/issues/702), [#703](https://github.com/GrafeoDB/grafeo/issues/703)); RDF triples inserted and deleted by value ([#834](https://github.com/GrafeoDB/grafeo/issues/834), [#844](https://github.com/GrafeoDB/grafeo/pull/844))
- **jakeboone02** ([@jakeboone02](https://github.com/jakeboone02)): Gremlin `notRegex()` ([#336](https://github.com/GrafeoDB/grafeo/pull/336)) and negated text predicates `notContaining()`, `notStartingWith()`, `notEndingWith()` ([#340](https://github.com/GrafeoDB/grafeo/pull/340)); anonymous traversals `__.` ([#631](https://github.com/GrafeoDB/grafeo/pull/631))
- **jarmen423** ([@jarmen423](https://github.com/jarmen423)): HNSW connectivity when replacing indexed vectors, report ([#374](https://github.com/GrafeoDB/grafeo/issues/374)) and fix ([#375](https://github.com/GrafeoDB/grafeo/pull/375))
- **1pxone** ([@1pxone](https://github.com/1pxone)): zero-length named paths and long `CREATE` chains in Cypher ([#798](https://github.com/GrafeoDB/grafeo/issues/798), [#807](https://github.com/GrafeoDB/grafeo/pull/807)); refused rebinding of path variables and bound nodes ([#795](https://github.com/GrafeoDB/grafeo/issues/795), [#845](https://github.com/GrafeoDB/grafeo/pull/845)); custom procedures registered on the configuration ([#802](https://github.com/GrafeoDB/grafeo/issues/802), [#846](https://github.com/GrafeoDB/grafeo/pull/846)); Cypher's dotted temporal functions ([#804](https://github.com/GrafeoDB/grafeo/issues/804), [#847](https://github.com/GrafeoDB/grafeo/pull/847))
- **TimoCDV** ([@TimoCDV](https://github.com/TimoCDV)): points as property values ([#534](https://github.com/GrafeoDB/grafeo/issues/534), [#840](https://github.com/GrafeoDB/grafeo/pull/840)) and `point()`, `distance()` and `withinBBox()` in GQL and Cypher ([#841](https://github.com/GrafeoDB/grafeo/pull/841))
- **atontini** ([@atontini](https://github.com/atontini)): read-only docs corrections and the lock test behind them ([#734](https://github.com/GrafeoDB/grafeo/pull/734), [#735](https://github.com/GrafeoDB/grafeo/pull/735))

Thanks also for reports, ideas and fixes elsewhere:

- **Reports**: [@Fraenkstan](https://github.com/Fraenkstan) ([#317](https://github.com/GrafeoDB/grafeo/issues/317)), [@stiff](https://github.com/stiff), [@halaharvi](https://github.com/halaharvi), [@GanbaruTobi](https://github.com/GanbaruTobi) and [@cuongvo](https://github.com/cuongvo)
- **Ideas**: [@maxwellflitton](https://github.com/maxwellflitton) for the [async storage discussion](https://github.com/orgs/GrafeoDB/discussions/190), [@gregerolsson](https://github.com/gregerolsson) for GQL compliance tracking ([#122](https://github.com/GrafeoDB/grafeo/issues/122))
- **Tests**: [@reversTeam](https://github.com/reversTeam) for the WAL directory tests ([#174](https://github.com/GrafeoDB/grafeo/pull/174))
- **graph-bench**: [@0xdevalias](https://github.com/0xdevalias) ([graph-bench#1](https://github.com/GrafeoDB/graph-bench/pull/1)) and [@bitsnaps](https://github.com/bitsnaps) ([graph-bench#2](https://github.com/GrafeoDB/graph-bench/pull/2)) for README link fixes

## Recognition

Contributors are recognized in:
- Release notes
- Project documentation
- This file

## Current Maintainers

- **Steven** ([@StevenBtw](https://github.com/StevenBtw))
- **Michael** ([@teipsum](https://github.com/teipsum))
- **Timo** ([@TimoCDV](https://github.com/TimoCDV))

## License

All contributions are licensed under Apache-2.0.

---

**Ready to contribute?** Pick a repo, find an issue and send a PR. We're excited to have you.
