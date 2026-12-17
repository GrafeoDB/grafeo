---
title: WebAssembly API
description: API reference for the @grafeo-db/wasm package.
---

# WebAssembly API

Run Grafeo in the browser, Deno or Cloudflare Workers. ~513 KB gzipped.

```bash
npm install @grafeo-db/wasm
```

## Quick Start

```javascript
import init, { Database } from '@grafeo-db/wasm';

await init();
const db = new Database();

db.execute("INSERT (:Person {name: 'Alix', age: 30})");
db.execute("INSERT (:Person {name: 'Gus', age: 25})");

const results = db.execute("MATCH (p:Person) RETURN p.name, p.age");
console.log(results); // [{name: "Alix", age: 30}, {name: "Gus", age: 25}]
```

## Database

```javascript
const db = new Database();   // in-memory (all WASM databases are in-memory)
const kept = new Database({ historyRetention: 60 * 60 * 1000 });  // keeps an hour of history
```

`historyRetention` is `'off'` (the default), `'forever'` or a number of milliseconds: how much history the
database keeps for [time-travel reads](#time-travel).

## Query Methods

```javascript
db.execute(gql);                              // GQL: returns array of row objects
db.executeRaw(gql);                          // GQL: returns {columns, rows, executionTimeMs, counters}, and profile for PROFILE
db.executeWithParams(gql, params);           // GQL with parameter binding
db.executeWithLanguage(query, language);     // "gql", "cypher", "graphql", etc.
db.executeWithLanguageAndParams(query, language, params);  // language + params
db.executeCypher(query);                     // Cypher shorthand
db.executeGremlin(query);                    // Gremlin shorthand
db.executeGraphql(query);                    // GraphQL shorthand
db.executeSparql(query);                     // SPARQL shorthand (requires rdf feature)
db.executeSql(query);                        // SQL/PGQ shorthand
db.executeRawWithLanguage(query, language);  // raw result with language selection
db.executeRawWithParams(gql, params);        // raw result with parameter binding
db.executeRawWithLanguageAndParams(query, language, params);  // raw result, language + params
```

A raw result's `counters` tell what a write changed: `nodesCreated`, `nodesDeleted`, `edgesCreated`,
`edgesDeleted`, `propertiesSet`, `labelsAdded` and `labelsRemoved` (all zero for a read).

A query that fails throws an `Error` whose message starts with its Grafeo code and whose `gqlStatus` holds its ISO
GQL status (`22012` for a division by zero, `42001` for a syntax error; see
[Error Codes](../../operate/error-codes.md)).

## Time Travel

A point in time is a `bigint` (an epoch), a `Date` (the last commit at or before it) or `{ ago: milliseconds }`. A
plain `number` throws a `TypeError`: it could be either an epoch or a time. A point before the history the database
keeps throws ("not retained").

```javascript
const then = db.currentEpoch();                           // a bigint
const view = db.asOf({ ago: 5 * 60 * 1000 });            // read-only, as five minutes ago
view.execute("MATCH (p:Person) RETURN count(p) AS n");   // also executeWithParams and executeRaw
view.close();                                             // releases the history it keeps
db.executeAsOf("MATCH (p:Person) RETURN p.name", then);  // one query, optional params
db.epochAsOf(new Date("2026-03-01T12:00:00+01:00"));     // the epoch a point reads at
```

A query that writes through a view throws.

## Properties

```javascript
db.getNodeEdges(id, { direction: "out", edgeTypes: ["KNOWS"] });  // [[neighborId, edgeId], ...]
db.detachDeleteNode(id);  // deletes the node with its edges; false if it does not exist
db.nodeCount();   // number of nodes
db.edgeCount();   // number of edges
db.schema();      // database schema as JSON
Database.version(); // Grafeo version string
```

`detachDeleteNode` runs in the open transaction when there is one, as in the other bindings.

A `Float32Array` or `Float64Array` parameter or property is a vector (of 32-bit floats, as vectors are stored), so
it can be indexed and found by `vectorSearch`. A `Uint8Array` is bytes.

## Decimals

An exact decimal (GQL `1.50`, `CAST(x AS DECIMAL(10, 2))`) comes back as
`{ $decimal: '1.50' }`, its text with its scale,
and such an object passed as a parameter is a decimal. With other keys beside
`$decimal`, the object is a map.

```javascript
db.execute("RETURN 0.1 + 0.2 AS x");      // [{ x: { $decimal: '0.3' } }]
db.executeWithParams("RETURN $p * 3 AS x", { p: { $decimal: '0.10' } });  // { $decimal: '0.30' }
```

## Points

A point (experimental, new in 0.6.4) is
`{ $point: { crs: 'wgs-84', longitude: 4.9041, latitude: 52.3676 } }`, both
ways. `wgs-84-3d` adds a `height`, `cartesian` has `x` and `y`, and
`cartesian-3d` adds a `z`. With another key beside `$point`, or content that
makes no point, the object is a map.

```javascript
const at = { $point: { crs: 'wgs-84', longitude: 4.9041, latitude: 52.3676 } };
db.executeWithParams("INSERT (:City {name: 'Amsterdam', at: $at})", { at });
```

## Dates, Times and Durations

A date, time, datetime or duration comes back as its ISO text
(`'2024-01-15'`, `'12:31:14.645876123'`, `'P1Y2M10D'`), exact to the
nanosecond and with its offset. Passed back as a parameter that text is a
string. To pass the typed value, wrap the text in its tag:
`{ $date: '...' }`, `{ $time: '...' }`, `{ $duration: '...' }`,
`{ $zoned_datetime: '...' }`, or `{ $timestamp_us: n }` (microseconds since
the Unix epoch). A JavaScript `Date` is a timestamp to the millisecond.

```javascript
const [{ d }] = db.execute("RETURN duration('P1Y2M10D') AS d");    // 'P1Y2M10D'
db.executeWithParams("RETURN $d IS TYPED DURATION AS t", { d: { $duration: d } });  // [{ t: true }]
```

## RDF Terms

A SPARQL result holds each IRI, blank node and literal as an RDF/JS term
object: `{ termType: 'NamedNode', value }`, `{ termType: 'BlankNode', value }`
(the label, without `_:`) or `{ termType: 'Literal', value, language,
datatype }`, where `language` is the tag in lowercase, `''` without a tag,
and `datatype` is a `NamedNode` (`xsd:string` for a simple literal,
`rdf:langString` for a tagged one). Each term, and its datatype, has the RDF/JS
`equals(other)` method: true for a term of the same `termType` and `value`,
and for a literal the same language (tags compare without case) and datatype;
false for `null` and `undefined`. The method is not enumerable, so a term's
keys and its JSON hold the fields only.

A parameter or property takes any object of that shape, the terms of other
RDF/JS libraries (N3.js, rdf-data-factory) too: it is read by `termType`
(`NamedNode`, `BlankNode` or `Literal`) and `value`, and for a literal
`language` and the `value` of `datatype`, through getters as well, and other
keys are ignored. A language tag is kept in lowercase. An object with another
`termType`, or none, is a map.
A raw result's `kind` is `'rows'`, `'boolean'` for a SPARQL ASK (its answer
in `boolean`) or `'graph'` for CONSTRUCT and DESCRIBE.

```javascript
db.executeSparql('SELECT ?s WHERE { ?s <http://ex.org/label> "Pomme"@fr }');
// [{ s: { termType: 'NamedNode', value: 'http://ex.org/apple' } }]
const [{ s }] = db.executeSparql('SELECT ?s WHERE { ?s <http://ex.org/label> "Pomme"@fr }');
s.equals({ termType: 'NamedNode', value: 'http://ex.org/apple' });  // true
```

## Text Search

Create BM25 text indexes and run full-text queries:

```javascript
db.createTextIndex("Document", "content");
const results = db.textSearch("Document", "content", "graph database", 10);
// [{id, score}, ...]

// Options: BM25 k1 (>= 0, default 1.2) and b (0 to 1, default 0.75), the
// tokenizer ("simple", the default, "standard" or "cjk_bigram") and stop words
db.createTextIndex("Note", "body", { tokenizer: "cjk_bigram", k1: 1.5, stopWords: ["住在"] });

// Only the nodes the filters match, as in vectorSearch()
const berlin = db.textSearch("Document", "content", "graph", 10, { filters: { city: "Berlin" } });

db.rebuildTextIndex("Document", "content");
db.dropTextIndex("Document", "content");
```

## Hybrid Search

Combine BM25 text scores with HNSW vector similarity:

```javascript
// Create indexes via GQL queries
db.execute("CREATE INDEX document_content FOR (d:Document) ON (d.content) USING TEXT");
db.execute("CREATE VECTOR INDEX document_embedding ON :Document(embedding) DIMENSION 384");

const results = db.hybridSearch(
    "Document",
    "content",                        // text field
    "embedding",                      // vector field
    "graph database",                 // text query
    10,                               // top-k
    {
        queryVector: queryEmbedding,  // the vector half's query (Float32Array or number[])
        fusion: "rrf",                // or "weighted", with weights: [text, vector]
        ef: 200,                      // the vector half's beam width, as in vectorSearch()
        filters: { city: "Berlin" },  // property filters, as in vectorSearch()
    }
);
```

Every option is optional. Without `queryVector` only the text half runs. With `filters`, the search keeps only the matching nodes before fusion, so up to `k` matching nodes come back.

!!! tip "Vector Index Creation"
    Vector indexes are in the full build (`@grafeo-db/wasm`): there both `createVectorIndex()` and GQL
    `CREATE VECTOR INDEX` queries via `db.execute()` are supported. The edge build (`@grafeo-db/wasm-lite`) has no
    vector index: compare embeddings in a query with `cosine_similarity()` instead.

A node whose property holds no vector (a string such as `'pending'`, a number, a map, null) is left out of the index and of search results; a list with an element that is not a number is refused. See [What the Index Takes](../../model-and-query/search/hnsw-index.md#what-the-index-takes).

## Batch Import

Load structured data in a single call, avoiding per-row query overhead.

### LPG Import

```javascript
const result = db.importLpg({
    nodes: [
        { labels: ["Person"], properties: { name: "Alix", age: 30 } },
        { labels: ["Person"], properties: { name: "Gus", age: 25 } },
    ],
    edges: [
        { source: 0, target: 1, type: "KNOWS", properties: { since: 2020 } }
    ]
});
console.log(result); // { nodes: 2, edges: 1 }
```

Edge `source` and `target` are zero-based indexes into the `nodes` array from the same call.

### Batches and Upserts

The batches, upserts and graph handles (below) need the `direct-api` feature, which the `lpg` and
`full` builds include (`@grafeo-db/wasm`); the lite `edge` build leaves them out to keep its size.

```javascript
// One transaction each; IDs in input order
const ids = db.batchCreateNodesWithProps(["Person"], [{ name: "Alix" }, { name: "Gus" }]);
db.batchCreateEdges([{ src: ids[0], dst: ids[1], type: "KNOWS", properties: { since: 2020 } }]);

// Create or update by a key property: {created, updated, skipped, skippedRows}
db.upsertNodes(["File"], [{ path: "a.rs", size: 3 }], { key: "path" });
db.upsertEdges("IMPORTS", [{ id: "a-b", src: "a.rs", dst: "b.rs" }],
    { endpointKey: "path", endpointLabels: ["File"] });
```

An edge to a missing node fails the edge batch and writes nothing. A node row without the key is
skipped, and so is an edge row whose endpoint matches no node or several; endpoints are never
created. The upsert options are `key` and `replace`, and for edges also `endpointKey`,
`endpointLabels`, `srcField` and `dstField`. Upserts run in the open transaction when there is one;
the batches commit on their own, so they throw while a transaction is open.

With the `vector-index` feature, `db.batchVectorSearch(label, property, queries, k, { ef, filters })`
searches several query vectors at once and returns one `[{id, distance}]` array per query.

### Named Graphs

With the `direct-api` feature, `db.graph(name)` returns a `GraphHandle` that works in one named graph without switching the current
graph: the `execute*` and `executeRaw*` methods, `batchCreateNodesWithProps`, `batchCreateEdges`,
`upsertNodes`, `upsertEdges`, and its `name`. Each call runs on its own, so a call throws while the
database has a transaction open, once the graph is dropped, and after `db.close()`.

```javascript
db.execute("CREATE GRAPH trips");
const trips = db.graph("trips");
trips.execute("INSERT (:City {name: 'Prague'})");
trips.execute("MATCH (c:City) RETURN c.name");  // the default graph stays empty
```

### RDF Import

Requires the `rdf` feature flag.

```javascript
const result = db.importRdf({
    triples: [
        {
            subject: "http://example.org/Alix",
            predicate: "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
            object: "http://example.org/Person"
        },
        {
            subject: "http://example.org/Alix",
            predicate: "http://example.org/name",
            object: { value: "Alix" }
        },
        {
            subject: "http://example.org/Alix",
            predicate: "http://example.org/age",
            object: { value: "30", datatype: "http://www.w3.org/2001/XMLSchema#integer" }
        }
    ]
});
console.log(result); // { triples: 3 }
```

Objects can be a plain string (treated as IRI), or a structured literal with `value`, optional `datatype` and optional `language` fields.

## Compact Store

`compact()` drops the old versions no open transaction can see any more, compresses the property values held decoded in memory and returns what it did: `{ checkpointed, versions_collected, rows_compressed, duration_ms }` (a database in memory, as every WASM database is, writes no checkpoint). Since 0.6.0 it no longer builds a separate columnar store. See the [Compact Store guide](../../operate/persistence/compact-store.md).

```javascript
const report = db.compact();
```

## Snapshots (Persistence)

Export/import the entire database as a binary snapshot for IndexedDB persistence:

```javascript
// Export
const snapshot = db.exportSnapshot();
// Store in IndexedDB...

// Import
const db2 = Database.importSnapshot(snapshot);
```

`importSnapshot(data, options)` and `importSnapshotSigned(data, key, options)` take the constructor's options and `maxSnapshotBytes`, the most bytes the snapshot may have: by default the memory limit (`memoryLimit`, or its 768 MiB default). A bigger snapshot is refused, naming the option, before it is decoded:

```javascript
const db3 = Database.importSnapshot(snapshot, { memoryLimit: 256 * 1024 * 1024, maxSnapshotBytes: 512 * 1024 * 1024 });
```

At its peak an import holds the snapshot, the database it builds and, for a graph of many small values, about as much again as the snapshot (the snapshot decoded); long texts move into the database without that copy. A snapshot is often smaller than the database it builds.

## Supported Query Languages

The WASM build supports query languages based on compile-time features:

| Feature | Language | Default |
|---------|----------|---------|
| `gql` | GQL | Yes |
| `cypher` | Cypher | No |
| `sparql` | SPARQL | No |
| `gremlin` | Gremlin | No |
| `graphql` | GraphQL | No |
| `sql-pgq` | SQL/PGQ | No |

The `full` feature enables all languages. The npm package `@grafeo-db/wasm` is built with `full` and has every language; `@grafeo-db/wasm-lite` is built with the default features and has GQL only, for a smaller bundle.

## Bundle Size

| Build | Size |
|-------|------|
| Lite (GQL only) | ~513 KB gzipped |
| AI variant (GQL + vector/text/hybrid search) | ~531 KB gzipped |

## Links

- [npm package](https://www.npmjs.com/package/@grafeo-db/wasm)
- [GitHub](https://github.com/GrafeoDB/grafeo/tree/main/crates/bindings/wasm)
