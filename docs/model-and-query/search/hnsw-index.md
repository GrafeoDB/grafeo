---
title: HNSW Index
description: Hierarchical Navigable Small World index for fast approximate nearest neighbor search.
tags:
  - vector-search
  - hnsw
  - index
---

# HNSW Index

The HNSW (Hierarchical Navigable Small World) index provides O(log n) approximate nearest neighbor search, making vector queries fast even with millions of vectors.

## Overview

HNSW builds a multi-layer graph structure where:

- Higher layers have fewer nodes for fast global navigation
- Lower layers have more connections for accurate local search
- Search starts at the top layer and descends to find nearest neighbors

## Creating an HNSW Index

### GQL Syntax

```sql
-- Create a vector index on the embedding property
CREATE VECTOR INDEX movie_embeddings ON :Movie(embedding)
  DIMENSION 384 METRIC 'cosine'

-- Dimensions and metric are optional (defaults: auto-detect dimensions, cosine)
CREATE VECTOR INDEX document_embeddings ON :Document(embedding)
  DIMENSION 768 METRIC 'euclidean'
```

### Python API

```python
import grafeo

db = grafeo.GrafeoDB()

# Create index with default settings
db.create_vector_index(
    "Movie",             # label
    "embedding",         # property
    dimensions=384,      # optional
    metric="cosine"      # optional (default: cosine)
)

# With HNSW tuning parameters
db.create_vector_index(
    "Document",
    "embedding",
    dimensions=768,
    metric="euclidean",
    m=32,                # connections per node (default: 16)
    ef_construction=256  # build-time quality (default: 128)
)
```

## Configuration Parameters

| Parameter | Default | Description |
| --------- | ------- | ----------- |
| `dimensions` | Required | Number of dimensions in vectors |
| `metric` | `cosine` | Distance metric: `cosine`, `euclidean`, `dot_product`, `manhattan` |
| `m` | 16 | Max connections per node (higher = better recall, more memory) |
| `ef_construction` | 128 | Build-time beam width (higher = better index quality, slower build) |
| `ef_search` | 50 | Search-time beam width (higher = better recall, slower search) |

## What the Index Takes

A vector index is an index, not a type constraint on its property. For each node with the index's label:

- A vector, or a list of numbers (taken as the vector of their nearest 32-bit floats), is indexed. It must have the index's dimensions and finite values; otherwise the write, or the index build, fails with `GRAFEO-V001`.
- A list with an element that is not a number is refused the same way, at a write and at the build.
- Any other value (a string such as `'pending'`, a number, a map, a boolean, null, or no value) is written as the property allows and left out of the index. A search never returns that node.
- A vector of other dimensions, or with a value that is not finite, that a database file already holds is left out of the index; `rebuild_vector_index` fails and names the node.

A node whose vector is replaced by such a value leaves the index, and it is indexed again once it holds a vector. So a placeholder can stand in for an embedding that is computed later:

```sql
INSERT (:Paper {title: 'Graph Search', embedding: 'pending'})
-- later, once the embedding is ready
MATCH (p:Paper {title: 'Graph Search'}) SET p.embedding = vector([0.12, 0.83, 0.41])
```

## Tuning Parameters

### M (Connections per Node)

Controls the graph connectivity:

- **Lower (8-12)**: Faster build, less memory, lower recall
- **Default (16)**: Good balance for most use cases
- **Higher (24-48)**: Better recall, more memory, slower build

Configure via the Python/Node.js API `create_vector_index()` parameter.

### ef_construction (Build Quality)

Controls index build quality:

- **Lower (64)**: Faster build, slightly lower quality
- **Default (128)**: Good balance
- **Higher (256-512)**: Best quality, slower build

Configure via the Python/Node.js API `create_vector_index()` parameter.

### ef_search (Search Quality)

Controls search-time recall:

```python
# Adjust at query time
result = db.execute("""
    MATCH (d:Document)
    RETURN d.title, cosine_similarity(d.embedding, $query) AS sim
    ORDER BY sim DESC
    LIMIT 10
""", {"query": embedding}, ef_search=100)  # Higher ef for better recall
```

## Performance Characteristics

### Time Complexity

| Operation | Complexity |
| --------- | ---------- |
| Build | O(n log n) |
| Insert | O(log n) |
| Search | O(log n) |
| Delete | O(log n) |

### Memory Usage

Approximate memory per vector:

```
memory = dimensions * 4 bytes (f32)
       + m * 2 * 8 bytes (connections)
       + overhead (~50 bytes)
```

For 1 million 384-dimensional vectors with m=16:

```
1M * (384 * 4 + 16 * 2 * 8 + 50) ≈ 1.8 GB
```

## Recall vs Speed Tradeoffs

| Configuration | Recall | Search Time | Memory |
| ------------- | ------ | ----------- | ------ |
| m=8, ef=25 | ~85% | Fastest | Lowest |
| m=16, ef=50 (default) | ~95% | Fast | Medium |
| m=32, ef=100 | ~99% | Moderate | Higher |
| m=48, ef=200 | ~99.5% | Slower | Highest |

## Best Practices

### 1. Choose the Right Metric

```sql
-- For text embeddings (usually normalized)
CREATE VECTOR INDEX idx ON :Doc(embedding) METRIC 'cosine'

-- For image embeddings or spatial data
CREATE VECTOR INDEX idx ON :Doc(embedding) METRIC 'euclidean'

-- For retrieval models with dot product training
CREATE VECTOR INDEX idx ON :Doc(embedding) METRIC 'dot_product'
```

### 2. Build Index After Bulk Loading

```python
# Load data first
for doc in documents:
    db.execute("INSERT (:Document {title: $title, embedding: $emb})",
               {"title": doc.title, "emb": doc.embedding})

# Then create index (faster than incremental inserts)
db.create_vector_index("Document", "embedding", dimensions=384, metric="cosine")
```

### 3. Monitor Recall

Periodically verify recall against brute-force search:

```python
# Sample query
query = get_random_query()

# HNSW result
hnsw_result = db.execute("MATCH (d:Document) RETURN d.id ORDER BY cosine_similarity(d.embedding, $q) DESC LIMIT 10",
                          {"q": query})

# Compare with brute-force (on small sample)
# to ensure HNSW recall meets requirements
```

## Combining with Quantization

`create_vector_index` takes a `quantization`: `scalar`, `binary` or `product`. An index reads the
vectors from the nodes and holds no copy of them, so quantization does not make it smaller. See
[In a Vector Index](quantization.md#in-a-vector-index) for what each one keeps and how it searches.

## Next Steps

- [**Quantization**](quantization.md) - Compress vectors into codes
- [**Python API**](../../languages/python/vector-search.md) - Low-level Python bindings
