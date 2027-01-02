---
title: Centrality Algorithms
description: Centrality measures for graph analysis.
tags:
  - algorithms
  - centrality
---

# Centrality Algorithms

Centrality algorithms identify the most important nodes in a graph.

## PageRank

Measures node importance based on incoming links.

```python
import grafeo

db = grafeo.GrafeoDB()
algs = db.algorithms

scores = algs.pagerank()

for node_id, score in scores.items():
    print(f"Node {node_id}: {score:.4f}")
```

### From Chosen Nodes

`sources` ranks from the given nodes instead of from every node (a
personalized PageRank). The walk starts at them, and both its random jump and
the score of a node with no way out go back to them, in equal parts. What is
near them scores higher. A node they cannot reach scores 0, and so can a node
farther away than the walk gets before it stops: a smaller `tolerance` and a
larger `max_iterations` reach farther.

```python
home = db.create_node(["Page"], {"name": "home"})
about = db.create_node(["Page"], {"name": "about"})
db.create_edge(home.id, about.id, "LINKS", {})

scores = db.algorithms.pagerank(sources=[home.id])
```

```sql
CALL grafeo.pagerank({sources: [12, 40]}) YIELD node_id, score
```

`sources` is a list of node ids, and the order of the list and repeats in it
change nothing. An empty list is an error, and so is a source that is not a
node of the graph, or of the projection, being ranked. A procedure argument is
a constant, so ids from an earlier query go in as a parameter:
`CALL grafeo.pagerank({sources: $ids})`.

In Python with `key=`, the sources are values of the key instead of node ids,
and a value that no node in scope holds is an error:

```python
scores = db.algorithms.pagerank(sources=["home"], key="name")
```

With `damping` at 1 there is no random jump, so the sources only set where the
walk starts and where the score of a dead end returns; on a graph that cycles
the scores may never settle, and with a `tolerance` above 0 `CALL` warns when
they have not.

### Use Cases

- Search engine ranking
- Social influence analysis
- Citation importance

## Betweenness Centrality

Measures how often a node lies on shortest paths.

```python
algs = db.algorithms
scores = algs.betweenness_centrality()
```

By default a score is the share of the ordered pairs of other nodes whose shortest
paths pass through the node, at most 1; `normalized=False` gives the plain sum.

### Use Cases

- Identifying bridges/brokers
- Network vulnerability analysis
- Information flow bottlenecks

## Closeness Centrality

Measures average distance to all other nodes.

```python
algs = db.algorithms
scores = algs.closeness_centrality()
```

### Use Cases

- Identifying well-connected nodes
- Optimal placement problems
- Influence spread analysis

## Degree Centrality

Simple count of connections.

```python
algs = db.algorithms
scores = algs.degree_centrality()
```

### Use Cases

- Quick importance estimate
- Hub identification
- Activity analysis
