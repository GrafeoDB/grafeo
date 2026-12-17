---
title: Pattern Matching
description: Advanced pattern matching in Cypher.
tags:
  - cypher
  - patterns
---

# Pattern Matching

Pattern matching is the core of Cypher. This guide covers node and edge patterns in detail.

## Node Patterns

```cypher
// Any node
(n)

// Node with label
(p:Person)

// Node with multiple labels
(e:Person:Employee)

// Node with properties
(p:Person {name: 'Alix'})

// Anonymous node (no variable)
(:Person)
```

## Edge Patterns

```cypher
// Outgoing edge
(a)-[:KNOWS]->(b)

// Incoming edge
(a)<-[:KNOWS]-(b)

// Either direction
(a)-[:KNOWS]-(b)

// Any edge type
(a)-[r]->(b)

// Edge with properties
(a)-[:KNOWS {since: 2020}]->(b)
```

## Complex Patterns

```cypher
// Chain of relationships
MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(c)
RETURN a.name, b.name, c.name

// Multiple patterns
MATCH (a:Person)-[:KNOWS]->(b), (a)-[:WORKS_AT]->(c)
RETURN a.name, b.name, c.name

// Triangle pattern
MATCH (a)-[:KNOWS]->(b)-[:KNOWS]->(c)-[:KNOWS]->(a)
RETURN a.name, b.name, c.name
```

## Multiple Relationship Types

```cypher
// Match any of multiple types
MATCH (a)-[:KNOWS|:WORKS_WITH]->(b)
RETURN a.name, b.name

// Match with type variable
MATCH (a)-[r:KNOWS|:WORKS_WITH]->(b)
RETURN a.name, type(r), b.name
```

## Optional Patterns

```cypher
// Return results even if pattern doesn't match
MATCH (p:Person)
OPTIONAL MATCH (p)-[:HAS_PET]->(pet)
RETURN p.name, pet.name
```

A `WHERE` right after an `OPTIONAL MATCH` decides which matches count, also when it reads a variable bound
before: a row none of whose matches pass it keeps `null`. An `OPTIONAL MATCH` can also start a query (no match
gives one row of `null`s), and `EXISTS { }` and `COUNT { }` take `OPTIONAL MATCH` clauses.

## Bound Variables

A variable keeps the kind it was bound as, a node, a relationship, a path or a value, for the rest of the query. These are refused, as openCypher refuses them:

```cypher
// A path's name used as a node, and a list of nodes matched as a node
MATCH p = (p)-->() RETURN p
WITH [n] AS users MATCH (users) RETURN users

// A property of a path
MATCH p = (a)-->(b) RETURN p.name

// A node, a relationship or a path as a condition
MATCH (n) WHERE n RETURN n
MATCH (n) WHERE NOT n RETURN n

// size() of a pattern: count it with COUNT { } instead
MATCH (n) RETURN size((n)-->())
```

A list of relationships still binds a variable-length relationship: `[rs*]`.

Three forms still run in 0.6, and are refused from 0.7.0:

- a pattern condition that names a new variable: `WHERE (a)-->(b)`;
- a pattern returned, passed on with `WITH` or set as a value;
- `MATCH (a) CREATE (a)` of a lone bound node (see [Merge](mutations.md#merge-upsert)).
