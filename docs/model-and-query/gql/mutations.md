---
title: Mutations
description: Creating, updating and deleting graph data in GQL.
tags:
  - gql
  - mutations
---

# Mutations

GQL supports mutations for creating, updating and deleting graph data.

## Creating Nodes

```sql
-- Create a node
INSERT (:Person {name: 'Alix', age: 30})

-- Create multiple nodes
INSERT (:Person {name: 'Alix'})
INSERT (:Person {name: 'Gus'})

-- Create with multiple labels
INSERT (:Person:Employee {name: 'Harm'})
```

## Creating Edges

```sql
-- Create an edge between existing nodes
MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'})
INSERT (a)-[:KNOWS]->(b)

-- Create edge with properties
MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'})
INSERT (a)-[:KNOWS {since: 2020, strength: 'close'}]->(b)
```

## Updating Properties

```sql
-- Set a property
MATCH (p:Person {name: 'Alix'})
SET p.age = 31

-- Set multiple properties
MATCH (p:Person {name: 'Alix'})
SET p.age = 31, p.city = 'New York'

-- Set from another property
MATCH (p:Person)
SET p.displayName = p.firstName + ' ' + p.lastName
```

A `SET` runs one row at a time. A value reads what earlier rows wrote through a variable that the same `SET` writes, so `SET p.n = p.n + x` adds up over the rows (where `p.n` may have no value yet, write `SET p.n = coalesce(p.n, 0) + x`, as null plus `x` is null). Through any other variable it reads the graph as it was before the `SET` (since 0.6.5): `MATCH (a:P)-[:R]->(b:P) SET a.k = b.k + 1` gives each `a` the old `k` of its `b`, in any order of the rows. If the `SET` writes both variables (`SET a.k = b.k + 1, b.seen = true`), read the value first: `WITH a, b, b.k + 1 AS v SET a.k = v, b.seen = true`.

A property holds a value, never a node, an edge or a path, nor a list or a map with one in it. Writing one (`SET p.friend = q`, `INSERT (:Team {members: collect(q)})`) raises an invalid value type error (`22G12`), and the statement writes nothing. Create an edge to point at a node, or store ids:

```sql
-- Store the id of a node
MATCH (p:Person {name: 'Alix'})-[:KNOWS]->(q:Person {name: 'Gus'})
SET p.friendId = id(q)

-- Store the ids of a list of nodes
MATCH (p:Person {name: 'Alix'})-[:KNOWS]->(q)
WITH p, collect(q) AS friends
SET p.friendIds = [x IN friends | id(x)]
```

## Removing Properties

```sql
-- Remove a property
MATCH (p:Person {name: 'Alix'})
REMOVE p.temporaryField

-- Set to null (equivalent)
MATCH (p:Person {name: 'Alix'})
SET p.temporaryField = null
```

## Map Property Operations

### Replace All Properties

`SET n = {map}` replaces all existing properties with the map contents:

```sql
-- Replace all properties on a node
MATCH (p:Person {name: 'Alix'})
SET p = {name: 'Alix', age: 31, city: 'NYC'}
-- Any properties not in the map are removed
```

### Merge Properties

`SET n += {map}` merges the map into existing properties, keeping properties not in the map:

```sql
-- Add or update properties, keep existing ones
MATCH (p:Person {name: 'Alix'})
SET p += {city: 'NYC', role: 'engineer'}
-- Existing properties like name and age are preserved
```

The property and map items of one `SET` on the same variable apply in the order written: `SET p = {age: 31}, p.name = 'Alix'` leaves both `age` and `name`.

A value set on another variable reads the graph as it was before the map, unless a property of the map's own variable follows the map: `SET p = {age: 31}, q.other = p.age` stores the old age. A `UNIQUE` property is checked when its item is written, so `SET p = {email: 'a'}, q.email = 'b'` is refused while `q` holds `'a'`; write the item that frees the value first.

With either form, a null map (`SET p = null`, or a parameter that is null) changes nothing, and a value that is neither a map nor null (`SET p += 5`) raises an invalid value type error (`22G12`).

## Label Operations

```sql
-- Add labels to a node
MATCH (p:Person {name: 'Alix'})
SET p:Employee:Manager

-- Remove a label
MATCH (p:Person {name: 'Alix'})
REMOVE p:Manager
```

## Deleting Nodes

GQL supports two delete modes for nodes:

```sql
-- DELETE (or NODETACH DELETE): errors if the node has edges
MATCH (p:Person {name: 'Alix'})
DELETE p

-- Explicit NODETACH (same behavior as bare DELETE)
MATCH (p:Person {name: 'Alix'})
NODETACH DELETE p

-- DETACH DELETE: delete the node and all its connected edges
MATCH (p:Person {name: 'Alix'})
DETACH DELETE p

-- The edges may go in the same DELETE, in any order
MATCH (p:Person {name: 'Alix'})-[r]-()
DELETE p, r
```

The check comes at the end of the `DELETE` clause (since 0.6.4): a node is refused only for an edge that no row of the
clause names. `DELETE p DELETE r` is two clauses, so the first one still refuses `p`.

!!! tip
    Use `DELETE` (without DETACH) when you want to ensure no edges are accidentally removed. The query will fail if the node still has connections, giving you a chance to handle them explicitly.

## Deleting Edges

```sql
-- Delete specific edge
MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b:Person {name: 'Gus'})
DELETE r

-- Delete all edges of a type from a node
MATCH (p:Person {name: 'Alix'})-[r:KNOWS]->()
DELETE r
```

## DELETE with Expressions

DELETE targets can be general expressions, not just plain variables (GD04):

```sql
-- Delete using a property access expression
MATCH (n:Person)-[:MANAGES]->(dept:Department)
DELETE dept

-- Delete with a function expression
MATCH (n:Person)-[:HAS]->(item)
WHERE item.expired = true
DELETE item
```

## UNWIND (List Expansion)

Expand a list into individual rows. Useful for batch operations.

```sql
-- Unwind a literal list
UNWIND [1, 2, 3] AS x
RETURN x

-- Unwind with parameters (Python: db.execute(query, {'names': ['Alix', 'Gus']}))
UNWIND $names AS name
RETURN name

-- Batch create edges from a parameter list
UNWIND $edges AS e
MATCH (a:Person {name: e.from}), (b:Person {name: e.to})
INSERT (a)-[:KNOWS]->(b)
```

## FOR (GQL Standard List Iteration)

The GQL standard equivalent of UNWIND (ISO/IEC 39075 section 14.8).

```sql
-- Iterate over a list
FOR x IN [4, 5, 6]
RETURN x

-- Batch insert nodes
FOR person IN $people
INSERT (:Person {name: person.name, age: person.age})
```

### FOR WITH ORDINALITY / OFFSET

Track the position of each element during iteration:

```sql
-- 1-based index (ORDINALITY)
FOR x IN ['a', 'b', 'c'] WITH ORDINALITY i
RETURN x, i
-- Returns: ('a', 1), ('b', 2), ('c', 3)

-- 0-based index (OFFSET)
FOR x IN ['a', 'b', 'c'] WITH OFFSET i
RETURN x, i
-- Returns: ('a', 0), ('b', 1), ('c', 2)
```

## Merge (Upsert)

```sql
-- Create if not exists, match if exists
MERGE (p:Person {email: 'alix@example.com'})
SET p.lastSeen = timestamp()
RETURN p

-- Merge with different actions
MERGE (p:Person {email: 'alix@example.com'})
ON CREATE SET p.created = timestamp()
ON MATCH SET p.lastSeen = timestamp()
RETURN p

-- Merge relationships
MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'})
MERGE (a)-[r:KNOWS]->(b)
ON CREATE SET r.since = 2024
RETURN r

-- Merge with UNWIND for batch upserts
UNWIND $people AS person
MERGE (p:Person {email: person.email})
ON CREATE SET p.name = person.name, p.created = timestamp()
ON MATCH SET p.lastSeen = timestamp()
```

A null in the pattern is an error (`GRAFEO-Q002`), and the statement writes nothing. In `MERGE (t:T {id: r.id, nick: r.nick})`, take a property that may be null out of the pattern and set it after (`MERGE (t:T {id: r.id}) SET t.nick = r.nick`), and leave out rows without a key first (`WITH r WHERE r.id IS NOT NULL`). An empty field of a CSV file is null.

A node bound earlier in the query cannot be merged again: `MATCH (a) MERGE (a)` and `MERGE (m) MERGE (m)` are refused, with or without labels or properties. Merge a pattern around the bound node instead, as `MERGE (a)-[r:KNOWS]->(b)` does. In that pattern a bound node is written by its name alone: a label or a property on it is refused, and so is a bound name for the relationship.

When the pattern matches more than one existing node or relationship, `MERGE` binds each of them, one row per
match, and `ON MATCH` and a later `SET` apply to all of them.

Two transactions that MERGE the same pattern do not both create it: the second fails with the retryable `GRAFEO-T001`, so retry the statement or the transaction, and the retry matches. `INSERT` and `CREATE` of the same node still add one each time (see [MERGE and concurrent transactions](../../operate/transactions.md#merge-and-concurrent-transactions)).

## LOAD DATA (Multi-Format Import)

Import data from external files directly in GQL:

```sql
-- CSV import
LOAD DATA FROM 'data/people.csv' FORMAT CSV WITH HEADERS AS row
INSERT (:Person {name: row.name, age: CAST(row.age AS INT)})

-- JSONL import (requires jsonl-import feature)
LOAD DATA FROM 'data/events.jsonl' FORMAT JSONL AS event
INSERT (:Event {type: event.type, timestamp: event.ts})

-- Parquet import (requires parquet-import feature)
LOAD DATA FROM 'data/records.parquet' FORMAT PARQUET AS rec
INSERT (:Record {id: rec.id, value: rec.value})
```

`CAST` of a field that spells no number fails the whole statement with `22018`; use `toInteger(row.age)` to store
null for such rows instead. A quoted CSV field may hold line breaks, also in the header, and a quote that is never
closed fails with the line it opens on.

## EXPLAIN and PROFILE

Inspect query plans without or with execution:

```sql
-- Show optimized logical plan (no execution)
EXPLAIN MATCH (p:Person)-[:KNOWS]->(f:Person)
WHERE p.name = 'Alix'
RETURN f.name

-- Execute and return per-operator metrics (rows, time, calls)
PROFILE MATCH (p:Person)-[:KNOWS]->(f:Person)
WHERE p.name = 'Alix'
RETURN f.name
```
