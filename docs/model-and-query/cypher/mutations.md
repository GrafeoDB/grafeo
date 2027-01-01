---
title: Mutations
description: Creating, updating and deleting graph data in Cypher.
tags:
  - cypher
  - mutations
---

# Mutations

Cypher supports mutations for creating, updating and deleting graph data. A query that ends with an update
(`CREATE`, `MERGE`, `SET`, `REMOVE`, `DELETE`, `FOREACH` or a `CALL` subquery without `RETURN`) has no result, as
in openCypher: no rows and no columns. End it with `RETURN` to get values back; the result's write counters say
what it changed either way.

## Creating Nodes

```cypher
// Create a node
CREATE (p:Person {name: 'Alix', age: 30})
RETURN p

// Create multiple nodes
CREATE (a:Person {name: 'Alix'})
CREATE (b:Person {name: 'Gus'})

// Create with multiple labels
CREATE (e:Person:Employee {name: 'Harm'})
```

## Creating Relationships

```cypher
// Create a relationship between existing nodes
MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'})
CREATE (a)-[:KNOWS]->(b)

// Create relationship with properties
MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'})
CREATE (a)-[:KNOWS {since: 2020, strength: 'close'}]->(b)

// Create nodes and relationships together
CREATE (a:Person {name: 'Alix'})-[:KNOWS]->(b:Person {name: 'Gus'})
RETURN a, b
```

## Updating Properties

```cypher
// Set a property
MATCH (p:Person {name: 'Alix'})
SET p.age = 31

// Set multiple properties
MATCH (p:Person {name: 'Alix'})
SET p.age = 31, p.city = 'New York'

// Set from another property
MATCH (p:Person)
SET p.displayName = p.firstName + ' ' + p.lastName

// Replace all properties
MATCH (p:Person {name: 'Alix'})
SET p = {name: 'Alix', age: 31, city: 'NYC'}

// Add to existing properties
MATCH (p:Person {name: 'Alix'})
SET p += {city: 'NYC', active: true}
```

A `SET` runs one row at a time. A value reads what earlier rows wrote through a variable that the same `SET` writes, so `SET p.n = p.n + x` adds up over the rows (where `p.n` may have no value yet, write `SET p.n = coalesce(p.n, 0) + x`, as null plus `x` is null). Through any other variable it reads the graph as it was before the `SET` (since 0.6.5): `MATCH (a:P)-[:R]->(b:P) SET a.k = b.k + 1` gives each `a` the old `k` of its `b`, in any order of the rows. If the `SET` writes both variables (`SET a.k = b.k + 1, b.seen = true`), read the value first: `WITH a, b, b.k + 1 AS v SET a.k = v, b.seen = true`.

A property holds a value, never a node, a relationship or a path, nor a list or a map with one in it. Writing one (`SET p.friend = q`, `CREATE (:Team {members: collect(q)})`) raises an invalid value type error (`22G12`), and the statement writes nothing. Create a relationship to point at a node, or store ids:

```cypher
// Store the id of a node
MATCH (p:Person {name: 'Alix'})-[:KNOWS]->(q:Person {name: 'Gus'})
SET p.friendId = id(q)

// Store the ids of a list of nodes
MATCH (p:Person {name: 'Alix'})-[:KNOWS]->(q)
WITH p, collect(q) AS friends
SET p.friendIds = [x IN friends | id(x)]
```

## Removing Properties

```cypher
// Remove a property
MATCH (p:Person {name: 'Alix'})
REMOVE p.temporaryField

// Set to null (equivalent)
MATCH (p:Person {name: 'Alix'})
SET p.temporaryField = null
```

## Deleting Nodes

```cypher
// Delete a node (must have no relationships)
MATCH (p:Person {name: 'Alix'})
DELETE p

// Delete node and all its relationships
MATCH (p:Person {name: 'Alix'})
DETACH DELETE p

// The relationships may go in the same DELETE, in any order
MATCH (p:Person {name: 'Alix'})-[r]-()
DELETE p, r
```

The check comes at the end of the `DELETE` clause (since 0.6.4): a node is refused only for a relationship that no row
of the clause names.

## Deleting Relationships

```cypher
// Delete specific relationship
MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b:Person {name: 'Gus'})
DELETE r

// Delete all relationships of a type from a node
MATCH (p:Person {name: 'Alix'})-[r:KNOWS]->()
DELETE r
```

## UNWIND (List Expansion)

Expand a list into individual rows. Useful for batch operations.

```cypher
// Unwind a literal list
UNWIND [1, 2, 3] AS x
RETURN x

// Unwind with parameters (Python: db.execute_cypher(query, {'names': ['Alix', 'Gus']}))
UNWIND $names AS name
RETURN name

// Batch create relationships from a parameter list
UNWIND $edges AS e
MATCH (a:Person {name: e.from}), (b:Person {name: e.to})
CREATE (a)-[:KNOWS]->(b)
```

## Merge (Upsert)

```cypher
// Create if not exists, match if exists
MERGE (p:Person {email: 'alix@example.com'})
SET p.lastSeen = timestamp()
RETURN p

// Merge with different actions
MERGE (p:Person {email: 'alix@example.com'})
ON CREATE SET p.created = timestamp()
ON MATCH SET p.lastSeen = timestamp()
RETURN p

// Merge relationships
MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'})
MERGE (a)-[:KNOWS]->(b)

// Merge with inline relationship SET
MERGE (a:Person {id: 1})-[r:KNOWS]->(b:Person {id: 2})
SET r.weight = 0.5
```

A null in the pattern is an error (`GRAFEO-Q002`), and the statement writes nothing. In `MERGE (t:T {id: r.id, nick: r.nick})`, take a property that may be null out of the pattern and set it after (`MERGE (t:T {id: r.id}) SET t.nick = r.nick`), and leave out rows without a key first (`WITH r WHERE r.id IS NOT NULL`). An empty field of a CSV file is null.

A node bound earlier in the query cannot be merged again: `MATCH (a) MERGE (a)` and `MERGE (m) MERGE (m)` are refused, with or without labels or properties, and so is a bound node given labels or properties in a `CREATE`, such as `MATCH (a) CREATE (a:Person)`. Merge a pattern around the bound node instead, as `MERGE (a)-[:KNOWS]->(b)` does. `CREATE` also refuses a variable-length relationship. `MATCH (a) CREATE (a)` of a lone bound node still runs, and is refused from 0.7.0.

When the pattern matches more than one existing node or relationship, `MERGE` binds each of them, one row per
match, and `ON MATCH` and a later `SET` apply to all of them.

Two transactions that MERGE the same pattern do not both create it: the second fails with the retryable `GRAFEO-T001`, so retry the statement or the transaction, and the retry matches. `INSERT` and `CREATE` of the same node still add one each time (see [MERGE and concurrent transactions](../../operate/transactions.md#merge-and-concurrent-transactions)).

## FOREACH

Iterate over a list and execute mutations for each element. `FOREACH` passes each row on once, unchanged; its
variable and what its updates bind are not visible after it. With several clauses inside, all of them run for one
element before the next, so a clause reads what the elements before its own wrote:

```cypher
// Create nodes from a list
FOREACH (name IN ['Alix', 'Gus', 'Vincent'] |
    CREATE (:Person {name: name})
)

// Update nodes from a list
MATCH (p:Person)
WITH collect(p) AS people
FOREACH (person IN people |
    SET person.updated = true
)
```

## CALL Subqueries

Run a subquery for each input row. The subquery sees the outer variables its importing `WITH` lists, or the ones
a variable scope clause names (`CALL (p) { ... }`, `CALL (*) { ... }` for all of them, `CALL () { ... }` for
none). An importing `WITH` only lists variables: a `WHERE`, `DISTINCT`, alias or expression in it, or an
`ORDER BY`, `SKIP` or `LIMIT` right after it, is an error (a second `WITH` can do those). The imported variables
stay visible in the whole body, as in openCypher, also after a later `WITH` that leaves them out:
`CALL (p) { MATCH (p)-[:KNOWS]->(f) WITH count(f) AS n RETURN p.name AS name, n }` gives one row per person,
`0` for one who knows nobody. A subquery returns new
names only, so rename an imported variable to return it (`RETURN p AS person`). A subquery without a final
`RETURN` (a unit subquery) runs for its writes and passes each row on once, as it came in, as `FOREACH` does:
nothing it binds is visible after it.

```cypher
// Per-person friend count via subquery
MATCH (p:Person)
CALL {
    WITH p
    MATCH (p)-[:KNOWS]->(friend)
    RETURN count(friend) AS friend_count
}
RETURN p.name, friend_count

// Subquery with mutations
MATCH (p:Person)
CALL {
    WITH p
    MATCH (p)-[:OWNS]->(item:Item)
    WHERE item.expired = true
    DETACH DELETE item
    RETURN count(*) AS deleted
}
RETURN p.name, deleted

// Each person's oldest friend, with a scope clause (a person who knows nobody is left out)
MATCH (p:Person)
CALL (p) {
    MATCH (p)-[:KNOWS]->(friend)
    RETURN friend.name AS oldest_friend ORDER BY friend.age DESC LIMIT 1
}
RETURN p.name, oldest_friend

// Parts joined by UNION, each with its own importing WITH
MATCH (p:Person)
CALL {
    WITH p MATCH (p)-[:KNOWS]->(other) RETURN other.name AS contact
    UNION
    WITH p MATCH (other)-[:KNOWS]->(p) RETURN other.name AS contact
}
RETURN p.name, contact
```

## UNION

Combine results from multiple queries:

```cypher
// UNION (deduplicates rows)
MATCH (p:Person) WHERE p.city = 'Amsterdam'
RETURN p.name AS name
UNION
MATCH (p:Person) WHERE p.city = 'Berlin'
RETURN p.name AS name

// UNION ALL (keeps duplicates)
MATCH (p:Person)-[:LIVES_IN]->(c:City)
RETURN c.name AS city
UNION ALL
MATCH (p:Person)-[:WORKS_IN]->(c:City)
RETURN c.name AS city
```

## LOAD CSV

Import data from CSV files:

```cypher
// With headers (access fields by name)
LOAD CSV WITH HEADERS FROM 'data/people.csv' AS row
CREATE (:Person {name: row.name, age: toInteger(row.age)})

// Without headers (access fields by index)
LOAD CSV FROM 'data/people.csv' AS row
CREATE (:Person {name: row[0], age: toInteger(row[1])})

// Custom field terminator
LOAD CSV WITH HEADERS FROM 'data/people.tsv' AS row FIELDTERMINATOR '\t'
CREATE (:Person {name: row.name})

// File URI
LOAD CSV WITH HEADERS FROM 'file:///data/people.csv' AS row
RETURN row.name
```

After another clause, `LOAD CSV` gives the file's rows for each row before it, whose variables stay in scope: `MATCH (c:City) LOAD CSV FROM 'data/people.csv' AS row` gives every city with every line of the file. The file is then held in memory while the clause runs, so put `LOAD CSV` first for a large file.

!!! note "File path restrictions"
    LOAD CSV reads from the local filesystem only. You can give a path, relative to the working directory or absolute (e.g., `'data/people.csv'`, `'/srv/data/people.csv'`), or a `file:` URL as RFC 8089 reads it: `'file:///srv/data/people.csv'` and `'file://localhost/srv/data/people.csv'` both name `/srv/data/people.csv`, and on Windows `'file:///C:/data/people.csv'` names `C:/data/people.csv`. A URL always names an absolute path; `%20` in it is a space. A `file:` URL with another host, and remote URLs such as `http://` or `https://`, are refused.

A quoted field may hold line breaks, also in the header, and is read as one value. A quote that is never closed fails with the line it opens on.

## Schema DDL

Create and manage indexes and constraints:

The name after `INDEX` or `CONSTRAINT` is optional. Without one, an index is named after its label and
properties (`Person_name_index`) and a constraint after its label, properties and kind
(`Person_email_unique`), the names `SHOW` lists and `DROP` takes.

```cypher
// Create index (named Person_name_index)
CREATE INDEX FOR (p:Person) ON (p.name)

// Create a named index
CREATE INDEX person_name FOR (p:Person) ON (p.name)

// Create vector index, with its options
CREATE INDEX FOR (n:Document) ON (n.embedding) USING VECTOR {dimensions: 384, metric: 'cosine'}

// Create text index (BM25), optionally with k1, b, tokenizer and stop_words
CREATE INDEX FOR (n:Article) ON (n.content) USING TEXT
CREATE INDEX FOR (n:Article) ON (n.content) USING TEXT {k1: 1.2, b: 0.75}

// USING BTREE is refused: an ordered index for range lookups is not available yet

// Create constraint (named Person_email_unique)
CREATE CONSTRAINT FOR (p:Person) REQUIRE p.email IS UNIQUE
CREATE CONSTRAINT FOR (p:Person) REQUIRE p.name IS NOT NULL

// Create a node key: required and unique together (see the GQL schema guide)
CREATE CONSTRAINT person_key FOR (p:Person) REQUIRE (p.firstName, p.lastName) IS NODE KEY

// List indexes and constraints
SHOW INDEXES
SHOW CONSTRAINTS

// Drop
DROP INDEX index_name
DROP CONSTRAINT constraint_name
```

A constraint over data that already breaks it is refused with `GRAFEO-V001`, naming the constraint and a value that breaks it.

## EXPLAIN and PROFILE

```cypher
// Show query plan without executing
EXPLAIN MATCH (p:Person)-[:KNOWS]->(f:Person)
RETURN f.name

// Execute and return per-operator metrics
PROFILE MATCH (p:Person)-[:KNOWS]->(f:Person)
RETURN f.name
```
