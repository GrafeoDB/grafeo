---
title: Path Queries
description: Variable-length paths and shortest path queries in GQL.
tags:
  - gql
  - paths
---

# Path Queries

GQL supports variable-length paths for traversing the graph.

## Variable-Length Patterns

```sql
-- One or more hops
MATCH TRAIL (a:Person)-[:KNOWS*]->(b:Person)
RETURN a.name, b.name

-- Exactly 2 hops
MATCH (a:Person)-[:KNOWS*2]->(b:Person)
RETURN a.name, b.name

-- 1 to 3 hops
MATCH (a:Person)-[:KNOWS*1..3]->(b:Person)
RETURN a.name, b.name

-- 1 to 5 hops
MATCH (a:Person)-[:KNOWS*..5]->(b:Person)
RETURN a.name, b.name

-- At least 2 hops
MATCH TRAIL (a:Person)-[:KNOWS*2..]->(b:Person)
RETURN a.name, b.name
```

## Path Variables

```sql
-- Capture the path
MATCH path = TRAIL (a:Person)-[:KNOWS*]->(b:Person)
WHERE a.name = 'Alix' AND b.name = 'Dave'
RETURN path

-- Path length
MATCH path = TRAIL (a:Person)-[:KNOWS*]->(b:Person)
WHERE a.name = 'Alix'
RETURN b.name, length(path) AS distance
ORDER BY distance
```

A path variable holds the whole path of its pattern: over several edges, `path` runs from the first node through every edge and node to the last.

```sql
-- Three nodes and two edges per path
MATCH path = (a:Person)-[:KNOWS]->(b:Person)-[:WORKS_AT]->(c:Company)
RETURN [n IN nodes(path) | n.name] AS names, length(path) AS hops
```

## Shortest Path

```sql
-- Find shortest path
MATCH path = shortestPath((a:Person)-[:KNOWS*]-(b:Person))
WHERE a.name = 'Alix' AND b.name = 'Dave'
RETURN path, length(path)

-- All shortest paths
MATCH path = allShortestPaths((a:Person)-[:KNOWS*]-(b:Person))
WHERE a.name = 'Alix' AND b.name = 'Dave'
RETURN path
```

## Path Filtering

```sql
-- Filter paths by node properties
MATCH path = TRAIL (a:Person)-[:KNOWS*]->(b:Person)
WHERE a.name = 'Alix'
  AND all(n IN nodes(path) WHERE n.active = true)
RETURN path

-- Filter by relationship properties
MATCH path = TRAIL (a:Person)-[:KNOWS*]->(b:Person)
WHERE a.name = 'Alix'
  AND all(r IN relationships(path) WHERE r.strength > 0.5)
RETURN path
```

## Path Functions

| Function | Description |
|----------|-------------|
| `nodes(path)` | List of nodes in path |
| `relationships(path)` / `edges(path)` | List of edges in path |
| `length(path)` | Number of edges in path |
| `isAcyclic(path)` | True if no node appears more than once |
| `isSimple(path)` | True if no node repeats except first = last |
| `isTrail(path)` | True if no edge repeats |

## ISO Path Quantifiers

The ISO standard uses curly-brace syntax as an alternative to `*m..n`. See [Pattern Matching](patterns.md#iso-path-quantifiers) for the full comparison.

```sql
-- ISO: 2 to 4 hops
MATCH (a:Person)-[:KNOWS]->{2,4}(b:Person)
RETURN a.name, b.name

-- ISO: exactly 3 hops
MATCH (a:Person)-[:KNOWS]->{3}(b:Person)
RETURN a.name, b.name
```

## Path Modes

Path modes restrict which traversals are valid. Place the mode keyword after the path variable, as below, or after `MATCH` for every pattern of the clause. A walk can go round a cycle without end, so an unbounded quantifier needs a mode other than `WALK` or a selector (see [Unbounded quantifiers](patterns.md#unbounded-quantifiers-need-a-mode-or-a-selector)); a `WALK` takes an upper bound.

```sql
-- WALK (default): repeated nodes and edges allowed, up to an upper bound
MATCH path = WALK (a:Person)-[:KNOWS*1..5]->(b:Person)
WHERE a.name = 'Alix'
RETURN b.name, length(path)

-- TRAIL: no edge can be visited more than once
MATCH path = TRAIL (a:Person)-[:KNOWS*]->(b:Person)
WHERE a.name = 'Alix'
RETURN b.name, length(path)

-- SIMPLE: no node visited more than once (except start = end)
MATCH path = SIMPLE (a:Person)-[:KNOWS*]->(b:Person)
WHERE a.name = 'Alix'
RETURN b.name, length(path)

-- ACYCLIC: strictly no repeated nodes
MATCH path = ACYCLIC (a:Person)-[:KNOWS*]->(b:Person)
WHERE a.name = 'Alix'
RETURN b.name, length(path)
```

Use path modes to control traversal behavior in cyclic graphs. `ACYCLIC` prevents infinite loops, while `TRAIL` allows revisiting nodes but not edges.

An unbounded `WALK` (`-[:KNOWS*]->` without a path mode or selector) is refused with `42001` before it runs: around a cycle its walks never end, so ISO GQL requires an upper bound, a path mode such as `TRAIL` or `ACYCLIC`, or a selector such as `ANY SHORTEST` (see [Unbounded quantifiers](patterns.md#unbounded-quantifiers-need-a-mode-or-a-selector)). A bounded walk (`-[:KNOWS*1..5]->`) returns every walk within its bounds.

Two limits end a path search that grows too large, and each error names its setting (see [Query limits](../../get-started/configuration.md#query-limits)): the memory one search may hold at once (the path search budget, `GRAFEO-S001`), and the work all the path searches of one statement may do together (the path expansion limit, 100 million by default: each edge a search reads to extend a path, and each node and edge it copies out of a path into a row, `GRAFEO-Q009`). A search for `DISTINCT` targets visits each node once and is not counted.

### Path Mode Inside Parenthesized Patterns (G049)

Path modes can also be placed inside a parenthesized quantified pattern, overriding any outer mode:

```sql
-- TRAIL mode inside quantified pattern
MATCH (s) (TRAIL (a)-[:KNOWS]->(b)){1,3} (t)
RETURN DISTINCT t.name

-- ACYCLIC inside, with outer WALK
MATCH WALK (s) (ACYCLIC (a)-[:KNOWS]->(b)){2,5} (t)
RETURN s.name, t.name
```

### Conditions Inside Parenthesized Patterns (G050)

The nodes and the edge of a parenthesized quantified pattern can have labels, properties and a `WHERE`, and so can
the pattern itself:

```sql
-- Only follow edges where the target meets a condition
MATCH (s) ((a:Person)-[:KNOWS]->(b:Person) WHERE b.age > 30){1,3} (t)
RETURN DISTINCT t.name

-- Combined with path mode
MATCH (s) (TRAIL (a)-[e:KNOWS]->(b) WHERE e.since > 2020){1,4} (t)
RETURN s.name, t.name
```

All of them hold for each step of the path, in every direction and path mode: `((a:Person)-[:KNOWS]->(b)){2}` needs
a `Person` at the start of both steps. A condition may read the other elements of the step (`a.x < b.x`), and
`((x)-[:R]->(x)){1,3}` repeats an edge from a node to itself. An `EXISTS` or `COUNT` on an
element of the step may follow one edge from it, as in `EXISTS { MATCH (b)-[:LIKES]->(:Post) }`; one that asks more of the
step fails with an error, and one that names no element of the step can be any subquery. The node patterns around the quantified pattern
(`(s:City)(...){1,3}(t)`) hold once, for the first and the last node of the path. `+` and `*` are accepted after a parenthesized pattern, with a path mode or selector
(see [Unbounded quantifiers](patterns.md#unbounded-quantifiers-need-a-mode-or-a-selector)).

A parenthesized pattern of more than one edge repeats as a whole within its bounds:
`((a)-[e1]->(m)-[e2]->(b)){1,3}` matches 1 to 3 repetitions of the segment, and its `WHERE` holds for each repetition.
Such a pattern needs an upper bound of at most 16 repetitions; without one, or with a larger one, it fails with an error.

Where the repeated pattern stands in a second pair of parentheses with a quantifier, as in
`MATCH (s) ((()-[:KNOWS]->()){2}){1} (t)`, the nodes beside it cannot have a label, properties or a `WHERE` yet, and
their names cannot be used elsewhere in the query; that is a syntax error. Where the outer parentheses repeat once,
leave them out: `MATCH (s:Person) (()-[:KNOWS]->()){2} (t) RETURN t.name`.

### Names Inside a Repeated Pattern

Inside a repeated pattern a name is the node or edge of one repetition. Outside it, the name is a list with one item
for each repetition, in path order (a group variable, ISO/IEC 39075:2024 16.7): `{1}` gives a list of one, and a path of
no repetitions an empty list. A pattern in parentheses without a quantifier, and `->?`, make no lists.

```sql
-- The last person of each path, and everyone before
MATCH (s:Person {name: 'Alix'}) ((a)-[e:KNOWS]->(b)){1,3} (t)
RETURN t.name, [p IN a | p.name] AS before, size(e) AS hops

-- One item: from the start, or with a negative index from the end
MATCH ((a:Person)-[:KNOWS]->(b)){2}
RETURN a[0].name, b[-1].name

-- An aggregate over a property of the edges is computed for each path
MATCH (s) ((a)-[e:KNOWS]->(b)){1,3} (t)
RETURN s.name, t.name, sum(e.weight) AS weight
```

A list has no property or label of its own, so `b.name`, `labels(b)`, `SET b.seen = true`, `DELETE b` and a later
`MATCH (b)` fail with an error before the statement runs. Name the first or the last node beside the pattern instead,
as `s` and `t` above. That is also faster: `RETURN DISTINCT t.name` visits each node once, where `b` needs every path.

A name in a repeated pattern joins with nothing, so one that is bound before it is an error as well. To start from a
known node, write it beside the pattern: `MATCH (p:Person {name: 'Alix'}) MATCH (p) (()-[:KNOWS]->(q)){1,3} ()`.
For an edge, give the repeated one its own name and look the known one up in its list:
`MATCH (a)-[e:KNOWS]->(b) MATCH (c)-[es:KNOWS]->{1,3}(d) WHERE e IN es`.
An aggregate over a list of nodes, such as `count(DISTINCT b)` or `avg(b.age)`, is an error too; `count(b)` counts the
paths. For one value over all paths, aggregate the last node, as in `avg(b[-1].age)`, or the node beside the pattern, as
in `avg(t.age)`. For one path, `size(b)` counts its nodes and `[p IN b | p.age]` lists their values.

An edge with a quantifier of its own is a list inside the pattern too, except in its own `WHERE`, which holds for each of
its edges: `((a)-[e:KNOWS WHERE e.since > 2020]->{1,2}(b)){1,3}`. With `{1}` on the only edge of a pattern in
parentheses, `e.since` in the pattern's `WHERE` still reads that edge; leave the `{1}` out where you need its properties.

## Path Search Prefixes

Search prefixes control how many matching paths are returned, for each pair of endpoints: the paths of a pattern are grouped by their first and last node (for each row the pattern starts from), and each group keeps its own selection. See [Pattern Matching](patterns.md#path-search-prefixes) for the complete list.

```sql
-- ANY SHORTEST: any one shortest path
MATCH path = ANY SHORTEST (a:Person)-[:KNOWS*]->(b:Person)
WHERE a.name = 'Alix' AND b.name = 'Dave'
RETURN path, length(path)

-- ALL SHORTEST: all paths of minimum length
MATCH path = ALL SHORTEST (a:Person)-[:KNOWS*]->(b:Person)
WHERE a.name = 'Alix' AND b.name = 'Dave'
RETURN path, length(path)

-- SHORTEST 3: the 3 shortest paths
MATCH path = SHORTEST 3 (a:Person)-[:KNOWS*]->(b:Person)
WHERE a.name = 'Alix' AND b.name = 'Dave'
RETURN path, length(path)

-- SHORTEST 2 GROUPS: every path of the 2 shortest lengths
MATCH path = SHORTEST 2 GROUPS (a:Person)-[:KNOWS*]->(b:Person)
WHERE a.name = 'Alix' AND b.name = 'Dave'
RETURN path, length(path)

-- ANY: one path to each person Alix reaches
MATCH path = ANY (a:Person {name: 'Alix'})-[:KNOWS*]->(b:Person)
RETURN b.name, length(path)

-- ANY SHORTEST TRAIL: the shortest path that takes no edge twice
MATCH path = ANY SHORTEST TRAIL (a:Person)-[:KNOWS]-{3,}(b:Person)
WHERE a.name = 'Alix' AND b.name = 'Dave'
RETURN path
```

The path mode of a search prefix restricts the paths it selects among: with a minimum of edges, the shortest walk may go back over an edge, which the shortest trail does not.

Shortest-path searches (these prefixes and `shortestPath`) only return paths that fit the edge's quantifier: `->+` or `-[:KNOWS*]->` is one or more hops, `->{1,3}` at most three, `->*` also pairs a node with itself (length 0), and an edge without a quantifier is a single hop. A pair of nodes without such a path has no row; use `OPTIONAL MATCH` to keep it with a null path.

The path variable holds the path found, with `nodes(path)` and `edges(path)`, and the variable of a quantified edge is the list of the path's edges. A property map or `WHERE` on the edge holds for every edge of the path: the search only takes such edges, so the shortest path is picked among the paths that meet it. A `WHERE` or `FILTER` after the pattern is checked on the path found instead. A search runs over a chain of edge patterns, fixed and quantified (`(m)-[:REPLY_OF]->*(p:Post)<-[:CONTAINER_OF]-(f:Forum)`): the length counts every edge, the node patterns between them filter at their place, and each of their variables binds, the variable of a quantified edge pattern to that edge pattern's edges. GQL's `shortestPath(...)` and `allShortestPaths(...)` forms, Grafeo's extension forms of `ANY SHORTEST` and `ALL SHORTEST`, take any chain those prefixes take and answer as they do (Cypher's take one relationship pattern, as in openCypher). Not supported in a selective pattern: a parenthesized or alternated pattern, a questioned edge pattern (`->?`), a variable bound at two places of the pattern, and an element `WHERE` that reads another element of the same path, unless it is the last node's.

The `WHERE` or property map of the last node may read one edge or one node of the path: `ANY (a)-[r:RATED]->(b WHERE r.stars = 4)` finds the same paths as `ANY (a)-[r:RATED WHERE r.stars = 4]->(b)`. A condition there that reads the whole path (`length(path)`), the list of a quantified edge pattern, two elements, or one in a subquery fails with `GRAFEO-Q004`. For `ANY`, the same pattern without it gives the pairs of nodes with `RETURN DISTINCT a, b`.

```sql
-- The shortest route that takes roads only
MATCH path = ANY SHORTEST (a:City {name: 'Amsterdam'})-[r:ROUTE WHERE r.kind = 'road']->+(b:City {name: 'Prague'})
RETURN [n IN nodes(path) | n.name] AS stops, [x IN r | x.km] AS legs
```

## Path Predicate Functions

Test structural properties of a captured path:

```sql
MATCH path = TRAIL (a:Person)-[:KNOWS*]->(b:Person)
WHERE a.name = 'Alix'
RETURN
    b.name,
    length(path) AS hops,
    isAcyclic(path) AS acyclic,
    isSimple(path) AS simple,
    isTrail(path) AS trail

-- Filter: only acyclic paths
MATCH path = TRAIL (a:Person)-[:KNOWS*]->(b:Person)
WHERE a.name = 'Alix' AND isAcyclic(path)
RETURN b.name, length(path)
```

## Paths as Values

Paths are first-class values in GQL (GV55). A path variable can be returned, compared and passed to functions:

```sql
-- Return the path itself
MATCH p = (a:Person {name: 'Alix'})-[:KNOWS]->(b:Person)
RETURN p

-- Path equality: two paths are equal if they traverse the same nodes and edges
MATCH p1 = (a:Person)-[:KNOWS]->(b:Person),
      p2 = (c:Person)-[:KNOWS]->(d:Person)
WHERE a = c AND b = d
RETURN p1 = p2 AS same_path
```
