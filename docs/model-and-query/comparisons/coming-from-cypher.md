---
title: Coming from Cypher
description: What changes when you move a query from Cypher to GQL in Grafeo.
tags:
  - gql
  - cypher
  - migration
---

# Coming from Cypher

Grafeo runs openCypher and ISO GQL on the same database, and most Cypher queries read much the same in GQL. This
page lists the places where the same query gives other rows in GQL, or where GQL writes it another way.

## Path Mode

A variable-length pattern in GQL matches walks by default (`WALK`): a walk may use an edge more than once, so it can
go back along the edge it came in on. openCypher uses each relationship at most once in a pattern, as a trail. On a
graph with one edge, Alix KNOWS Gus:

=== "Cypher"

    ```cypher
    MATCH (a:Person {name: 'Alix'})-[:KNOWS*1..2]-(b)
    RETURN b.name
    // Gus
    ```

=== "GQL"

    ```sql
    MATCH (a:Person {name: 'Alix'})-[:KNOWS]-{1,2}(b)
    RETURN b.name
    -- Gus, and Alix (the walk Alix, Gus, Alix)

    -- The rows Cypher gives: no edge twice
    MATCH TRAIL (a:Person {name: 'Alix'})-[:KNOWS]-{1,2}(b)
    RETURN b.name
    -- Gus
    ```

Write `MATCH TRAIL ...` to get Cypher's rows. See [Path Modes](../gql/paths.md#path-modes) for `ACYCLIC` and `SIMPLE`.

## Numbers With a Point

In GQL a number with a point is an exact `DECIMAL`; in Cypher it is a float:

=== "Cypher"

    ```cypher
    RETURN 0.1 + 0.2 = 0.3 AS exact
    // false
    ```

=== "GQL"

    ```sql
    RETURN 0.1 + 0.2 = 0.3 AS exact
    -- true
    ```

A decimal compares with a float by value, so `WHERE n.score > 0.77` keeps the same rows of a float property in both
languages. For a float in GQL, write an exponent (`0.77e0`) or the suffix `F` (`0.77F`), or pass the value as a
parameter. See [Exact and Approximate Numbers](../gql/types.md#exact-and-approximate-numbers).

## Quantifiers

ISO GQL writes the repetition after the edge: `-[:KNOWS]->{1,3}` for Cypher's `-[:KNOWS*1..3]->`, and
`MATCH TRAIL ... -[:KNOWS]->{1,}` for `-[:KNOWS*]->`. Cypher's variable-length relationships never repeat a
relationship, which is GQL's `TRAIL`; and GQL refuses an unbounded quantifier without a path mode or a selector
(`42001`), since a walk around a cycle never ends (see
[Unbounded quantifiers](../gql/patterns.md#unbounded-quantifiers-need-a-mode-or-a-selector)).

=== "Cypher"

    ```cypher
    MATCH (a:Person {name: 'Alix'})-[:KNOWS*1..3]->(b)
    RETURN DISTINCT b.name
    ```

=== "GQL"

    ```sql
    MATCH (a:Person {name: 'Alix'})-[:KNOWS]->{1,3}(b)
    RETURN DISTINCT b.name
    ```

Grafeo's GQL also takes the Cypher form `-[:KNOWS*1..3]->`, but only the ISO form runs in other GQL engines.

## WITH, UNWIND and LET

ISO GQL has no `WITH`: bind a value with `LET`, and keep rows with `FILTER` or a `WHERE` after a `MATCH`. Cypher's
`UNWIND list AS x` is `FOR x IN list`.

=== "Cypher"

    ```cypher
    MATCH (n:Person)
    WITH n, n.age * 2 AS doubled
    RETURN n.name, doubled

    MATCH (p:Person)
    UNWIND p.hobbies AS h
    RETURN p.name, h
    ```

=== "GQL"

    ```sql
    MATCH (n:Person)
    LET doubled = n.age * 2
    RETURN n.name, doubled

    MATCH (p:Person)
    FOR h IN p.hobbies
    RETURN p.name, h
    ```

Grafeo's GQL also takes `WITH`, `UNWIND`, `MERGE` and list comprehensions (`[x IN list WHERE x > 1 | x * 2]`), so a
Cypher query that uses them often runs as it is. These are not ISO GQL, and other GQL engines may refuse them.
`EXISTS { ... }` is ISO GQL.

A GQL query cannot start with `WITH`: write a leading `WITH 'Alix' AS name` as `LET name = 'Alix'`.

## Map Projection

Cypher's map projection `n {.name, .age}` is a map literal in GQL, `{name: n.name, age: n.age}`. A missing property
is a null value in both.

=== "Cypher"

    ```cypher
    MATCH (n:Person)
    RETURN n {.name, .age} AS person
    ```

=== "GQL"

    ```sql
    MATCH (n:Person)
    RETURN {name: n.name, age: n.age} AS person
    ```

## Comments

A line comment starts with `//` in both languages, and a block comment is `/* ... */`, so Cypher comments move to
GQL as they are. GQL also reads `--` and a space as a line comment (`--` without one is an undirected edge); Cypher
has no such comment, so keep `//` in a query that must run in both.

```sql
// People in Amsterdam
MATCH (p:Person {city: 'Amsterdam'}) /* any age */
RETURN p.name -- one row per person
```

## Reserved Words as Names

GQL reserves more words than openCypher, among them `LIKE` and `EXISTS`, so they cannot stand as a variable or an
alias as they are. `LIKE` is a common one: a Cypher variable `like` must be renamed or quoted as `` `like` `` in
GQL. Rename such a name, or quote it in backticks; the error for a reserved word names it and says to quote it.
After `AS` and as a `LET` or `FOR` variable a double-quoted name works too (`RETURN 1 AS "two words"`); in an
expression a double-quoted sequence is a string, so read such a name back with backticks:

=== "Cypher"

    ```cypher
    MATCH (:Message)<-[like:LIKES]-(p:Person)
    RETURN p.name, like.creationDate
    ```

=== "GQL"

    ```sql
    MATCH (:Message)<-[lk:LIKES]-(p:Person)
    RETURN p.name, lk.creationDate

    -- The same name, quoted
    MATCH (:Message)<-[`like`:LIKES]-(p:Person)
    RETURN p.name, `like`.creationDate

    -- A reserved word as an alias, in backticks
    MATCH (p:Person)
    RETURN count(p) AS `exists`
    ```

## `sum()` of No Values

`sum()` over no rows, or over only nulls, is 0 in Cypher, as openCypher defines it, and `NULL` in GQL, as in SQL:

=== "Cypher"

    ```cypher
    UNWIND [] AS x
    RETURN sum(x) AS total
    // 0
    ```

=== "GQL"

    ```sql
    UNWIND [] AS x
    RETURN sum(x) AS total
    -- NULL
    ```

## Zoned and Local Datetimes

GQL compares a zoned datetime with a local one by reading the local value at the session time zone (UTC when the
session sets none, see `SESSION SET TIME ZONE`). openCypher keeps them apart: `=` between them is false and `<` is
null. Two zoned datetimes compare by their instant in both languages.

=== "Cypher"

    ```cypher
    RETURN datetime('2024-03-15T10:00:00+01:00') = localdatetime('2024-03-15T09:00:00') AS eq
    // false
    ```

=== "GQL"

    ```sql
    RETURN zoned_datetime('2024-03-15T10:00:00+01:00') = local_datetime('2024-03-15T09:00:00') AS eq
    -- true: the local value is read at UTC
    ```

## Temporal Functions and Their Text

Cypher has temporal functions with a dotted name. `date.truncate('month', d)` truncates as `date_trunc('month', d)`
does, and also to a millennium, a century, a decade, a week year, a quarter, a week, a millisecond or a microsecond,
with an optional map of fields to set after. `duration.between(a, b)` and `duration.inMonths`, `duration.inDays` and
`duration.inSeconds` give the duration between two temporals, and `datetime.fromepoch(s, ns)` and
`datetime.fromepochmillis(ms)` an instant from the epoch. `date.statement()` reads the statement's clock, as `date()`
does in both languages, `date.transaction()` the instant the transaction began, and `date.realtime()` the clock on each
call; `time`, `localtime`, `datetime` and `localdatetime` take the same three.

The constructors read openCypher's text forms: a week, a quarter, a day of the year, a date without its day or month,
and a date or a time without separators, as in `date('2015-W30-2')`, `date('2015-202')` and `time('2140-02')`; a
duration takes a fraction in any part (`duration('P2.5W')`). In GQL those texts give null. A map takes the same fields
in both languages, `date({year: 2015, week: 30, dayOfWeek: 2})`, and a value to start from,
`datetime({date: d, time: t, timezone: '+02:00'})`; fields that exclude each other, such as `week` and `month`, raise
`22G05`.

GQL has no dotted function call: it reads `date.truncate` as a property and refuses the `(` after it as a syntax error.
Two of these have a GQL form. `date_trunc(unit, value)`, also written `truncate`, truncates to a year, a month, a day,
an hour, a minute or a second, without the other units or a map of fields. `current_date`, `current_time` and
`current_timestamp` read the statement's clock, as `date()`, `time()` and `datetime()` without an argument do. The
durations between two temporals, the instants from the epoch, and the transaction and real-time clocks have no GQL
form.

`toString()` writes a temporal as openCypher does in Cypher, and as ISO 8601 does in GQL: Cypher leaves out seconds
that are zero and puts the sign on each part of a duration.

=== "Cypher"

    ```cypher
    RETURN toString(localtime('12:00:00')) AS t, toString(-duration('PT1M30S')) AS d
    // '12:00', 'PT-1M-30S'
    ```

=== "GQL"

    ```sql
    RETURN toString(TIME '12:00:00') AS t, toString(-DURATION 'PT1M30S') AS d
    -- '12:00:00', '-PT1M30S'
    ```
