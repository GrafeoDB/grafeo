---
title: Python API
description: Python API reference.
---

# Python API Reference

Complete reference for the `grafeo` Python package.

## Installation

```bash
uv add grafeo
```

## Quick Start

```python
import grafeo

db = grafeo.GrafeoDB()
db.execute("INSERT (:Person {name: 'Alix'})")
```

## Decimals

An exact decimal (GQL and SQL/PGQ `1.50`, `CAST(x AS DECIMAL(10, 2))`) comes
back as a `decimal.Decimal` with its scale, and a
`decimal.Decimal` parameter or property goes in exactly:

```python
from decimal import Decimal

db.execute("INSERT (:Item {price: 19.99})")
db.execute("MATCH (i:Item) RETURN i.price")[0]["i.price"]  # Decimal('19.99')
db.execute("RETURN $p * 3 AS total", {"p": Decimal("0.10")})  # Decimal('0.30')
```

A float stays a `float`. NaN, the infinities and a `Decimal` of more than 38
digits are refused with a `TypeError`. `to_pandas()` and `to_polars()` keep
the `Decimal` objects.

## Dates, Times and Durations

A temporal value comes back as Python's own type when that type holds it
exactly, and as a Grafeo type when it does not. Passed back as a parameter,
either is the same value again.

| Value | Python's type | Grafeo type, when Python's would lose data |
| --- | --- | --- |
| date | `datetime.date` | `grafeo.Date`, outside years 1 to 9999 |
| time | `datetime.time`, aware with its UTC offset | `grafeo.Time`, with nanoseconds or an offset with seconds |
| local datetime | naive `datetime`, read as UTC | `grafeo.Timestamp`, outside years 1 to 9999 |
| zoned datetime | aware `datetime` with its UTC offset | `grafeo.ZonedDateTime`, outside years 1 to 9999 or with an offset with seconds |
| duration | `timedelta` | `grafeo.Duration`, with months, nanoseconds, or a time part of a day or more or of the other sign than the days (`P1DT-1H`, which a `timedelta` turns into 23 hours) |

As a parameter, a naive `datetime` is a local datetime read as UTC (the
machine's zone is not stored: the instant is exact), an aware one a zoned
datetime that keeps the offset its `tzinfo` gives, and a `timedelta` a
duration of days and a time part with one sign (`timedelta(hours=-1)` is
`PT-1H`). An offset that is not whole minutes (Europe/Amsterdam before 1937,
+00:19:32) raises `GrafeoError` with GQLSTATUS 22009: a time zone
displacement is hours and minutes. A time that has such an offset, from a
Cypher constructor or stored by an earlier release, comes back as a Grafeo
type, which passes back unchanged.
Before 0.6.4 an aware `datetime` was stored as a local datetime of its UTC
instant, and came back naive.

The Grafeo types (experimental, new in 0.6.4) give the engine's text with
`str()`, compare with `==` and hash. `grafeo.Time` has `hour`, `minute`,
`second`, `nanosecond` and `offset_seconds`; `grafeo.Duration` has `months`,
`days` and `nanos`; `grafeo.Date` has `year`, `month` and `day`. Each takes
the engine's text (`grafeo.Time("12:31:14.645876123")`; `grafeo.Timestamp`
takes microseconds since the Unix epoch), and `to_native()` gives Python's
type, cut to microseconds, or raises `ValueError` where Python's type cannot
hold the value (`OverflowError` for a duration past 999,999,999 days, as
`timedelta` raises).

```python
db.execute("RETURN localtime('12:31:14.645876123') AS t")[0]["t"]  # grafeo.Time('12:31:14.645876123')
db.execute("RETURN duration('P1DT2H') AS d")[0]["d"]            # datetime.timedelta(days=1, seconds=7200)
db.execute("RETURN duration('P1Y2M') AS d")[0]["d"]             # grafeo.Duration('P1Y2M')
```

A dataframe (`to_arrow()`, `to_pandas()`, `to_polars()`, `nodes_df()`) holds
a duration as `{"months": ..., "days": ..., "nanos": ...}`, with or without
pyarrow.

## Points

A point comes back as a `grafeo.Point` (experimental, new in 0.6.4), and
passed back as a parameter it is the same value:

```python
import grafeo

amsterdam = grafeo.Point(longitude=4.9041, latitude=52.3676)
db.execute("INSERT (:City {name: 'Amsterdam', at: $at})", {"at": amsterdam})
at = db.execute("MATCH (c:City) RETURN c.at AS at")[0]["at"]
at.longitude, at.latitude, at.crs  # (4.9041, 52.3676, 'wgs-84')
```

It takes keywords only: `longitude` and `latitude` in degrees (and `height` in
metres) for WGS84, or `x` and `y` (and `z`) for a Cartesian plane. A `crs` name
or `srid` number may be added: with a WGS84 one, `x`, `y` and `z` are the
longitude, the latitude and the height. Anything else raises `ValueError`: a
coordinate missing, one too many for the system, not finite or out of range,
keywords of both systems, or a Cartesian system for a longitude and a latitude.
A `dict` with the same keys stays a map.

`x`, `y` and `z` read the coordinates in either system; `longitude`,
`latitude` and `height` are `None` for a Cartesian point. Points compare with
`==` and hash, and `str()` gives the engine's text,
`point({srid: 4326, x: 4.9041, y: 52.3676})`. A dataframe holds that text.

## RDF Terms

A SPARQL result holds each IRI, blank node and literal as the exact term:
`grafeo.IRI`, `grafeo.BlankNode` (its label, without `_:`) and
`grafeo.Literal`, all subclasses of `str`, so a term formats, indexes and
takes the `str` methods as its text. A `Literal` has `language` (`None`
without a tag, lowercase otherwise) and `datatype` (an `IRI`: `xsd:string` for
a simple literal, `rdf:langString` for a tagged one); `to_python()` gives its
native value (`int`, `Decimal`, `float`, `bool`, `date`, `datetime`, or the
text), and `n3()` the N-Triples form. A term passed as a parameter, or stored
as a property, is that exact term.

Terms compare and hash as RDF terms, as in rdflib: two terms are equal when
they are of the same kind with the same text, language tag and datatype, so
they work as set members and dict keys. A term never equals a plain `str`
(`IRI("http://ex.org/a") != "http://ex.org/a"`): compare `str(term)` for its
text. An `IRI` never equals a `Literal` of the same text, language tags
compare case-insensitively (`Literal("Pomme", language="FR")` is
`Literal("Pomme", language="fr")`), and a literal of the datatype
`xsd:string` is the simple literal of its text (`Literal("Apple")`).

```python
db = grafeo.GrafeoDB()
db.execute_sparql('INSERT DATA { <http://ex.org/apple> <http://ex.org/price> "1.50"^^<http://www.w3.org/2001/XMLSchema#decimal> }')
price = db.execute_sparql("SELECT ?p WHERE { ?s <http://ex.org/price> ?p }")[0]["p"]
price                # Literal('1.50', datatype='http://www.w3.org/2001/XMLSchema#decimal')
price.to_python()    # Decimal('1.50')
price == "1.50"      # False: a term is not a plain str
str(price) == "1.50" # True
db.create_node(["Item"], {"price": price})  # stored as that exact term
```

`to_arrow()`, `to_pandas()` and `to_polars()` give a literal of a known XSD
type as its native value (an `xsd:integer` column is `int64`, `xsd:decimal`
a decimal, `xsd:double` a float, and `xsd:boolean`, `xsd:date` and
`xsd:dateTime` their types), and any other term as text: an IRI, a blank node
as `_:label`, a literal as its lexical form. The language tag and the
datatype of a literal exported as text are dropped.

An ASK result is one row with the column `boolean`, and the result's `kind`
is `"boolean"`; CONSTRUCT and DESCRIBE give rows of `subject`, `predicate` and
`object` with the kind `"graph"`, and every other result `"rows"`.

## Classes

| Class | Description |
|-------|-------------|
| [Database](database.md) | Database connection and management |
| [Node](node.md) | Graph node representation |
| [Edge](edge.md) | Graph edge representation |
| [QueryResult](result.md) | Query result iteration |
| [Transaction](transaction.md) | Transaction management |

## Module Functions

| Function | Description |
|----------|-------------|
| `grafeo.features()` | Features compiled into this build, by Cargo feature name: the query languages (`gql`, `cypher`, `sparql`, `gremlin`, `graphql`, `sql-pgq`) and optional capabilities such as `algos`, `vector-index` or `triple-store` |
| `grafeo.build_info()` | Dict describing the build: `version`, `commit` (git commit, or `None` outside a git checkout unless the build sets `GRAFEO_BUILD_COMMIT`), `dirty` (uncommitted changes at build time), `features` and `profile` (`"release"` or `"debug"`) |
| `grafeo.simd_support()` | SIMD instruction set used for vector operations: `"avx2"`, `"sse"`, `"neon"` or `"scalar"` |
| `grafeo.vector(values)` | Makes a vector of 32-bit floats from a list, a tuple or a NumPy array of numbers: a `list` that is stored as a vector, the small form for embeddings. A plain list of floats is stored as a list of 64-bit floats, unless its property has a vector index |

Check at startup that a build has what your application needs:

```python
import grafeo

missing = {"cypher", "algos"} - set(grafeo.features())
if missing:
    raise RuntimeError(f"grafeo build lacks: {sorted(missing)}")
```
