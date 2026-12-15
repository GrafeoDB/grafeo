---
title: Point Functions
description: Points, their components, distances and bounding boxes in GQL and Cypher.
tags:
  - gql
  - cypher
  - functions
  - spatial
---

# Point Functions

!!! note "Experimental, new in 0.6.4"
    ISO GQL has no points: in GQL these functions are a Grafeo extension with the meaning of the Cypher point
    functions. Their names and rules may change in any release (see [API Stability](../../project/stability.md)).

## Summary

| GQL and Cypher | Cypher only | Description |
|----------------|-------------|-------------|
| `point({...})` | | A point from a map of coordinates |
| `distance(a, b)` | `point.distance(a, b)` | The distance between two points |
| `withinBBox(p, lowerLeft, upperRight)` | `point.withinBBox(p, lowerLeft, upperRight)` | Whether a point lies in a box |

A null argument gives null. An argument of another kind is an error (`22G12`).

## Making a Point

The keys of the map choose the coordinate system:

| Keys | System (`crs`) | `srid` |
|------|----------------|--------|
| `longitude`, `latitude` | `wgs-84`, in degrees | 4326 |
| `longitude`, `latitude`, `height` | `wgs-84-3d`, the height in metres | 4979 |
| `x`, `y` | `cartesian` | 7203 |
| `x`, `y`, `z` | `cartesian-3d` | 9157 |

```sql
INSERT (:City {name: 'Amsterdam', loc: point({longitude: 4.9041, latitude: 52.3676})})
INSERT (:City {name: 'Paris', loc: point({longitude: 2.3522, latitude: 48.8566})})
INSERT (:City {name: 'Berlin', loc: point({longitude: 13.4050, latitude: 52.5200})})

RETURN point({x: 3, y: 4, z: 12})
RETURN point({x: 4.9041, y: 52.3676, srid: 4326})  -- WGS84 by its number
```

`crs` (the name) and `srid` (the number) are optional and name the system. With a WGS84 one, `x` is the longitude,
`y` the latitude and `z` the height, so the text a point is shown as makes the same point again.

Some combinations do not fit and are errors:

- `longitude`, `latitude` or `height` with a Cartesian `crs` or `srid`
- two coordinates for a 3D system, or three for a 2D one: `point({x: 1, y: 2, srid: 4979})` has no `z`
- a `crs` and an `srid` that name two systems

A null coordinate gives null. An unknown key, a missing coordinate, keys of both families, a longitude outside -180
to 180, a latitude outside -90 to 90 and a number that is infinite or NaN are errors that name the key or the value.

A point can also come in as a parameter: see the page of your [language](../../languages/index.md).

## Components

A component is read like a property, in every build:

| Component | Value |
|-----------|-------|
| `x`, `y` | The coordinates (for WGS84 the longitude and the latitude) |
| `z` | The third coordinate, null in the two 2D systems |
| `longitude`, `latitude` | Degrees, null for a Cartesian point |
| `height` | Metres, null except in `wgs-84-3d` |
| `crs`, `srid` | The name and the number of the system |

```sql
MATCH (c:City)
RETURN c.name, c.loc.latitude, c.loc.crs
```

Any other name gives null, as a property that is not there does. Names ignore case.

## distance

```sql
-- Cities within 500 km of Amsterdam, nearest first
MATCH (a:City {name: 'Amsterdam'}), (c:City)
WHERE c.name <> 'Amsterdam' AND distance(a.loc, c.loc) < 500000
RETURN c.name, distance(a.loc, c.loc) AS metres
ORDER BY metres
```

This gives Paris, at about 429,862 metres.

- **WGS84**: the great-circle distance in metres, on a sphere of radius 6,371,008.8 m.
- **WGS84 with a height**: that distance and the difference in height, combined by Pythagoras. This is an
  approximation, good for heights that are small against the distance.
- **Cartesian**: the straight-line distance, in the unit of the coordinates.

Two points of different systems have no distance: the result is null. For two vectors, use `cosine_distance` or
`euclidean_distance`.

There is no point index yet, so a query like this one reads every city.

## withinBBox

`withinBBox(p, lowerLeft, upperRight)` is true when `p` lies in the box between the two corners, its edges included:

```sql
MATCH (c:City)
WHERE withinBBox(c.loc, point({longitude: 0, latitude: 48}), point({longitude: 10, latitude: 53}))
RETURN c.name  -- Amsterdam and Paris
```

A WGS84 box whose lower-left longitude is greater than its upper-right one crosses the antimeridian: from 170 to
-170 it holds 175 and -175, and not 0. Any other lower bound above its upper bound gives an empty box. In a 3D system
the box bounds the third coordinate too. Corners or a point of different systems give null.

## Cypher

Cypher has the same functions under both names:

```cypher
MATCH (a:City {name: 'Amsterdam'}), (c:City)
WHERE point.distance(a.loc, c.loc) < 500000
RETURN c.name
```

## Builds

The three functions need the `spatial` feature, which every published package except `@grafeo-db/wasm-lite` has.
Without it, a query that calls one fails with an error that names the feature. Points themselves are stored,
returned, compared, sorted and read by component in every build.
