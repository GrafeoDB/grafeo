---
title: Temporal Functions
description: GQL date, time, datetime, duration and zoned temporal functions in Grafeo.
tags:
  - gql
  - functions
  - temporal
---

# Temporal Functions

## Summary

| Function | Description |
|----------|-------------|
| `current_date()` | Today's date |
| `current_time()` | Current time |
| `now()` / `current_timestamp()` | Current datetime |
| `date()` / `date(str)` | Today / parse date |
| `time()` / `time(str)` | Current time / parse time |
| `datetime(str)` / `localdatetime()` | Parse or current datetime |
| `duration(str)` | Parse ISO 8601 duration |
| `year(val)` | Extract year |
| `month(val)` | Extract month |
| `day(val)` | Extract day |
| `hour(val)` | Extract hour |
| `minute(val)` | Extract minute |
| `second(val)` | Extract second |
| `toDate(expr)` | Convert to date |
| `toTime(expr)` | Convert to time |
| `toDatetime(expr)` | Convert to datetime |
| `toDuration(expr)` | Convert to duration |
| `toZonedDatetime(expr)` | Convert to zoned datetime |
| `toZonedTime(expr)` | Convert to zoned time |
| `date({...})` | Construct date from map: `year` with `month` and `day`, with `week` and `dayOfWeek`, with `ordinalDay`, or with `quarter` and `dayOfQuarter`; `date` gives a value to start from |
| `time({...})` | Construct time from map; it keeps the offset of the map's `timezone`, or of a `time` or `datetime` value in it |
| `datetime({...})` | Construct datetime from map: the fields of a date and a time, or `date`, `time` or `datetime` values to start from. With an offset in the map it is the instant, as for a text |
| `duration({...})` | Construct duration from map; a fraction carries down, so `{days: 1.5}` is `P1DT12H` |
| `date_trunc(unit, val)` | Truncate to unit |
| `local_time()` / `local_time(val)` | Current local time, or the time of day of a value, without its offset |
| `local_datetime()` / `local_datetime(val)` | Current local datetime, or the local date and time of a value, without its offset |
| `zoned_datetime(str)` | Parse zoned datetime |

The clock functions without arguments (`now()`, `current_timestamp()`, `timestamp()`, `current_date()`, `current_time()`, `date()`, `time()`, `datetime()`, `localdatetime()` and the zoned forms) read one instant per statement: every row of a statement, and two calls in one row, see the time the statement started.

## Current Date and Time

```sql
-- Today's date
RETURN current_date()       -- e.g., 2024-06-15

-- Current time
RETURN current_time()       -- e.g., 14:30:00

-- Current datetime (timestamp)
RETURN now()                -- e.g., 2024-06-15T14:30:00
RETURN current_timestamp()  -- alias for now()
```

## Constructors

### From Strings

Parse temporal values from ISO 8601 strings:

```sql
-- Date
RETURN date('2024-01-15')

-- Time
RETURN time('14:30:00')

-- Datetime
RETURN datetime('2024-01-15T14:30:00')
RETURN localdatetime()  -- current local datetime

-- Duration (ISO 8601 format)
RETURN duration('P1Y')       -- 1 year
RETURN duration('P1Y2M')     -- 1 year, 2 months
RETURN duration('P1Y2M3D')   -- 1 year, 2 months, 3 days
RETURN duration('PT12H30M')  -- 12 hours, 30 minutes
RETURN duration('P1DT2H')    -- 1 day, 2 hours
```

### From Maps

Construct temporal values from named components:

```sql
-- Date from components
RETURN date({year: 2024, month: 3, day: 15})

-- Time from components
RETURN time({hour: 14, minute: 30, second: 0})

-- Datetime from components
RETURN datetime({year: 2024, month: 3, day: 15, hour: 14, minute: 30})

-- Duration from components
RETURN duration({years: 1, months: 2, days: 3})
RETURN duration({hours: 12, minutes: 30})
RETURN duration({years: 1, months: 2, days: 3, hours: 4, minutes: 5, seconds: 6})
```

Omitted components default to zero (or 1 for month/day in dates). Components that exclude each other, such as `week` and `month`, raise `22G05`. A `timezone` beside a value that has an offset moves the whole value to that zone: `zoned_datetime({year: 2024, month: 3, day: 15, time: zoned_time('23:00:00+01:00'), timezone: '+05:00'})` is `2024-03-16T03:00:00+05:00`. A `timezone` is an offset, `Z` or `UTC`; any other fails with `22009`, and named zones such as `Europe/Amsterdam` are not supported yet.

## Typed Temporal Literals

Use typed literal syntax for inline temporal values:

```sql
-- Date literal
RETURN DATE '2024-01-15'

-- Time literal
RETURN TIME '14:30:00'

-- Datetime literal (with or without UTC offset: with one, it is a zoned datetime)
RETURN DATETIME '2024-01-15T14:30:00Z'
RETURN DATETIME '2024-01-15T14:30:00+05:30'
RETURN TIMESTAMP '2024-01-15T14:30:00'   -- another name for DATETIME

-- Duration literal
RETURN DURATION 'P1Y2M3D'
```

A literal whose text gives no value, such as `DATE '2024-13-01'`, fails the statement before it runs, with `42000` (`22G0H` for a duration). `date('2024-13-01')` is null instead, and `CAST('2024-13-01' AS DATE)` fails when a row reaches it.

The deprecated `ZONED DATETIME '...'` and `ZONED TIME '...'` forms still work until 0.7: see [Deprecations](../../get-started/upgrading/deprecations.md).

## Zoned Temporals

Zoned datetime and zoned time carry a fixed UTC offset:

```sql
-- Create zoned datetime from CAST
RETURN CAST('2024-01-15T14:30:00+05:30' AS ZONED DATETIME)

-- Create zoned time
RETURN CAST('14:30:00-04:00' AS ZONED TIME)

-- Conversion functions
RETURN toZonedDatetime('2024-01-15T14:30:00+05:30')
RETURN toZonedTime('14:30:00+05:30')

-- Practical: store with timezone info
MATCH (e:Event)
SET e.starts_at = ZONED DATETIME '2024-06-15T09:00:00+02:00'
```

## Component Extraction

Extract individual components from temporal values:

```sql
-- From a date
LET d = DATE '2024-06-15'
RETURN year(d), month(d), day(d)
-- 2024, 6, 15

-- From a time
LET t = TIME '14:30:45'
RETURN hour(t), minute(t), second(t)
-- 14, 30, 45

-- From a datetime
LET dt = DATETIME '2024-06-15T14:30:45Z'
RETURN year(dt), month(dt), day(dt),
       hour(dt), minute(dt), second(dt)
-- 2024, 6, 15, 14, 30, 45

-- A field of a function's result
RETURN date('2020-05-25').year, datetime('2024-06-15T14:30:00').month
-- 2020, 6

-- Practical: group events by month
MATCH (e:Event)
RETURN year(e.created_at) AS yr,
       month(e.created_at) AS mo,
       count(*) AS event_count
ORDER BY yr, mo
```

## Type Conversion

Convert between temporal types:

```sql
-- String to temporal
RETURN toDate('2024-01-15')
RETURN toTime('14:30:00')
RETURN toDatetime('2024-01-15T14:30:00Z')
RETURN toDuration('P1Y2M')

-- CAST syntax: text that spells no such value is an error, where the functions give null
RETURN CAST('2024-01-15' AS DATE)
RETURN CAST('14:30:00' AS TIME)
RETURN CAST('2024-01-15T14:30:00Z' AS DATETIME)
RETURN CAST('P1Y2M' AS DURATION)
```

## Temporal Arithmetic

Add and subtract durations from temporal values:

```sql
-- Date + duration
RETURN DATE '2024-01-15' + DURATION 'P30D'
-- 2024-02-14

-- Datetime + duration
RETURN DATETIME '2024-01-15T14:30:00Z' + DURATION 'PT2H30M'

-- Practical: find events in the last 7 days
MATCH (e:Event)
WHERE e.created_at > now() - DURATION 'P7D'
RETURN e.title, e.created_at

-- Practical: set expiration date
MATCH (s:Subscription {plan: 'annual'})
SET s.expires_at = s.started_at + DURATION 'P1Y'
```

## Truncation

Truncate a temporal value to a given unit:

```sql
-- Truncate datetime to month
RETURN date_trunc('month', DATETIME '2024-06-15T14:30:00Z')
-- 2024-06-01T00:00:00Z

-- Truncate to year
RETURN date_trunc('year', DATE '2024-06-15')
-- 2024-01-01

-- Practical: group by month
MATCH (e:Event)
RETURN date_trunc('month', e.created_at) AS month, count(*) AS total
ORDER BY month
```

Supported units: `year`, `month`, `day`, `hour`, `minute`, `second`.

Cypher also has dotted temporal functions, such as `date.truncate`, `duration.between` and `datetime.fromepoch`, with more truncation units; GQL has no dotted function call. See [Coming from Cypher](../comparisons/coming-from-cypher.md#temporal-functions-and-their-text) for the list and the GQL forms.

## Local and Zoned Constructors

```sql
-- Current local time (no timezone)
RETURN local_time()

-- Current local datetime (no timezone)
RETURN local_datetime()

-- Parse zoned datetime with offset
RETURN zoned_datetime('2024-06-15T14:30:00+02:00')
```
