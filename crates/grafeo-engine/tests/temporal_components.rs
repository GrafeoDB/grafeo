//! Temporal values built from the Unix epoch and read by component (the
//! Cypher temporal functions and accessors of openCypher):
//!
//! - `datetime({epochMillis: n})` and `datetime({epochSeconds: n, nanosecond: m})`
//!   are the instant `n` milliseconds (seconds) after 1970-01-01T00:00:00Z.
//! - A component of a date, time, datetime or duration reads like a property:
//!   `d.year`, `d.month`, `d.day`, `t.hour`, `dt.epochMillis`, `dur.minutes`, ...
//!
//! Both were null, so a filter on a date component dropped every row. The
//! GQL component functions (`month(d)`, ...) read the same values.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main temporal_components::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::{Timestamp, Value};
use grafeo_core::execution::operators::{BuiltinFunction, FunctionGroup};
use grafeo_engine::{GrafeoDB, Session};

/// 2020-05-25T00:00:00Z, a Monday, in milliseconds after the Unix epoch.
const MAY_25_2020_MILLIS: i64 = 1_590_364_800_000;

fn cypher(session: &Session, query: &str) -> Vec<Vec<Value>> {
    session
        .execute_cypher(query)
        .unwrap_or_else(|error| panic!("`{query}` failed: {error}"))
        .rows()
        .to_vec()
}

fn gql(session: &Session, query: &str) -> Vec<Vec<Value>> {
    session
        .execute(query)
        .unwrap_or_else(|error| panic!("`{query}` failed: {error}"))
        .rows()
        .to_vec()
}

/// Reads each `component` of the value `binding` (a Cypher expression), as
/// `WITH <binding> AS d RETURN d.<component>` and, of a call, as
/// `RETURN <binding>.<component>`, and checks it.
fn assert_components(session: &Session, binding: &str, expected: &[(&str, Value)]) {
    for (component, value) in expected {
        let query = format!("WITH {binding} AS d RETURN d.{component} AS c");
        assert_eq!(
            cypher(session, &query),
            [vec![value.clone()]],
            "{binding}.{component}"
        );
        if binding.ends_with(')') {
            let query = format!("RETURN {binding}.{component} AS c");
            assert_eq!(cypher(session, &query), [vec![value.clone()]], "{query}");
            assert_eq!(gql(session, &query), [vec![value.clone()]], "GQL: {query}");
        }
    }
}

fn int(value: i64) -> Value {
    Value::Int64(value)
}

#[test]
fn datetime_from_epoch_millis_is_that_instant() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    for (expression, expected) in [
        ("datetime({epochMillis: 0})", Timestamp::from_micros(0)),
        (
            "datetime({epochMillis: 1590364800000})",
            Timestamp::from_millis(MAY_25_2020_MILLIS),
        ),
        // Before the epoch: 1969-12-31T23:59:59.912Z.
        (
            "datetime({epochMillis: -88})",
            Timestamp::from_micros(-88_000),
        ),
        (
            "datetime({epochSeconds: 1590364800})",
            Timestamp::from_millis(MAY_25_2020_MILLIS),
        ),
        // Timestamps keep microseconds: 19,088 nanoseconds are 19 microseconds.
        (
            "datetime({epochSeconds: 3, nanosecond: 19088})",
            Timestamp::from_micros(3_000_019),
        ),
    ] {
        // openCypher's datetime() is zoned: an epoch names an instant at +00:00
        assert_eq!(
            cypher(&session, &format!("RETURN {expression} AS d")),
            [vec![Value::ZonedDatetime(
                grafeo_common::types::ZonedDatetime::from_timestamp_offset(expected, 0)
            )]],
            "{expression}"
        );
    }
    assert_eq!(
        cypher(
            &session,
            "RETURN datetime({epochMillis: 1590364800000}) = datetime('2020-05-25T00:00:00Z') AS same"
        ),
        [vec![Value::Bool(true)]]
    );
}

#[test]
fn datetime_from_a_null_epoch_is_null() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    assert_eq!(
        cypher(&session, "RETURN datetime({epochMillis: null}) AS d"),
        [vec![Value::Null]]
    );
}

#[test]
fn the_components_of_a_date() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    assert_components(
        &session,
        "date('2020-05-25')",
        &[
            ("year", int(2020)),
            ("quarter", int(2)),
            ("month", int(5)),
            ("week", int(22)),
            ("weekYear", int(2020)),
            ("day", int(25)),
            ("ordinalDay", int(146)),
            ("dayOfWeek", int(1)),
            ("dayOfQuarter", int(55)),
        ],
    );
    // 2021-01-01 is a Friday in ISO week 53 of 2020.
    assert_components(
        &session,
        "date('2021-01-01')",
        &[
            ("week", int(53)),
            ("weekYear", int(2020)),
            ("dayOfWeek", int(5)),
            ("ordinalDay", int(1)),
        ],
    );
}

#[test]
fn the_components_of_a_datetime() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    assert_components(
        &session,
        "datetime('2020-05-25T19:03:08.088Z')",
        &[
            ("year", int(2020)),
            ("month", int(5)),
            ("day", int(25)),
            ("dayOfWeek", int(1)),
            ("hour", int(19)),
            ("minute", int(3)),
            ("second", int(8)),
            ("millisecond", int(88)),
            ("microsecond", int(88_000)),
            ("nanosecond", int(88_000_000)),
            ("epochSeconds", int(1_590_433_388)),
            ("epochMillis", int(1_590_433_388_088)),
        ],
    );
}

#[test]
fn the_components_of_a_datetime_built_from_epoch_millis() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    assert_components(
        &session,
        "datetime({epochMillis: 1590433388088})",
        &[
            ("year", int(2020)),
            ("month", int(5)),
            ("day", int(25)),
            ("hour", int(19)),
            ("epochMillis", int(1_590_433_388_088)),
        ],
    );
}

#[test]
fn the_components_of_a_zoned_datetime_are_local_to_its_offset() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    assert_components(
        &session,
        "zoned_datetime('2020-05-25T01:03:08+02:00')",
        &[
            ("year", int(2020)),
            ("month", int(5)),
            ("day", int(25)),
            ("hour", int(1)),
            ("minute", int(3)),
            ("offsetSeconds", int(7200)),
            ("offsetMinutes", int(120)),
            ("offset", Value::from("+02:00")),
            // 2020-05-24T23:03:08Z
            ("epochSeconds", int(1_590_361_388)),
        ],
    );
}

#[test]
fn the_components_of_a_time() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    assert_components(
        &session,
        "time('19:03:08.088')",
        &[
            ("hour", int(19)),
            ("minute", int(3)),
            ("second", int(8)),
            ("millisecond", int(88)),
            ("microsecond", int(88_000)),
            ("nanosecond", int(88_000_000)),
        ],
    );
    assert_components(
        &session,
        "time('19:03:08+02:00')",
        &[
            ("hour", int(19)),
            ("offsetSeconds", int(7200)),
            ("offset", Value::from("+02:00")),
        ],
    );
}

#[test]
fn the_components_of_a_duration() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    // 15 months, 19 days and 3 h 8 min 19 s (11,299 seconds).
    assert_components(
        &session,
        "duration({years: 1, months: 3, days: 19, hours: 3, minutes: 8, seconds: 19})",
        &[
            ("years", int(1)),
            ("quarters", int(5)),
            ("months", int(15)),
            ("weeks", int(2)),
            ("days", int(19)),
            ("hours", int(3)),
            ("minutes", int(188)),
            ("seconds", int(11_299)),
            ("milliseconds", int(11_299_000)),
            ("quartersOfYear", int(1)),
            ("monthsOfQuarter", int(0)),
            ("monthsOfYear", int(3)),
            ("daysOfWeek", int(5)),
            ("minutesOfHour", int(8)),
            ("secondsOfMinute", int(19)),
            ("nanosecondsOfSecond", int(0)),
        ],
    );
}

#[test]
fn a_component_of_a_null_temporal_value_is_null() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    assert_components(&session, "null", &[("month", Value::Null)]);
}

/// The shape of LDBC Interactive complex query 10: birthdays stored as epoch
/// milliseconds, filtered by the month and day of `datetime({epochMillis: ...})`.
#[test]
fn a_where_on_the_month_and_day_of_an_epoch_birthday_keeps_the_matching_rows() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    // 1988-07-21, 1988-07-19 and 1988-08-03, each at 00:00:00Z.
    cypher(
        &session,
        "CREATE (:Person {name: 'Alix', birthday: 585446400000}), \
         (:Person {name: 'Gus', birthday: 585273600000}), \
         (:Person {name: 'Vincent', birthday: 586569600000})",
    );
    let rows = cypher(
        &session,
        "MATCH (p:Person) WITH p, datetime({epochMillis: p.birthday}) AS birthday \
         WHERE (birthday.month = 7 AND birthday.day >= 21) OR (birthday.month = 8 AND birthday.day < 22) \
         RETURN p.name AS name, birthday.month AS month, birthday.day AS day ORDER BY name",
    );
    assert_eq!(
        rows,
        [
            vec![Value::from("Alix"), int(7), int(21)],
            vec![Value::from("Vincent"), int(8), int(3)],
        ]
    );
}

#[test]
fn a_component_of_a_temporal_property_reads_through_the_property() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    cypher(
        &session,
        "CREATE (:Person {name: 'Alix', born: date('1988-07-21')})",
    );
    assert_eq!(
        cypher(
            &session,
            "MATCH (p:Person) RETURN p.born.year AS y, p.born.month AS m"
        ),
        [vec![int(1988), int(7)]]
    );
}

#[test]
fn a_component_written_into_a_property() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    cypher(&session, "CREATE (:Person {name: 'Alix'})");
    cypher(
        &session,
        "MATCH (p:Person) WITH p, date('2020-05-25') AS d SET p.month = d.month",
    );
    assert_eq!(
        cypher(&session, "MATCH (p:Person) RETURN p.month"),
        [vec![int(5)]]
    );
}

#[test]
fn gql_component_functions_read_the_same_values() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    assert_eq!(
        gql(
            &session,
            "FOR d IN [datetime({epochMillis: 1590433388088})] \
             RETURN year(d), month(d), day(d), hour(d), minute(d), second(d)"
        ),
        [vec![int(2020), int(5), int(25), int(19), int(3), int(8)]]
    );
    assert_eq!(
        cypher(
            &session,
            "WITH datetime({epochMillis: 1590433388088}) AS d \
             RETURN d.year, d.month, d.day, d.hour, d.minute, d.second"
        ),
        [vec![int(2020), int(5), int(25), int(19), int(3), int(8)]]
    );
}

/// A component reads from every expression that gives a temporal value, not
/// only from a name.
#[test]
fn a_component_of_an_expression_reads_as_one_of_a_name() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    for (expression, expected) in [
        ("date_trunc('month', date('2020-05-25')).day", int(1)),
        ("coalesce(null, date('2020-05-25')).month", int(5)),
        (
            "nullif(date('2020-05-25'), date('2021-01-01')).month",
            int(5),
        ),
        (
            "(CASE WHEN true THEN date('2020-05-25') ELSE null END).month",
            int(5),
        ),
        ("(date('2020-05-25') + duration('P1M')).month", int(6)),
        ("head([date('2020-05-25')]).month", int(5)),
    ] {
        let query = format!("RETURN {expression} AS c");
        assert_eq!(
            cypher(&session, &query),
            [vec![expected.clone()]],
            "{query}"
        );
        assert_eq!(gql(&session, &query), [vec![expected]], "GQL: {query}");
    }
    // Read from the clock: only that there is one.
    for call in ["date()", "datetime()", "current_date()", "now()"] {
        let query = format!("RETURN {call}.year >= 2020 AS c");
        assert_eq!(
            cypher(&session, &query),
            [vec![Value::Bool(true)]],
            "{query}"
        );
    }
}

/// A component in a filter and as a grouping key, without a name for the
/// value.
#[test]
fn a_component_of_a_call_filters_and_groups() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    cypher(
        &session,
        "CREATE (:Person {name: 'Richard', birthday: 585446400000}), \
         (:Person {name: 'Erlich', birthday: 585273600000}), \
         (:Person {name: 'Monica', birthday: 586569600000})",
    );
    assert_eq!(
        cypher(
            &session,
            "MATCH (p:Person) WHERE datetime({epochMillis: p.birthday}).month = 8 RETURN p.name"
        ),
        [vec![Value::from("Monica")]]
    );
    assert_eq!(
        cypher(
            &session,
            "MATCH (p:Person) RETURN datetime({epochMillis: p.birthday}).month AS month, \
             count(*) AS n ORDER BY month"
        ),
        [vec![int(7), int(2)], vec![int(8), int(1)]]
    );
}

/// A key of a map, and a property of a node, read through a function that
/// passes its argument on.
#[test]
fn a_key_reads_through_a_function_that_passes_its_argument_on() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    cypher(&session, "CREATE (:Person {name: 'Dinesh'})");
    for query in [
        "MATCH (p:Person) OPTIONAL MATCH (p)-[:KNOWS]->(q) RETURN coalesce(q, p).name AS name",
        "MATCH (p:Person) RETURN (CASE WHEN p.name = 'Dinesh' THEN p ELSE null END).name AS name",
        "RETURN coalesce(null, {name: 'Dinesh'}).name AS name",
    ] {
        assert_eq!(
            cypher(&session, query),
            [vec![Value::from("Dinesh")]],
            "{query}"
        );
    }
}

/// What gives a number or a string has no key, and the statement says so.
#[test]
fn a_key_of_a_number_or_a_string_is_refused() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    for expression in [
        "month(date('2020-05-25')).day",
        "toUpper('x').name",
        "coalesce(1, 2).name",
        "(1 + 2).name",
        "timestamp().year",
    ] {
        let query = format!("RETURN {expression} AS c");
        for result in [session.execute_cypher(&query), session.execute(&query)] {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("so ."), "{query}: {error}");
        }
    }
}

/// A call of every temporal builtin that returns a date, a time, a datetime
/// or a duration, with a component to read from its result.
const TEMPORAL_RESULTS: &[(BuiltinFunction, &str, &str)] = &[
    (BuiltinFunction::Date, "toDate('2020-05-25')", "year"),
    (BuiltinFunction::Time, "toTime('10:15:30')", "hour"),
    (BuiltinFunction::LocalTime, "local_time('10:15:30')", "hour"),
    (
        BuiltinFunction::Datetime,
        "toDatetime('2020-05-25T10:15:30')",
        "year",
    ),
    (
        BuiltinFunction::LocalDatetime,
        "local_datetime('2020-05-25T10:15:30')",
        "year",
    ),
    (BuiltinFunction::Duration, "toDuration('P1Y2M')", "months"),
    (
        BuiltinFunction::OpenCypherDate,
        "date('2020-W22-1')",
        "year",
    ),
    (
        BuiltinFunction::OpenCypherLocalTime,
        "localtime('1015')",
        "hour",
    ),
    (BuiltinFunction::OpenCypherTime, "time('1015+01')", "hour"),
    (
        BuiltinFunction::OpenCypherLocalDatetime,
        "localdatetime('20200525T1015')",
        "year",
    ),
    (
        BuiltinFunction::OpenCypherDatetime,
        "datetime('2020146T1015Z')",
        "year",
    ),
    (
        BuiltinFunction::OpenCypherDuration,
        "duration('P0.5Y')",
        "months",
    ),
    (
        BuiltinFunction::ZonedDatetime,
        "zoned_datetime('2020-05-25T10:15:30+01:00')",
        "year",
    ),
    (
        BuiltinFunction::ZonedTime,
        "zoned_time('10:15:30+01:00')",
        "hour",
    ),
    (BuiltinFunction::CurrentDate, "current_date()", "year"),
    (BuiltinFunction::CurrentTime, "current_time()", "hour"),
    (BuiltinFunction::Now, "now()", "year"),
    (
        BuiltinFunction::DateTrunc,
        "date_trunc('month', date('2020-05-25'))",
        "day",
    ),
    (
        BuiltinFunction::TruncateDate,
        "date.truncate('month', date('2020-05-25'))",
        "day",
    ),
    (
        BuiltinFunction::TruncateTime,
        "time.truncate('hour', time('10:15:30+01:00'))",
        "hour",
    ),
    (
        BuiltinFunction::TruncateLocalTime,
        "localtime.truncate('hour', localtime('10:15:30'))",
        "hour",
    ),
    (
        BuiltinFunction::TruncateDatetime,
        "datetime.truncate('day', datetime('2020-05-25T10:15:30'))",
        "day",
    ),
    (
        BuiltinFunction::TruncateLocalDatetime,
        "localdatetime.truncate('day', localdatetime('2020-05-25T10:15:30'))",
        "day",
    ),
    (
        BuiltinFunction::DurationBetween,
        "duration.between(date('2020-01-01'), date('2020-05-25'))",
        "days",
    ),
    (
        BuiltinFunction::DurationInMonths,
        "duration.inMonths(date('2020-01-01'), date('2020-05-25'))",
        "months",
    ),
    (
        BuiltinFunction::DurationInDays,
        "duration.inDays(date('2020-01-01'), date('2020-05-25'))",
        "days",
    ),
    (
        BuiltinFunction::DurationInSeconds,
        "duration.inSeconds(datetime('2020-05-25T10:00:00'), datetime('2020-05-25T10:15:30'))",
        "seconds",
    ),
    (
        BuiltinFunction::DatetimeFromEpoch,
        "datetime.fromepoch(0, 0)",
        "year",
    ),
    (
        BuiltinFunction::DatetimeFromEpochMillis,
        "datetime.fromepochmillis(0)",
        "year",
    ),
    (
        BuiltinFunction::DateTransaction,
        "date.transaction()",
        "year",
    ),
    (BuiltinFunction::DateStatement, "date.statement()", "year"),
    (BuiltinFunction::DateRealtime, "date.realtime()", "year"),
    (
        BuiltinFunction::TimeTransaction,
        "time.transaction()",
        "hour",
    ),
    (BuiltinFunction::TimeStatement, "time.statement()", "hour"),
    (BuiltinFunction::TimeRealtime, "time.realtime()", "hour"),
    (
        BuiltinFunction::LocalTimeTransaction,
        "localtime.transaction()",
        "hour",
    ),
    (
        BuiltinFunction::LocalTimeStatement,
        "localtime.statement()",
        "hour",
    ),
    (
        BuiltinFunction::LocalTimeRealtime,
        "localtime.realtime()",
        "hour",
    ),
    (
        BuiltinFunction::DatetimeTransaction,
        "datetime.transaction()",
        "year",
    ),
    (
        BuiltinFunction::DatetimeStatement,
        "datetime.statement()",
        "year",
    ),
    (
        BuiltinFunction::DatetimeRealtime,
        "datetime.realtime()",
        "year",
    ),
    (
        BuiltinFunction::LocalDatetimeTransaction,
        "localdatetime.transaction()",
        "year",
    ),
    (
        BuiltinFunction::LocalDatetimeStatement,
        "localdatetime.statement()",
        "year",
    ),
    (
        BuiltinFunction::LocalDatetimeRealtime,
        "localdatetime.realtime()",
        "year",
    ),
];

/// The temporal builtins that return an integer, which has no components.
const INTEGER_RESULTS: &[BuiltinFunction] = &[
    BuiltinFunction::Timestamp,
    BuiltinFunction::Year,
    BuiltinFunction::Month,
    BuiltinFunction::Day,
    BuiltinFunction::Hour,
    BuiltinFunction::Minute,
    BuiltinFunction::Second,
];

/// Every temporal builtin is in one of the two lists, so a new one fails
/// here until it is placed, and a component of each that returns a date, a
/// time, a datetime or a duration reads, called directly or through `WITH`.
#[test]
fn a_component_of_every_temporal_builtin_reads() {
    for function in BuiltinFunction::ALL {
        if !matches!(
            function.group(),
            FunctionGroup::Temporal | FunctionGroup::CypherTemporal
        ) {
            continue;
        }
        let placed = TEMPORAL_RESULTS
            .iter()
            .any(|(listed, _, _)| listed == function)
            || INTEGER_RESULTS.contains(function);
        assert!(
            placed,
            "{function:?} is in neither TEMPORAL_RESULTS nor INTEGER_RESULTS"
        );
    }
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    for (function, call, component) in TEMPORAL_RESULTS {
        for query in [
            format!("RETURN {call}.{component} AS c"),
            format!("WITH {call} AS d RETURN d.{component} AS c"),
        ] {
            let rows = cypher(&session, &query);
            assert!(
                matches!(rows.as_slice(), [row] if matches!(row.as_slice(), [Value::Int64(_)])),
                "{function:?}: `{query}` gave {rows:?}"
            );
        }
    }
}

/// The values of a few of them, read as components.
#[test]
fn a_component_of_a_dotted_temporal_call_has_its_value() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    for (expression, expected) in [
        ("date.truncate('month', date('2020-05-25')).day", 1),
        ("datetime.fromepoch(0, 0).year", 1970),
        (
            "duration.inDays(date('2020-05-01'), date('2020-05-25')).days",
            24,
        ),
        (
            "localdatetime.truncate('hour', localdatetime('2020-05-25T10:15:30')).minute",
            0,
        ),
    ] {
        let query = format!("RETURN {expression} AS c");
        assert_eq!(cypher(&session, &query), [vec![int(expected)]], "{query}");
    }
}

/// The GQLSTATUS a GQL query fails with.
fn status(session: &Session, query: &str) -> String {
    let error = session
        .execute(query)
        .map(|result| result.rows().to_vec())
        .expect_err(query);
    grafeo_common::utils::GqlStatus::from(&error)
        .as_str()
        .to_string()
}

/// A sum or a difference that its type does not hold fails the query: a datetime past the last one
/// was another instant, a date stayed at its last day, and two datetimes more than 292 years apart
/// had a duration below zero.
#[test]
fn a_temporal_sum_or_difference_out_of_range_fails() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let (y2000, y2400) = ("2000-01-01T00:00", "2400-01-01T00:00");
    for (expression, code) in [
        (
            "localdatetime('2024-01-01T00:00') + duration({days: 200000000})".to_string(),
            "22008",
        ),
        (
            "duration({years: 300000}) + localdatetime('2024-01-01T00:00')".to_string(),
            "22008",
        ),
        (
            "localdatetime('2024-01-01T00:00') - duration({years: 300000})".to_string(),
            "22008",
        ),
        (
            "datetime('2024-01-01T00:00Z') + duration({days: 200000000})".to_string(),
            "22008",
        ),
        (
            "datetime('2024-01-01T00:00+02:00') - duration({years: 300000})".to_string(),
            "22008",
        ),
        (
            "date('2024-01-01') + duration({years: 9000000})".to_string(),
            "22008",
        ),
        (
            "date('2024-01-01') - duration({days: 3000000000})".to_string(),
            "22008",
        ),
        (
            format!("localdatetime('{y2400}') - localdatetime('{y2000}')"),
            "22003",
        ),
        (
            format!("localdatetime('{y2000}') - localdatetime('{y2400}')"),
            "22003",
        ),
        (
            format!("datetime('{y2400}Z') - datetime('{y2000}+02:00')"),
            "22003",
        ),
        (
            "duration({hours: 2000000}) + duration({hours: 2000000})".to_string(),
            "22003",
        ),
        (
            "duration({hours: -2000000}) - duration({hours: 2000000})".to_string(),
            "22003",
        ),
    ] {
        let query = format!("RETURN {expression} AS v");
        assert_eq!(status(&session, &query), code, "GQL: {query}");
        let error = session
            .execute_cypher(&query)
            .map(|_| ())
            .expect_err(&query);
        let found = grafeo_common::utils::GqlStatus::from(&error);
        assert_eq!(found.as_str(), code, "Cypher: {query}");
    }
    let literals = "RETURN DURATION 'PT2000000H' + DURATION 'PT2000000H' AS v";
    assert_eq!(status(&session, literals), "22003");
    // The least part of a duration has no negative. A date and a time ask only for the parts they read.
    for least in ["P-9223372036854775808D", "P-9223372036854775808M"] {
        let query = format!("RETURN date('2024-01-01') - duration('{least}') AS v");
        assert_eq!(status(&session, &query), "22008", "{query}");
    }
    let (nanoseconds, days, months) = (
        "PT-9223372036.854775808S",
        "P-9223372036854775808D",
        "P-9223372036854775808M",
    );
    for (least, year) in [(nanoseconds, 294_000), (days, 2024), (months, 2024)] {
        for (expression, code) in [
            ("-d".to_string(), "22003"),
            ("duration('PT0S') - d".to_string(), "22003"),
            (format!("localdatetime({{year: {year}}}) - d"), "22008"),
            (
                format!("datetime({{year: {year}, timezone: '+02:00'}}) - d"),
                "22008",
            ),
        ] {
            let query = format!("LET d = DURATION '{least}' RETURN {expression} AS v");
            assert_eq!(status(&session, &query), code, "GQL: {query}");
            let query = format!("WITH duration('{least}') AS d RETURN {expression} AS v");
            let error = session
                .execute_cypher(&query)
                .map(|_| ())
                .expect_err(&query);
            let found = grafeo_common::utils::GqlStatus::from(&error);
            assert_eq!(found.as_str(), code, "Cypher: {query}");
        }
    }
    // A time goes round the clock, however long the duration.
    for (expression, right) in [
        (
            "localtime('23:59') + duration({hours: 2562047})",
            "localtime('22:59')",
        ),
        (
            "duration({hours: 2562047}) + localtime('23:59')",
            "localtime('22:59')",
        ),
        (
            "localtime('23:59') - duration({hours: -2562047})",
            "localtime('22:59')",
        ),
        (
            "localtime('00:01') - duration({hours: 2562047})",
            "localtime('01:01')",
        ),
        (
            "time('23:59+02:00') + duration({hours: 2562047})",
            "time('22:59+02:00')",
        ),
        (
            "localtime('00:01') - duration('PT-9223372036.854775808S')",
            "localtime('23:48:16.854775808')",
        ),
        (
            "localtime('12:00') - duration('P-9223372036854775808D')",
            "localtime('12:00')",
        ),
        (
            "localtime('12:00') - duration('P-9223372036854775808M')",
            "localtime('12:00')",
        ),
        (
            "date('2024-01-01') - duration('PT-9223372036.854775808S')",
            "date('2024-01-01')",
        ),
    ] {
        let query = format!("RETURN {expression} = {right} AS v");
        let wanted = [vec![Value::Bool(true)]];
        assert_eq!(
            session.execute(&query).expect(&query).rows(),
            wanted,
            "GQL: {query}"
        );
        assert_eq!(cypher(&session, &query), wanted, "Cypher: {query}");
    }
    cypher(&session, "CREATE (:Shift {at: localtime('23:59')})");
    let late =
        "MATCH (s:Shift) WHERE s.at + duration({hours: 2562047}) > localtime('23:00') DELETE s";
    session.execute(late).unwrap();
    session.execute_cypher(late).unwrap();
    assert_eq!(
        cypher(&session, "MATCH (s:Shift) RETURN count(s)"),
        [vec![int(1)]]
    );
    // A condition with one fails before anything is deleted.
    cypher(
        &session,
        "CREATE (:Demo {at: localdatetime('2000-01-01T00:00')})",
    );
    let delete = "MATCH (d:Demo) WHERE localdatetime('2400-01-01T00:00') - d.at < duration({hours: 1}) DELETE d";
    assert_eq!(status(&session, delete), "22003");
    assert_eq!(
        cypher(&session, "MATCH (d:Demo) RETURN count(d)"),
        [vec![int(1)]]
    );
    // The nearest that fit, and the ways to a longer time.
    for (expression, text) in [
        (
            "localdatetime('2200-01-01T00:00') - localdatetime('2000-01-01T00:00')",
            "PT1753176H",
        ),
        (
            "localdatetime('2292-01-01T00:00') - localdatetime('2000-01-01T00:00')",
            "PT2559624H",
        ),
        (
            "datetime('2000-01-01T00:00Z') - datetime('2292-01-01T00:00Z')",
            "PT-2559624H",
        ),
        (
            "duration({hours: 2000000}) + duration({hours: 562047})",
            "PT2562047H",
        ),
        (
            "duration({hours: -2000000}) - duration({hours: 562047})",
            "PT-2562047H",
        ),
        ("date('2400-01-01') - date('2000-01-01')", "P146097D"),
        (
            "duration.between(localdatetime('2000-01-01T00:00'), localdatetime('2400-01-01T00:00'))",
            "P400Y",
        ),
        ("date('2024-01-31') + duration({months: 1})", "2024-02-29"),
        (
            "localdatetime('2024-01-01T00:00') + duration({years: 290000})",
            "292024-01-01T00:00",
        ),
    ] {
        let query = format!("RETURN toString({expression}) AS v");
        assert_eq!(
            cypher(&session, &query),
            [vec![Value::from(text)]],
            "{query}"
        );
    }
}

/// A datetime minus the longest negative duration, about 292 years, is the datetime that much
/// later, as with the duration one nanosecond shorter: it was an error, and in 0.6.4 a datetime
/// 292 years earlier. Reported by Threadwise in PR #888.
#[test]
fn a_datetime_minus_the_longest_negative_duration_is_later() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    for nanoseconds in ["-9223372036854775807 - 1", "-9223372036854775807"] {
        for (from, text) in [
            (
                "localdatetime('1970-01-01T00:00')",
                "2262-04-11T23:47:16.854775",
            ),
            ("ZONED('1970-01-01T00:00Z')", "2262-04-11T23:47:16.854775Z"),
            (
                "ZONED('2024-01-01T00:00+02:00')",
                "2316-04-11T23:47:16.854775+02:00",
            ),
        ] {
            let query =
                format!("RETURN toString({from} - duration({{nanoseconds: {nanoseconds}}})) AS v");
            let wanted = [vec![Value::from(text)]];
            // GQL's `datetime` is a local one
            let zoned = query.replace("ZONED", "zoned_datetime");
            assert_eq!(gql(&session, &zoned), wanted, "GQL: {zoned}");
            let zoned = query.replace("ZONED", "datetime");
            assert_eq!(cypher(&session, &zoned), wanted, "Cypher: {zoned}");
        }
    }
}

/// CAST of text to each temporal type: a value, or 22007 for text that gives
/// none (22G0H for a duration), a field out of range included, which SQL/PGQ
/// tells apart (22008). Null stays null.
#[test]
fn a_cast_of_text_that_is_no_temporal_fails() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    session.execute("INSERT (:Demo)").unwrap();
    let past_64_bits = format!("P{}Y", "9".repeat(30));
    for (target, readable, unreadable, out_of_range) in [
        (
            "DATE",
            "2024-03-15",
            &["2024", "2024-03", "2024-W11-5", "10:00:00"][..],
            &["2024-13-01", "2023-02-29", "2024-00-10", "999999999-01-01"][..],
        ),
        (
            "TIME",
            "12:34:56+02:05",
            &["12", "123456", "12:34:56+02:05:59", "2024-03-15"],
            &["25:00:00", "24:00", "12:60", "12:00:60+01:00"],
        ),
        (
            "LOCALTIME",
            "12:34:56",
            &["12", "12:34:56+02:05:59"],
            &["25:00:00"],
        ),
        (
            "DATETIME",
            "2024-03-15T12:34:56",
            &["2024", "2024-03-15 12:34", "2024-03-15T12:34:56+02:05:59"],
            &[
                "2024-13-01T10:00:00",
                "2024-03-15T25:00",
                "300000-01-01T00:00",
            ],
        ),
        (
            "LOCALDATETIME",
            "2024-03-15T12:34:56+01:00",
            &["20240315T1234", "2024-03-15T"],
            &["2024-02-30T10:00:00"],
        ),
        (
            "ZONED TIME",
            "12:34:56-04:00",
            &["12:34:56-04:00:30"],
            &["25:00:00Z"],
        ),
        (
            "ZONED DATETIME",
            "2024-03-15T12:34:56Z",
            &["2024-03-15T12:34:56+02:05:59"],
            &["2024-03-32T12:34:56Z"],
        ),
        (
            "DURATION",
            "P1Y2M",
            &["P", "1Y", "P2.5W"],
            &[past_64_bits.as_str()],
        ),
    ] {
        let cast = |text: &str| format!("CAST('{text}' AS {target})");
        let query = format!(
            "RETURN {} IS NOT NULL AS a, CAST(null AS {target}) IS NULL AS b",
            cast(&format!(" {readable} "))
        );
        assert_eq!(
            gql(&session, &query),
            [vec![Value::Bool(true), Value::Bool(true)]],
            "{query}"
        );
        let expected = if target == "DURATION" {
            "22G0H"
        } else {
            "22007"
        };
        // SQL/PGQ's name of the type, for the types its CAST has.
        let sql_name = match target {
            _ if cfg!(not(feature = "sql-pgq")) => None,
            "DATE" | "TIME" => Some(target),
            "DATETIME" => Some("TIMESTAMP"),
            _ => None,
        };
        for (texts, in_sql) in [
            (["", "abc", "20\u{e9}4-03-15"].as_slice(), "22007"),
            (unreadable, "22007"),
            (out_of_range, "22008"),
        ] {
            for text in texts {
                let query = format!("RETURN {} AS v", cast(text));
                assert_eq!(status(&session, &query), expected, "{query}");
                if let Some(name) = sql_name {
                    let query = format!(
                        "SELECT * FROM GRAPH_TABLE (MATCH (n) COLUMNS (CAST('{text}' AS {name}) AS v))"
                    );
                    let error = session
                        .execute_language(&query, "sql", None)
                        .map(|_| ())
                        .expect_err(&query);
                    let code = grafeo_common::utils::GqlStatus::from(&error);
                    assert_eq!(code.as_str(), in_sql, "{query}");
                }
            }
        }
    }
}

/// `CAST([item] AS LIST<type>)` gives the item `CAST(item AS type)` gives, or fails with its code:
/// a text that is no number gave no list, and a float past the integers the last one.
#[test]
fn a_cast_to_a_typed_list_converts_each_item_as_a_cast_of_it() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let outcome = |query: &str| match session.execute(query) {
        Ok(result) => Ok(result.rows()[0][0].clone()),
        Err(error) => Err(grafeo_common::utils::GqlStatus::from(&error)
            .as_str()
            .to_string()),
    };
    let scalars = [
        "null",
        "1",
        "0",
        "9223372036854775807",
        "2.9e0",
        "-2.9e0",
        "1e300",
        "-1e300",
        "9.3e18",
        "CAST('Infinity' AS FLOAT)",
        "CAST('NaN' AS FLOAT)",
        "CAST('2.5' AS DECIMAL)",
        "CAST('99999999999999999999' AS DECIMAL)",
        "true",
        "false",
    ];
    let texts = [
        "''",
        "'Alix'",
        "'42'",
        "' 4.7 '",
        "'1e300'",
        "'99999999999999999999'",
        "'true'",
        "' TRUE '",
        "'2024-03-15'",
        "' 2024-03-15 '",
        "'2024-13-01'",
        "'12:34:56'",
        "'12:34:56+01:00'",
        "'25:00'",
        "'2024-03-15T12:34:56'",
        "'2024-03-15T12:34:56+01:00'",
        "'P1Y2M'",
    ];
    let mut failed = 0;
    for target in [
        "INT",
        "INTEGER",
        "INT64",
        "BIGINT",
        "FLOAT",
        "FLOAT64",
        "DOUBLE",
        "REAL",
        "DECIMAL",
        "DEC",
        "BOOLEAN",
        "BOOL",
        "STRING",
        "DATE",
        "TIME",
        "LOCALTIME",
        "DATETIME",
        "TIMESTAMP",
        "LOCALDATETIME",
        "DURATION",
    ] {
        for item in scalars.iter().chain(&texts) {
            let one = outcome(&format!("RETURN CAST({item} AS {target}) AS v"));
            failed += usize::from(one.is_err());
            let list =
                |items: &str| outcome(&format!("RETURN CAST([{items}] AS LIST<{target}>) AS v"));
            // A null item is kept, and one with no such value gives no list.
            let expected = one.map(|value| match value {
                Value::Null if *item != "null" => Value::Null,
                value => Value::List(vec![value].into()),
            });
            // By their text: NaN is not equal to itself.
            assert_eq!(
                format!("{:?}", list(item)),
                format!("{expected:?}"),
                "{item} AS {target}"
            );
            let beside_null = expected.map(|value| match value {
                Value::List(items) => Value::List(vec![Value::Null, items[0].clone()].into()),
                other => other,
            });
            assert_eq!(
                format!("{:?}", list(&format!("null, {item}"))),
                format!("{beside_null:?}"),
                "null and {item} AS {target}"
            );
        }
    }
    assert!(failed > 100, "{failed} casts of one value fail");
    // The codes themselves, and a type that takes every value as it is.
    for (items, target, code) in [
        ("1, 'Alix'", "INT64", "22018"),
        ("1, 'Alix'", "FLOAT", "22018"),
        ("1e300", "INT64", "22003"),
        ("'2024-13-01'", "DATE", "22007"),
        ("'1 day'", "DURATION", "22G0H"),
    ] {
        let query = format!("RETURN CAST([{items}] AS LIST<{target}>) AS v");
        assert_eq!(status(&session, &query), code, "{query}");
    }
    assert_eq!(
        gql(&session, "RETURN CAST([' a ', 1, null] AS LIST<ANY>) AS v"),
        [vec![Value::List(
            vec![Value::from(" a "), int(1), Value::Null].into()
        )]]
    );
}

/// A list CAST to an item type the scalar CAST refuses keeps the items of that type and fails for
/// any other: the list was null, and a `SET` with it removed the property.
#[test]
fn a_cast_to_a_list_of_a_type_no_value_converts_to_fails() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    for name in [
        "INT8", "INT32", "UINT8", "FLOAT32", "CHAR", "FOO", "MAP", "RECORD", "BYTES", "NODE",
        "PATH", "INTERVAL",
    ] {
        for item in ["1", "'a'", "2.5", "true", "[1]", "date('2024-03-15')"] {
            for items in [item.to_string(), format!("null, {item}")] {
                let query = format!("RETURN CAST([{items}] AS LIST<{name}>) AS v");
                assert_eq!(status(&session, &query), "42000", "{query}");
            }
        }
        for (list, kept) in [("[]", "[]"), ("[null]", "[null]"), ("null", "null")] {
            let query = format!("RETURN CAST({list} AS LIST<{name}>) AS v, {kept} AS kept");
            let rows = gql(&session, &query);
            assert_eq!(rows[0][0], rows[0][1], "{query}");
        }
    }
    let rows = gql(
        &session,
        "RETURN size(CAST([{a: 1}, null] AS LIST<MAP>)) AS maps, \
         CAST([{a: 1}] AS LIST<MAP>)[0]['a'] AS a, CAST([1, [2], 'a', null, vector([1.5])] AS LIST<LIST>) AS lists, \
         CAST([1] AS LIST<DATE>) AS dates",
    );
    let list = |values: Vec<Value>| Value::List(values.into());
    let lists = list(vec![
        list(vec![int(1)]),
        list(vec![int(2)]),
        list(vec![Value::from("a")]),
        Value::Null,
        list(vec![Value::Float64(1.5)]),
    ]);
    assert_eq!(rows, [vec![int(2), int(1), lists, Value::Null]]);

    session.execute("INSERT (:Stop)-[:NEXT]->(:Stop)").unwrap();
    for cast in [
        "[a] AS LIST<NODE>",
        "[e] AS LIST<EDGE>",
        "[vector([1.5])] AS LIST<VECTOR>",
    ] {
        let query = format!("MATCH (a)-[e:NEXT]->() RETURN CAST({cast}) AS v");
        assert_eq!(status(&session, &query), "42000", "{query}");
    }

    // A vector as the value is the list of its numbers, as `CAST(... AS LIST)` gives it.
    let floats = || list(vec![Value::Float64(1.5), Value::Float64(2.5)]);
    for (cast, expected) in [
        ("vector([1.5, 2.5]) AS LIST", floats()),
        ("vector([1.5, 2.5]) AS LIST<FLOAT>", floats()),
        ("vector([1.5, 2.5]) AS LIST<ANY>", floats()),
        (
            "vector([1.5, 2.5]) AS LIST<STRING>",
            list(vec![Value::from("1.5"), Value::from("2.5")]),
        ),
        (
            "vector([1.5, 2.5]) AS LIST<LIST>",
            list(vec![
                list(vec![Value::Float64(1.5)]),
                list(vec![Value::Float64(2.5)]),
            ]),
        ),
        ("null AS LIST<FLOAT>", Value::Null),
        ("'7' AS LIST<INT>", list(vec![int(7)])),
    ] {
        let query = format!("RETURN CAST({cast}) AS v");
        assert_eq!(gql(&session, &query), [vec![expected]], "{query}");
    }

    session.execute("INSERT (:Visit {k: [1, 2]})").unwrap();
    for query in [
        "MATCH (v:Visit) SET v.k = CAST(v.k AS LIST<INT32>)",
        "MATCH (v:Visit) WHERE CAST(v.k AS LIST<INT32>) IS NULL DELETE v",
    ] {
        assert_eq!(status(&session, query), "42000", "{query}");
        let error = session.execute(query).unwrap_err().to_string();
        assert!(error.contains("GRAFEO-Q004"), "{query}: {error}");
    }
    assert_eq!(
        gql(&session, "MATCH (v:Visit) RETURN v.k"),
        [vec![list(vec![int(1), int(2)])]]
    );
}

/// An item of a list CAST to a temporal type is what the scalar CAST makes of it, a map and another
/// temporal value included: a map made the whole list null, and a `SET` with it removed the
/// property.
#[test]
fn a_list_cast_converts_an_item_as_the_scalar_cast_does() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let types = [
        "DATE",
        "TIME",
        "LOCALTIME",
        "DATETIME",
        "TIMESTAMP",
        "LOCALDATETIME",
        "DURATION",
        "ZONED TIME",
        "ZONED DATETIME",
    ];
    let mut converted = 0;
    let mut wrong = Vec::new();
    for name in types {
        for item in [
            "{hour: 10, minute: 5}",
            "{hour: 10, timezone: '+02:00'}",
            "{year: 2024, month: 5, day: 1}",
            "{year: 2024, month: 5, day: 1, hour: 10, timezone: '+02:00'}",
            "{year: 2024, month: 13}",
            "{hour: 25}",
            "{days: 2}",
            "{k: 1}",
            "{}",
            "date('2024-03-15')",
            "time('12:34')",
            "localtime('12:34')",
            "datetime('2024-03-15T10:00:00Z')",
            "localdatetime('2024-03-15T10:00:00')",
            "duration('P2D')",
            "1",
            "true",
            "[1]",
        ] {
            let given = |query: &str| {
                session
                    .execute(query)
                    .map(|result| result.rows()[0][0].clone())
                    .map_err(|error| grafeo_common::utils::GqlStatus::from(&error))
            };
            // The parser takes no `LIST<ZONED TIME>`, the function CAST calls does
            let listed = if name.starts_with("ZONED") {
                format!("RETURN toTypedList([null, {item}], '{name}') AS v")
            } else {
                format!("RETURN CAST([null, {item}] AS LIST<{name}>) AS v")
            };
            let expected = given(&format!("RETURN CAST({item} AS {name}) AS v")).map(|alone| {
                if alone.is_null() {
                    return alone;
                }
                converted += 1;
                Value::List(vec![Value::Null, alone].into())
            });
            let list = given(&listed);
            if list != expected {
                wrong.push(format!("{listed}: {list:?}, not {expected:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert!(converted > 20, "only {converted} items converted");

    let rows = gql(
        &session,
        "LET v = CAST([{hour: 10, minute: 5}, '11:30'] AS LIST<TIME>) \
         LET d = CAST([{year: 2024, month: 5, day: 1}] AS LIST<DATE>) \
         RETURN v[0].hour, v[0].minute, v[1].hour, d[0].month, \
         CAST([{days: 2}] AS LIST<DURATION>) = [duration({days: 2})]",
    );
    assert_eq!(
        rows,
        [vec![int(10), int(5), int(11), int(5), Value::Bool(true)]]
    );
    session.execute("INSERT (:Visit {t: 1})").unwrap();
    session
        .execute("MATCH (v:Visit) SET v.t = CAST([{hour: 10}] AS LIST<TIME>)")
        .unwrap();
    assert_eq!(
        gql(&session, "MATCH (v:Visit) RETURN size(v.t)"),
        [vec![int(1)]]
    );
}

/// A time zone that is no offset fails with 22009, a named zone by saying so: it gave null, and a
/// `SET` with it removed the property. A null zone stays null.
#[test]
fn a_time_zone_that_cannot_be_read_fails() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    session.execute("INSERT (:Visit {at: 1})").unwrap();
    let code = |error: &grafeo_common::utils::error::Error| {
        grafeo_common::utils::GqlStatus::from(error)
            .as_str()
            .to_string()
    };
    for zone in [
        "Europe/Amsterdam",
        "GMT",
        " UTC",
        "",
        "+19:00",
        "+1",
        "+02:60",
        "Z ",
    ] {
        for call in [
            format!("datetime({{year: 2024, month: 3, day: 15, timezone: '{zone}'}})"),
            format!("time({{hour: 12, timezone: '{zone}'}})"),
            format!("datetime({{epochMillis: 0, timezone: '{zone}'}})"),
        ] {
            let query = format!("RETURN {call} AS v");
            let error = session.execute(&query).expect_err(&query);
            assert_eq!(code(&error), "22009", "{query}");
            assert!(
                error
                    .to_string()
                    .contains("a named time zone is not supported yet"),
                "{error}"
            );
            let error = session.execute_cypher(&query).expect_err(&query);
            assert_eq!(code(&error), "22009", "Cypher: {query}");
        }
        for call in [
            format!("datetime.truncate('day', date('2024-03-15'), {{timezone: '{zone}'}})"),
            format!("datetime.statement('{zone}')"),
            format!("date.transaction('{zone}')"),
        ] {
            let query = format!("RETURN {call} AS v");
            let error = session.execute_cypher(&query).expect_err(&query);
            assert_eq!(code(&error), "22009", "{query}");
        }
    }
    // Every constructor of a zoned type, in a write: the property keeps its value
    let day = "year: 2024, month: 3, day: 15, hour: 12, timezone: 'GMT'";
    let hour = "hour: 12, timezone: 'nonsense'";
    for (cypher, call) in [
        (false, format!("datetime({{{day}}})")),
        (false, format!("zoned_datetime({{{day}}})")),
        (false, format!("time({{{hour}}})")),
        (false, format!("zoned_time({{{hour}}})")),
        (true, format!("datetime({{{day}}})")),
        (true, format!("time({{{hour}}})")),
    ] {
        let set = format!("MATCH (v:Visit) SET v.at = {call}");
        let result = if cypher {
            session.execute_cypher(&set)
        } else {
            session.execute(&set)
        };
        assert_eq!(code(&result.expect_err(&set)), "22009", "{set}");
        assert_eq!(
            gql(&session, "MATCH (v:Visit) RETURN v.at"),
            [vec![int(1)]],
            "{set}"
        );
    }
    // A local type has no zone and does not read the key
    let local = |text: &str| [vec![Value::from(text)]];
    let read = |name: &str| format!("RETURN toString({name}({{{day}}})) AS v");
    assert_eq!(
        gql(&session, &read("local_datetime")),
        local("2024-03-15T12:00:00")
    );
    assert_eq!(
        cypher(&session, &read("localdatetime")),
        local("2024-03-15T12:00")
    );
    for call in [
        "datetime({year: 2024, timezone: null})",
        "datetime.truncate('day', date('2024-03-15'), {timezone: null})",
        "datetime.statement(null)",
        "time('12:00+19:00')",
    ] {
        let query = format!("RETURN {call} AS v");
        assert_eq!(cypher(&session, &query), [vec![Value::Null]], "{query}");
    }
}

/// `UTC` is an offset of zero in a map, a truncation and a clock, as in `SESSION SET TIME ZONE`.
#[test]
fn utc_is_a_time_zone_in_any_case() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    session.execute("INSERT (:Visit {at: 1})").unwrap();
    let day = "year: 2024, month: 3, day: 15, hour: 12, timezone: 'ZONE'";
    for run in [gql, cypher] {
        for zone in ["UTC", "utc"] {
            for call in [
                format!("datetime({{{day}}})"),
                "time({hour: 12, timezone: 'ZONE'})".to_string(),
                "datetime({epochMillis: 0, timezone: 'ZONE'})".to_string(),
            ] {
                let set = format!("MATCH (v:Visit) SET v.at = {call}");
                run(&session, &set.replace("ZONE", zone));
                let stored = run(&session, "MATCH (v:Visit) RETURN v.at");
                let expected = run(&session, &format!("RETURN {call}").replace("ZONE", "Z"));
                assert_ne!(expected, [vec![Value::Null]], "{call}");
                assert_eq!(stored, expected, "{call} in {zone}");
            }
        }
    }
    let read = |name: &str| format!("RETURN toString({name}({{{day}}}))").replace("ZONE", "UTC");
    for (rows, expected) in [
        (gql(&session, &read("datetime")), "2024-03-15T12:00:00"),
        (
            gql(&session, &read("zoned_datetime")),
            "2024-03-15T12:00:00Z",
        ),
        (cypher(&session, &read("datetime")), "2024-03-15T12:00Z"),
        (
            cypher(
                &session,
                "RETURN toString(datetime.truncate('day', date('2024-03-15'), {timezone: 'UTC'}))",
            ),
            "2024-03-15T00:00Z",
        ),
    ] {
        assert_eq!(rows, [vec![Value::from(expected)]]);
    }
    assert_eq!(
        cypher(
            &session,
            "RETURN datetime.statement('utc') = datetime.statement('Z')"
        ),
        [vec![Value::Bool(true)]]
    );
}

/// A part of a duration that is no finite number does not fit, as one too large does not (22003):
/// it gave null.
#[test]
fn a_duration_of_an_infinite_part_fails() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    for number in ["Infinity", "-Infinity", "NaN", "1e300"] {
        for part in ["days", "months", "nanoseconds"] {
            let query = format!("RETURN duration({{{part}: CAST('{number}' AS FLOAT)}}) AS v");
            assert_eq!(status(&session, &query), "22003", "{query}");
        }
    }
    assert_eq!(
        gql(&session, "RETURN duration({days: null}) IS NULL AS v"),
        [vec![Value::Bool(true)]]
    );
}

/// openCypher has seconds in an offset and GQL has not: GQL writes such a
/// value whole, and its CAST does not read that text back.
#[test]
fn gql_writes_an_offset_with_seconds_and_does_not_cast_it_back() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    cypher(
        &session,
        "CREATE (:Demo {at: time('12:34:56.123456789+02:05:59'), since: datetime('2024-03-15T12:34:56+02:05:59')})",
    );
    let query = "MATCH (d:Demo) RETURN CAST(d.at AS STRING) AS a, CAST(d.since AS STRING) AS b";
    assert_eq!(
        gql(&session, query),
        [vec![
            Value::from("12:34:56.123456789+02:05:59"),
            Value::from("2024-03-15T12:34:56+02:05:59")
        ]]
    );
    for query in [
        "MATCH (d:Demo) RETURN CAST(CAST(d.at AS STRING) AS TIME) AS t",
        "MATCH (d:Demo) RETURN CAST(CAST(d.since AS STRING) AS ZONED DATETIME) AS t",
    ] {
        assert_eq!(status(&session, query), "22007", "{query}");
    }
}

/// An instant from the epoch whose local time is past the last or before the first one held is
/// 22008, as for a map of fields. The year came back from the other end of the range.
#[test]
fn an_epoch_datetime_whose_local_time_is_not_held_is_an_error() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let last_millis = i64::MAX / 1_000;
    let last_seconds = i64::MAX / 1_000_000;

    for map in [
        format!("epochMillis: {last_millis}, timezone: '+02:00'"),
        format!("epochMillis: -{last_millis}, timezone: '-02:00'"),
        format!("epochSeconds: {last_seconds}, timezone: '+02:00'"),
        format!("epochSeconds: -{last_seconds}, timezone: '-02:00'"),
    ] {
        let query = format!("RETURN datetime({{{map}}}) AS d");
        assert_eq!(status(&session, &query), "22008", "{query}");
    }
}

/// The last instant keeps an offset that moves its local time back into the range, and an ordinary
/// one keeps any.
#[test]
fn an_epoch_datetime_whose_local_time_is_held_keeps_its_offset() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let last_millis = i64::MAX / 1_000;

    for (map, local) in [
        (
            format!("epochMillis: {last_millis}, timezone: '-02:00'"),
            (294_247, 2, last_millis, -7_200),
        ),
        (
            "epochMillis: 0, timezone: '+02:00'".to_string(),
            (1970, 2, 0, 7_200),
        ),
    ] {
        let query = format!(
            "WITH datetime({{{map}}}) AS d RETURN d.year, d.hour, d.epochMillis, d.offsetSeconds"
        );
        assert_eq!(
            cypher(&session, &query),
            [vec![int(local.0), int(local.1), int(local.2), int(local.3)]],
            "{query}"
        );
    }
}
