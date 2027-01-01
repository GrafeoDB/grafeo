//! The temporal constructors (`date`, `time`, `datetime`, `duration`, ...),
//! and openCypher's temporal functions with a dotted name: `date.truncate` and
//! the other truncations, `duration.between` and its `inMonths`, `inDays`
//! and `inSeconds` forms, and the `transaction`, `statement` and `realtime`
//! clocks of each temporal type. The module `cypher` has the constructors
//! that read openCypher's other texts.
//!
//! A value is read as its local fields: its date, its time of day and its
//! offset, each when it has one. `localdatetime` is a [`Timestamp`],
//! `localtime` a [`Time`] without an offset, `datetime` a [`ZonedDatetime`]
//! and `time` a [`Time`] with one; a zoned type without a zone is at +00:00,
//! the default zone. A function answers what it cannot compute (a unit or a
//! key it does not know) with no value, and a zone that is no offset fails.

use grafeo_common::types::{
    Date, Decimal, DecimalError, Duration, PropertyKey, Time, Timestamp, Value, ZonedDatetime,
};
use std::collections::BTreeMap;

use super::OperatorError;
use grafeo_common::utils::error::QueryErrorKind;

#[cfg(feature = "cypher-temporal")]
pub(super) mod cypher;

const NANOS_PER_MICROSECOND: i64 = 1_000;
const MICROS_PER_SECOND: i64 = 1_000_000;
const NANOS_PER_MILLISECOND: i64 = 1_000_000;
const NANOS_PER_SECOND: i64 = 1_000_000_000;
const NANOS_PER_MINUTE: i64 = 60 * NANOS_PER_SECOND;
const NANOS_PER_HOUR: i64 = 60 * NANOS_PER_MINUTE;
const NANOS_PER_DAY: i64 = 24 * NANOS_PER_HOUR;

/// The temporal type a function gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    /// `date`
    Date,
    /// `time`, with an offset.
    Time,
    /// `localtime`
    LocalTime,
    /// `datetime`, with an offset.
    Datetime,
    /// `localdatetime`
    LocalDatetime,
}

impl Kind {
    fn has_date(self) -> bool {
        matches!(self, Self::Date | Self::Datetime | Self::LocalDatetime)
    }

    fn is_zoned(self) -> bool {
        matches!(self, Self::Time | Self::Datetime)
    }
}

/// What `duration.between` and its forms measure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Measure {
    /// `duration.between`: months, then days, then the time left.
    Duration,
    /// `duration.inMonths`: whole months.
    Months,
    /// `duration.inDays`: whole days.
    Days,
    /// `duration.inSeconds`: the time between, in seconds and nanoseconds.
    Seconds,
}

/// The local fields of a temporal value.
#[derive(Debug, Clone, Copy)]
struct Fields {
    date: Option<Date>,
    /// The time of day, in nanoseconds.
    nanos: Option<i64>,
    /// The offset from UTC, in seconds.
    offset: Option<i32>,
}

fn fields(value: &Value) -> Option<Fields> {
    let nanos = |time: Time| i64::try_from(time.as_nanos()).ok();
    Some(match value {
        Value::Date(date) => Fields {
            date: Some(*date),
            nanos: None,
            offset: None,
        },
        Value::Time(time) => Fields {
            date: None,
            nanos: Some(nanos(*time)?),
            offset: time.offset_seconds(),
        },
        Value::Timestamp(timestamp) => Fields {
            date: Some(timestamp.to_date()),
            nanos: Some(nanos(timestamp.to_time())?),
            offset: None,
        },
        Value::ZonedDatetime(zoned) => Fields {
            date: Some(zoned.to_local_date()),
            nanos: Some(nanos(zoned.to_local_time())?),
            offset: Some(zoned.offset_seconds()),
        },
        _ => return None,
    })
}

/// The value of `kind` with these local fields; `None` for a datetime
/// [`Timestamp::checked_from_date_time`] does not hold.
fn value_of(kind: Kind, date: Date, nanos: i64, offset: i32) -> Option<Value> {
    let time = Time::from_nanos(u64::try_from(nanos).ok()?)?;
    Some(match kind {
        Kind::Date => Value::Date(date),
        Kind::Time => Value::Time(time.with_offset(offset)),
        Kind::LocalTime => Value::Time(time),
        Kind::Datetime => Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(
            Timestamp::checked_from_date_time(date, time.with_offset(offset))?,
            offset,
        )),
        Kind::LocalDatetime => Value::Timestamp(Timestamp::checked_from_date_time(date, time)?),
    })
}

/// The value of `kind` a constructor makes of `value`: a text, a map of
/// fields, or a temporal value that has the parts `kind` has, whose local
/// fields it keeps. `None` for what names no such value, and an error for a
/// field outside its range.
pub(super) fn construct(kind: Kind, value: &Value) -> Option<Result<Value, OperatorError>> {
    match (kind, value) {
        (_, Value::String(text)) => of_text(kind, text, Date::parse, Time::parse).map(Ok),
        (_, Value::Map(map)) => of_map(kind, map),
        (Kind::Datetime, Value::ZonedDatetime(_)) | (Kind::LocalDatetime, Value::Timestamp(_)) => {
            Some(Ok(value.clone()))
        }
        _ => {
            let input = fields(value)?;
            let date = if kind.has_date() {
                input.date?
            } else {
                Date::from_days(0)
            };
            let nanos = if kind == Kind::Date { 0 } else { input.nanos? };
            value_of(kind, date, nanos, input.offset.unwrap_or(0)).map(Ok)
        }
    }
}

/// The value of `kind` a text names, its date and its time of day each as
/// their reader takes them.
fn of_text(
    kind: Kind,
    text: &str,
    read_date: fn(&str) -> Option<Date>,
    read_time: fn(&str) -> Option<Time>,
) -> Option<Value> {
    let (date, time) = if kind == Kind::Date {
        (read_date(text)?, Time::default())
    } else if !kind.has_date() {
        (Date::from_days(0), read_time(text)?)
    } else if let Some(date) = read_date(text) {
        (date, Time::default())
    } else {
        let (date, time) = text.split_once(['T', 't'])?;
        (read_date(date)?, read_time(time)?)
    };
    let nanos = i64::try_from(time.as_nanos()).ok()?;
    value_of(kind, date, nanos, time.offset_seconds().unwrap_or(0))
}

/// The number `text` writes in ASCII digits only.
fn digits(text: &str) -> Option<i64> {
    (!text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()))
        .then(|| text.parse().ok())?
}

/// The offset `text` names, in seconds: `Z`, or a sign and hours, with
/// minutes and seconds when given (`-02`, `-0205`, `-02:05`, `-020507`,
/// `-02:05:07`), 18 hours at the most. A named zone such as `Europe/Stockholm`
/// is not known yet.
fn offset_of_text(text: &str) -> Option<i32> {
    if text == "Z" {
        return Some(0);
    }
    let (sign, text) = match text.split_at_checked(1)? {
        ("+", rest) => (1, rest),
        ("-", rest) => (-1, rest),
        _ => return None,
    };
    let fields: Vec<&str> = if text.contains(':') {
        text.split(':').collect()
    } else {
        (0..text.len())
            .step_by(2)
            .map(|at| text.get(at..at + 2))
            .collect::<Option<_>>()?
    };
    if !(1..=3).contains(&fields.len()) {
        return None;
    }
    let mut numbers = [0; 3];
    for (number, field) in numbers.iter_mut().zip(fields) {
        if field.len() != 2 {
            return None;
        }
        *number = digits(field)?;
    }
    let [hours, minutes, seconds] = numbers;
    let offset = hours * 3600 + minutes * 60 + seconds;
    if minutes > 59 || seconds > 59 || offset > 18 * 3600 {
        return None;
    }
    i32::try_from(sign * offset).ok()
}

/// The offset `zone` names, in seconds, `UTC` included as in `SESSION SET TIME ZONE`, or the
/// error that it names none.
fn zone_offset(zone: &str) -> Result<i32, OperatorError> {
    if zone.eq_ignore_ascii_case("UTC") {
        return Ok(0);
    }
    offset_of_text(zone).ok_or_else(|| {
        OperatorError::query_data(
            QueryErrorKind::InvalidTimeZoneDisplacement,
            format!(
                "'{zone}' is not an offset such as '+01:00', 'Z' or 'UTC' (at most 18 hours); \
                 a named time zone is not supported yet"
            ),
        )
    })
}

/// The fields of a map that the constructors read, found in one walk over its
/// entries: there are many more fields than a map has entries.
#[derive(Default)]
struct MapFields<'a> {
    year: Option<&'a Value>,
    month: Option<&'a Value>,
    day: Option<&'a Value>,
    week: Option<&'a Value>,
    day_of_week: Option<&'a Value>,
    ordinal_day: Option<&'a Value>,
    quarter: Option<&'a Value>,
    day_of_quarter: Option<&'a Value>,
    hour: Option<&'a Value>,
    minute: Option<&'a Value>,
    second: Option<&'a Value>,
    millisecond: Option<&'a Value>,
    microsecond: Option<&'a Value>,
    nanosecond: Option<&'a Value>,
    timezone: Option<&'a Value>,
    date: Option<&'a Value>,
    time: Option<&'a Value>,
    datetime: Option<&'a Value>,
    epoch_millis: Option<&'a Value>,
    epoch_seconds: Option<&'a Value>,
}

impl<'a> MapFields<'a> {
    fn of(map: &'a BTreeMap<PropertyKey, Value>) -> Self {
        let mut fields = Self::default();
        for (key, value) in map {
            let field = match key.as_str() {
                "year" => &mut fields.year,
                "month" => &mut fields.month,
                "day" => &mut fields.day,
                "week" => &mut fields.week,
                "dayOfWeek" => &mut fields.day_of_week,
                "ordinalDay" => &mut fields.ordinal_day,
                "quarter" => &mut fields.quarter,
                "dayOfQuarter" => &mut fields.day_of_quarter,
                "hour" => &mut fields.hour,
                "minute" => &mut fields.minute,
                "second" => &mut fields.second,
                "millisecond" => &mut fields.millisecond,
                "microsecond" => &mut fields.microsecond,
                "nanosecond" => &mut fields.nanosecond,
                "timezone" => &mut fields.timezone,
                "date" => &mut fields.date,
                "time" => &mut fields.time,
                "datetime" => &mut fields.datetime,
                "epochMillis" => &mut fields.epoch_millis,
                "epochSeconds" => &mut fields.epoch_seconds,
                _ => continue,
            };
            *field = Some(value);
        }
        fields
    }
}

/// The integer a field of a map holds, `None` without the field. A float is
/// cut to its integer part; any other value is no number, an error.
fn int_field(field: Option<&Value>) -> Result<Option<i64>, NoNumber> {
    match field {
        None => Ok(None),
        Some(Value::Int64(number)) => Ok(Some(*number)),
        // `i64::MAX as f64` is 2^63, one more than an i64 holds.
        Some(&Value::Float64(number)) if number >= i64::MIN as f64 && number < i64::MAX as f64 => {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "the guard keeps the number within the range of i64"
            )]
            let whole = number as i64;
            Ok(Some(whole))
        }
        Some(_) => Err(NoNumber),
    }
}

/// A field of a map that holds no integer.
#[derive(Debug, Clone, Copy)]
struct NoNumber;

/// The value of `kind` a map of fields names. `datetime`, or `date` and
/// `time`, give a value whose parts the other fields replace; a field left
/// out is the value's, or its first. `epochMillis`, or `epochSeconds` and
/// `nanosecond`, name an instant.
///
/// A zoned type is in the offset of `timezone`, else in the offset of the
/// time given, else at +00:00. The other fields count in the offset of the time
/// given, and `timezone` then moves the whole value to the same instant there;
/// without an offset to move from, the fields are local to `timezone`.
fn of_map(kind: Kind, map: &BTreeMap<PropertyKey, Value>) -> Option<Result<Value, OperatorError>> {
    let map = &MapFields::of(map);
    let zone = match map.timezone {
        Some(Value::String(zone)) if kind.is_zoned() => match zone_offset(zone) {
            Ok(offset) => Some(offset),
            Err(error) => return Some(Err(error)),
        },
        Some(_) if kind.is_zoned() => return None,
        _ => None,
    };
    if matches!(kind, Kind::Datetime | Kind::LocalDatetime)
        && let Some(instant) = instant_of_map(map).ok()?
    {
        return Some(instant.and_then(|instant| match kind {
            Kind::Datetime => zoned_instant(instant, zone.unwrap_or(0)),
            _ => Ok(Value::Timestamp(instant)),
        }));
    }

    let given = |field: Option<&Value>| field.is_some_and(|value| !value.is_null());
    for (key, field, read) in [
        ("date", map.date, kind.has_date()),
        ("time", map.time, kind != Kind::Date),
    ] {
        if read && given(map.datetime) && given(field) {
            return Some(Err(OperatorError::conflicting_datetime_fields(
                "datetime", key,
            )));
        }
    }
    let part = |field: Option<&Value>| match (map.datetime, field) {
        (None, None) => Some(None),
        (Some(value), None) | (None, Some(value)) => fields(value).map(Some),
        (Some(_), Some(_)) => None,
    };
    let date_given = if kind.has_date() {
        part(map.date)?
    } else {
        None
    };
    let base_date = match date_given {
        Some(given) => Some(given.date?),
        None => None,
    };
    let time_given = if kind == Kind::Date {
        None
    } else {
        part(map.time)?
    };
    let (mut nanos, base_offset) = match time_given {
        Some(given) => (given.nanos?, given.offset),
        None => (0, None),
    };

    let mut date = if kind.has_date() {
        match date_of_map(kind, map, base_date)? {
            Ok(date) => date,
            Err(error) => return Some(Err(error)),
        }
    } else {
        Date::from_days(0)
    };
    if kind != Kind::Date {
        let whole = |field: Option<&Value>, size: i64, count: i64| {
            let given = int_field(field).ok()?;
            Some(given.unwrap_or(nanos / size % count))
        };
        let time = time_of_fields(
            whole(map.hour, NANOS_PER_HOUR, 24)?,
            whole(map.minute, NANOS_PER_MINUTE, 60)?,
            whole(map.second, NANOS_PER_SECOND, 60)?,
            nanos % NANOS_PER_SECOND,
            [
                int_field(map.millisecond).ok()?,
                int_field(map.microsecond).ok()?,
                int_field(map.nanosecond).ok()?,
            ],
        );
        match time {
            Ok(time) => nanos = time,
            Err(error) => return Some(Err(error)),
        }
    }
    if let (Some(zone), Some(from)) = (zone, base_offset) {
        let moved = i128::from(zone - from) * i128::from(NANOS_PER_SECOND);
        let Some(local) = split(instant(date, nanos) + moved) else {
            return Some(Err(datetime_not_held(date)));
        };
        (date, nanos) = local;
    }
    let offset = zone.or(base_offset).unwrap_or(0);
    Some(value_of(kind, date, nanos, offset).ok_or_else(|| datetime_not_held(date)))
}

/// The datetime of `instant` at `offset` seconds from UTC, or an error where
/// its local time is before the first or after the last one held.
fn zoned_instant(instant: Timestamp, offset: i32) -> Result<Value, OperatorError> {
    let moved = i64::from(offset) * MICROS_PER_SECOND;
    if instant.as_micros().checked_add(moved).is_none() {
        return Err(datetime_not_held(instant.to_date()));
    }
    Ok(Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(
        instant, offset,
    )))
}

/// The error for a datetime on `date` that is before the first or after the
/// last one held (GQLSTATUS 22008).
fn datetime_not_held(date: Date) -> OperatorError {
    OperatorError::query_data(
        QueryErrorKind::DatetimeFieldOverflow,
        format!(
            "a datetime in year {} is outside -290308-12-21T19:59:05.224192 to \
             294247-01-10T04:00:54.775807, in local time or in UTC",
            date.year()
        ),
    )
}

/// Whether a map of fields names an offset: `timezone`, or a value given with
/// one.
pub(super) fn names_offset(map: &BTreeMap<PropertyKey, Value>) -> bool {
    map.contains_key("timezone")
        || ["time", "datetime"].into_iter().any(|key| {
            map.get(key)
                .and_then(fields)
                .is_some_and(|given| given.offset.is_some())
        })
}

/// The instant `epochMillis`, or `epochSeconds` and `nanosecond`, name:
/// `Ok(None)` for a map without them, and [`NoNumber`] for what names none.
fn instant_of_map(
    map: &MapFields<'_>,
) -> Result<Option<Result<Timestamp, OperatorError>>, NoNumber> {
    let millis = int_field(map.epoch_millis)?;
    let seconds = int_field(map.epoch_seconds)?;
    let (micros, nanosecond) = match (millis, seconds) {
        (Some(millis), _) => (millis.checked_mul(1_000), None),
        (None, Some(seconds)) => (seconds.checked_mul(1_000_000), int_field(map.nanosecond)?),
        (None, None) => return Ok(None),
    };
    let nanos = match sub_second(0, 0, [None, None, nanosecond]) {
        Ok(nanos) => nanos,
        Err(error) => return Ok(Some(Err(error))),
    };
    let micros = micros
        .and_then(|micros| micros.checked_add(nanos / NANOS_PER_MICROSECOND))
        .ok_or(NoNumber)?;
    Ok(Some(Ok(Timestamp::from_micros(micros))))
}

/// The date a map's fields name, those left out read from `base`: a year with
/// a month and a day, a week and a day of the week, a day of the year, or a
/// quarter and a day of it. `None` without a year, and an error for fields of
/// two of these forms.
fn date_of_map(
    kind: Kind,
    map: &MapFields<'_>,
    base: Option<Date>,
) -> Option<Result<Date, OperatorError>> {
    let year = int_field(map.year).ok()?;
    let (month, day) = (int_field(map.month).ok()?, int_field(map.day).ok()?);
    let (week, day_of_week) = (int_field(map.week).ok()?, int_field(map.day_of_week).ok()?);
    let ordinal_day = int_field(map.ordinal_day).ok()?;
    let (quarter, day_of_quarter) = (
        int_field(map.quarter).ok()?,
        int_field(map.day_of_quarter).ok()?,
    );

    let is_week = week.or(day_of_week).is_some();
    let is_quarter = quarter.or(day_of_quarter).is_some();
    // The first field given of each form.
    let mut forms = [
        [("month", month), ("day", day)],
        [("week", week), ("dayOfWeek", day_of_week)],
        [("ordinalDay", ordinal_day), ("ordinalDay", None)],
        [("quarter", quarter), ("dayOfQuarter", day_of_quarter)],
    ]
    .into_iter()
    .filter_map(|form| form.into_iter().find(|(_, number)| number.is_some()));
    if let (Some((first, _)), Some((second, _))) = (forms.next(), forms.next()) {
        return Some(Err(OperatorError::conflicting_datetime_fields(
            first, second,
        )));
    }

    let (base_year, base_month, base_day) = match base.map(Date::to_ymd) {
        Some((year, month, day)) => (Some(i64::from(year)), i64::from(month), i64::from(day)),
        None => (None, 1, 1),
    };
    let (year, form) = if is_week {
        let (base_year, base_week, base_day) = match base {
            Some(date) => {
                let start = week_year_start(date)?;
                // The Thursday of its first week is in the week-based year.
                let year = Date::from_days(start.as_days() + 3).year();
                let week = (date.as_days() - start.as_days()) / 7 + 1;
                (
                    Some(i64::from(year)),
                    i64::from(week),
                    i64::from(weekday(date)) + 1,
                )
            }
            None => (None, 1, 1),
        };
        let form = DateForm::Week {
            week: week.unwrap_or(base_week),
            day: day_of_week.unwrap_or(base_day),
        };
        (year.or(base_year)?, form)
    } else if let Some(day) = ordinal_day {
        (year.or(base_year)?, DateForm::Ordinal { day })
    } else if is_quarter {
        let quarter = quarter.unwrap_or((base_month - 1) / 3 + 1);
        let form = match day_of_quarter {
            // The same month and day of another quarter.
            None if (1..=4).contains(&quarter) => DateForm::Calendar {
                month: quarter * 3 - 2 + (base_month - 1) % 3,
                day: base_day,
            },
            day => DateForm::Quarter {
                quarter,
                day: day.unwrap_or(1),
            },
        };
        (year.or(base_year)?, form)
    } else {
        let form = DateForm::Calendar {
            month: month.unwrap_or(base_month),
            day: day.unwrap_or(base_day),
        };
        (year.or(base_year)?, form)
    };
    Some(date_of_form(kind, year, form))
}

/// The fields that name a date within a year.
#[derive(Debug, Clone, Copy)]
enum DateForm {
    /// A month and a day of it.
    Calendar { month: i64, day: i64 },
    /// An ISO 8601 week, of a week-based year, and a day from 1 (Monday).
    Week { week: i64, day: i64 },
    /// A day of the year.
    Ordinal { day: i64 },
    /// A quarter and a day of it.
    Quarter { quarter: i64, day: i64 },
}

/// The date `form` names in `year`, as a value of `kind` holds it. A field
/// outside its range is an error that names it, the coarsest first.
fn date_of_form(kind: Kind, year: i64, form: DateForm) -> Result<Date, OperatorError> {
    let bounded = |field: &str, number: i64, last: i32| {
        i32::try_from(number)
            .ok()
            .filter(|number| (1..=last).contains(number))
            .ok_or_else(|| {
                OperatorError::datetime_field_overflow(field, number, 1, i64::from(last))
            })
    };
    let first = match form {
        DateForm::Calendar { month, day } => return date_of_fields(kind, year, month, day),
        _ => date_of_fields(kind, year, 1, 1)?,
    };
    let is_leap = Date::days_in_month(first.year(), 2) == 29;
    let days = match form {
        DateForm::Calendar { .. } => 0,
        DateForm::Ordinal { day } => bounded("ordinalDay", day, 365 + i32::from(is_leap))? - 1,
        DateForm::Quarter { quarter, day } => {
            let quarter = bounded("quarter", quarter, 4)?;
            // The days before each quarter of a common year, and its days.
            let (before, length) = [(0, 90), (90, 91), (181, 92), (273, 92)]
                [usize::try_from(quarter - 1).unwrap_or(0)];
            let leap_day = i32::from(is_leap);
            let (before, length) = if quarter == 1 {
                (before, length + leap_day)
            } else {
                (before + leap_day, length)
            };
            before + bounded("dayOfQuarter", day, length)? - 1
        }
        DateForm::Week { week, day } => {
            // A year has 53 weeks when it has 53 Thursdays: it starts on one,
            // or is a leap year that starts on a Wednesday.
            let is_long = weekday(first) == 3 || (is_leap && weekday(first) == 2);
            let week = bounded("week", week, 52 + i32::from(is_long))?;
            let day = bounded("dayOfWeek", day, 7)?;
            let january_4 = Date::from_days(first.as_days() + 3);
            3 - weekday(january_4) + (week - 1) * 7 + day - 1
        }
    };
    Ok(Date::from_days(first.as_days() + days))
}

/// The parts of a duration: the name of each in a map, its designator in a
/// text, whether it follows the `T` there, the component of a [`Duration`]
/// it counts for (months, days or nanoseconds) and its size in it.
const DURATION_PARTS: [(&str, Option<(char, bool)>, usize, i64); 10] = [
    ("years", Some(('Y', false)), 0, 12),
    ("months", Some(('M', false)), 0, 1),
    ("weeks", Some(('W', false)), 1, 7),
    ("days", Some(('D', false)), 1, 1),
    ("hours", Some(('H', true)), 2, NANOS_PER_HOUR),
    ("minutes", Some(('M', true)), 2, NANOS_PER_MINUTE),
    ("seconds", Some(('S', true)), 2, NANOS_PER_SECOND),
    ("milliseconds", None, 2, NANOS_PER_MILLISECOND),
    ("microseconds", None, 2, NANOS_PER_MICROSECOND),
    ("nanoseconds", None, 2, 1),
];

/// The duration `parts` add up to, each a component, a size in it and a
/// number; a fraction goes on to the finer components (see
/// [`Duration::from_decimals`]).
fn duration_of_parts(
    parts: impl IntoIterator<Item = (usize, i64, Decimal)>,
) -> Result<Duration, DecimalError> {
    let mut totals = [Decimal::from_i64(0); 3];
    for (component, size, number) in parts {
        totals[component] = totals[component]
            .checked_add_rounded(&number.checked_mul(&Decimal::from_i64(size))?)?;
    }
    let [months, days, nanos] = &totals;
    Duration::from_decimals(months, days, nanos)
}

/// The duration a value names: a text, a map of its parts, or itself. `None`
/// for what names none, and an error for one that does not fit.
pub(super) fn duration_of(value: &Value) -> Option<Result<Value, OperatorError>> {
    let map = match value {
        Value::Duration(_) => return Some(Ok(value.clone())),
        Value::String(text) => {
            return Duration::parse(text).map(|duration| Ok(Value::Duration(duration)));
        }
        Value::Map(map) => map,
        _ => return None,
    };
    let too_long =
        || OperatorError::numeric_out_of_range("a duration of more than 64 bits in a component");
    let mut parts = Vec::new();
    for (key, _, component, size) in DURATION_PARTS {
        let number = match map.get(key) {
            None => continue,
            Some(Value::Int64(number)) => Decimal::from_i64(*number),
            Some(Value::Decimal(number)) => *number,
            Some(Value::Float64(number)) => match Decimal::from_f64(*number) {
                Ok(number) => number,
                Err(_) => return Some(Err(too_long())),
            },
            Some(_) => return None,
        };
        parts.push((component, size, number));
    }
    Some(
        duration_of_parts(parts)
            .map(Value::Duration)
            .map_err(|_| too_long()),
    )
}

/// The day of the week, from 0 (Monday) to 6 (Sunday).
fn weekday(date: Date) -> i32 {
    // 1970-01-01 was a Thursday.
    (date.as_days() + 3).rem_euclid(7)
}

/// The first day of the ISO week-based year `date` is in: the Monday of the
/// week of its January 4th.
fn week_year_start(date: Date) -> Option<Date> {
    let thursday = Date::from_days(date.as_days() + 3 - weekday(date));
    let january_4 = Date::from_ymd(thursday.year(), 1, 4)?;
    Some(Date::from_days(january_4.as_days() - weekday(january_4)))
}

/// The unit a truncation keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Unit {
    Millennium,
    Century,
    Decade,
    Year,
    WeekYear,
    Quarter,
    Month,
    Week,
    Day,
    Hour,
    Minute,
    Second,
    Millisecond,
    Microsecond,
}

impl Unit {
    fn parse(text: &str) -> Option<Self> {
        const UNITS: [(&str, Unit); 14] = [
            ("millennium", Unit::Millennium),
            ("century", Unit::Century),
            ("decade", Unit::Decade),
            ("year", Unit::Year),
            ("weekYear", Unit::WeekYear),
            ("quarter", Unit::Quarter),
            ("month", Unit::Month),
            ("week", Unit::Week),
            ("day", Unit::Day),
            ("hour", Unit::Hour),
            ("minute", Unit::Minute),
            ("second", Unit::Second),
            ("millisecond", Unit::Millisecond),
            ("microsecond", Unit::Microsecond),
        ];
        UNITS
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(text))
            .map(|&(_, unit)| unit)
    }
}

/// `kind.truncate(unit, value, overrides)`: `value` truncated to `unit` as
/// a value of `kind`, with the fields `overrides` names set after. A date is
/// at midnight, and a zoned type keeps the value's offset, +00:00 without
/// one; `timezone` sets the offset and keeps the local fields. A date type
/// truncates to a day at the finest, a time type to a day at the coarsest
/// (midnight). `None` for what it cannot compute, and an error for a field
/// outside its range, a zone that is no offset or a result no datetime holds.
pub(super) fn truncate(
    kind: Kind,
    unit: &str,
    value: &Value,
    overrides: &BTreeMap<PropertyKey, Value>,
) -> Option<Result<Value, OperatorError>> {
    let unit = Unit::parse(unit)?;
    let input = fields(value)?;
    let (mut date, mut nanos) = if kind.has_date() {
        if unit > Unit::Day && kind == Kind::Date {
            return None;
        }
        (input.date?, input.nanos.unwrap_or(0))
    } else {
        if unit < Unit::Day {
            return None;
        }
        (Date::from_days(0), input.nanos?)
    };
    let mut offset = input.offset.unwrap_or(0);

    let (year, month, _) = date.to_ymd();
    let start_of_year = |year: i32| Date::from_ymd(year, 1, 1);
    match unit {
        Unit::Millennium => date = start_of_year(year.div_euclid(1000) * 1000)?,
        Unit::Century => date = start_of_year(year.div_euclid(100) * 100)?,
        Unit::Decade => date = start_of_year(year.div_euclid(10) * 10)?,
        Unit::Year => date = start_of_year(year)?,
        Unit::WeekYear => date = week_year_start(date)?,
        Unit::Quarter => date = Date::from_ymd(year, (month - 1) / 3 * 3 + 1, 1)?,
        Unit::Month => date = Date::from_ymd(year, month, 1)?,
        Unit::Week => date = Date::from_days(date.as_days() - weekday(date)),
        Unit::Day => {}
        Unit::Hour => nanos -= nanos % NANOS_PER_HOUR,
        Unit::Minute => nanos -= nanos % NANOS_PER_MINUTE,
        Unit::Second => nanos -= nanos % NANOS_PER_SECOND,
        Unit::Millisecond => nanos -= nanos % NANOS_PER_MILLISECOND,
        Unit::Microsecond => nanos -= nanos % NANOS_PER_MICROSECOND,
    }
    if unit <= Unit::Day {
        nanos = 0;
    }

    // The fields `overrides` sets, each an integer but the zone.
    let field = |key: &str| -> Option<Option<i64>> {
        match overrides.get(key) {
            None => Some(None),
            Some(Value::Int64(number)) => Some(Some(*number)),
            Some(_) => None,
        }
    };
    const KEYS: [&str; 11] = [
        "year",
        "month",
        "day",
        "dayOfWeek",
        "hour",
        "minute",
        "second",
        "millisecond",
        "microsecond",
        "nanosecond",
        "timezone",
    ];
    if overrides.keys().any(|key| !KEYS.contains(&key.as_str())) {
        return None;
    }
    let (year, month, day) = (field("year")?, field("month")?, field("day")?);
    let day_of_week = field("dayOfWeek")?;
    if !kind.has_date()
        && (year.is_some() || month.is_some() || day.is_some() || day_of_week.is_some())
    {
        return None;
    }
    if year.is_some() || month.is_some() || day.is_some() {
        let (y, m, d) = date.to_ymd();
        match date_of_fields(
            kind,
            year.unwrap_or(i64::from(y)),
            month.unwrap_or(i64::from(m)),
            day.unwrap_or(i64::from(d)),
        ) {
            Ok(fields) => date = fields,
            Err(error) => return Some(Err(error)),
        }
    }
    if let Some(day_of_week) = day_of_week {
        if !(1..=7).contains(&day_of_week) {
            return Some(Err(OperatorError::datetime_field_overflow(
                "dayOfWeek",
                day_of_week,
                1,
                7,
            )));
        }
        let day_of_week = i32::try_from(day_of_week).ok()?;
        date = Date::from_days(date.as_days() - weekday(date) + day_of_week - 1);
    }
    let whole_fields = [
        ("hour", NANOS_PER_HOUR, 24),
        ("minute", NANOS_PER_MINUTE, 60),
        ("second", NANOS_PER_SECOND, 60),
    ];
    let sub_second_fields = [
        field("millisecond")?,
        field("microsecond")?,
        field("nanosecond")?,
    ];
    if kind == Kind::Date
        && (whole_fields
            .iter()
            .any(|(key, ..)| field(key) != Some(None))
            || sub_second_fields.iter().any(Option::is_some))
    {
        return None;
    }
    for (key, size, count) in whole_fields {
        let Some(number) = field(key)? else {
            continue;
        };
        if !(0..count).contains(&number) {
            return Some(Err(OperatorError::datetime_field_overflow(
                key,
                number,
                0,
                count - 1,
            )));
        }
        nanos += (number - nanos / size % count) * size;
    }
    let kept_groups = match unit {
        Unit::Millisecond => 1,
        Unit::Microsecond => 2,
        _ => 0,
    };
    let fraction = nanos % NANOS_PER_SECOND;
    match sub_second(fraction, kept_groups, sub_second_fields) {
        Ok(new_fraction) => nanos += new_fraction - fraction,
        Err(error) => return Some(Err(error)),
    }
    match overrides.get("timezone") {
        None => {}
        Some(Value::String(zone)) if kind.is_zoned() => match zone_offset(zone) {
            Ok(given) => offset = given,
            Err(error) => return Some(Err(error)),
        },
        Some(_) => return None,
    }
    Some(value_of(kind, date, nanos, offset).ok_or_else(|| datetime_not_held(date)))
}

/// The first and the last year of `kind`: of a date, which counts days in an
/// `i32`, the years it holds every day of; of a datetime, which counts
/// microseconds in an `i64`, the years of its first and its last value, so
/// [`value_of`] decides within them.
fn year_range(kind: Kind) -> (i64, i64) {
    let year = |date: Date| i64::from(date.year());
    if matches!(kind, Kind::Datetime | Kind::LocalDatetime) {
        let year_at = |micros| year(Timestamp::from_micros(micros).to_date());
        (year_at(i64::MIN), year_at(i64::MAX))
    } else {
        let year_on = |days| year(Date::from_days(days));
        (year_on(-i32::MAX) + 1, year_on(i32::MAX) - 1)
    }
}

/// The date `year`, `month` and `day` name, as a value of `kind` holds it. A
/// field outside its range is an error that names it, the coarsest first; a
/// day is 1 to the last day of its month.
fn date_of_fields(kind: Kind, year: i64, month: i64, day: i64) -> Result<Date, OperatorError> {
    let overflow = OperatorError::datetime_field_overflow;
    let (first, last) = year_range(kind);
    let year_error = || overflow("year", year, first, last);
    if !(first..=last).contains(&year) {
        return Err(year_error());
    }
    let full_year = i32::try_from(year).map_err(|_| year_error())?;
    let month_error = || overflow("month", month, 1, 12);
    let month_number = u32::try_from(month).map_err(|_| month_error())?;
    let days = Date::days_in_month(full_year, month_number);
    if days == 0 {
        return Err(month_error());
    }
    let day_error = || overflow("day", day, 1, i64::from(days));
    let day_number = u32::try_from(day).map_err(|_| day_error())?;
    Date::from_ymd(full_year, month_number, day_number).ok_or_else(day_error)
}

/// The time of day, in nanoseconds since midnight, that `hour`, `minute`,
/// `second` and the sub-second fields `given` name, which replace digits of
/// `fraction` nanoseconds (see [`sub_second`]). A field outside its range is
/// an error that names it, the coarsest first.
fn time_of_fields(
    hour: i64,
    minute: i64,
    second: i64,
    fraction: i64,
    given: [Option<i64>; 3],
) -> Result<i64, OperatorError> {
    let mut nanos = 0;
    for (key, number, size, count) in [
        ("hour", hour, NANOS_PER_HOUR, 24),
        ("minute", minute, NANOS_PER_MINUTE, 60),
        ("second", second, NANOS_PER_SECOND, 60),
    ] {
        if !(0..count).contains(&number) {
            return Err(OperatorError::datetime_field_overflow(
                key,
                number,
                0,
                count - 1,
            ));
        }
        nanos += number * size;
    }
    Ok(nanos + sub_second(fraction, 0, given)?)
}

/// The fraction of a second, in nanoseconds, that the sub-second fields
/// `given` (millisecond, microsecond and nanosecond, each when given) make of
/// `kept`, whose first `kept_groups` groups of three digits a truncation
/// keeps (one after a truncation to a millisecond, two to a microsecond).
///
/// A field sets the digits from its own group up to the finest coarser group
/// kept or field given, and keeps the finer digits: a nanosecond is 0 to 999
/// after a microsecond, 0 to 999,999 after a millisecond and 0 to
/// 999,999,999 alone; a microsecond 0 to 999 after a millisecond, else 0 to
/// 999,999; a millisecond 0 to 999. A field outside its range is an error
/// that names it, the coarsest first; no field carries into another.
fn sub_second(
    mut kept: i64,
    kept_groups: u32,
    given: [Option<i64>; 3],
) -> Result<i64, OperatorError> {
    const FIELDS: [(&str, i64); 3] = [
        ("millisecond", NANOS_PER_MILLISECOND),
        ("microsecond", NANOS_PER_MICROSECOND),
        ("nanosecond", 1),
    ];
    // The first group a field may set: the one after the last group kept
    // or set.
    let mut first = 0;
    for (group, ((name, size), number)) in (0_u32..).zip(FIELDS.into_iter().zip(given)) {
        if let Some(number) = number {
            let count = 1_000_i64.pow(group - first + 1);
            if !(0..count).contains(&number) {
                return Err(OperatorError::datetime_field_overflow(
                    name,
                    number,
                    0,
                    count - 1,
                ));
            }
            kept += (number - kept / size % count) * size;
        }
        if number.is_some() || group < kept_groups {
            first = group + 1;
        }
    }
    Ok(kept)
}

/// A date and a time of day as one count of nanoseconds since 1970-01-01.
fn instant(date: Date, nanos: i64) -> i128 {
    i128::from(date.as_days()) * i128::from(NANOS_PER_DAY) + i128::from(nanos)
}

/// The date and time of day of a count of nanoseconds since 1970-01-01.
fn split(instant: i128) -> Option<(Date, i64)> {
    let day = i128::from(NANOS_PER_DAY);
    Some((
        Date::from_days(i32::try_from(instant.div_euclid(day)).ok()?),
        i64::try_from(instant.rem_euclid(day)).ok()?,
    ))
}

/// The whole months or days (`months`) from one date and time to another, as
/// java.time counts them: a last day that is not complete does not count.
fn whole_units(from: (Date, i64), to: (Date, i64), months: bool) -> i64 {
    let (start, start_time) = from;
    let (mut end, end_time) = to;
    if end > start && end_time < start_time {
        end = Date::from_days(end.as_days() - 1);
    } else if end < start && end_time > start_time {
        end = Date::from_days(end.as_days() + 1);
    }
    if months {
        let packed = |date: Date| {
            let (year, month, day) = date.to_ymd();
            (i64::from(year) * 12 + i64::from(month) - 1) * 32 + i64::from(day)
        };
        (packed(end) - packed(start)) / 32
    } else {
        i64::from(end.as_days()) - i64::from(start.as_days())
    }
}

/// `date` plus `months` months, on the last day of the month when the month
/// is shorter.
fn add_months(date: Date, months: i64) -> Option<Date> {
    let (year, month, day) = date.to_ymd();
    let index = i64::from(year) * 12 + i64::from(month) - 1 + months;
    let year = i32::try_from(index.div_euclid(12)).ok()?;
    let month = u32::try_from(index.rem_euclid(12) + 1).ok()?;
    (day.saturating_sub(3)..=day)
        .rev()
        .find_map(|day| Date::from_ymd(year, month, day))
}

/// The duration from `from` to `to`, as `measure` counts it. Before it is
/// counted, a value without a time of day is at midnight next to one with
/// it (and always for `inSeconds`), a value without a date is on the other's
/// date, and a local value is in the other's zone. Two zoned values are
/// compared in `from`'s offset.
pub(super) fn between(measure: Measure, from: &Value, to: &Value) -> Option<Value> {
    let (mut from, mut to) = (fields(from)?, fields(to)?);
    if measure == Measure::Seconds || from.nanos.is_some() != to.nanos.is_some() {
        from.nanos.get_or_insert(0);
        to.nanos.get_or_insert(0);
    }
    if from.date.is_none() {
        from.date = to.date;
    }
    if to.date.is_none() {
        to.date = from.date;
    }
    if from.offset.is_none() {
        from.offset = to.offset;
    }
    if to.offset.is_none() {
        to.offset = from.offset;
    }
    let start_offset = i128::from(from.offset.unwrap_or(0)) * i128::from(NANOS_PER_SECOND);
    let end_offset = i128::from(to.offset.unwrap_or(0)) * i128::from(NANOS_PER_SECOND);
    let (Some(start_date), Some(end_date)) = (from.date, to.date) else {
        // Two times of day: no months or days between them.
        let nanos = match measure {
            Measure::Months | Measure::Days => 0,
            Measure::Duration | Measure::Seconds => i64::try_from(
                (i128::from(to.nanos?) - end_offset) - (i128::from(from.nanos?) - start_offset),
            )
            .ok()?,
        };
        return Some(Value::Duration(Duration::new(0, 0, nanos)));
    };
    let start = (start_date, from.nanos.unwrap_or(0));
    // The end in the start's offset.
    let end = split(instant(end_date, to.nanos.unwrap_or(0)) - end_offset + start_offset)?;
    let nanos_between =
        |from: (Date, i64)| i64::try_from(instant(end.0, end.1) - instant(from.0, from.1)).ok();
    let duration = match measure {
        Measure::Months => Duration::new(whole_units(start, end, true), 0, 0),
        Measure::Days => Duration::new(0, whole_units(start, end, false), 0),
        Measure::Seconds => Duration::new(0, 0, nanos_between(start)?),
        Measure::Duration => {
            let months = whole_units(start, end, true);
            let start = (add_months(start.0, months)?, start.1);
            let days = whole_units(start, end, false);
            let start = (
                Date::from_days(start.0.as_days().checked_add(i32::try_from(days).ok()?)?),
                start.1,
            );
            Duration::new(months, days, nanos_between(start)?)
        }
    };
    Some(Value::Duration(duration))
}

/// The value of `kind` a clock that reads `instant` gives, in `zone`
/// (`'+01:00'`), or at +00:00, the default zone, without one.
pub(super) fn clock(
    kind: Kind,
    instant: Timestamp,
    zone: Option<&Value>,
) -> Option<Result<Value, OperatorError>> {
    let offset = match zone {
        None => 0,
        Some(Value::Null) => return Some(Ok(Value::Null)),
        Some(Value::String(zone)) => match zone_offset(zone) {
            Ok(offset) => offset,
            Err(error) => return Some(Err(error)),
        },
        Some(_) => return None,
    };
    if kind == Kind::Datetime {
        let zoned = ZonedDatetime::from_timestamp_offset(instant, offset);
        return Some(Ok(Value::ZonedDatetime(zoned)));
    }
    let local = instant.add_micros(i64::from(offset) * 1_000_000);
    let nanos = i64::try_from(local.to_time().as_nanos()).ok()?;
    value_of(kind, local.to_date(), nanos, offset).map(Ok)
}

/// `datetime.fromepoch(seconds, nanoseconds)`: the instant that long after
/// 1970-01-01T00:00:00Z, at +00:00.
pub(super) fn from_epoch(seconds: i64, nanoseconds: i64) -> Option<Value> {
    let micros = seconds
        .checked_mul(1_000_000)?
        .checked_add(nanoseconds.div_euclid(NANOS_PER_MICROSECOND))?;
    Some(Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(
        Timestamp::from_micros(micros),
        0,
    )))
}

/// The text openCypher's `toString()` gives a temporal value, as java.time
/// writes it: a time of day without its seconds when they and their
/// fraction are zero (`12:00`, `1984-10-11T00:00Z`) and with a fraction in
/// groups of three digits (`12:00:00.500`, `12:00:00.000001`), and a
/// duration with the fewest digits and the sign on each component
/// (`PT-1M-0.5S`, where ISO writes `-PT1M0.5S`). `None` for a value that is
/// no temporal.
pub(super) fn opencypher_text(value: &Value) -> Option<String> {
    // Display writes `HH:MM:SS` first in a time and after the `T` of a
    // datetime, and a fraction with the fewest digits.
    let without_zero_seconds = |mut text: String, time: Time, start: usize| {
        if time.second() == 0 && time.nanosecond() == 0 {
            text.replace_range(start + 5..start + 8, "");
        } else if time.nanosecond() != 0 {
            let fraction = start + 9;
            let digits = text[fraction..]
                .bytes()
                .take_while(u8::is_ascii_digit)
                .count();
            text.insert_str(
                fraction + digits,
                &"0".repeat(digits.next_multiple_of(3) - digits),
            );
        }
        text
    };
    Some(match value {
        Value::Date(date) => date.to_string(),
        Value::Time(time) => without_zero_seconds(time.to_string(), *time, 0),
        Value::Timestamp(timestamp) => {
            let text = timestamp.to_local_text();
            let start = text.find('T')? + 1;
            without_zero_seconds(text, timestamp.to_time(), start)
        }
        Value::ZonedDatetime(zoned) => {
            let text = zoned.to_string();
            let start = text.find('T')? + 1;
            without_zero_seconds(text, zoned.to_local_time(), start)
        }
        Value::Duration(duration) => duration_text(duration),
        _ => return None,
    })
}

fn duration_text(duration: &Duration) -> String {
    use std::fmt::Write as _;
    let mut text = String::from("P");
    let (months, days, nanos) = (duration.months(), duration.days(), duration.nanos());
    for (amount, unit) in [(months / 12, 'Y'), (months % 12, 'M'), (days, 'D')] {
        if amount != 0 {
            let _ = write!(text, "{amount}{unit}");
        }
    }
    if nanos != 0 {
        text.push('T');
        let hours = nanos / NANOS_PER_HOUR;
        let minutes = nanos % NANOS_PER_HOUR / NANOS_PER_MINUTE;
        let seconds = nanos % NANOS_PER_MINUTE / NANOS_PER_SECOND;
        let fraction = nanos % NANOS_PER_SECOND;
        for (amount, unit) in [(hours, 'H'), (minutes, 'M')] {
            if amount != 0 {
                let _ = write!(text, "{amount}{unit}");
            }
        }
        if seconds != 0 || fraction != 0 {
            let sign = if nanos < 0 { "-" } else { "" };
            let _ = write!(text, "{sign}{}", seconds.unsigned_abs());
            if fraction != 0 {
                let digits = format!("{:09}", fraction.unsigned_abs());
                let _ = write!(text, ".{}", digits.trim_end_matches('0'));
            }
            text.push('S');
        }
    }
    if text == "P" {
        text.push_str("T0S");
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opencypher_text_drops_zero_seconds_and_signs_each_component() {
        let text = |value: Value| opencypher_text(&value).unwrap();
        assert_eq!(text(local_time("12:00")), "12:00");
        assert_eq!(text(local_time("12:00:00.5")), "12:00:00.500");
        assert_eq!(text(local_time("12:00:00.12")), "12:00:00.120");
        assert_eq!(text(local_time("12:00:00.000001")), "12:00:00.000001");
        assert_eq!(text(local_time("12:00:00.0000001")), "12:00:00.000000100");
        assert_eq!(
            text(Value::Time(Time::parse("12:00:00.5+01:00").unwrap())),
            "12:00:00.500+01:00"
        );
        assert_eq!(
            text(local_datetime("1984-10-11", "12:31:14.5")),
            "1984-10-11T12:31:14.500"
        );
        assert_eq!(
            text(zoned("1984-10-11", "12:31:14.12-01:00")),
            "1984-10-11T12:31:14.120-01:00"
        );
        assert_eq!(
            text(Value::Time(Time::parse("12:00:00+01:00").unwrap())),
            "12:00+01:00"
        );
        assert_eq!(
            text(local_datetime("1984-10-11", "12:31")),
            "1984-10-11T12:31"
        );
        assert_eq!(
            text(local_datetime("1984-10-11", "12:31:14")),
            "1984-10-11T12:31:14"
        );
        assert_eq!(text(zoned("1984-10-11", "00:00Z")), "1984-10-11T00:00Z");
        assert_eq!(text(date("1984-10-11")), "1984-10-11");
        let duration = |months, days, nanos| Value::Duration(Duration::new(months, days, nanos));
        assert_eq!(
            text(duration(0, 0, -400 * NANOS_PER_MILLISECOND)),
            "PT-0.4S"
        );
        assert_eq!(
            text(duration(0, 0, -(NANOS_PER_MINUTE + NANOS_PER_MILLISECOND))),
            "PT-1M-0.001S"
        );
        assert_eq!(text(duration(-20, -27, 0)), "P-1Y-8M-27D");
        assert_eq!(text(duration(0, 1, -NANOS_PER_MILLISECOND)), "P1DT-0.001S");
        assert_eq!(
            text(duration(149, 14, 16 * NANOS_PER_HOUR)),
            "P12Y5M14DT16H"
        );
        assert_eq!(text(duration(0, 0, 0)), "PT0S");
        assert_eq!(opencypher_text(&Value::Int64(1)), None);
    }

    pub(super) fn date(text: &str) -> Value {
        Value::Date(Date::parse(text).unwrap())
    }

    pub(super) fn local_time(text: &str) -> Value {
        Value::Time(Time::parse(text).unwrap())
    }

    pub(super) fn local_datetime(date: &str, time: &str) -> Value {
        Value::Timestamp(Timestamp::from_date_time(
            Date::parse(date).unwrap(),
            Time::parse(time).unwrap(),
        ))
    }

    fn zoned(date: &str, time: &str) -> Value {
        Value::ZonedDatetime(
            ZonedDatetime::from_date_time(Date::parse(date).unwrap(), Time::parse(time).unwrap())
                .unwrap(),
        )
    }

    fn map(entries: &[(&str, Value)]) -> BTreeMap<PropertyKey, Value> {
        entries
            .iter()
            .map(|(key, value)| (PropertyKey::from(*key), value.clone()))
            .collect()
    }

    fn duration(months: i64, days: i64, nanos: i64) -> Option<Value> {
        Some(Value::Duration(Duration::new(months, days, nanos)))
    }

    /// [`super::truncate`], with a field out of range a test failure.
    fn truncate(
        kind: Kind,
        unit: &str,
        value: &Value,
        overrides: &BTreeMap<PropertyKey, Value>,
    ) -> Option<Value> {
        super::truncate(kind, unit, value, overrides).map(|result| result.unwrap())
    }

    /// The message of the error [`super::truncate`] gives for `overrides`
    /// after truncating 12:31:14.645876123 to `unit`.
    fn refusal(unit: &str, overrides: &[(&str, i64)]) -> String {
        let fields: Vec<(&str, Value)> = overrides
            .iter()
            .map(|&(key, number)| (key, Value::Int64(number)))
            .collect();
        let kind = if overrides.iter().any(|(key, _)| *key == "dayOfWeek") {
            Kind::LocalDatetime
        } else {
            Kind::LocalTime
        };
        let value = local_datetime("1984-10-11", "12:31:14.645876123");
        match super::truncate(kind, unit, &value, &map(&fields)) {
            Some(Err(error)) => error.to_string(),
            other => panic!("{unit} {overrides:?}: {other:?}"),
        }
    }

    #[test]
    fn a_field_outside_its_range_is_refused_by_name() {
        for (unit, overrides, message) in [
            ("hour", &[("hour", 24)][..], "hour 24 is outside 0 to 23"),
            ("hour", &[("minute", -1)], "minute -1 is outside 0 to 59"),
            ("minute", &[("second", 60)], "second 60 is outside 0 to 59"),
            ("week", &[("dayOfWeek", 8)], "dayOfWeek 8 is outside 1 to 7"),
            ("week", &[("dayOfWeek", 0)], "dayOfWeek 0 is outside 1 to 7"),
            (
                "second",
                &[("millisecond", 1_000)],
                "millisecond 1000 is outside 0 to 999",
            ),
            (
                "second",
                &[("nanosecond", 1_000_000_000)],
                "nanosecond 1000000000 is outside 0 to 999999999",
            ),
            (
                "millisecond",
                &[("microsecond", 1_000)],
                "microsecond 1000 is outside 0 to 999",
            ),
            (
                "microsecond",
                &[("microsecond", 1_000)],
                "microsecond 1000 is outside 0 to 999",
            ),
            (
                "second",
                &[("microsecond", 7), ("nanosecond", -1)],
                "nanosecond -1 is outside 0 to 999",
            ),
            // The coarsest field out of range is named.
            (
                "second",
                &[("millisecond", 1_000), ("microsecond", 1_000)],
                "millisecond 1000 is outside 0 to 999",
            ),
            (
                "second",
                &[("hour", 24), ("nanosecond", -1)],
                "hour 24 is outside 0 to 23",
            ),
        ] {
            let text = refusal(unit, overrides);
            assert!(
                text.contains(&format!("datetime field overflow: {message}")),
                "{unit} {overrides:?}: {text}"
            );
        }
    }

    #[test]
    fn a_sub_second_field_reaches_up_to_the_finest_coarser_group() {
        // 0.645876123 s; a truncation keeps none, one or two groups of it.
        let kept = |groups: u32| [0, 645_000_000, 645_876_000][groups as usize];
        for (groups, given, expected) in [
            (0, [None, None, Some(999_999_999)], 999_999_999),
            (0, [None, Some(999_999), None], 999_999_000),
            (0, [Some(5), None, Some(999_999)], 5_999_999),
            (1, [None, None, Some(999_999)], 645_999_999),
            (1, [None, Some(7), Some(2)], 645_007_002),
            (2, [None, None, Some(2)], 645_876_002),
            (2, [Some(5), None, None], 5_876_000),
            (2, [None, Some(7), None], 645_007_000),
            (2, [None, None, None], 645_876_000),
        ] {
            assert_eq!(
                sub_second(kept(groups), groups, given).unwrap(),
                expected,
                "{groups} {given:?}"
            );
        }
        for (groups, given) in [
            (0, [None, Some(1_000_000), None]),
            (0, [Some(5), None, Some(1_000_000)]),
            (1, [None, None, Some(1_000_000)]),
            (2, [None, None, Some(1_000)]),
            (2, [None, Some(1_000), None]),
        ] {
            assert!(
                sub_second(kept(groups), groups, given).is_err(),
                "{groups} {given:?}"
            );
        }
    }

    #[test]
    fn a_strict_constructor_reads_no_other_text_form() {
        for (kind, text) in [
            (Kind::Date, "2015"),
            (Kind::Date, "2015-W30-2"),
            (Kind::Time, "2140"),
            (Kind::Datetime, "2015T21"),
            (Kind::LocalDatetime, "20150721T21:40"),
        ] {
            let value = construct(kind, &Value::from(text));
            assert!(value.is_none(), "{kind:?} {text}");
        }
        assert!(duration_of(&Value::from("P2.5W")).is_none());
    }

    #[test]
    fn a_local_datetime_keeps_the_local_fields_of_an_offset() {
        let noon = local_datetime("1984-10-11", "12:00");
        let zoned_noon = zoned("1984-10-11", "12:00+01:00");
        for value in [
            zoned_noon.clone(),
            Value::from("1984-10-11T12:00+01:00"),
            Value::Map(std::sync::Arc::new(map(&[("datetime", zoned_noon)]))),
        ] {
            assert_eq!(
                construct(Kind::LocalDatetime, &value).unwrap().unwrap(),
                noon,
                "{value:?}"
            );
        }
    }

    #[test]
    fn a_zone_moves_a_datetime_given_across_midnight() {
        let late = zoned("2024-12-31", "23:30+01:00");
        let moved = |fields: &[(&str, Value)]| {
            of_map(Kind::Datetime, &map(fields))
                .unwrap()
                .unwrap()
                .to_string()
        };
        let zone = ("timezone", Value::from("+02:00"));
        assert_eq!(
            moved(&[("datetime", late.clone()), zone.clone()]),
            zoned("2025-01-01", "00:30+02:00").to_string()
        );
        // The fields given are in the offset of the value given, and move too.
        assert_eq!(
            moved(&[
                ("datetime", late.clone()),
                zone.clone(),
                ("day", Value::Int64(5))
            ]),
            zoned("2024-12-06", "00:30+02:00").to_string()
        );
        assert_eq!(
            moved(&[
                ("datetime", late.clone()),
                zone.clone(),
                ("hour", Value::Int64(10))
            ]),
            zoned("2024-12-31", "11:30+02:00").to_string()
        );
        // A date alone gives no offset to move from.
        assert_eq!(
            moved(&[("date", late), ("hour", Value::Int64(23)), zone]),
            zoned("2024-12-31", "23:00+02:00").to_string()
        );
    }

    /// A time with an offset and a `timezone`, over midnight both ways: each
    /// way to give the date names the same instant.
    #[test]
    fn a_zone_moves_the_date_however_it_is_given() {
        let int = Value::Int64;
        for (day, clock, zone, expected) in [
            (
                "2024-03-15",
                "23:00+01:00",
                "+05:00",
                "2024-03-16T03:00:00+05:00",
            ),
            (
                "2024-03-15",
                "01:00+01:00",
                "-05:00",
                "2024-03-14T19:00:00-05:00",
            ),
            // the end of February, in a leap year and in another
            (
                "2024-02-28",
                "23:00+01:00",
                "+05:00",
                "2024-02-29T03:00:00+05:00",
            ),
            (
                "2023-02-28",
                "23:00+01:00",
                "+05:00",
                "2023-03-01T03:00:00+05:00",
            ),
            (
                "2024-03-01",
                "01:00+01:00",
                "-05:00",
                "2024-02-29T19:00:00-05:00",
            ),
            // a year's end
            (
                "2024-12-31",
                "23:00+01:00",
                "+05:00",
                "2025-01-01T03:00:00+05:00",
            ),
            (
                "2025-01-01",
                "01:00+01:00",
                "-05:00",
                "2024-12-31T19:00:00-05:00",
            ),
            // the most two offsets are apart
            (
                "2024-12-31",
                "23:00-18:00",
                "+18:00",
                "2025-01-02T11:00:00+18:00",
            ),
            (
                "2024-03-15",
                "12:00+01:00",
                "+01:00",
                "2024-03-15T12:00:00+01:00",
            ),
        ] {
            let given = date(day);
            let Value::Date(on) = given else { panic!() };
            let (year, month, day_of_month) = on.to_ymd();
            let start = week_year_start(on).unwrap();
            let year_start = Date::from_ymd(year, 1, 1).unwrap();
            let quarter_start = Date::from_ymd(year, (month - 1) / 3 * 3 + 1, 1).unwrap();
            let days_from = |start: Date| int(i64::from(on.as_days() - start.as_days()) + 1);
            let year = int(i64::from(year));
            let dates = [
                vec![("date", given)],
                vec![
                    ("year", year.clone()),
                    ("month", int(i64::from(month))),
                    ("day", int(i64::from(day_of_month))),
                ],
                vec![
                    (
                        "year",
                        int(i64::from(Date::from_days(start.as_days() + 3).year())),
                    ),
                    (
                        "week",
                        int(i64::from((on.as_days() - start.as_days()) / 7 + 1)),
                    ),
                    ("dayOfWeek", int(i64::from(weekday(on)) + 1)),
                ],
                vec![
                    ("year", year.clone()),
                    ("ordinalDay", days_from(year_start)),
                ],
                vec![
                    ("year", year),
                    ("quarter", int(i64::from((month - 1) / 3 + 1))),
                    ("dayOfQuarter", days_from(quarter_start)),
                ],
                // another day of the same month, replaced
                vec![
                    (
                        "date",
                        Value::Date(Date::from_ymd(on.year(), month, 10).unwrap()),
                    ),
                    ("day", int(i64::from(day_of_month))),
                ],
            ];
            let time = Value::Time(Time::parse(clock).unwrap());
            for mut fields in dates {
                fields.push(("time", time.clone()));
                fields.push(("timezone", Value::from(zone)));
                let value = of_map(Kind::Datetime, &map(&fields)).unwrap().unwrap();
                assert_eq!(value.to_string(), expected, "{fields:?}");
            }
            // A time has no date to move: it wraps.
            let fields = [("time", time), ("timezone", Value::from(zone))];
            let wrapped = of_map(Kind::Time, &map(&fields)).unwrap().unwrap();
            assert_eq!(wrapped.to_string(), expected[11..], "{fields:?}");
        }
    }

    #[test]
    fn a_zone_that_moves_past_the_dates_held_is_refused() {
        // The last day ends at 04:00:54.775807, the first starts at
        // 19:59:05.224192. The instant is held at each, the local clock not.
        for (day, clock, past, within) in [
            (106_751_991, "04:00+01:00", "+02:00", "+01:00"),
            (106_751_991, "04:00+01:00", "+01:01", "-18:00"),
            (106_751_990, "23:30+01:00", "+18:00", "+05:00"),
            (-106_751_992, "20:00-01:00", "-02:00", "-01:00"),
            (-106_751_992, "20:00-01:00", "-01:01", "+18:00"),
            (-106_751_991, "00:30-01:00", "-18:00", "-05:00"),
        ] {
            let moved = |zone: &str| {
                let fields = map(&[
                    ("date", Value::Date(Date::from_days(day))),
                    ("time", Value::Time(Time::parse(clock).unwrap())),
                    ("timezone", Value::from(zone)),
                ]);
                of_map(Kind::Datetime, &fields).unwrap()
            };
            assert!(moved(within).is_ok(), "{day} {within}");
            let error = moved(past).unwrap_err().to_string();
            let year = if day > 0 {
                "year 294247"
            } else {
                "year -290308"
            };
            assert!(error.contains(year), "{day} {past}: {error}");
        }
        // The first and the last date, moved to a day no date holds.
        for (day, clock, zone) in [
            (i32::MAX, "23:00+01:00", "+05:00"),
            (i32::MIN, "01:00+01:00", "-05:00"),
        ] {
            let date = Date::from_days(day);
            let fields = map(&[
                ("date", Value::Date(date)),
                ("time", Value::Time(Time::parse(clock).unwrap())),
                ("timezone", Value::from(zone)),
            ]);
            let error = of_map(Kind::Datetime, &fields).unwrap().unwrap_err();
            let year = format!("year {}", date.year());
            assert!(error.to_string().contains(&year), "{day} {zone}: {error}");
        }
    }

    /// The first and the last datetime, from their fields and from the value
    /// itself, and one microsecond beyond each.
    #[test]
    fn the_first_and_last_datetime_are_built() {
        let ends = [
            (i64::MIN, (-290_308, 12, 21), (19, 59, 5, 224_192), -1),
            (i64::MAX, (294_247, 1, 10), (4, 0, 54, 775_807), 1),
        ];
        for (micros, (year, month, day), (hour, minute, second, microsecond), beyond) in ends {
            let end = Timestamp::from_micros(micros);
            let zoned = Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(end, 0));
            let fields = |microsecond: i64| {
                map(&[
                    ("year", Value::Int64(year)),
                    ("month", Value::Int64(month)),
                    ("day", Value::Int64(day)),
                    ("hour", Value::Int64(hour)),
                    ("minute", Value::Int64(minute)),
                    ("second", Value::Int64(second)),
                    ("microsecond", Value::Int64(microsecond)),
                ])
            };
            for (kind, value) in [
                (Kind::LocalDatetime, Value::Timestamp(end)),
                (Kind::Datetime, zoned),
            ] {
                let built = of_map(kind, &fields(microsecond)).unwrap().unwrap();
                assert_eq!(built, value, "{kind:?} {year}");
                let from = of_map(kind, &map(&[("datetime", value.clone())]));
                assert_eq!(from.unwrap().unwrap(), value, "{kind:?} {year}");
                let error = of_map(kind, &fields(microsecond + beyond))
                    .unwrap()
                    .unwrap_err()
                    .to_string();
                let expected = format!("a datetime in year {year} is outside");
                assert!(error.contains(&expected), "{kind:?}: {error}");
            }
        }
    }

    /// Each field of a map counts, whatever the others are: a value of the wrong kind in any of
    /// them gives no datetime, and an entry with another name is not read.
    #[test]
    fn every_field_of_a_map_is_read() {
        let year = ("year", Value::Int64(2024));
        for key in [
            "year",
            "month",
            "day",
            "week",
            "dayOfWeek",
            "ordinalDay",
            "quarter",
            "dayOfQuarter",
            "hour",
            "minute",
            "second",
            "millisecond",
            "microsecond",
            "nanosecond",
            "timezone",
            "date",
            "time",
            "datetime",
            "epochMillis",
            "epochSeconds",
        ] {
            let mut fields = map(std::slice::from_ref(&year));
            fields.insert(PropertyKey::new(key), Value::Bool(true));
            assert!(of_map(Kind::Datetime, &fields).is_none(), "{key}");
        }
        let other = map(&[
            year,
            ("Month", Value::Bool(true)),
            ("days", Value::Int64(3)),
        ]);
        assert_eq!(
            of_map(Kind::Date, &other).unwrap().unwrap(),
            date("2024-01-01")
        );
    }

    /// Every pair of fields of two date forms, and a `datetime` with a date
    /// or a time: refused, in every type that reads both.
    #[test]
    fn fields_that_exclude_each_other_are_refused() {
        const FORMS: [&[&str]; 4] = [
            &["month", "day"],
            &["week", "dayOfWeek"],
            &["ordinalDay"],
            &["quarter", "dayOfQuarter"],
        ];
        let refusal = |kind: Kind, fields: &[(&str, Value)]| match of_map(kind, &map(fields)) {
            Some(Err(error)) => error.to_string(),
            other => panic!("{kind:?} {fields:?}: {other:?}"),
        };
        let one = || Value::Int64(1);
        for (at, first) in FORMS.iter().enumerate() {
            for second in &FORMS[at + 1..] {
                for (a, b) in first
                    .iter()
                    .flat_map(|a| second.iter().map(move |b| (*a, *b)))
                {
                    let expected = format!(
                        "invalid date, time, or datetime function field name: {a} and {b} \
                         cannot be given together"
                    );
                    for kind in [Kind::Date, Kind::Datetime, Kind::LocalDatetime] {
                        let base = ("date", date("2024-05-31"));
                        for start in [("year", one()), base] {
                            let text = refusal(kind, &[start, (a, one()), (b, one())]);
                            assert!(text.contains(&expected), "{kind:?}: {text}");
                        }
                    }
                }
            }
        }
        let noon = local_datetime("2024-05-31", "12:00");
        for (kind, key) in [
            (Kind::Date, "date"),
            (Kind::Datetime, "date"),
            (Kind::LocalDatetime, "time"),
            (Kind::Time, "time"),
            (Kind::LocalTime, "time"),
        ] {
            let text = refusal(kind, &[("datetime", noon.clone()), (key, noon.clone())]);
            assert!(text.contains(&format!("datetime and {key} ")), "{text}");
            let null = map(&[("datetime", noon.clone()), (key, Value::Null)]);
            assert!(of_map(kind, &null).is_none(), "{kind:?}");
        }
    }

    #[test]
    fn a_local_time_drops_an_offset() {
        let noon = local_time("12:00");
        for value in [
            local_time("12:00+01:00"),
            zoned("1984-10-11", "12:00+01:00"),
            Value::from("12:00+01:00"),
        ] {
            assert_eq!(
                construct(Kind::LocalTime, &value).unwrap().unwrap(),
                noon,
                "{value:?}"
            );
        }
    }

    #[test]
    fn an_offset_is_two_digits_a_field_up_to_18_hours() {
        for (text, expected) in [
            ("Z", 0),
            ("+02", 7_200),
            ("-0205", -7_500),
            ("-02:05", -7_500),
            ("+020507", 7_507),
            ("-02:05:07", -7_507),
            ("+18:00:00", 64_800),
        ] {
            assert_eq!(offset_of_text(text), Some(expected), "{text}");
        }
        for text in [
            "",
            "+",
            "02",
            "z",
            "+2",
            "+020",
            "+02:",
            "+02:5",
            "+0205:07",
            "+02:05:07:01",
            "+02:60",
            "+02:05:60",
            "+18:00:01",
            "+-2:05",
            "+\u{e9}",
            "\u{e9}02",
        ] {
            assert_eq!(offset_of_text(text), None, "{text}");
        }
    }

    #[test]
    fn a_number_past_an_integer_is_no_field() {
        let year = |number: f64| int_field(Some(&Value::Float64(number))).ok();
        assert_eq!(year(2024.9), Some(Some(2024)));
        assert_eq!(year(-9_223_372_036_854_775_808.0), Some(Some(i64::MIN)));
        for number in [9_223_372_036_854_775_808.0, -1e19, f64::NAN, f64::INFINITY] {
            assert_eq!(year(number), None, "{number}");
        }
    }

    #[test]
    fn fields_that_name_no_one_date_give_no_value() {
        let one = Value::Int64(1);
        let base = date("2024-05-31");
        for fields in [
            &[("week", one.clone())][..],
            &[
                ("year", one.clone()),
                ("week", Value::Null),
                ("month", one.clone()),
            ],
            &[("date", Value::Null)],
            &[("date", one.clone())],
        ] {
            assert!(of_map(Kind::Date, &map(fields)).is_none(), "{fields:?}");
        }
        // The 31st of the second month of a quarter that has none.
        let quarter = map(&[("date", base), ("quarter", one)]);
        assert!(of_map(Kind::Date, &quarter).unwrap().is_err());
    }

    #[test]
    fn a_duration_that_does_not_fit_is_refused() {
        for (key, number) in [
            ("years", Value::Int64(i64::MAX)),
            ("hours", Value::Int64(i64::MAX)),
            ("days", Value::Float64(1e19)),
            ("days", Value::Float64(1e40)),
            ("nanoseconds", Value::Float64(-1e300)),
            ("days", Value::Float64(f64::NAN)),
            ("days", Value::Float64(f64::INFINITY)),
            ("seconds", Value::Float64(f64::NEG_INFINITY)),
        ] {
            let value = Value::Map(std::sync::Arc::new(map(&[(key, number)])));
            let result = duration_of(&value);
            assert!(matches!(result, Some(Err(_))), "{key}: {result:?}");
        }
    }

    /// A fraction of many digits in one part and a large number in another
    /// one: every pair of parts gives the sum exact arithmetic gives.
    #[test]
    fn a_fraction_of_many_digits_adds_to_a_large_number() {
        let of = |fields: &[(&str, Value)]| {
            let value = Value::Map(std::sync::Arc::new(map(fields)));
            match duration_of(&value) {
                Some(Ok(Value::Duration(duration))) => duration,
                other => panic!("{fields:?}: {other:?}"),
            }
        };
        let third = Value::Float64(0.333_333_333_333_333_3);
        assert_eq!(
            of(&[("months", third), ("hours", Value::Int64(3_000))]).to_string(),
            "P10DT3003H29M42S"
        );
        assert_eq!(
            of(&[
                ("months", Value::Float64(0.033_333_333_333_333_33)),
                ("hours", Value::Int64(300))
            ])
            .to_string(),
            "P1DT300H20M58.2S"
        );
        // Nothing of any part, beside the most another one holds.
        let tiny = Value::Float64(5e-20);
        for (part, ..) in DURATION_PARTS {
            for (key, _, component, size) in DURATION_PARTS {
                if key == part {
                    continue;
                }
                let most = i64::MAX / size;
                let mut expected = [0; 3];
                expected[component] = most * size;
                let given = of(&[(part, tiny.clone()), (key, Value::Int64(most))]);
                assert_eq!(
                    [given.months(), given.days(), given.nanos()],
                    expected,
                    "{part} {key}"
                );
            }
        }
    }

    #[test]
    fn a_date_truncates_to_each_unit_down_to_a_day() {
        let d = date("1984-11-11");
        for (unit, expected) in [
            ("millennium", "1000-01-01"),
            ("century", "1900-01-01"),
            ("decade", "1980-01-01"),
            ("year", "1984-01-01"),
            ("quarter", "1984-10-01"),
            ("month", "1984-11-01"),
            ("week", "1984-11-05"),
            ("day", "1984-11-11"),
        ] {
            assert_eq!(
                truncate(Kind::Date, unit, &d, &BTreeMap::new()),
                Some(date(expected)),
                "{unit}"
            );
        }
        assert_eq!(truncate(Kind::Date, "hour", &d, &BTreeMap::new()), None);
        assert_eq!(
            truncate(Kind::Date, "fortnight", &d, &BTreeMap::new()),
            None
        );
    }

    #[test]
    fn a_week_year_starts_on_the_monday_of_its_january_4th() {
        let none = BTreeMap::new();
        assert_eq!(
            truncate(Kind::Date, "weekYear", &date("1984-02-01"), &none),
            Some(date("1984-01-02"))
        );
        // 1984-01-01 is a Sunday of the last week of 1983.
        assert_eq!(
            truncate(Kind::Date, "weekYear", &date("1984-01-01"), &none),
            Some(date("1983-01-03"))
        );
    }

    #[test]
    fn overrides_set_fields_after_the_truncation() {
        let d = date("1984-10-11");
        assert_eq!(
            truncate(
                Kind::Date,
                "millennium",
                &d,
                &map(&[("day", Value::Int64(2))])
            ),
            Some(date("1000-01-02"))
        );
        assert_eq!(
            truncate(
                Kind::Date,
                "week",
                &d,
                &map(&[("dayOfWeek", Value::Int64(2))])
            ),
            Some(date("1984-10-09"))
        );
        let t = local_time("12:31:14.645876123");
        let nanosecond = map(&[("nanosecond", Value::Int64(2))]);
        assert_eq!(
            truncate(Kind::LocalTime, "millisecond", &t, &nanosecond),
            Some(local_time("12:31:14.645000002"))
        );
        assert_eq!(
            truncate(Kind::LocalTime, "microsecond", &t, &nanosecond),
            Some(local_time("12:31:14.645876002"))
        );
        assert_eq!(
            truncate(
                Kind::LocalTime,
                "second",
                &t,
                &map(&[("nanosecond", Value::Int64(5_000))])
            ),
            Some(local_time("12:31:14.000005"))
        );
        assert_eq!(
            truncate(Kind::Date, "year", &d, &map(&[("hour", Value::Int64(1))])),
            None
        );
        assert_eq!(
            truncate(Kind::Date, "year", &d, &map(&[("days", Value::Int64(1))])),
            None
        );
    }

    #[test]
    fn a_zoned_truncation_keeps_the_offset_or_takes_the_new_zone() {
        let at_minus_one = zoned("1984-10-11", "12:31:14-01:00");
        assert_eq!(
            truncate(Kind::Time, "hour", &at_minus_one, &BTreeMap::new()),
            Some(Value::Time(Time::parse("12:00-01:00").unwrap()))
        );
        assert_eq!(
            truncate(
                Kind::Datetime,
                "hour",
                &at_minus_one,
                &map(&[("timezone", Value::from("+01:00"))])
            ),
            Some(zoned("1984-10-11", "12:00+01:00"))
        );
        // A local value is at +00:00, and a named zone is refused.
        assert_eq!(
            truncate(Kind::Datetime, "day", &date("1984-10-11"), &BTreeMap::new()),
            Some(zoned("1984-10-11", "00:00Z"))
        );
        let named = map(&[("timezone", Value::from("Europe/Stockholm"))]);
        let refused = super::truncate(Kind::Datetime, "day", &date("1984-10-11"), &named);
        assert!(matches!(refused, Some(Err(_))), "{refused:?}");
        assert_eq!(
            truncate(Kind::LocalTime, "hour", &at_minus_one, &BTreeMap::new()),
            Some(local_time("12:00"))
        );
    }

    #[test]
    fn a_year_is_refused_past_what_its_type_holds() {
        let d = local_datetime("1984-10-11", "12:00");
        let far = map(&[("year", Value::Int64(300_000))]);
        let Some(Err(error)) = super::truncate(Kind::LocalDatetime, "year", &d, &far) else {
            panic!("a datetime of the year 300000");
        };
        let (first, last) = year_range(Kind::LocalDatetime);
        assert!(
            error
                .to_string()
                .contains(&format!("year 300000 is outside {first} to {last}")),
            "{error}"
        );
        assert_eq!(
            truncate(Kind::Date, "year", &d, &far),
            Some(Value::Date(Date::from_ymd(300_000, 1, 1).unwrap()))
        );
        // Within the last year, past the last datetime; and the start of the
        // first year, before the first one.
        let late = map(&[("year", Value::Int64(last)), ("month", Value::Int64(2))]);
        let early = Value::Timestamp(Timestamp::from_micros(i64::MIN));
        for (value, overrides, year) in [(&d, late, last), (&early, map(&[]), first)] {
            let Some(Err(error)) = super::truncate(Kind::LocalDatetime, "year", value, &overrides)
            else {
                panic!("a datetime of the year {year}");
            };
            let expected = format!("a datetime in year {year} is outside");
            assert!(error.to_string().contains(&expected), "{error}");
        }
    }

    #[test]
    fn the_years_in_range_are_those_of_the_type() {
        for kind in [Kind::Date, Kind::LocalDatetime] {
            let (first, last) = year_range(kind);
            assert!(date_of_fields(kind, first, 1, 1).is_ok(), "{kind:?}");
            assert!(date_of_fields(kind, last, 12, 31).is_ok(), "{kind:?}");
            assert!(date_of_fields(kind, first - 1, 12, 31).is_err(), "{kind:?}");
            assert!(date_of_fields(kind, last + 1, 1, 1).is_err(), "{kind:?}");
        }
        assert_eq!(year_range(Kind::LocalDatetime), (-290_308, 294_247));
        // A year is checked before it is narrowed, so it does not wrap.
        assert!(date_of_fields(Kind::Date, 5_000_000_000, 1, 1).is_err());
        assert!(date_of_fields(Kind::Date, i64::MIN, 1, 1).is_err());
    }

    #[test]
    fn a_date_field_outside_its_range_is_refused_by_name() {
        for ((year, month, day), message) in [
            ((2020, 13, 25), "month 13 is outside 1 to 12"),
            ((2020, 0, 25), "month 0 is outside 1 to 12"),
            ((2020, -1, 25), "month -1 is outside 1 to 12"),
            ((2020, 5, 32), "day 32 is outside 1 to 31"),
            ((2020, 5, 0), "day 0 is outside 1 to 31"),
            ((2021, 2, 29), "day 29 is outside 1 to 28"),
            ((2020, 4, 31), "day 31 is outside 1 to 30"),
            ((2020, 13, 32), "month 13 is outside 1 to 12"),
        ] {
            let error = date_of_fields(Kind::Date, year, month, day).unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
        }
        assert_eq!(
            date_of_fields(Kind::Date, 2020, 2, 29).unwrap(),
            Date::from_ymd(2020, 2, 29).unwrap()
        );
    }

    #[test]
    fn a_time_of_day_takes_every_field_without_carrying() {
        assert_eq!(
            time_of_fields(12, 0, 0, 0, [Some(5), None, Some(1)]).unwrap(),
            12 * NANOS_PER_HOUR + 5_000_001
        );
        for ((hour, minute, second, given), message) in [
            ((24, 60, 0, [None; 3]), "hour 24 is outside 0 to 23"),
            (
                (12, 0, 60, [Some(1_000), None, None]),
                "second 60 is outside 0 to 59",
            ),
            (
                (12, 0, 0, [Some(5), None, Some(1_000_000)]),
                "nanosecond 1000000 is outside 0 to 999999",
            ),
            ((-1, 0, 0, [None; 3]), "hour -1 is outside 0 to 23"),
        ] {
            let error = time_of_fields(hour, minute, second, 0, given).unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[test]
    fn a_time_truncates_from_a_day_down() {
        let t = local_datetime("1984-10-11", "12:31:14");
        assert_eq!(
            truncate(Kind::LocalTime, "day", &t, &BTreeMap::new()),
            Some(local_time("00:00"))
        );
        assert_eq!(
            truncate(Kind::LocalTime, "month", &t, &BTreeMap::new()),
            None
        );
        assert_eq!(
            truncate(
                Kind::LocalTime,
                "hour",
                &date("1984-10-11"),
                &BTreeMap::new()
            ),
            None
        );
    }

    #[test]
    fn between_counts_months_then_days_then_the_rest() {
        let hour = NANOS_PER_HOUR;
        assert_eq!(
            between(Measure::Duration, &date("1984-10-11"), &date("2015-06-24")),
            duration(30 * 12 + 8, 13, 0)
        );
        assert_eq!(
            between(
                Measure::Duration,
                &local_datetime("2018-01-01", "12:00"),
                &local_datetime("2018-01-02", "10:00")
            ),
            duration(0, 0, 22 * hour)
        );
        assert_eq!(
            between(
                Measure::Duration,
                &zoned("2014-07-21", "21:40:36.143+02:00"),
                &date("2015-06-24")
            ),
            duration(
                11,
                2,
                2 * hour + 19 * NANOS_PER_MINUTE + 23_857 * NANOS_PER_MILLISECOND
            )
        );
        // In the start's offset: 21:40:32.142+01:00 is 22:40:32.142+02:00.
        assert_eq!(
            between(
                Measure::Duration,
                &zoned("2014-07-21", "21:40:36.143+02:00"),
                &zoned("2015-07-21", "21:40:32.142+01:00")
            ),
            duration(
                12,
                0,
                59 * NANOS_PER_MINUTE + 55_999 * NANOS_PER_MILLISECOND
            )
        );
    }

    #[test]
    fn a_missing_part_comes_from_the_other_value() {
        let hour = NANOS_PER_HOUR;
        let minute = NANOS_PER_MINUTE;
        assert_eq!(
            between(Measure::Duration, &date("1984-10-11"), &local_time("16:30")),
            duration(0, 0, 16 * hour + 30 * minute)
        );
        // Both zoned: 14:30Z to 16:30+01:00 is an hour.
        assert_eq!(
            between(
                Measure::Seconds,
                &Value::Time(Time::parse("14:30Z").unwrap()),
                &Value::Time(Time::parse("16:30+01:00").unwrap())
            ),
            duration(0, 0, hour)
        );
        // A local time is in the other's zone.
        assert_eq!(
            between(
                Measure::Seconds,
                &local_time("14:30"),
                &Value::Time(Time::parse("16:30+01:00").unwrap())
            ),
            duration(0, 0, 2 * hour)
        );
        assert_eq!(
            between(Measure::Months, &date("1984-10-11"), &local_time("16:30")),
            duration(0, 0, 0)
        );
    }

    #[test]
    fn whole_months_and_days_round_toward_zero() {
        assert_eq!(
            between(
                Measure::Months,
                &date("2018-07-21"),
                &zoned("2016-07-21", "21:40:32.142+01:00")
            ),
            duration(-23, 0, 0)
        );
        assert_eq!(
            between(
                Measure::Days,
                &local_datetime("2015-07-21", "21:40:32.142"),
                &date("2015-06-24")
            ),
            duration(0, -27, 0)
        );
        assert_eq!(
            between(
                Measure::Seconds,
                &local_time("12:34:56.3"),
                &local_time("12:34:54.7")
            ),
            duration(0, 0, -1_600 * NANOS_PER_MILLISECOND)
        );
    }

    #[test]
    fn a_month_added_past_a_short_month_ends_on_its_last_day() {
        let jan_31 = Date::parse("2015-01-31").unwrap();
        assert_eq!(add_months(jan_31, 1), Date::parse("2015-02-28"));
        assert_eq!(add_months(jan_31, -2), Date::parse("2014-11-30"));
    }

    #[test]
    fn a_clock_reads_its_instant_in_a_zone() {
        let instant = Timestamp::from_date_time(
            Date::parse("2024-03-15").unwrap(),
            Time::parse("23:30").unwrap(),
        );
        let clock = |kind, zone: Option<&Value>| super::clock(kind, instant, zone).unwrap();
        assert_eq!(clock(Kind::Date, None).unwrap(), date("2024-03-15"));
        let at_plus_one = Value::from("+01:00");
        assert_eq!(
            clock(Kind::Date, Some(&at_plus_one)).unwrap(),
            date("2024-03-16")
        );
        assert_eq!(
            clock(Kind::Datetime, Some(&at_plus_one)).unwrap(),
            zoned("2024-03-16", "00:30+01:00")
        );
        assert_eq!(clock(Kind::Date, Some(&Value::Null)).unwrap(), Value::Null);
        assert!(clock(Kind::Date, Some(&Value::from("Europe/Paris"))).is_err());
    }

    #[test]
    fn an_epoch_instant_is_at_utc() {
        assert_eq!(
            from_epoch(237_821_673, 987_000_000),
            Some(zoned("1977-07-15", "13:34:33.987Z"))
        );
    }
}
