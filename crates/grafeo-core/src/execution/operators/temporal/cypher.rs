//! Cypher's own temporal constructors (feature `cypher-temporal`, which the
//! engine's `cypher` turns on): they read more texts than GQL's.

use super::{
    DURATION_PARTS, DateForm, Kind, date_of_form, digits, duration_of_parts, of_text,
    offset_of_text,
};
use crate::execution::operators::OperatorError;
use grafeo_common::types::{Date, Decimal, Duration, Time, Value};

/// [`super::construct`], which also reads openCypher's other texts: a date
/// without its day or its month, or of a week, a quarter or a day of the year
/// (`2015-07`, `2015`, `2015-W30-2`, `2015-Q3-20`, `2015-202`), and a date, a
/// time of day and an offset without separators (`20150721T214032-0130`).
pub(in crate::execution::operators) fn construct(
    kind: Kind,
    value: &Value,
) -> Option<Result<Value, OperatorError>> {
    match value {
        Value::String(text) => of_text(kind, text, date_of_text, time_of_text).map(Ok),
        _ => super::construct(kind, value),
    }
}

/// [`super::duration_of`], which also reads the texts of [`duration_of_text`].
pub(in crate::execution::operators) fn duration_of(
    value: &Value,
) -> Option<Result<Value, OperatorError>> {
    match value {
        Value::String(text) => Duration::parse(text)
            .or_else(|| duration_of_text(text))
            .map(|duration| Ok(Value::Duration(duration))),
        _ => super::duration_of(value),
    }
}

/// The date an openCypher text names (see [`construct`]).
fn date_of_text(text: &str) -> Option<Date> {
    if let Some(date) = Date::parse(text) {
        return Some(date);
    }
    let (year, rest) = text.split_at_checked(4)?;
    let year = digits(year)?;
    let (separated, rest) = match rest.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, rest),
    };
    // A week or a quarter of `width` digits and its day of `day_width`.
    let with_day = |text: &str, width: usize, day_width: usize| {
        let (number, day) = text.split_at_checked(width)?;
        if day.is_empty() {
            return Some((digits(number)?, 1));
        }
        let day = if separated {
            day.strip_prefix('-')?
        } else {
            day
        };
        (day.len() == day_width).then_some(())?;
        Some((digits(number)?, digits(day)?))
    };
    let form = if let Some(rest) = rest.strip_prefix('W') {
        let (week, day) = with_day(rest, 2, 1)?;
        DateForm::Week { week, day }
    } else if let Some(rest) = rest.strip_prefix('Q') {
        let (quarter, day) = with_day(rest, 1, 2)?;
        DateForm::Quarter { quarter, day }
    } else {
        match rest.len() {
            0 if !separated => DateForm::Calendar { month: 1, day: 1 },
            2 => DateForm::Calendar {
                month: digits(rest)?,
                day: 1,
            },
            3 => DateForm::Ordinal { day: digits(rest)? },
            4 if !separated => {
                let number = digits(rest)?;
                DateForm::Calendar {
                    month: number / 100,
                    day: number % 100,
                }
            }
            _ => return None,
        }
    };
    date_of_form(Kind::Date, year, form).ok()
}

/// The time of day an openCypher text names (see [`construct`]).
fn time_of_text(text: &str) -> Option<Time> {
    if let Some(time) = Time::parse(text) {
        return Some(time);
    }
    let zone_at = text.find(['Z', '+', '-']).unwrap_or(text.len());
    let (clock, zone) = text.split_at(zone_at);
    let time = if clock.contains(':') {
        Time::parse(clock)?
    } else {
        let (whole, fraction) = match clock.split_once('.') {
            Some((whole, fraction)) => (whole, Some(fraction)),
            None => (clock, None),
        };
        digits(whole)?;
        match (whole.len(), fraction) {
            (2, None) => Time::parse(&format!("{whole}:00"))?,
            (4, None) => Time::parse(&format!("{}:{}", &whole[..2], &whole[2..]))?,
            (6, _) => {
                let seconds = &clock[4..];
                Time::parse(&format!("{}:{}:{seconds}", &whole[..2], &whole[2..4]))?
            }
            _ => return None,
        }
    };
    if zone.is_empty() {
        return Some(time);
    }
    Some(time.with_offset(offset_of_text(zone)?))
}

/// The duration an openCypher text names that [`Duration::parse`] does not
/// read: a fraction in any part (`P2.5W`), or a date and a time
/// (`P2012-02-02T14:37:21.545`).
fn duration_of_text(text: &str) -> Option<Duration> {
    let (sign, text) = match text.strip_prefix('-') {
        Some(rest) => (-1, rest),
        None => (1, text),
    };
    let text = text.strip_prefix('P')?;
    let part = |component, size, number| (component, sign * size, number);
    let mut parts = Vec::new();

    if let Some((date, time)) = text.split_once('T')
        && let [Some(year), Some(month), Some(day)] =
            date.split('-').map(digits).collect::<Vec<_>>()[..]
    {
        let time = Time::parse(time).filter(|time| time.offset_seconds().is_none())?;
        if month > 12 || day > 31 {
            return None;
        }
        let nanos = i64::try_from(time.as_nanos()).ok()?;
        for (component, size, number) in [(0, 12, year), (0, 1, month), (1, 1, day), (2, 1, nanos)]
        {
            parts.push(part(component, size, Decimal::from_i64(number)));
        }
        return duration_of_parts(parts).ok();
    }

    // A `T` with no time after it
    if text.ends_with('T') {
        return None;
    }
    let mut in_time = false;
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(time) = rest.strip_prefix('T') {
            if in_time {
                return None;
            }
            in_time = true;
            rest = time;
            continue;
        }
        let at = rest.find(|c: char| c.is_ascii_alphabetic())?;
        // A decimal's own parser takes a `+` before the digits
        if rest.starts_with('+') {
            return None;
        }
        let designator = char::from(rest.as_bytes()[at]);
        let (_, _, component, size) = DURATION_PARTS
            .into_iter()
            .find(|(_, text_form, ..)| *text_form == Some((designator, in_time)))?;
        parts.push(part(component, size, Decimal::parse(&rest[..at]).ok()?));
        rest = &rest[at + 1..];
    }
    if parts.is_empty() {
        return None;
    }
    duration_of_parts(parts).ok()
}

#[cfg(test)]
mod tests {
    use super::super::opencypher_text;
    use super::super::tests::{date, local_datetime, local_time};
    use super::*;

    fn read(kind: Kind, text: &str) -> Option<Value> {
        construct(kind, &Value::from(text)).map(|value| value.unwrap())
    }

    #[test]
    fn a_date_reads_each_text_form() {
        for (text, expected) in [
            ("2015-07-21", "2015-07-21"),
            ("20150721", "2015-07-21"),
            ("2015-07", "2015-07-01"),
            ("201507", "2015-07-01"),
            ("2015", "2015-01-01"),
            ("2015-W30-2", "2015-07-21"),
            ("2015W302", "2015-07-21"),
            ("2015-W30", "2015-07-20"),
            ("2015W30", "2015-07-20"),
            ("2020-W53-7", "2021-01-03"),
            ("2015-Q3-21", "2015-07-21"),
            ("2015Q321", "2015-07-21"),
            ("2015-Q3", "2015-07-01"),
            ("2015-202", "2015-07-21"),
            ("2015202", "2015-07-21"),
            ("2024366", "2024-12-31"),
        ] {
            assert_eq!(read(Kind::Date, text), Some(date(expected)), "{text}");
        }
        for text in [
            "",
            "201",
            "2015-",
            "2015-7",
            "2015-0721",
            "20151321",
            "2015-13",
            "2015-000",
            "2015-366",
            "2021-W53",
            "2015-W3",
            "2015-W302",
            "2015W30-2",
            "2015-W30-8",
            "2015-Q5",
            "2015-Q3-93",
            "2015-w30",
            "201\u{e9}-07",
            "2015-\u{e9}",
            "+201507",
        ] {
            assert_eq!(read(Kind::Date, text), None, "{text}");
        }
    }

    #[test]
    fn a_time_reads_each_text_form() {
        for (text, expected) in [
            ("21:40:32.142", "21:40:32.142"),
            ("214032.142", "21:40:32.142"),
            ("214032", "21:40:32"),
            ("2140", "21:40"),
            ("21", "21:00"),
            ("214032-0100", "21:40:32-01:00"),
            ("2140-00:00", "21:40Z"),
            ("2140-02", "21:40-02:00"),
            ("22+18:00", "22:00+18:00"),
            ("21:40+02:05", "21:40+02:05"),
        ] {
            let expected = Time::parse(expected).unwrap();
            let zoned = expected.with_offset(expected.offset_seconds().unwrap_or(0));
            assert_eq!(read(Kind::Time, text), Some(Value::Time(zoned)), "{text}");
        }
        for (zone, offset) in [("+02:05:59", 7_559), ("-020507", -7_507), ("+1800", 64_800)] {
            assert_eq!(offset_of_text(zone), Some(offset), "{zone}");
        }
        for text in [
            "",
            "2",
            "214",
            "25",
            "2160",
            "21403",
            "21.5",
            "2140.5",
            "214032.",
            "214032.x",
            "21+",
            "21+1",
            "21+18:01",
            "21+19",
            "21:40+19:00",
            "21:40+18:01",
            "21:40+02:60",
            "21:40-99:00",
            "+21:40",
            "21:+40",
            "21:40 junk",
            "2140 ",
            "21:40:32.142x",
            "21+02:60",
            "21+02:05:60",
            "21+02:0559",
            "21Z+01",
            "21\u{e9}",
        ] {
            assert_eq!(read(Kind::Time, text), None, "{text}");
        }
    }

    #[test]
    fn a_duration_reads_fractions_and_a_date_and_time() {
        let read = |text: &str| {
            duration_of(&Value::from(text)).map(|value| opencypher_text(&value.unwrap()).unwrap())
        };
        for (text, expected) in [
            ("P5M1.5D", "P5M1DT12H"),
            ("P0.75M", "P22DT19H51M49.5S"),
            ("PT0.75M", "PT45S"),
            ("P2.5W", "P17DT12H"),
            ("-P1.5D", "P-1DT-12H"),
            ("P1Y-2M-3.5DT1H", "P10M-3DT-11H"),
            ("P2012-02-02T14:37:21.545", "P2012Y2M2DT14H37M21.545S"),
            ("-P0001-02-03T04:05", "P-1Y-2M-3DT-4H-5M"),
        ] {
            assert_eq!(read(text).as_deref(), Some(expected), "{text}");
        }
        for text in [
            "1.5D",
            "P",
            "P1.5",
            "P1.5X",
            "PT1.5D",
            "P1.5DTT1H",
            "P1.5D junk",
            "P1D junk",
            "P1D5",
            "P1D ",
            "P1DT",
            "P1.5DT",
            "PT",
            "P5T1H",
            "P+1D",
            "P+1.5D",
            "PT1.1234567891xS",
            "P2012-13-02T14:37",
            "P2012-02-32T14:37",
            "P2012-02-02T14:37Z",
            "P2012-02-02T25:00",
        ] {
            assert_eq!(read(text), None, "{text}");
        }
    }

    /// The rule of the shared constructors holds for the texts read here.
    #[test]
    fn a_local_type_keeps_the_local_fields_of_an_offset() {
        for (kind, text, expected) in [
            (
                Kind::LocalDatetime,
                "19841011T1200+01",
                local_datetime("1984-10-11", "12:00"),
            ),
            (Kind::LocalTime, "1200+01", local_time("12:00")),
        ] {
            assert_eq!(read(kind, text), Some(expected), "{text}");
        }
    }
}
