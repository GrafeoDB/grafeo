//! Zoned datetime type: an instant in time with a fixed UTC offset.
//!
//! [`ZonedDatetime`] pairs a UTC microsecond timestamp with a numeric
//! offset (in seconds). Two values representing the same instant are
//! equal regardless of offset.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

use super::{Date, Time, Timestamp};

/// A datetime with a fixed UTC offset.
///
/// Internally stores the instant as microseconds since the Unix epoch
/// (same as [`Timestamp`]) plus an offset in seconds from UTC. Two
/// `ZonedDatetime` values are equal when they refer to the same instant,
/// even if their offsets differ.
///
/// # Examples
///
/// ```
/// use grafeo_common::types::ZonedDatetime;
///
/// let zdt = ZonedDatetime::parse("2024-06-15T10:30:00+05:30").unwrap();
/// assert_eq!(zdt.offset_seconds(), 19800);
/// assert_eq!(zdt.to_string(), "2024-06-15T10:30:00+05:30");
/// ```
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct ZonedDatetime {
    /// Microseconds since Unix epoch (UTC).
    utc_micros: i64,
    /// Fixed offset from UTC in seconds (e.g., +19800 for +05:30).
    offset_seconds: i32,
}

impl ZonedDatetime {
    /// Creates a `ZonedDatetime` from a UTC timestamp and an offset in seconds.
    #[inline]
    #[must_use]
    pub const fn from_timestamp_offset(ts: Timestamp, offset_seconds: i32) -> Self {
        Self {
            utc_micros: ts.as_micros(),
            offset_seconds,
        }
    }

    /// Creates a `ZonedDatetime` from a date and a time with a required offset.
    ///
    /// Returns `None` if the time has no offset, or out of the range of
    /// [`Timestamp::checked_from_date_time`].
    #[must_use]
    pub fn from_date_time(date: Date, time: Time) -> Option<Self> {
        let offset = time.offset_seconds()?;
        let ts = Timestamp::checked_from_date_time(date, time)?;
        Some(Self {
            utc_micros: ts.as_micros(),
            offset_seconds: offset,
        })
    }

    /// Returns the underlying UTC timestamp.
    #[inline]
    #[must_use]
    pub const fn as_timestamp(&self) -> Timestamp {
        Timestamp::from_micros(self.utc_micros)
    }

    /// Returns the UTC offset in seconds.
    #[inline]
    #[must_use]
    pub const fn offset_seconds(&self) -> i32 {
        self.offset_seconds
    }

    /// Returns the date in the local (offset-adjusted) timezone.
    #[must_use]
    pub fn to_local_date(&self) -> Date {
        let local_micros = self.utc_micros + self.offset_seconds as i64 * 1_000_000;
        Timestamp::from_micros(local_micros).to_date()
    }

    /// Returns the time-of-day in the local (offset-adjusted) timezone,
    /// carrying the offset.
    #[must_use]
    pub fn to_local_time(&self) -> Time {
        let local_micros = self.utc_micros + self.offset_seconds as i64 * 1_000_000;
        Timestamp::from_micros(local_micros)
            .to_time()
            .with_offset(self.offset_seconds)
    }

    /// Truncates this zoned datetime to the given unit, preserving the offset.
    ///
    /// Truncation is performed on the local (offset-adjusted) time, then
    /// converted back to UTC. This ensures that truncating to "day" gives
    /// midnight in the local timezone, not midnight UTC.
    #[must_use]
    pub fn truncate(&self, unit: &str) -> Option<Self> {
        // Convert to local, truncate, convert back
        let local_micros = self.utc_micros + self.offset_seconds as i64 * 1_000_000;
        let local_ts = Timestamp::from_micros(local_micros);
        let truncated_local = local_ts.truncate(unit)?;
        let utc_micros = truncated_local.as_micros() - self.offset_seconds as i64 * 1_000_000;
        Some(Self {
            utc_micros,
            offset_seconds: self.offset_seconds,
        })
    }

    /// The zoned datetime a duration later, at the same offset. Months and days
    /// move the local date and time (`2024-01-31T10:00+01:00` plus `P1M` is
    /// `2024-02-29T10:00+01:00`), as for a local datetime. `None` past the first
    /// or the last one.
    #[must_use]
    pub fn checked_add_duration(&self, duration: &super::Duration) -> Option<Self> {
        let offset = i64::from(self.offset_seconds) * 1_000_000;
        let local = Timestamp::from_micros(self.utc_micros.checked_add(offset)?);
        let sum = local.checked_add_duration(duration)?.as_micros();
        let utc = Timestamp::from_micros(sum.checked_sub(offset)?);
        Some(Self::from_timestamp_offset(utc, self.offset_seconds))
    }

    /// The zoned datetime a duration earlier, as
    /// [`checked_add_duration`](Self::checked_add_duration).
    #[must_use]
    pub fn checked_sub_duration(&self, duration: &super::Duration) -> Option<Self> {
        self.checked_add_duration(&duration.checked_neg_for_datetime()?)
    }

    /// [`checked_add_duration`](Self::checked_add_duration), but past the range the first or the
    /// last one whose instant and local time both fit.
    #[deprecated(since = "0.6.5", note = "use `checked_add_duration`")]
    #[must_use]
    pub fn add_duration(&self, dur: &super::Duration) -> Self {
        let offset = i64::from(self.offset_seconds) * 1_000_000;
        let local = self.as_timestamp().add_micros(offset);
        let end = if dur.goes_back() { i64::MIN } else { i64::MAX };
        let sum = (local.checked_add_duration(dur)).unwrap_or(Timestamp::from_micros(end));
        Self::from_timestamp_offset(sum.sub_micros(offset), self.offset_seconds)
    }

    /// Parses an ISO 8601 datetime string with a mandatory UTC offset.
    ///
    /// Accepted formats:
    /// - `YYYY-MM-DDTHH:MM:SS+HH:MM`
    /// - `YYYY-MM-DDTHH:MM:SS.fff+HH:MM`
    /// - `YYYY-MM-DDTHH:MM:SSZ`
    ///
    /// Returns `None` if the string is not valid or has no offset.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        Self::read(s, Time::parse)
    }

    /// Reads every text [`Display`](fmt::Display) writes, an offset with
    /// seconds included (see [`Time::parse_display`]).
    #[must_use]
    pub fn parse_display(s: &str) -> Option<Self> {
        Self::read(s, Time::parse_display)
    }

    fn read(s: &str, read_time: fn(&str) -> Option<Time>) -> Option<Self> {
        let pos = s.find('T').or_else(|| s.find('t'))?;
        let date = Date::parse(&s[..pos])?;
        let time = read_time(&s[pos + 1..])?;
        // Require an explicit offset
        time.offset_seconds()?;
        Self::from_date_time(date, time)
    }
}

impl PartialEq for ZonedDatetime {
    fn eq(&self, other: &Self) -> bool {
        self.utc_micros == other.utc_micros
    }
}

impl Eq for ZonedDatetime {}

impl Hash for ZonedDatetime {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // Hash by UTC instant only, consistent with PartialEq
        self.utc_micros.hash(state);
    }
}

impl Ord for ZonedDatetime {
    fn cmp(&self, other: &Self) -> Ordering {
        self.utc_micros.cmp(&other.utc_micros)
    }
}

impl PartialOrd for ZonedDatetime {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Debug for ZonedDatetime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ZonedDatetime({})", self)
    }
}

impl fmt::Display for ZonedDatetime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let local_micros = self.utc_micros + self.offset_seconds as i64 * 1_000_000;
        write!(
            f,
            "{}",
            Timestamp::from_micros(local_micros).to_local_text()
        )?;

        f.write_str(&super::temporal_component::offset_text(self.offset_seconds))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adding_a_duration_keeps_the_offset() {
        let zdt = ZonedDatetime::parse("2024-03-15T10:00:00+01:00").unwrap();
        let hour = super::super::Duration::parse("PT1H").unwrap();
        assert_eq!(
            zdt.checked_add_duration(&hour).unwrap().to_string(),
            "2024-03-15T11:00:00+01:00"
        );
        assert_eq!(
            zdt.checked_add_duration(&hour.neg()).unwrap().to_string(),
            "2024-03-15T09:00:00+01:00"
        );
        // A month moves the local date: the last day of January plus a month
        let end = ZonedDatetime::parse("2024-01-31T23:30:00+01:00").unwrap();
        let month = super::super::Duration::parse("P1M").unwrap();
        assert_eq!(
            end.checked_add_duration(&month).unwrap().to_string(),
            "2024-02-29T23:30:00+01:00"
        );
    }

    #[test]
    fn a_datetime_out_of_range_is_none() {
        for text in [
            "294247-01-10T04:00:54.775807Z",
            "294247-01-10T04:00:54+01:00",
            "-290308-12-21T19:59:05.224192Z",
        ] {
            let read = ZonedDatetime::parse(text).unwrap();
            assert_eq!(read.to_string(), text);
        }
        for text in [
            "300000-01-01T00:00:00Z",
            "294247-01-10T04:00:54.775808Z",
            // Only the UTC instant, then only the local clock, is out of range
            "294247-01-10T04:00:54-01:00",
            "294247-01-10T05:00:00+18:00",
            "-290308-12-21T19:59:05.224191Z",
            "-300000-01-01T00:00:00+01:00",
        ] {
            assert_eq!(ZonedDatetime::parse(text), None, "{text}");
            assert_eq!(ZonedDatetime::parse_display(text), None, "{text}");
        }
    }

    #[test]
    fn test_parse_utc() {
        let zdt = ZonedDatetime::parse("2024-06-15T10:30:00Z").unwrap();
        assert_eq!(zdt.offset_seconds(), 0);
        assert_eq!(zdt.to_string(), "2024-06-15T10:30:00Z");
    }

    #[test]
    fn test_parse_positive_offset() {
        let zdt = ZonedDatetime::parse("2024-06-15T10:30:00+05:30").unwrap();
        assert_eq!(zdt.offset_seconds(), 19800);
        assert_eq!(zdt.to_string(), "2024-06-15T10:30:00+05:30");
    }

    #[test]
    fn test_parse_negative_offset() {
        let zdt = ZonedDatetime::parse("2024-06-15T10:30:00-04:00").unwrap();
        assert_eq!(zdt.offset_seconds(), -14400);
        assert_eq!(zdt.to_string(), "2024-06-15T10:30:00-04:00");
    }

    #[test]
    fn test_equality_same_instant() {
        // Same instant, different offsets: should be equal
        let z1 = ZonedDatetime::parse("2024-06-15T15:30:00+05:30").unwrap();
        let z2 = ZonedDatetime::parse("2024-06-15T10:00:00Z").unwrap();
        assert_eq!(z1, z2);
    }

    #[test]
    fn test_no_offset_fails() {
        assert!(ZonedDatetime::parse("2024-06-15T10:30:00").is_none());
    }

    #[test]
    fn test_local_date_time() {
        let zdt = ZonedDatetime::parse("2024-06-15T23:30:00+05:30").unwrap();
        let local_date = zdt.to_local_date();
        assert_eq!(local_date.year(), 2024);
        assert_eq!(local_date.month(), 6);
        assert_eq!(local_date.day(), 15);

        let local_time = zdt.to_local_time();
        assert_eq!(local_time.hour(), 23);
        assert_eq!(local_time.minute(), 30);
        assert_eq!(local_time.offset_seconds(), Some(19800));
    }

    #[test]
    fn test_from_timestamp_offset() {
        let ts = Timestamp::from_secs(1_718_444_400); // 2024-06-15T09:40:00Z
        let zdt = ZonedDatetime::from_timestamp_offset(ts, 3600); // +01:00
        assert_eq!(zdt.as_timestamp(), ts);
        assert_eq!(zdt.offset_seconds(), 3600);
        assert_eq!(zdt.to_string(), "2024-06-15T10:40:00+01:00");
    }

    #[test]
    fn test_ordering() {
        let earlier = ZonedDatetime::parse("2024-06-15T10:00:00Z").unwrap();
        let later = ZonedDatetime::parse("2024-06-15T12:00:00Z").unwrap();
        assert!(earlier < later);
    }

    #[test]
    fn test_truncate() {
        // 2024-06-15T14:30:45+02:00 (Amsterdam summer time)
        let zdt = ZonedDatetime::parse("2024-06-15T14:30:45+02:00").unwrap();

        let day = zdt.truncate("day").unwrap();
        assert_eq!(day.offset_seconds(), 7200);
        // Truncated to midnight local time
        assert_eq!(day.to_string(), "2024-06-15T00:00:00+02:00");

        let hour = zdt.truncate("hour").unwrap();
        assert_eq!(hour.to_string(), "2024-06-15T14:00:00+02:00");

        let minute = zdt.truncate("minute").unwrap();
        assert_eq!(minute.to_string(), "2024-06-15T14:30:00+02:00");
    }

    #[test]
    fn test_with_fractional_seconds() {
        let zdt = ZonedDatetime::parse("2024-06-15T10:30:00.123Z").unwrap();
        assert_eq!(zdt.to_string(), "2024-06-15T10:30:00.123Z");
    }
}
