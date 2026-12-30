//! Timestamps for temporal properties.
//!
//! Stored as microseconds since Unix epoch - plenty of precision for most uses.

use super::date::civil_from_days;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::time::{Duration as StdDuration, SystemTime, UNIX_EPOCH};

/// A point in time, stored as microseconds since Unix epoch.
///
/// Microsecond precision, covering roughly 290,000 years in each direction
/// from 1970. Create with [`from_secs()`](Self::from_secs),
/// [`from_millis()`](Self::from_millis), or [`now()`](Self::now).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
#[repr(transparent)]
pub struct Timestamp(i64);

impl Timestamp {
    /// The Unix epoch (1970-01-01 00:00:00 UTC).
    pub const EPOCH: Self = Self(0);

    /// The minimum representable timestamp.
    pub const MIN: Self = Self(i64::MIN);

    /// The maximum representable timestamp.
    pub const MAX: Self = Self(i64::MAX);

    /// Creates a timestamp from microseconds since the Unix epoch.
    #[inline]
    #[must_use]
    pub const fn from_micros(micros: i64) -> Self {
        Self(micros)
    }

    /// Creates a timestamp from milliseconds since the Unix epoch.
    #[inline]
    #[must_use]
    pub const fn from_millis(millis: i64) -> Self {
        Self(millis * 1000)
    }

    /// Creates a timestamp from seconds since the Unix epoch.
    #[inline]
    #[must_use]
    pub const fn from_secs(secs: i64) -> Self {
        Self(secs * 1_000_000)
    }

    /// Returns the current time as a timestamp.
    #[must_use]
    pub fn now() -> Self {
        Self::from_micros(crate::clock::unix_micros())
    }

    /// Returns the timestamp as microseconds since the Unix epoch.
    #[inline]
    #[must_use]
    pub const fn as_micros(&self) -> i64 {
        self.0
    }

    /// Returns the timestamp as milliseconds since the Unix epoch.
    #[inline]
    #[must_use]
    pub const fn as_millis(&self) -> i64 {
        self.0 / 1000
    }

    /// Returns the timestamp as seconds since the Unix epoch.
    #[inline]
    #[must_use]
    pub const fn as_secs(&self) -> i64 {
        self.0 / 1_000_000
    }

    /// Returns the timestamp as a `SystemTime`, if it's within the representable range.
    #[must_use]
    pub fn as_system_time(&self) -> Option<SystemTime> {
        if self.0 >= 0 {
            // reason: self.0 is checked >= 0 on the line above
            #[allow(clippy::cast_sign_loss)]
            Some(UNIX_EPOCH + StdDuration::from_micros(self.0 as u64))
        } else {
            UNIX_EPOCH.checked_sub(StdDuration::from_micros(self.0.unsigned_abs()))
        }
    }

    /// Adds a duration to this timestamp.
    #[must_use]
    pub const fn add_micros(self, micros: i64) -> Self {
        Self(self.0.saturating_add(micros))
    }

    /// Subtracts a duration from this timestamp.
    #[must_use]
    pub const fn sub_micros(self, micros: i64) -> Self {
        Self(self.0.saturating_sub(micros))
    }

    /// Returns the microseconds between this timestamp and another, at most an `i64`.
    ///
    /// Returns a positive value if `other` is before `self`, negative otherwise.
    #[deprecated(since = "0.6.5", note = "use `checked_duration_since`")]
    #[must_use]
    pub const fn duration_since(self, other: Self) -> i64 {
        self.0.saturating_sub(other.0)
    }

    /// Returns the duration between this timestamp and another; `None` past the about 292
    /// years that a duration counts in nanoseconds.
    ///
    /// Returns a positive value if `other` is before `self`, negative otherwise.
    #[must_use]
    pub fn checked_duration_since(self, other: Self) -> Option<super::Duration> {
        let nanos = self.0.checked_sub(other.0)?.checked_mul(1000)?;
        Some(super::Duration::from_nanos(nanos))
    }

    /// Creates a timestamp from a date and time in the range of
    /// [`checked_from_date_time`](Self::checked_from_date_time); any other overflows.
    #[must_use]
    pub fn from_date_time(date: super::Date, time: super::Time) -> Self {
        let day_micros = date.as_days() as i64 * 86_400_000_000;
        // reason: time nanos < 86.4e12, divided by 1000 is well within i64 range
        #[allow(clippy::cast_possible_wrap)]
        let time_micros = (time.as_nanos() / 1000) as i64;
        // If the time has an offset, subtract it to get UTC
        let offset_micros = time.offset_seconds().unwrap_or(0) as i64 * 1_000_000;
        Self(day_micros + time_micros - offset_micros)
    }

    /// Creates a timestamp from a date and time; `None` when its microseconds
    /// from 1970 do not fit an `i64`, in UTC or on the local clock the time is
    /// written in: from -290308-12-21T19:59:05.224192 to
    /// 294247-01-10T04:00:54.775807.
    #[must_use]
    pub fn checked_from_date_time(date: super::Date, time: super::Time) -> Option<Self> {
        let local = local_micros(date, time);
        let utc = local - i128::from(time.offset_seconds().unwrap_or(0)) * 1_000_000;
        i64::try_from(local).ok()?;
        i64::try_from(utc).ok().map(Self)
    }

    /// Extracts the date component (UTC).
    #[must_use]
    pub fn to_date(self) -> super::Date {
        // reason: i64 micros / 86.4e9 yields a day count within i32 range for any valid timestamp
        #[allow(clippy::cast_possible_truncation)]
        let days = self.0.div_euclid(86_400_000_000) as i32;
        super::Date::from_days(days)
    }

    /// Extracts the time-of-day component (UTC).
    #[must_use]
    pub fn to_time(self) -> super::Time {
        let day_nanos = self.0.rem_euclid(86_400_000_000) as u64 * 1000;
        super::Time::from_nanos(day_nanos).unwrap_or_default()
    }

    /// Truncates this timestamp to the given unit.
    ///
    /// - `"year"`: truncates to midnight on January 1st
    /// - `"month"`: truncates to midnight on the 1st of the month
    /// - `"day"`: truncates to midnight (zeroes time component)
    /// - `"hour"`: zeroes minutes, seconds, microseconds
    /// - `"minute"`: zeroes seconds, microseconds
    /// - `"second"`: zeroes microseconds
    #[must_use]
    pub fn truncate(self, unit: &str) -> Option<Self> {
        match unit {
            "year" => {
                let date = self.to_date();
                let jan1 = super::Date::from_ymd(date.year(), 1, 1)?;
                Some(jan1.to_timestamp())
            }
            "month" => {
                let date = self.to_date();
                let first = super::Date::from_ymd(date.year(), date.month(), 1)?;
                Some(first.to_timestamp())
            }
            "day" => {
                let days = self.0.div_euclid(86_400_000_000);
                Some(Self(days * 86_400_000_000))
            }
            "hour" => {
                let days = self.0.div_euclid(86_400_000_000);
                let day_micros = self.0.rem_euclid(86_400_000_000);
                let hours = day_micros / 3_600_000_000;
                Some(Self(days * 86_400_000_000 + hours * 3_600_000_000))
            }
            "minute" => {
                let days = self.0.div_euclid(86_400_000_000);
                let day_micros = self.0.rem_euclid(86_400_000_000);
                let minutes = day_micros / 60_000_000;
                Some(Self(days * 86_400_000_000 + minutes * 60_000_000))
            }
            "second" => {
                let days = self.0.div_euclid(86_400_000_000);
                let day_micros = self.0.rem_euclid(86_400_000_000);
                let seconds = day_micros / 1_000_000;
                Some(Self(days * 86_400_000_000 + seconds * 1_000_000))
            }
            _ => None,
        }
    }

    /// Adds a temporal duration to this timestamp; past the range, the first or the last one.
    #[deprecated(since = "0.6.5", note = "use `checked_add_duration`")]
    #[must_use]
    pub fn add_duration(self, dur: &super::Duration) -> Self {
        let end = if dur.goes_back() { i64::MIN } else { i64::MAX };
        self.checked_add_duration(dur).unwrap_or(Self(end))
    }

    /// Adds a temporal duration to this timestamp; `None` past the first or the last one.
    #[must_use]
    pub fn checked_add_duration(self, dur: &super::Duration) -> Option<Self> {
        // Add months via date arithmetic
        let date = self
            .to_date()
            .checked_add_duration(&super::Duration::from_months(dur.months()))?;
        // Add days and nanos directly
        let micros = local_micros(date, self.to_time())
            + i128::from(dur.days()) * 86_400_000_000
            + i128::from(dur.nanos() / 1000);
        i64::try_from(micros).ok().map(Self)
    }

    /// Subtracts a duration from this timestamp, as
    /// [`checked_add_duration`](Self::checked_add_duration).
    #[must_use]
    pub fn checked_sub_duration(self, dur: &super::Duration) -> Option<Self> {
        self.checked_add_duration(&dur.checked_neg_for_datetime()?)
    }
}

/// The microseconds from 1970 to `time` on `date`, whatever its offset. In `i128`: the midnight
/// of the first day is below `i64::MIN`.
fn local_micros(date: super::Date, time: super::Time) -> i128 {
    i128::from(date.as_days()) * 86_400_000_000 + i128::from(time.as_nanos() / 1000)
}

impl fmt::Debug for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Timestamp({}μs)", self.0)
    }
}

impl Timestamp {
    /// The date and time of day as a LOCAL DATETIME writes them, without a
    /// zone: `2024-03-15T10:00:00`, with the fraction of a second only when
    /// there is one (`2024-03-15T10:00:00.25`).
    #[must_use]
    pub fn to_local_text(&self) -> String {
        let date = self.to_date();
        let time = self.to_time();
        let (year, month, day) = (date.year(), date.month(), date.day());
        let (h, m, s) = (time.hour(), time.minute(), time.second());
        let text = format!("{year:04}-{month:02}-{day:02}T{h:02}:{m:02}:{s:02}");
        match self.0.rem_euclid(1_000_000) {
            0 => text,
            micros => {
                let fraction = format!("{micros:06}");
                format!("{text}.{}", fraction.trim_end_matches('0'))
            }
        }
    }
}

impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let micros = self.0;
        let micro_frac = micros.rem_euclid(1_000_000) as u64;

        // reason: i64 micros / 86.4e9 yields a day count within i32 range for any valid timestamp
        #[allow(clippy::cast_possible_truncation)]
        let total_days = micros.div_euclid(86_400_000_000) as i32;
        let day_micros = micros.rem_euclid(86_400_000_000);
        let day_secs = day_micros / 1_000_000;

        let hours = day_secs / 3600;
        let minutes = (day_secs % 3600) / 60;
        let seconds = day_secs % 60;

        let (year, month, day) = civil_from_days(total_days);

        write!(
            f,
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:06}Z",
            year, month, day, hours, minutes, seconds, micro_frac
        )
    }
}

impl From<i64> for Timestamp {
    fn from(micros: i64) -> Self {
        Self::from_micros(micros)
    }
}

impl From<Timestamp> for i64 {
    fn from(ts: Timestamp) -> Self {
        ts.0
    }
}

impl TryFrom<SystemTime> for Timestamp {
    type Error = ();

    fn try_from(time: SystemTime) -> Result<Self, Self::Error> {
        match time.duration_since(UNIX_EPOCH) {
            Ok(duration) => {
                let micros = i64::try_from(duration.as_micros()).map_err(|_| ())?;
                Ok(Self::from_micros(micros))
            }
            Err(e) => {
                let micros = i64::try_from(e.duration().as_micros()).map_err(|_| ())?;
                Ok(Self::from_micros(micros.checked_neg().ok_or(())?))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_date_and_time_past_what_a_timestamp_counts_is_none() {
        use crate::types::{Date, Time};
        const HOUR: i64 = 3_600_000_000;
        // The day and the microsecond of the day of `i64::MAX` and `i64::MIN`.
        let (last, last_at) = (106_751_991, 14_454_775_807);
        let (first, first_at) = (-106_751_992, 71_945_224_192);
        for (day, at, offset_hours, held) in [
            (last, last_at, 0, Some(i64::MAX)),
            (last, last_at + 1, 0, None),
            (first, first_at, 0, Some(i64::MIN)),
            (first, first_at - 1, 0, None),
            // Only the UTC count overflows, then only the local one.
            (last, last_at, -1, None),
            (last, last_at + 1, 1, None),
            (first, first_at, 1, None),
            (first, first_at - 1, -1, None),
            // Both fit, up to the widest offset.
            (last, last_at, 1, Some(i64::MAX - HOUR)),
            (last, last_at, 18, Some(i64::MAX - 18 * HOUR)),
            (last, last_at - HOUR, -1, Some(i64::MAX)),
            (first, first_at, -1, Some(i64::MIN + HOUR)),
            (first, first_at, -18, Some(i64::MIN + 18 * HOUR)),
            (first, first_at + HOUR, 1, Some(i64::MIN)),
            (last + 1, 0, 0, None),
            (first, 0, 0, None),
            (i32::MAX, 0, 0, None),
            (i32::MIN, 0, 0, None),
        ] {
            let time = Time::from_nanos(u64::try_from(at).unwrap() * 1000)
                .unwrap()
                .with_offset(offset_hours * 3600);
            let timestamp = Timestamp::checked_from_date_time(Date::from_days(day), time);
            assert_eq!(
                timestamp.map(|timestamp| timestamp.as_micros()),
                held,
                "day {day}, microsecond {at}, offset {offset_hours}"
            );
        }
    }

    #[test]
    fn test_timestamp_creation() {
        let ts = Timestamp::from_secs(1000);
        assert_eq!(ts.as_secs(), 1000);
        assert_eq!(ts.as_millis(), 1_000_000);
        assert_eq!(ts.as_micros(), 1_000_000_000);

        let ts = Timestamp::from_millis(1234);
        assert_eq!(ts.as_millis(), 1234);

        let ts = Timestamp::from_micros(1_234_567);
        assert_eq!(ts.as_micros(), 1_234_567);
    }

    #[test]
    #[cfg(not(miri))] // SystemTime::now() requires clock_gettime, blocked by Miri isolation
    fn test_timestamp_now() {
        let ts = Timestamp::now();
        // Should be after year 2020
        assert!(ts.as_secs() > 1_577_836_800);
    }

    #[test]
    fn test_timestamp_arithmetic() {
        let ts = Timestamp::from_secs(1000);

        let ts2 = ts.add_micros(1_000_000);
        assert_eq!(ts2.as_secs(), 1001);

        let ts3 = ts.sub_micros(1_000_000);
        assert_eq!(ts3.as_secs(), 999);

        let second = super::super::Duration::from_seconds;
        assert_eq!(ts2.checked_duration_since(ts), Some(second(1)));
        assert_eq!(ts.checked_duration_since(ts2), Some(second(-1)));
    }

    /// The least nanoseconds have no negative, but a datetime keeps microseconds, and those do.
    /// Reported by Threadwise in PR #888.
    #[test]
    fn a_datetime_minus_the_least_duration_is_exact() {
        use crate::types::{Duration, ZonedDatetime};
        let start = Timestamp::from_secs(1_704_067_200); // 2024-01-01T00:00:00Z
        let zoned = ZonedDatetime::from_timestamp_offset(start, 7200);
        let micros = i64::MAX / 1000;
        let (last, fits) = (i64::MAX, i64::MAX - micros);
        for nanos in [i64::MIN, i64::MIN + 1] {
            let least = Duration::from_nanos(nanos);
            let later = start.checked_sub_duration(&least).unwrap();
            assert_eq!(later.to_local_text(), "2316-04-11T23:47:16.854775");
            let later = zoned.checked_sub_duration(&least).unwrap();
            assert_eq!(later.to_string(), "2316-04-12T01:47:16.854775+02:00");
            // The last datetime, and one microsecond past it
            let sum = |micros| Timestamp::from_micros(micros).checked_sub_duration(&least);
            assert_eq!(sum(fits), Some(Timestamp::from_micros(last)));
            assert_eq!(sum(fits + 1), None);
        }
        for least in [
            Duration::from_months(i64::MIN),
            Duration::from_days(i64::MIN),
        ] {
            for from in [Timestamp::from_micros(i64::MIN), start] {
                assert_eq!(from.checked_sub_duration(&least), None, "{least}");
            }
            assert_eq!(zoned.checked_sub_duration(&least), None, "{least}");
        }
        // The other parts go back as for a date: the month first, then the days and the time
        let part = Duration::new(1, 1, 1_000);
        let earlier = start.checked_sub_duration(&part).unwrap();
        assert_eq!(earlier.to_local_text(), "2023-11-29T23:59:59.999999");
    }

    #[test]
    fn sums_and_differences_past_the_range_are_none() {
        use crate::types::{Date, Duration, ZonedDatetime};
        let micro = Duration::from_nanos(1000);
        let (first, last) = (
            Timestamp::from_micros(i64::MIN),
            Timestamp::from_micros(i64::MAX),
        );
        assert_eq!(last.checked_add_duration(&micro), None);
        assert_eq!(first.checked_add_duration(&micro.neg()), None);
        assert_eq!(
            first.checked_add_duration(&Duration::default()),
            Some(first)
        );
        assert_eq!(last.checked_add_duration(&Duration::default()), Some(last));
        assert_eq!(
            last.checked_add_duration(&Duration::from_months(i64::MAX)),
            None
        );
        assert_eq!(
            first.checked_add_duration(&Duration::from_days(i64::MIN)),
            None
        );

        // The local clock and the instant must both fit.
        let hour = Duration::from_seconds(3600);
        for (instant, offset, step) in
            [(last, 0, hour), (last, -7200, hour), (first, 0, hour.neg())]
        {
            let zoned = ZonedDatetime::from_timestamp_offset(instant, offset);
            assert_eq!(zoned.checked_add_duration(&step), None, "{offset}");
        }

        let (first_day, last_day) = (Date::from_days(i32::MIN), Date::from_days(i32::MAX));
        let day = Duration::from_days(1);
        assert_eq!(last_day.checked_add_duration(&day), None);
        assert_eq!(
            last_day.checked_sub_duration(&Duration::default()),
            Some(last_day)
        );
        assert_eq!(first_day.checked_sub_duration(&day), None);
        assert_eq!(
            first_day.checked_add_duration(&Duration::default()),
            Some(first_day)
        );
        for months in [
            i64::MIN,
            i64::from(i32::MIN) * 12,
            i64::from(i32::MAX) * 12,
            i64::MAX,
        ] {
            assert_eq!(
                first_day.checked_add_duration(&Duration::from_months(months)),
                None,
                "{months}"
            );
            assert_eq!(
                last_day.checked_add_duration(&Duration::from_months(months)),
                None,
                "{months}"
            );
        }

        assert_eq!(last.checked_duration_since(first), None);
        let longest = i64::MAX / 1000;
        let zero = Timestamp::from_micros(0);
        assert!(
            Timestamp::from_micros(longest)
                .checked_duration_since(zero)
                .is_some()
        );
        assert_eq!(
            Timestamp::from_micros(longest + 1).checked_duration_since(zero),
            None
        );
        for (long, one) in [
            (Duration::from_months(i64::MAX), Duration::from_months(1)),
            (Duration::from_days(i64::MAX), Duration::from_days(1)),
            (Duration::from_nanos(i64::MAX), Duration::from_nanos(1)),
        ] {
            assert_eq!(long.checked_add(one), None);
            assert_eq!(
                long.neg()
                    .checked_sub(one)
                    .and_then(|least| least.checked_sub(one)),
                None
            );
            assert_eq!(
                long.checked_sub(one).and_then(|less| less.checked_add(one)),
                Some(long)
            );
        }
    }

    /// The names that go in 0.7.0: as the new ones where the result fits, else the first or the
    /// last value.
    #[test]
    #[expect(deprecated, reason = "tests the deprecated names")]
    fn the_old_sums_and_differences_stop_at_the_ends() {
        use crate::types::{Date, Duration, ZonedDatetime};
        let (least, most) = (i64::MIN, i64::MAX);
        let day = Duration::from_days(1);
        let (long, back) = (
            Duration::from_days(1 << 40),
            Duration::from_days(-(1 << 40)),
        );

        let date = Date::from_ymd(2024, 2, 29).unwrap();
        assert_eq!(
            Some(date.add_duration(&day)),
            date.checked_add_duration(&day)
        );
        assert_eq!(
            Some(date.sub_duration(&day)),
            date.checked_sub_duration(&day)
        );
        let (first, last) = (Date::from_days(i32::MIN), Date::from_days(i32::MAX));
        assert_eq!(
            [date.add_duration(&long), date.sub_duration(&back)],
            [last; 2]
        );
        assert_eq!(
            [date.add_duration(&back), date.sub_duration(&long)],
            [first; 2]
        );

        let noon = Timestamp::from_secs(1_700_000_000);
        assert_eq!(
            Some(noon.add_duration(&day)),
            noon.checked_add_duration(&day)
        );
        let (first, last) = (Timestamp::from_micros(least), Timestamp::from_micros(most));
        assert_eq!(
            [noon.add_duration(&long), noon.add_duration(&back)],
            [last, first]
        );
        assert_eq!(
            noon.duration_since(Timestamp::from_secs(1_699_999_999)),
            1_000_000
        );
        assert_eq!(
            [last.duration_since(first), first.duration_since(last)],
            [most, least]
        );

        for (offset, start, end) in [
            (
                7200,
                "-290308-12-21T21:59:05.224192+02:00",
                "294247-01-10T04:00:54.775807+02:00",
            ),
            (
                -7200,
                "-290308-12-21T19:59:05.224192-02:00",
                "294247-01-10T02:00:54.775807-02:00",
            ),
        ] {
            let zoned = ZonedDatetime::from_timestamp_offset(noon, offset);
            assert_eq!(
                Some(zoned.add_duration(&day)),
                zoned.checked_add_duration(&day)
            );
            let ends = [zoned.add_duration(&back), zoned.add_duration(&long)];
            assert_eq!(ends.map(|end| end.to_string()), [start, end]);
        }

        let (one, two) = (Duration::new(1, 2, 3), Duration::new(4, 6, 8));
        assert_eq!(Some(one.add(two)), one.checked_add(two));
        assert_eq!(Some(one.sub(two)), one.checked_sub(two));
        let (short, long) = (
            Duration::new(least, least, least),
            Duration::new(most, most, most),
        );
        assert_eq!([long.add(one), long.sub(short)], [long; 2]);
        assert_eq!([short.sub(one), short.sub(long)], [short; 2]);
    }

    #[test]
    fn test_timestamp_ordering() {
        let ts1 = Timestamp::from_secs(100);
        let ts2 = Timestamp::from_secs(200);

        assert!(ts1 < ts2);
        assert!(ts2 > ts1);
        assert_eq!(ts1, Timestamp::from_secs(100));
    }

    #[test]
    #[cfg(not(miri))] // SystemTime::now() requires clock_gettime, blocked by Miri isolation
    fn test_timestamp_system_time_conversion() {
        let now = SystemTime::now();
        let ts: Timestamp = now.try_into().unwrap();
        let back = ts.as_system_time().unwrap();

        // Should be within 1 microsecond
        let diff = back
            .duration_since(now)
            .or_else(|e| Ok::<_, ()>(e.duration()))
            .unwrap();
        assert!(diff.as_micros() < 2);
    }

    #[test]
    fn test_truncate() {
        // 2024-06-15T14:30:45.123456Z
        let date = crate::types::Date::from_ymd(2024, 6, 15).unwrap();
        let time = crate::types::Time::from_hms_nano(14, 30, 45, 123_456_000).unwrap();
        let ts = Timestamp::from_date_time(date, time);

        let year = ts.truncate("year").unwrap();
        assert_eq!(year.to_date().to_string(), "2024-01-01");
        assert_eq!(year.to_time().hour(), 0);

        let month = ts.truncate("month").unwrap();
        assert_eq!(month.to_date().to_string(), "2024-06-01");
        assert_eq!(month.to_time().hour(), 0);

        let day = ts.truncate("day").unwrap();
        assert_eq!(day.to_date().to_string(), "2024-06-15");
        assert_eq!(day.to_time().hour(), 0);

        let hour = ts.truncate("hour").unwrap();
        assert_eq!(hour.to_time().hour(), 14);
        assert_eq!(hour.to_time().minute(), 0);

        let minute = ts.truncate("minute").unwrap();
        assert_eq!(minute.to_time().hour(), 14);
        assert_eq!(minute.to_time().minute(), 30);
        assert_eq!(minute.to_time().second(), 0);

        let second = ts.truncate("second").unwrap();
        assert_eq!(second.to_time().second(), 45);
        assert_eq!(second.to_time().nanosecond(), 0);

        assert!(ts.truncate("invalid").is_none());
    }

    #[test]
    fn test_timestamp_epoch() {
        assert_eq!(Timestamp::EPOCH.as_micros(), 0);
        assert_eq!(Timestamp::EPOCH.as_secs(), 0);
    }

    #[test]
    fn test_add_duration_days_and_nanos() {
        use crate::types::Duration;
        let ts = Timestamp::from_secs(1_700_000_000); // 2023-11-14T22:13:20Z
        let dur = Duration::from_days(1);
        let result = ts.checked_add_duration(&dur).unwrap();
        // Adding 1 day = 86400 seconds = 86_400_000_000 microseconds
        assert_eq!(result.as_micros() - ts.as_micros(), 86_400_000_000);
    }

    #[test]
    fn test_add_duration_months() {
        use crate::types::Duration;
        let ts = Timestamp::from_secs(1_700_000_000); // 2023-11-14
        let dur = Duration::from_months(2);
        let result = ts.checked_add_duration(&dur).unwrap();
        let result_date = result.to_date();
        // Nov + 2 months = January (next year)
        assert_eq!(result_date.month(), 1);
        assert_eq!(result_date.year(), 2024);
    }
}
