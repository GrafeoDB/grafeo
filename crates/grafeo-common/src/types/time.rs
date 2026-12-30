//! Time of day type with optional UTC offset.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

/// Maximum nanoseconds in a day (exclusive).
const NANOS_PER_DAY: u64 = 86_400_000_000_000;
const NANOS_PER_HOUR: u64 = 3_600_000_000_000;
const NANOS_PER_MINUTE: u64 = 60_000_000_000;
const NANOS_PER_SECOND: u64 = 1_000_000_000;

/// A time of day with optional UTC offset.
///
/// Stored as nanoseconds since midnight plus an optional UTC offset in seconds.
/// Without an offset, this is a "local time."
///
/// The nanoseconds are always within a day (below 86,400,000,000,000): every
/// constructor and `Deserialize` keep them there, and the
/// [value codec](crate::storage::value_codec) relies on it.
///
/// # Examples
///
/// ```
/// use grafeo_common::types::Time;
///
/// let t = Time::from_hms(14, 30, 0).unwrap();
/// assert_eq!(t.hour(), 14);
/// assert_eq!(t.minute(), 30);
/// assert_eq!(t.to_string(), "14:30:00");
///
/// let tz = t.with_offset(3600); // +01:00
/// assert_eq!(tz.to_string(), "14:30:00+01:00");
/// ```
#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(try_from = "TimeFields")]
pub struct Time {
    /// Nanoseconds since midnight (0..86_400_000_000_000).
    nanos: u64,
    /// UTC offset in seconds, or None for local time.
    offset: Option<i32>,
}

/// What a [`Time`] deserializes from: its fields, under its name, in its
/// order, so the serialized form is unchanged. A time of day that
/// [`Time::from_nanos`] refuses is refused here too.
#[derive(Deserialize)]
#[serde(rename = "Time")]
struct TimeFields {
    nanos: u64,
    offset: Option<i32>,
}

impl TryFrom<TimeFields> for Time {
    type Error = String;

    fn try_from(fields: TimeFields) -> Result<Self, Self::Error> {
        let time = Self::from_nanos(fields.nanos)
            .ok_or_else(|| format!("a time of {} nanoseconds is not within a day", fields.nanos))?;
        Ok(match fields.offset {
            Some(offset) => time.with_offset(offset),
            None => time,
        })
    }
}

impl Time {
    /// Creates a time from hours (0-23), minutes (0-59), and seconds (0-59).
    #[must_use]
    pub fn from_hms(hour: u32, min: u32, sec: u32) -> Option<Self> {
        Self::from_hms_nano(hour, min, sec, 0)
    }

    /// Creates a time from hours, minutes, seconds, and nanoseconds.
    #[must_use]
    pub fn from_hms_nano(hour: u32, min: u32, sec: u32, nano: u32) -> Option<Self> {
        if hour >= 24 || min >= 60 || sec >= 60 || nano >= 1_000_000_000 {
            return None;
        }
        let nanos = hour as u64 * NANOS_PER_HOUR
            + min as u64 * NANOS_PER_MINUTE
            + sec as u64 * NANOS_PER_SECOND
            + nano as u64;
        Some(Self {
            nanos,
            offset: None,
        })
    }

    /// Creates a time from nanoseconds since midnight.
    #[must_use]
    pub fn from_nanos(nanos: u64) -> Option<Self> {
        if nanos >= NANOS_PER_DAY {
            return None;
        }
        Some(Self {
            nanos,
            offset: None,
        })
    }

    /// Returns a new Time with the given UTC offset in seconds.
    #[must_use]
    pub fn with_offset(self, offset_secs: i32) -> Self {
        Self {
            nanos: self.nanos,
            offset: Some(offset_secs),
        }
    }

    /// Returns the hour component (0-23).
    #[must_use]
    pub fn hour(&self) -> u32 {
        (self.nanos / NANOS_PER_HOUR) as u32
    }

    /// Returns the minute component (0-59).
    #[must_use]
    pub fn minute(&self) -> u32 {
        ((self.nanos % NANOS_PER_HOUR) / NANOS_PER_MINUTE) as u32
    }

    /// Returns the second component (0-59).
    #[must_use]
    pub fn second(&self) -> u32 {
        ((self.nanos % NANOS_PER_MINUTE) / NANOS_PER_SECOND) as u32
    }

    /// Returns the nanosecond component (0-999_999_999).
    #[must_use]
    pub fn nanosecond(&self) -> u32 {
        (self.nanos % NANOS_PER_SECOND) as u32
    }

    /// Returns the total nanoseconds since midnight.
    #[must_use]
    pub fn as_nanos(&self) -> u64 {
        self.nanos
    }

    /// Returns the UTC offset in seconds, if present.
    #[must_use]
    pub fn offset_seconds(&self) -> Option<i32> {
        self.offset
    }

    /// Parses a time from ISO 8601 format `HH:MM:SS[.nnn][+HH:MM|Z]`.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        Self::read(s, false)
    }

    /// Reads every text [`Display`](fmt::Display) writes: what
    /// [`parse`](Self::parse) reads, and an offset with seconds
    /// (`12:34:56+02:05:59`). For text Grafeo wrote; the query languages and
    /// XSD have no seconds in an offset.
    #[must_use]
    pub fn parse_display(s: &str) -> Option<Self> {
        Self::read(s, true)
    }

    fn read(s: &str, offset_seconds: bool) -> Option<Self> {
        // Split off timezone suffix
        let (time_part, offset) = parse_offset_suffix(s, offset_seconds);

        let parts: Vec<&str> = time_part.splitn(2, '.').collect();
        let hms: Vec<&str> = parts[0].splitn(3, ':').collect();
        // An integer's own parser takes a `+` before the digits
        if hms.len() < 2 || time_part.contains('+') {
            return None;
        }

        let hour: u32 = hms[0].parse().ok()?;
        let min: u32 = hms[1].parse().ok()?;
        let sec: u32 = if hms.len() == 3 {
            hms[2].parse().ok()?
        } else {
            0
        };

        // Parse fractional seconds
        let nano: u32 = if parts.len() == 2 {
            let frac = parts[1];
            // Not only the digits kept: past them stands an offset not read
            if !frac.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            // Pad or truncate to 9 digits
            let padded = if frac.len() >= 9 {
                &frac[..9]
            } else {
                // We need to pad, but can't modify the slice, so parse differently
                return {
                    let n: u32 = frac.parse().ok()?;
                    // reason: frac.len() is at most 8 here (< 9 branch), so 9 - len fits u32
                    #[allow(clippy::cast_possible_truncation)]
                    let scale = 10u32.pow(9 - frac.len() as u32);
                    let mut t = Self::from_hms_nano(hour, min, sec, n * scale)?;
                    if let Some(off) = offset {
                        t = t.with_offset(off);
                    }
                    Some(t)
                };
            };
            padded.parse().ok()?
        } else {
            0
        };

        let mut t = Self::from_hms_nano(hour, min, sec, nano)?;
        if let Some(off) = offset {
            t = t.with_offset(off);
        }
        Some(t)
    }

    /// Returns the current local time (UTC).
    #[must_use]
    pub fn now() -> Self {
        let ts = super::Timestamp::now();
        ts.to_time()
    }

    /// Adds a duration's time component to this time.
    ///
    /// Only the nanosecond component of the duration is used (months and days
    /// are not meaningful for time-of-day). The result wraps around at midnight.
    #[must_use]
    pub fn add_duration(self, dur: &super::Duration) -> Self {
        // reason: nanos < NANOS_PER_DAY (86.4e12), well within i64 range
        #[allow(clippy::cast_possible_wrap)]
        let (nanos, day) = (self.nanos as i64, NANOS_PER_DAY as i64);
        // The whole days go first: with them the sum may not fit
        let wrapped = (nanos + dur.nanos() % day).rem_euclid(day) as u64;
        Self {
            nanos: wrapped,
            offset: self.offset,
        }
    }

    /// Truncates this time to the given unit, preserving the offset.
    ///
    /// - `"hour"`: zeros minutes, seconds, and nanoseconds
    /// - `"minute"`: zeros seconds and nanoseconds
    /// - `"second"`: zeros nanoseconds
    #[must_use]
    pub fn truncate(&self, unit: &str) -> Option<Self> {
        let truncated_nanos = match unit {
            "hour" => (self.nanos / NANOS_PER_HOUR) * NANOS_PER_HOUR,
            "minute" => (self.nanos / NANOS_PER_MINUTE) * NANOS_PER_MINUTE,
            "second" => (self.nanos / NANOS_PER_SECOND) * NANOS_PER_SECOND,
            _ => return None,
        };
        Some(Self {
            nanos: truncated_nanos,
            offset: self.offset,
        })
    }

    /// Returns UTC-normalized nanoseconds (for comparison).
    fn utc_nanos(&self) -> u64 {
        match self.offset {
            Some(off) => {
                // reason: nanos < NANOS_PER_DAY and constants are well within i64 range
                #[allow(clippy::cast_possible_wrap)]
                let adjusted = self.nanos as i64 - off as i64 * NANOS_PER_SECOND as i64;
                // reason: rem_euclid result is non-negative and < NANOS_PER_DAY, fits u64
                #[allow(clippy::cast_possible_wrap)]
                let result = adjusted.rem_euclid(NANOS_PER_DAY as i64) as u64;
                result
            }
            None => self.nanos,
        }
    }
}

impl Default for Time {
    fn default() -> Self {
        Self {
            nanos: 0,
            offset: None,
        }
    }
}

// Equality, ordering and hashing agree and form one total order: every time
// compares by its UTC instant, a local time as if it were UTC (`14:00+01:00`
// equals `13:00Z`, like `ZonedDatetime`), and at the same instant a local time
// comes first, so it never equals an offset time. Comparing mixed pairs by wall
// clock instead is not transitive.

impl PartialEq for Time {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Time {}

impl Hash for Time {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.utc_nanos(), self.offset.is_some()).hash(state);
    }
}

impl Ord for Time {
    fn cmp(&self, other: &Self) -> Ordering {
        self.utc_nanos()
            .cmp(&other.utc_nanos())
            .then_with(|| self.offset.is_some().cmp(&other.offset.is_some()))
    }
}

impl PartialOrd for Time {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Parses an optional timezone offset suffix from a time string.
/// Returns (time_part, offset_in_seconds). Text Grafeo wrote may hold any
/// offset, with seconds too (`+HH:MM:SS`, `as_written`); elsewhere an offset is
/// 18 hours at most and its minutes 59.
fn parse_offset_suffix(s: &str, as_written: bool) -> (&str, Option<i32>) {
    if let Some(rest) = s.strip_suffix('Z') {
        return (rest, Some(0));
    }
    // Look for +HH:MM or -HH:MM at the end, or +HHMM (ISO 8601's basic
    // format), each field two digits
    for length in [9, 6, 5] {
        let Some(sign_pos) = s.len().checked_sub(length) else {
            continue;
        };
        let (sign, digits) = match s.as_bytes()[sign_pos..] {
            [sign, h1, h2, b':', m1, m2, b':', s1, s2] if as_written => {
                (sign, [h1, h2, m1, m2, s1, s2])
            }
            [sign, h1, h2, b':', m1, m2] | [sign, h1, h2, m1, m2] => {
                (sign, [h1, h2, m1, m2, b'0', b'0'])
            }
            _ => continue,
        };
        if matches!(sign, b'+' | b'-') && digits.iter().all(u8::is_ascii_digit) {
            let field =
                |at: usize| i32::from(digits[at] - b'0') * 10 + i32::from(digits[at + 1] - b'0');
            let sign: i32 = if sign == b'+' { 1 } else { -1 };
            let seconds = field(0) * 3600 + field(2) * 60 + field(4);
            if !as_written && (field(2) > 59 || seconds > 18 * 3600) {
                return (s, None);
            }
            // The bytes before an ASCII sign end a character
            return (&s[..sign_pos], Some(sign * seconds));
        }
    }
    (s, None)
}

impl fmt::Debug for Time {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Time({})", self)
    }
}

impl fmt::Display for Time {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let h = self.hour();
        let m = self.minute();
        let s = self.second();
        let ns = self.nanosecond();

        if ns > 0 {
            // Trim trailing zeros from fractional part
            let frac = format!("{:09}", ns);
            let trimmed = frac.trim_end_matches('0');
            write!(f, "{h:02}:{m:02}:{s:02}.{trimmed}")?;
        } else {
            write!(f, "{h:02}:{m:02}:{s:02}")?;
        }

        match self.offset {
            Some(offset) => f.write_str(&super::temporal_component::offset_text(offset)),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {

    /// A character wider than a byte in the place of each byte of each text:
    /// no value, and no panic, from any temporal parser.
    #[test]
    fn a_character_wider_than_a_byte_is_no_part_of_a_temporal() {
        use super::super::{Date, Duration, ZonedDatetime};
        let read = |text: &str| {
            [
                Date::parse(text).is_some(),
                Time::parse(text).is_some(),
                Time::parse_display(text).is_some(),
                ZonedDatetime::parse(text).is_some(),
                ZonedDatetime::parse_display(text).is_some(),
                Duration::parse(text).is_some(),
            ]
        };
        for text in [
            "-2024-03-15",
            "12:34:56.123456789",
            "12:34:56.123456789+02:05",
            "12:34:56.123456789-0205",
            "12:34:56.123456789+02:05:59",
            "2024-03-15T12:34:56.123456789+02:05",
            "2024-03-15T12:34:56.123456789+02:05:59",
            "-P1Y2M3W4DT5H6M7.123456789S",
            "PT-1.-05S",
        ] {
            assert!(read(text).contains(&true), "{text}");
            for at in 0..text.len() {
                for wide in ["\u{e9}", "\u{20ac}", "\u{1f600}"] {
                    let replaced = format!("{}{wide}{}", &text[..at], &text[at + 1..]);
                    let inserted = format!("{}{wide}{}", &text[..at], &text[at..]);
                    for text in [replaced, inserted] {
                        let read = read(&text);
                        assert!(!read.contains(&true), "{text}: {read:?}");
                    }
                }
            }
        }
    }

    /// A `+` is an offset's sign only, and a text is read to its end.
    #[test]
    fn a_field_is_digits_only_and_nothing_follows_the_last() {
        use super::super::{Date, ZonedDatetime};
        for text in ["2024-+3-05", "2024-03-+5", "+2024-03-05", "-+2024-03-05"] {
            assert_eq!(Date::parse(text), None, "{text}");
        }
        for text in ["+12:05:07", "12:+5:07", "12:05:+7", "+12:05", "12:+5+01:00"] {
            assert_eq!(Time::parse(text), None, "{text}");
            assert_eq!(Time::parse_display(text), None, "{text}");
        }
        for rest in [" junk", " ", "x", "-", "+", ":", "Zx", "+01:00x", "+01:00 "] {
            let (date, time) = (format!("2024-03-15{rest}"), format!("12:34:56{rest}"));
            assert_eq!(Date::parse(&date), None, "{date}");
            assert_eq!(Time::parse(&time), None, "{time}");
            let zoned = format!("2024-03-15T{time}");
            assert_eq!(ZonedDatetime::parse(&zoned), None, "{zoned}");
        }
    }

    /// 18 hours at most, and minutes to 59; a text Grafeo wrote reads back
    /// with the offset it has.
    #[test]
    fn an_offset_past_18_hours_is_none() {
        for (text, offset) in [
            ("12:00+18:00", 64_800),
            ("12:00-18:00", -64_800),
            ("12:00+1800", 64_800),
            ("12:00+17:59", 64_740),
        ] {
            assert_eq!(
                Time::parse(text).unwrap().offset_seconds(),
                Some(offset),
                "{text}"
            );
        }
        for (text, offset) in [
            ("12:00+18:01", 64_860),
            ("12:00-18:01", -64_860),
            ("12:00+99:00", 356_400),
            ("12:00+1900", 68_400),
            ("12:00+02:60", 10_800),
        ] {
            assert_eq!(Time::parse(text), None, "{text}");
            assert_eq!(
                Time::parse_display(text).unwrap().offset_seconds(),
                Some(offset),
                "{text}"
            );
        }
    }

    /// A fraction is digits to its end: the text past the ninth, an offset
    /// the reader does not take among it, is not dropped.
    #[test]
    fn a_fraction_is_digits_to_its_end() {
        for text in [
            "12:34:56.123456789+02:05:59",
            "12:34:56.123456789+2",
            "12:34:56.123456789x",
            "12:34:56.1234567891x",
            "12:34:56.12x",
            "12:34:56.+5",
            "12:34:56.",
        ] {
            assert_eq!(Time::parse(text), None, "{text}");
        }
        assert_eq!(
            Time::parse("12:34:56.1234567899"),
            Time::from_hms_nano(12, 34, 56, 123_456_789)
        );
    }

    /// Display and `parse_display` are inverses at every offset, and `parse`
    /// reads no seconds in one.
    #[test]
    fn a_displayed_offset_reads_back() {
        use super::super::{Date, ZonedDatetime};
        let date = Date::from_ymd(2024, 2, 29).unwrap();
        for offset in [
            0, 1, -1, 59, -59, 60, 3_600, 7_559, -7_507, 64_800, -64_800, 86_399, -86_399,
        ] {
            for nanos in [0, 120_000_000, 123_456_000] {
                let time = Time::from_hms_nano(23, 59, 58, nanos)
                    .unwrap()
                    .with_offset(offset);
                let text = time.to_string();
                let back = Time::parse_display(&text).unwrap();
                assert_eq!((back.as_nanos(), back.offset), (time.nanos, time.offset));
                let has_seconds = offset % 60 != 0;
                assert_eq!(Time::parse(&text).is_none(), has_seconds, "{text}");

                let zoned = ZonedDatetime::from_date_time(date, time).unwrap();
                let text = zoned.to_string();
                let back = ZonedDatetime::parse_display(&text).unwrap();
                assert_eq!(back, zoned, "{text}");
                assert_eq!(back.offset_seconds(), offset, "{text}");
                assert_eq!(ZonedDatetime::parse(&text).is_none(), has_seconds, "{text}");
            }
        }
        for text in ["12:34:56+02:05:5", "12:34:56+0205:59", "12:34:56+02:0559"] {
            assert_eq!(Time::parse_display(text), None, "{text}");
        }
    }

    #[test]
    fn an_offset_is_written_with_its_seconds() {
        let at = |offset| {
            Time::from_hms(12, 34, 56)
                .unwrap()
                .with_offset(offset)
                .to_string()
        };
        assert_eq!(at(7_559), "12:34:56+02:05:59");
        assert_eq!(at(-7_507), "12:34:56-02:05:07");
        assert_eq!(at(7_500), "12:34:56+02:05");
        assert_eq!(at(0), "12:34:56Z");
    }

    #[test]
    fn equal_instants_with_different_offsets_are_equal() {
        use std::collections::hash_map::DefaultHasher;
        let hash = |t: &Time| {
            let mut h = DefaultHasher::new();
            t.hash(&mut h);
            h.finish()
        };
        let amsterdam = Time::from_hms(14, 0, 0).unwrap().with_offset(3600);
        let utc = Time::from_hms(13, 0, 0).unwrap().with_offset(0);
        assert_eq!(amsterdam.cmp(&utc), Ordering::Equal);
        assert_eq!(amsterdam, utc);
        assert_eq!(hash(&amsterdam), hash(&utc));

        // A local time never equals an offset time, even at the same clock time.
        let local = Time::from_hms(14, 0, 0).unwrap();
        assert_ne!(local, amsterdam);
        assert_ne!(local.cmp(&amsterdam), Ordering::Equal);
        assert_eq!(local, Time::from_hms(14, 0, 0).unwrap());
    }

    /// Sorting, DISTINCT and grouping need one total order over local and
    /// offset times together. Offset pairs compared by UTC and mixed pairs by
    /// wall clock, which made `10:00-12:00 < 15:00 < 20:00+12:00 < 10:00-12:00`.
    #[test]
    fn local_and_offset_times_are_totally_ordered() {
        let local = |hour| Time::from_hms(hour, 0, 0).unwrap();
        let offset = |hour, seconds| Time::from_hms(hour, 0, 0).unwrap().with_offset(seconds);
        let times = [
            offset(10, -12 * 3600),
            local(15),
            offset(20, 12 * 3600),
            local(8),
            offset(8, 0),
            offset(9, 3600),
            local(22),
            offset(23, -3600),
        ];
        for a in &times {
            for b in &times {
                assert_eq!(a.cmp(b), b.cmp(a).reverse(), "{a} vs {b}");
                for c in &times {
                    if a < b && b < c {
                        assert!(a < c, "{a} < {b} < {c} but not {a} < {c}");
                    }
                }
            }
        }

        // A local time compares as if it were UTC, and before an offset time
        // at the same instant.
        assert!(local(13) < offset(14, 3600), "13:00 vs 13:00Z");
        assert!(Time::from_hms(13, 30, 0).unwrap() > offset(14, 3600));
        assert!(local(12) < offset(14, 3600));
    }
    use super::*;

    #[test]
    fn test_basic() {
        let t = Time::from_hms(14, 30, 45).unwrap();
        assert_eq!(t.hour(), 14);
        assert_eq!(t.minute(), 30);
        assert_eq!(t.second(), 45);
        assert_eq!(t.nanosecond(), 0);
    }

    #[test]
    fn test_with_nanos() {
        let t = Time::from_hms_nano(0, 0, 0, 123_456_789).unwrap();
        assert_eq!(t.nanosecond(), 123_456_789);
        assert_eq!(t.to_string(), "00:00:00.123456789");
    }

    #[test]
    fn test_validation() {
        assert!(Time::from_hms(24, 0, 0).is_none());
        assert!(Time::from_hms(0, 60, 0).is_none());
        assert!(Time::from_hms(0, 0, 60).is_none());
        assert!(Time::from_hms_nano(0, 0, 0, 1_000_000_000).is_none());
    }

    #[test]
    fn test_parse_basic() {
        let t = Time::parse("14:30:00").unwrap();
        assert_eq!(t.hour(), 14);
        assert_eq!(t.minute(), 30);
        assert_eq!(t.second(), 0);
        assert!(t.offset_seconds().is_none());
    }

    #[test]
    fn test_parse_with_offset() {
        let t = Time::parse("14:30:00+02:00").unwrap();
        assert_eq!(t.hour(), 14);
        assert_eq!(t.offset_seconds(), Some(7200));

        let t = Time::parse("14:30:00Z").unwrap();
        assert_eq!(t.offset_seconds(), Some(0));

        let t = Time::parse("14:30:00-05:30").unwrap();
        assert_eq!(t.offset_seconds(), Some(-19800));
    }

    #[test]
    fn an_offset_may_be_written_without_a_colon() {
        let t = Time::parse("16:30+0100").unwrap();
        assert_eq!((t.hour(), t.minute()), (16, 30));
        assert_eq!(t.offset_seconds(), Some(3600));
        let t = Time::parse("21:40:32.142-0530").unwrap();
        assert_eq!(t.nanosecond(), 142_000_000);
        assert_eq!(t.offset_seconds(), Some(-19800));
        for text in ["12:00+-100", "12:00:00+01-1", "12:00:00+1:00"] {
            assert_eq!(Time::parse(text), None, "{text}");
        }
    }

    #[test]
    fn an_offset_field_is_two_digits_without_a_sign() {
        for text in [
            "12:00+-1:00",
            "12:00:00+-1:00",
            "12:00:00+01:-1",
            "12:00:00-+1:00",
        ] {
            assert_eq!(Time::parse(text), None, "{text}");
        }
        // Not a panic on a character wider than a byte where the offset would be
        assert_eq!(Time::parse("12:00\u{e9}00:00"), None);
    }

    #[test]
    fn test_parse_fractional() {
        let t = Time::parse("14:30:00.5").unwrap();
        assert_eq!(t.nanosecond(), 500_000_000);

        let t = Time::parse("14:30:00.123").unwrap();
        assert_eq!(t.nanosecond(), 123_000_000);
    }

    #[test]
    fn test_display() {
        assert_eq!(Time::from_hms(9, 5, 3).unwrap().to_string(), "09:05:03");
        assert_eq!(
            Time::from_hms(14, 30, 0)
                .unwrap()
                .with_offset(0)
                .to_string(),
            "14:30:00Z"
        );
        assert_eq!(
            Time::from_hms(14, 30, 0)
                .unwrap()
                .with_offset(5 * 3600 + 30 * 60)
                .to_string(),
            "14:30:00+05:30"
        );
    }

    #[test]
    fn test_ordering() {
        let t1 = Time::from_hms(10, 0, 0).unwrap();
        let t2 = Time::from_hms(14, 0, 0).unwrap();
        assert!(t1 < t2);
    }

    #[test]
    fn test_ordering_with_offsets() {
        // 14:00 UTC+2 = 12:00 UTC
        // 13:00 UTC+0 = 13:00 UTC
        // So the UTC+2 time is earlier in UTC
        let t1 = Time::from_hms(14, 0, 0).unwrap().with_offset(7200);
        let t2 = Time::from_hms(13, 0, 0).unwrap().with_offset(0);
        assert!(t1 < t2);
    }

    #[test]
    fn test_truncate() {
        let t = Time::from_hms_nano(14, 30, 45, 123_456_789).unwrap();

        let hour = t.truncate("hour").unwrap();
        assert_eq!(hour.hour(), 14);
        assert_eq!(hour.minute(), 0);
        assert_eq!(hour.second(), 0);
        assert_eq!(hour.nanosecond(), 0);

        let minute = t.truncate("minute").unwrap();
        assert_eq!(minute.hour(), 14);
        assert_eq!(minute.minute(), 30);
        assert_eq!(minute.second(), 0);

        let second = t.truncate("second").unwrap();
        assert_eq!(second.hour(), 14);
        assert_eq!(second.minute(), 30);
        assert_eq!(second.second(), 45);
        assert_eq!(second.nanosecond(), 0);

        assert!(t.truncate("day").is_none());
    }

    #[test]
    fn test_truncate_preserves_offset() {
        let t = Time::from_hms_nano(14, 30, 45, 0)
            .unwrap()
            .with_offset(19800); // +05:30
        let truncated = t.truncate("hour").unwrap();
        assert_eq!(truncated.offset_seconds(), Some(19800));
        assert_eq!(truncated.hour(), 14);
        assert_eq!(truncated.minute(), 0);
    }

    #[test]
    fn test_default() {
        let t = Time::default();
        assert_eq!(t.hour(), 0);
        assert_eq!(t.minute(), 0);
        assert_eq!(t.second(), 0);
    }

    #[test]
    fn test_add_duration_wraps_at_midnight() {
        use crate::types::Duration;
        // 23:00:00 + 2 hours should wrap to 01:00:00
        let t = Time::from_hms(23, 0, 0).unwrap();
        let dur = Duration::from_nanos(2 * 3_600_000_000_000); // 2 hours
        let result = t.add_duration(&dur);
        assert_eq!(result.hour(), 1);
        assert_eq!(result.minute(), 0);
    }

    #[test]
    fn a_time_goes_round_the_clock_by_any_duration() {
        use crate::types::Duration;
        for (minute, nanos, wanted) in [
            (1439, i64::MAX, (23, 46, 16, 854_775_807)),
            (1, i64::MIN, (0, 13, 43, 145_224_192)),
        ] {
            let time = Time::from_nanos(minute * NANOS_PER_MINUTE).unwrap();
            let (hour, minute, second, nano) = wanted;
            assert_eq!(
                Some(time.add_duration(&Duration::from_nanos(nanos))),
                Time::from_hms_nano(hour, minute, second, nano)
            );
        }
    }

    #[test]
    fn test_add_duration_within_day() {
        use crate::types::Duration;
        let t = Time::from_hms(10, 30, 0).unwrap();
        let dur = Duration::from_nanos(90 * 60 * 1_000_000_000); // 90 minutes
        let result = t.add_duration(&dur);
        assert_eq!(result.hour(), 12);
        assert_eq!(result.minute(), 0);
    }

    /// `Time`'s serde fields, written as they were before deserializing
    /// checked them.
    #[derive(serde::Serialize)]
    struct RawTime {
        nanos: u64,
        offset: Option<i32>,
    }

    #[test]
    fn a_valid_time_keeps_its_bincode_bytes() {
        let config = bincode::config::standard();
        let offset_time = Time::from_nanos(3_600_000_000_019)
            .unwrap()
            .with_offset(3600);
        let mut pinned = vec![253];
        pinned.extend_from_slice(&3_600_000_000_019u64.to_le_bytes());
        pinned.extend_from_slice(&[1, 251, 0x20, 0x1C]);
        let local_time = Time::from_nanos(88).unwrap();
        for (time, pinned) in [(offset_time, pinned), (local_time, vec![88, 0])] {
            let bytes = bincode::serde::encode_to_vec(time, config).unwrap();
            assert_eq!(bytes, pinned, "{time}: the stored bytes of a time");
            let raw = RawTime {
                nanos: time.as_nanos(),
                offset: time.offset_seconds(),
            };
            assert_eq!(
                bincode::serde::encode_to_vec(&raw, config).unwrap(),
                pinned,
                "{time}: the same fields in the same order"
            );
            let (back, read): (Time, usize) =
                bincode::serde::decode_from_slice(&bytes, config).unwrap();
            assert_eq!(read, bytes.len());
            assert_eq!(
                (back.as_nanos(), back.offset_seconds()),
                (time.as_nanos(), time.offset_seconds()),
                "{time} came back as {back}"
            );
        }
    }

    #[test]
    fn deserializing_refuses_a_time_outside_a_day() {
        let config = bincode::config::standard();
        let raw = RawTime {
            nanos: 86_400_000_000_000,
            offset: Some(3600),
        };
        let bytes = bincode::serde::encode_to_vec(&raw, config).unwrap();
        let result: std::result::Result<(Time, usize), _> =
            bincode::serde::decode_from_slice(&bytes, config);
        let error = result
            .expect_err("a time of a full day is refused")
            .to_string();
        assert!(error.contains("not within a day"), "{error}");
    }
}
