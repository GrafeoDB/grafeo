//! Spill records of a group's live aggregate state.
//!
//! A record keeps everything an accumulator needs to go on (counts, sums,
//! compensation, DISTINCT identities, collected values), so a group reloaded
//! from a spilled partition aggregates later rows as if it never left memory.
//! The operator that writes a record reads it back within the same query: the
//! bytes are temporary, not a database format.

use grafeo_common::utils::hash::FxHashSet as HashSet;
use std::io::{Read, Write};

use grafeo_common::types::{DECIMAL_SUM_BYTES, DecimalSum, Value};

use super::GroupState;
use crate::execution::operators::accumulator::{AggregateFunction, AggregateState, HashableValue};
use crate::execution::spill::{
    deserialize_value, read_claimed_bytes, read_length, room_for, serialize_value,
};

/// The tag of each accumulator state in a record.
mod tags {
    pub const COUNT: u8 = 0;
    pub const SUM_INT: u8 = 1;
    pub const SUM_FLOAT: u8 = 2;
    pub const AVG: u8 = 3;
    pub const MIN: u8 = 4;
    pub const MAX: u8 = 5;
    pub const FIRST: u8 = 6;
    pub const LAST: u8 = 7;
    pub const COLLECT: u8 = 8;
    pub const COUNT_DISTINCT: u8 = 9;
    pub const SUM_INT_DISTINCT: u8 = 10;
    pub const SUM_FLOAT_DISTINCT: u8 = 11;
    pub const AVG_DISTINCT: u8 = 12;
    pub const COLLECT_DISTINCT: u8 = 13;
    pub const GROUP_CONCAT: u8 = 14;
    pub const GROUP_CONCAT_DISTINCT: u8 = 15;
    pub const STDDEV: u8 = 16;
    pub const STDDEV_POP: u8 = 17;
    pub const VARIANCE: u8 = 18;
    pub const VARIANCE_POP: u8 = 19;
    pub const PERCENTILE_DISC: u8 = 20;
    pub const PERCENTILE_CONT: u8 = 21;
    pub const BIVARIATE: u8 = 22;
    pub const SAMPLE: u8 = 23;
    pub const DISTINCT: u8 = 24;
    // 25 and 26 were the MIN and MAX of RDF literals held as text.
    pub const SUM_DECIMAL: u8 = 27;
    pub const AVG_DECIMAL: u8 = 28;
    pub const SUM_DURATION: u8 = 29;
    pub const AVG_DURATION: u8 = 30;
    pub const INVALID_OPERAND: u8 = 31;
    pub const SPARQL_NUMBERS: u8 = 32;
    pub const SPARQL_ERROR: u8 = 33;
    pub const COLLECT_KEEPING_NULLS: u8 = 34;
    pub const GQL_PERCENTILE_DISC: u8 = 35;
}

fn invalid(message: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message)
}

fn write_len(w: &mut dyn Write, len: usize) -> std::io::Result<()> {
    let len = u64::try_from(len).map_err(|_| invalid("aggregate length exceeds u64"))?;
    w.write_all(&len.to_le_bytes())
}

fn read_i64(r: &mut dyn Read) -> std::io::Result<i64> {
    let mut bytes = [0; 8];
    r.read_exact(&mut bytes)?;
    Ok(i64::from_le_bytes(bytes))
}

fn read_i128(r: &mut dyn Read) -> std::io::Result<i128> {
    let mut bytes = [0; 16];
    r.read_exact(&mut bytes)?;
    Ok(i128::from_le_bytes(bytes))
}

fn read_f64(r: &mut dyn Read) -> std::io::Result<f64> {
    let mut bytes = [0; 8];
    r.read_exact(&mut bytes)?;
    Ok(f64::from_le_bytes(bytes))
}

fn read_tag(r: &mut dyn Read) -> std::io::Result<u8> {
    let mut tag = [0];
    r.read_exact(&mut tag)?;
    Ok(tag[0])
}

fn read_flag(r: &mut dyn Read) -> std::io::Result<bool> {
    match read_tag(r)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(invalid("invalid aggregate presence flag")),
    }
}

/// Reads a count and that many items. The room set aside grows with the items read, so a
/// damaged count fails at the file's end (every item takes at least one byte) instead of
/// allocating by the count.
fn read_list<T>(
    r: &mut dyn Read,
    mut item: impl FnMut(&mut dyn Read) -> std::io::Result<T>,
) -> std::io::Result<Vec<T>> {
    let len = read_length(r)?;
    let mut items = Vec::with_capacity(room_for(len));
    for _ in 0..len {
        items.push(item(r)?);
    }
    Ok(items)
}

fn write_string(w: &mut dyn Write, value: &str) -> std::io::Result<()> {
    write_len(w, value.len())?;
    w.write_all(value.as_bytes())
}

fn read_string(r: &mut dyn Read) -> std::io::Result<String> {
    let len = read_length(r)?;
    String::from_utf8(read_claimed_bytes(r, len)?)
        .map_err(|_| invalid("aggregate string is not UTF-8"))
}

/// Writes a DISTINCT identity as its representative value, which the
/// identity is read back from.
fn write_identity(w: &mut dyn Write, value: &HashableValue) -> std::io::Result<()> {
    serialize_value(value.representative(), w).map(|_| ())
}

fn read_identity(r: &mut dyn Read) -> std::io::Result<HashableValue> {
    deserialize_value(r).map(HashableValue::from)
}

fn write_seen(w: &mut dyn Write, seen: &HashSet<HashableValue>) -> std::io::Result<()> {
    write_len(w, seen.len())?;
    for value in seen {
        write_identity(w, value)?;
    }
    Ok(())
}

fn read_seen(r: &mut dyn Read) -> std::io::Result<HashSet<HashableValue>> {
    let len = read_length(r)?;
    let mut seen = HashSet::with_capacity_and_hasher(room_for(len), Default::default());
    for _ in 0..len {
        seen.insert(read_identity(r)?);
    }
    Ok(seen)
}

fn bivariate_tag(kind: AggregateFunction) -> std::io::Result<u8> {
    match kind {
        AggregateFunction::CovarSamp => Ok(0),
        AggregateFunction::CovarPop => Ok(1),
        AggregateFunction::Corr => Ok(2),
        AggregateFunction::RegrSlope => Ok(3),
        AggregateFunction::RegrIntercept => Ok(4),
        AggregateFunction::RegrR2 => Ok(5),
        AggregateFunction::RegrCount => Ok(6),
        AggregateFunction::RegrSxx => Ok(7),
        AggregateFunction::RegrSyy => Ok(8),
        AggregateFunction::RegrSxy => Ok(9),
        AggregateFunction::RegrAvgx => Ok(10),
        AggregateFunction::RegrAvgy => Ok(11),
        _ => Err(invalid("non-bivariate function in aggregate state")),
    }
}

fn read_bivariate_kind(r: &mut dyn Read) -> std::io::Result<AggregateFunction> {
    match read_tag(r)? {
        0 => Ok(AggregateFunction::CovarSamp),
        1 => Ok(AggregateFunction::CovarPop),
        2 => Ok(AggregateFunction::Corr),
        3 => Ok(AggregateFunction::RegrSlope),
        4 => Ok(AggregateFunction::RegrIntercept),
        5 => Ok(AggregateFunction::RegrR2),
        6 => Ok(AggregateFunction::RegrCount),
        7 => Ok(AggregateFunction::RegrSxx),
        8 => Ok(AggregateFunction::RegrSyy),
        9 => Ok(AggregateFunction::RegrSxy),
        10 => Ok(AggregateFunction::RegrAvgx),
        11 => Ok(AggregateFunction::RegrAvgy),
        _ => Err(invalid("unknown bivariate aggregate function")),
    }
}

fn read_values(r: &mut dyn Read) -> std::io::Result<Vec<Value>> {
    read_list(r, |r| deserialize_value(r))
}

/// Writes a group's key values and the live state of its accumulators.
pub(super) fn serialize_group_state(state: &GroupState, w: &mut dyn Write) -> std::io::Result<()> {
    write_len(w, state.key_values.len())?;
    for value in &state.key_values {
        serialize_value(value, w)?;
    }
    write_len(w, state.accumulators.len())?;
    for accumulator in &state.accumulators {
        write_accumulator(w, accumulator)?;
    }
    Ok(())
}

/// Writes one accumulator: its tag, its values, then the identities a
/// DISTINCT state has seen. A `Distinct` wrapper writes the state it wraps
/// as its values.
fn write_accumulator(w: &mut dyn Write, accumulator: &AggregateState) -> std::io::Result<()> {
    let tag = match accumulator {
        AggregateState::Count(_) => tags::COUNT,
        AggregateState::CountDistinct(..) => tags::COUNT_DISTINCT,
        AggregateState::SumInt(..) => tags::SUM_INT,
        AggregateState::SumIntDistinct(..) => tags::SUM_INT_DISTINCT,
        AggregateState::SumFloat(..) => tags::SUM_FLOAT,
        AggregateState::SumFloatDistinct(..) => tags::SUM_FLOAT_DISTINCT,
        AggregateState::Avg(..) => tags::AVG,
        AggregateState::SumDecimal(..) => tags::SUM_DECIMAL,
        AggregateState::AvgDecimal(..) => tags::AVG_DECIMAL,
        AggregateState::AvgDistinct(..) => tags::AVG_DISTINCT,
        AggregateState::Min(_) => tags::MIN,
        AggregateState::Max(_) => tags::MAX,
        AggregateState::First(_) => tags::FIRST,
        AggregateState::Last(_) => tags::LAST,
        AggregateState::Collect(_) => tags::COLLECT,
        AggregateState::CollectKeepingNulls(_) => tags::COLLECT_KEEPING_NULLS,
        AggregateState::CollectDistinct(..) => tags::COLLECT_DISTINCT,
        AggregateState::StdDev { .. } => tags::STDDEV,
        AggregateState::StdDevPop { .. } => tags::STDDEV_POP,
        AggregateState::Variance { .. } => tags::VARIANCE,
        AggregateState::VariancePop { .. } => tags::VARIANCE_POP,
        AggregateState::PercentileDisc { .. } => tags::PERCENTILE_DISC,
        AggregateState::GqlPercentileDisc { .. } => tags::GQL_PERCENTILE_DISC,
        AggregateState::PercentileCont { .. } => tags::PERCENTILE_CONT,
        AggregateState::GroupConcat(..) => tags::GROUP_CONCAT,
        AggregateState::GroupConcatDistinct(..) => tags::GROUP_CONCAT_DISTINCT,
        AggregateState::Sample(_) => tags::SAMPLE,
        AggregateState::Bivariate { .. } => tags::BIVARIATE,
        AggregateState::Distinct { .. } => tags::DISTINCT,
        AggregateState::SumDuration(..) => tags::SUM_DURATION,
        AggregateState::AvgDuration(..) => tags::AVG_DURATION,
        AggregateState::InvalidOperand(_) => tags::INVALID_OPERAND,
        AggregateState::SparqlNumbers(_) => tags::SPARQL_NUMBERS,
        AggregateState::SparqlError => tags::SPARQL_ERROR,
    };
    w.write_all(&[tag])?;
    match accumulator {
        AggregateState::Count(count) | AggregateState::CountDistinct(count, _) => {
            w.write_all(&count.to_le_bytes())?;
        }
        AggregateState::SumInt(sum, count) | AggregateState::SumIntDistinct(sum, count, _) => {
            w.write_all(&sum.to_le_bytes())?;
            w.write_all(&count.to_le_bytes())?;
        }
        AggregateState::SumFloat(sum, compensation, count)
        | AggregateState::SumFloatDistinct(sum, compensation, count, _) => {
            w.write_all(&sum.to_le_bytes())?;
            w.write_all(&compensation.to_le_bytes())?;
            w.write_all(&count.to_le_bytes())?;
        }
        AggregateState::Avg(sum, count) | AggregateState::AvgDistinct(sum, count, _) => {
            w.write_all(&sum.to_le_bytes())?;
            w.write_all(&count.to_le_bytes())?;
        }
        // The exact sum (see `DecimalSum::to_le_bytes`), then the count.
        AggregateState::SumDecimal(total, count) | AggregateState::AvgDecimal(total, count) => {
            w.write_all(&total.to_le_bytes())?;
            w.write_all(&count.to_le_bytes())?;
        }
        AggregateState::Min(value)
        | AggregateState::Max(value)
        | AggregateState::First(value)
        | AggregateState::Last(value)
        | AggregateState::Sample(value) => {
            w.write_all(&[u8::from(value.is_some())])?;
            if let Some(value) = value {
                serialize_value(value, w)?;
            }
        }
        AggregateState::Collect(values)
        | AggregateState::CollectKeepingNulls(values)
        | AggregateState::CollectDistinct(values, _) => {
            write_len(w, values.len())?;
            for value in values {
                serialize_value(value, w)?;
            }
        }
        AggregateState::PercentileDisc { values, percentile } => {
            write_len(w, values.len())?;
            for value in values {
                serialize_value(value, w)?;
            }
            w.write_all(&percentile.to_le_bytes())?;
        }
        AggregateState::GroupConcat(values, separator)
        | AggregateState::GroupConcatDistinct(values, separator, _) => {
            write_len(w, values.len())?;
            for value in values {
                write_string(w, value)?;
            }
            write_string(w, separator)?;
        }
        AggregateState::StdDev { count, mean, m2 }
        | AggregateState::StdDevPop { count, mean, m2 }
        | AggregateState::Variance { count, mean, m2 }
        | AggregateState::VariancePop { count, mean, m2 } => {
            w.write_all(&count.to_le_bytes())?;
            w.write_all(&mean.to_le_bytes())?;
            w.write_all(&m2.to_le_bytes())?;
        }
        AggregateState::GqlPercentileDisc { values, percentile }
        | AggregateState::PercentileCont { values, percentile } => {
            write_len(w, values.len())?;
            for value in values {
                w.write_all(&value.to_le_bytes())?;
            }
            w.write_all(&percentile.to_le_bytes())?;
        }
        AggregateState::Bivariate {
            kind,
            count,
            mean_x,
            mean_y,
            m2_x,
            m2_y,
            c_xy,
        } => {
            w.write_all(&[bivariate_tag(*kind)?])?;
            w.write_all(&count.to_le_bytes())?;
            for value in [mean_x, mean_y, m2_x, m2_y, c_xy] {
                w.write_all(&value.to_le_bytes())?;
            }
        }
        AggregateState::Distinct { inner, .. } => {
            if matches!(**inner, AggregateState::Distinct { .. }) {
                return Err(invalid("a DISTINCT aggregate state wraps another"));
            }
            write_accumulator(w, inner)?;
        }
        // The sum (absent once it overflowed), then the count.
        AggregateState::SumDuration(total, count) | AggregateState::AvgDuration(total, count) => {
            w.write_all(&[u8::from(total.is_some())])?;
            if let Some(total) = total {
                serialize_value(&Value::Duration(*total), w)?;
            }
            w.write_all(&count.to_le_bytes())?;
        }
        AggregateState::InvalidOperand(message) => write_string(w, message)?,
        AggregateState::SparqlNumbers(inner) => {
            if matches!(
                **inner,
                AggregateState::SparqlNumbers(_) | AggregateState::SparqlError
            ) {
                return Err(invalid("a SPARQL numbers aggregate state wraps another"));
            }
            write_accumulator(w, inner)?;
        }
        AggregateState::SparqlError => {}
    }
    match accumulator {
        AggregateState::CountDistinct(_, seen)
        | AggregateState::SumIntDistinct(_, _, seen)
        | AggregateState::SumFloatDistinct(_, _, _, seen)
        | AggregateState::AvgDistinct(_, _, seen)
        | AggregateState::CollectDistinct(_, seen)
        | AggregateState::GroupConcatDistinct(_, _, seen)
        | AggregateState::Distinct { seen, .. } => write_seen(w, seen)?,
        _ => {}
    }
    Ok(())
}

/// Reads what [`serialize_group_state`] wrote: the group with its accumulators
/// live, ready for more rows.
pub(super) fn deserialize_group_state(r: &mut dyn Read) -> std::io::Result<GroupState> {
    let key_values = read_values(r)?;
    let accumulators = read_list(r, read_accumulator)?;
    Ok(GroupState {
        key_values,
        accumulators,
    })
}

/// Reads what [`write_accumulator`] wrote.
fn read_accumulator(r: &mut dyn Read) -> std::io::Result<AggregateState> {
    let tag = read_tag(r)?;
    read_tagged_accumulator(r, tag)
}

/// Reads the rest of an accumulator whose tag is `tag`.
fn read_tagged_accumulator(r: &mut dyn Read, tag: u8) -> std::io::Result<AggregateState> {
    Ok(match tag {
        tags::COUNT => AggregateState::Count(read_i64(r)?),
        tags::COUNT_DISTINCT => AggregateState::CountDistinct(read_i64(r)?, read_seen(r)?),
        tags::SUM_INT | tags::SUM_INT_DISTINCT => {
            // The 128-bit sum (16 bytes), as the writer writes it.
            let sum = read_i128(r)?;
            let count = read_i64(r)?;
            if tag == tags::SUM_INT {
                AggregateState::SumInt(sum, count)
            } else {
                AggregateState::SumIntDistinct(sum, count, read_seen(r)?)
            }
        }
        tags::SUM_FLOAT | tags::SUM_FLOAT_DISTINCT => {
            let sum = read_f64(r)?;
            let compensation = read_f64(r)?;
            let count = read_i64(r)?;
            if tag == tags::SUM_FLOAT {
                AggregateState::SumFloat(sum, compensation, count)
            } else {
                AggregateState::SumFloatDistinct(sum, compensation, count, read_seen(r)?)
            }
        }
        tags::AVG | tags::AVG_DISTINCT => {
            let sum = read_f64(r)?;
            let count = read_i64(r)?;
            if tag == tags::AVG {
                AggregateState::Avg(sum, count)
            } else {
                AggregateState::AvgDistinct(sum, count, read_seen(r)?)
            }
        }
        tags::SUM_DECIMAL | tags::AVG_DECIMAL => {
            let mut bytes = [0; DECIMAL_SUM_BYTES];
            r.read_exact(&mut bytes)?;
            let total = DecimalSum::from_le_bytes(&bytes)
                .ok_or_else(|| invalid("a decimal sum with a scale past 38"))?;
            let count = read_i64(r)?;
            if tag == tags::SUM_DECIMAL {
                AggregateState::SumDecimal(total, count)
            } else {
                AggregateState::AvgDecimal(total, count)
            }
        }
        tags::MIN | tags::MAX | tags::FIRST | tags::LAST | tags::SAMPLE => {
            let value = if read_flag(r)? {
                Some(deserialize_value(r)?)
            } else {
                None
            };
            match tag {
                tags::MIN => AggregateState::Min(value),
                tags::MAX => AggregateState::Max(value),
                tags::FIRST => AggregateState::First(value),
                tags::LAST => AggregateState::Last(value),
                _ => AggregateState::Sample(value),
            }
        }
        tags::COLLECT | tags::COLLECT_KEEPING_NULLS | tags::COLLECT_DISTINCT => {
            let values = read_values(r)?;
            if tag == tags::COLLECT {
                AggregateState::Collect(values)
            } else if tag == tags::COLLECT_KEEPING_NULLS {
                AggregateState::CollectKeepingNulls(values)
            } else {
                AggregateState::CollectDistinct(values, read_seen(r)?)
            }
        }
        tags::GROUP_CONCAT | tags::GROUP_CONCAT_DISTINCT => {
            let values = read_list(r, read_string)?;
            let separator = read_string(r)?;
            if tag == tags::GROUP_CONCAT {
                AggregateState::GroupConcat(values, separator)
            } else {
                AggregateState::GroupConcatDistinct(values, separator, read_seen(r)?)
            }
        }
        tags::STDDEV | tags::STDDEV_POP | tags::VARIANCE | tags::VARIANCE_POP => {
            let count = read_i64(r)?;
            let mean = read_f64(r)?;
            let m2 = read_f64(r)?;
            match tag {
                tags::STDDEV => AggregateState::StdDev { count, mean, m2 },
                tags::STDDEV_POP => AggregateState::StdDevPop { count, mean, m2 },
                tags::VARIANCE => AggregateState::Variance { count, mean, m2 },
                _ => AggregateState::VariancePop { count, mean, m2 },
            }
        }
        tags::PERCENTILE_DISC => AggregateState::PercentileDisc {
            values: read_values(r)?,
            percentile: read_f64(r)?,
        },
        tags::GQL_PERCENTILE_DISC | tags::PERCENTILE_CONT => {
            let values = read_list(r, read_f64)?;
            let percentile = read_f64(r)?;
            if tag == tags::GQL_PERCENTILE_DISC {
                AggregateState::GqlPercentileDisc { values, percentile }
            } else {
                AggregateState::PercentileCont { values, percentile }
            }
        }
        tags::BIVARIATE => AggregateState::Bivariate {
            kind: read_bivariate_kind(r)?,
            count: read_i64(r)?,
            mean_x: read_f64(r)?,
            mean_y: read_f64(r)?,
            m2_x: read_f64(r)?,
            m2_y: read_f64(r)?,
            c_xy: read_f64(r)?,
        },
        tags::DISTINCT => {
            let inner_tag = read_tag(r)?;
            if inner_tag == tags::DISTINCT {
                return Err(invalid("a DISTINCT aggregate state wraps another"));
            }
            AggregateState::Distinct {
                inner: Box::new(read_tagged_accumulator(r, inner_tag)?),
                seen: read_seen(r)?,
            }
        }
        tags::SUM_DURATION | tags::AVG_DURATION => {
            let total = if read_flag(r)? {
                match deserialize_value(r)? {
                    Value::Duration(total) => Some(total),
                    _ => return Err(invalid("a duration aggregate state holds another value")),
                }
            } else {
                None
            };
            let count = read_i64(r)?;
            if tag == tags::SUM_DURATION {
                AggregateState::SumDuration(total, count)
            } else {
                AggregateState::AvgDuration(total, count)
            }
        }
        tags::INVALID_OPERAND => AggregateState::InvalidOperand(read_string(r)?),
        tags::SPARQL_NUMBERS => {
            let inner_tag = read_tag(r)?;
            if inner_tag == tags::SPARQL_NUMBERS || inner_tag == tags::SPARQL_ERROR {
                return Err(invalid("a SPARQL numbers aggregate state wraps another"));
            }
            AggregateState::SparqlNumbers(Box::new(read_tagged_accumulator(r, inner_tag)?))
        }
        tags::SPARQL_ERROR => AggregateState::SparqlError,
        _ => return Err(invalid("unknown aggregate state tag")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Concatenates the parts of a spill encoding.
    fn encoded(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }

    /// A count or length a damaged spill file claims past what it holds fails
    /// the group's reload at the file's end, wherever it sits: nothing is
    /// allocated by the claim, so nothing panics or aborts.
    #[test]
    fn a_claimed_count_past_the_data_fails_the_reload() {
        let zero = 0u64.to_le_bytes();
        let one = 1u64.to_le_bytes();
        let mut null = Vec::new();
        serialize_value(&Value::Null, &mut null).unwrap();
        // A group with no key values and the one accumulator `state`.
        let group = |state: &[&[u8]]| encoded(&[&zero, &one, &state.concat()]);
        // Past the address space, then past what any allocation can get.
        for claim in [u64::MAX, 1 << 40] {
            let len = claim.to_le_bytes();
            let cases = [
                ("key values", encoded(&[&len, &null, &null])),
                ("accumulators", encoded(&[&zero, &len, &[tags::COUNT]])),
                ("collected values", group(&[&[tags::COLLECT], &len, &null])),
                (
                    "distinct identities",
                    group(&[&[tags::COLLECT_DISTINCT], &zero, &len, &null]),
                ),
                (
                    "concatenated strings",
                    group(&[&[tags::GROUP_CONCAT], &len, &zero]),
                ),
                (
                    "a concatenated string",
                    group(&[&[tags::GROUP_CONCAT], &one, &len, b"ab"]),
                ),
                (
                    "percentile values",
                    group(&[&[tags::PERCENTILE_CONT], &len, &[0; 8]]),
                ),
                (
                    "discrete percentile values",
                    group(&[&[tags::PERCENTILE_DISC], &len, &null]),
                ),
            ];
            for (name, bytes) in cases {
                assert!(
                    deserialize_group_state(&mut bytes.as_slice()).is_err(),
                    "{name} claiming {claim}"
                );
            }
        }
    }

    /// A duration sum or average, a failed operand, a SPARQL sum and a
    /// SPARQL sum that met an error spill and come back as they were.
    #[test]
    fn duration_invalid_and_numeric_text_states_round_trip() {
        use grafeo_common::types::Duration;
        let total = Duration::new(1, 2, 3);
        let group = GroupState {
            key_values: Vec::new(),
            accumulators: vec![
                AggregateState::SumDuration(Some(total), 3),
                AggregateState::AvgDuration(None, 4),
                AggregateState::InvalidOperand("sum takes numbers".to_string()),
                AggregateState::SparqlNumbers(Box::new(AggregateState::SumInt(7, 2))),
                AggregateState::SparqlError,
            ],
        };
        let mut bytes = Vec::new();
        serialize_group_state(&group, &mut bytes).unwrap();
        let back = deserialize_group_state(&mut bytes.as_slice()).unwrap();
        let printed: Vec<String> = back
            .accumulators
            .iter()
            .map(|state| format!("{:?}", state.finalize()))
            .collect();
        assert_eq!(
            printed[0],
            format!("{:?}", Ok::<_, ()>(Value::Duration(total)))
        );
        assert!(printed[1].contains("Err"), "{}", printed[1]);
        assert!(printed[2].contains("sum takes numbers"), "{}", printed[2]);
        assert_eq!(printed[3], format!("{:?}", Ok::<_, ()>(Value::Int64(7))));
        assert_eq!(printed[4], format!("{:?}", Ok::<_, ()>(Value::Null)));
    }

    /// A decimal sum or average spills and comes back with its exact sum
    /// (scale kept, also one past 38 digits that later rows may take back),
    /// and its count.
    #[test]
    fn decimal_states_round_trip() {
        use grafeo_common::types::{Decimal, DecimalSum};
        let mut total = DecimalSum::new();
        total.add(&Decimal::parse("-12.50").unwrap());
        let mut past = DecimalSum::new();
        let large = Decimal::parse("99999999999999999999999999999999999999").unwrap();
        past.add(&large);
        past.add(&large);
        let group = GroupState {
            key_values: Vec::new(),
            accumulators: vec![
                AggregateState::SumDecimal(total, 3),
                AggregateState::AvgDecimal(total, 4),
                AggregateState::SumDecimal(past, 7),
            ],
        };
        let mut bytes = Vec::new();
        serialize_group_state(&group, &mut bytes).unwrap();
        let back = deserialize_group_state(&mut bytes.as_slice()).unwrap();
        let described: Vec<String> = back
            .accumulators
            .iter()
            .map(|state| match state {
                AggregateState::SumDecimal(total, count) => format!("sum {total:?} {count}"),
                AggregateState::AvgDecimal(total, count) => format!("avg {total:?} {count}"),
                other => format!("{other:?}"),
            })
            .collect();
        assert_eq!(
            described,
            [
                "sum DecimalSum(-12.50) 3",
                "avg DecimalSum(-12.50) 4",
                "sum DecimalSum(past 38 digits, scale 0) 7",
            ]
        );
    }

    /// The whole decimal sum crosses a spill, not only what Debug shows: an
    /// empty sum, and one past 38 digits with positive and negative
    /// magnitudes at scale 38, give the same total and average after the
    /// round trip, and the next row added after it gives what it gives
    /// without the spill (here, a total that fits again).
    #[test]
    fn decimal_sums_keep_their_exact_state_across_a_spill() {
        use grafeo_common::types::{Decimal, DecimalSum};
        let d = |text: &str| Decimal::parse(text).unwrap();
        let mut mixed = DecimalSum::new();
        let tiny = format!("-0.{}1", "0".repeat(37));
        for value in [
            "99999999999999999999999999999999999999",
            "99999999999999999999999999999999999999",
            tiny.as_str(),
        ] {
            mixed.add(&d(value));
        }
        assert!(mixed.total().is_err(), "past 38 digits before the spill");
        let next = d("-99999999999999999999999999999999999999");
        for (state, count) in [(DecimalSum::new(), 0_i64), (mixed, 3)] {
            let group = GroupState {
                key_values: Vec::new(),
                accumulators: vec![
                    AggregateState::SumDecimal(state, count),
                    AggregateState::AvgDecimal(state, count),
                ],
            };
            let mut bytes = Vec::new();
            serialize_group_state(&group, &mut bytes).unwrap();
            let back = deserialize_group_state(&mut bytes.as_slice()).unwrap();
            for accumulator in &back.accumulators {
                let (AggregateState::SumDecimal(back, back_count)
                | AggregateState::AvgDecimal(back, back_count)) = accumulator
                else {
                    panic!("a decimal state comes back as {accumulator:?}");
                };
                assert_eq!(*back, state, "the exact state");
                assert_eq!(*back_count, count);
                assert_eq!(back.total(), state.total());
                if count > 0 {
                    let rows = u64::try_from(count).unwrap();
                    assert_eq!(back.average(rows), state.average(rows));
                }
                let (mut before, mut after) = (state, *back);
                before.add(&next);
                after.add(&next);
                assert_eq!(after, before, "the next row after the reload");
                assert_eq!(after.total(), before.total());
            }
        }
        // The mixed sum plus the next row fits again: 38 nines less 10^-38,
        // whose fraction at scale 0 rounds up to 38 nines.
        let mut fits = mixed;
        fits.add(&next);
        assert_eq!(
            fits.total().unwrap(),
            d("99999999999999999999999999999999999999")
        );
    }

    /// A decimal sum record whose scale is past 38 is refused, not read as
    /// some other value.
    #[test]
    fn a_decimal_sum_record_with_a_bad_scale_is_refused() {
        use grafeo_common::types::{Decimal, DecimalSum};
        let mut sum = DecimalSum::new();
        sum.add(&Decimal::parse("1.5").unwrap());
        let group = GroupState {
            key_values: Vec::new(),
            accumulators: vec![AggregateState::SumDecimal(sum, 1)],
        };
        let mut bytes = Vec::new();
        serialize_group_state(&group, &mut bytes).unwrap();
        let record = sum.to_le_bytes();
        let at = bytes
            .windows(record.len())
            .position(|window| window == record)
            .expect("the record is in the bytes");
        bytes[at] = 39;
        assert!(deserialize_group_state(&mut bytes.as_slice()).is_err());
    }

    /// A DISTINCT state wraps the state of the aggregate itself, never
    /// another DISTINCT state: a record that claims one is refused, without
    /// following it (a run of DISTINCT tags would otherwise recurse), and
    /// none is written.
    #[test]
    fn a_distinct_state_that_wraps_another_is_refused() {
        let mut bytes = Vec::new();
        write_len(&mut bytes, 0).unwrap(); // no key values
        write_len(&mut bytes, 1).unwrap(); // one accumulator
        bytes.extend([tags::DISTINCT; 64]);
        let error = deserialize_group_state(&mut bytes.as_slice())
            .err()
            .expect("a DISTINCT state in a DISTINCT state is refused");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);

        let distinct = |inner| AggregateState::Distinct {
            seen: HashSet::default(),
            inner: Box::new(inner),
        };
        let group = GroupState {
            key_values: Vec::new(),
            accumulators: vec![distinct(distinct(AggregateState::new(
                AggregateFunction::StdDev,
                false,
                None,
                None,
            )))],
        };
        assert!(serialize_group_state(&group, &mut Vec::new()).is_err());
    }
}
