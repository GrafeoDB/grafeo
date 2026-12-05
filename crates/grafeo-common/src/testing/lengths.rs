//! Damaged lengths for decode tests: copies of a bincode encoding with one
//! varint replaced by a length far past any input, so a test can check that
//! a decoder refuses it without allocating for it.

/// The length the damaged copies claim: 2^60 bytes, which no allocation
/// gets, so a decoder that allocates before it reads aborts the test.
pub const HUGE: u64 = 1 << 60;

/// `bytes` with the varint at `at` replaced by [`HUGE`], or `None` where no
/// whole varint starts.
#[must_use]
pub fn with_huge_length(bytes: &[u8], at: usize) -> Option<Vec<u8>> {
    let width = match *bytes.get(at)? {
        0..=250 => 1,
        251 => 3,
        252 => 5,
        253 => 9,
        254 => 17,
        255 => return None,
    };
    let end = at.checked_add(width).filter(|&end| end <= bytes.len())?;
    let mut copy = Vec::with_capacity(bytes.len() + 9);
    copy.extend_from_slice(&bytes[..at]);
    copy.push(253);
    copy.extend_from_slice(&HUGE.to_le_bytes());
    copy.extend_from_slice(&bytes[end..]);
    Some(copy)
}

/// Every copy [`with_huge_length`] makes of `bytes`, one per offset, with
/// the offset: every length, count and integer in turn.
pub fn each_length_huge(bytes: &[u8]) -> impl Iterator<Item = (usize, Vec<u8>)> + '_ {
    (0..bytes.len()).filter_map(|at| with_huge_length(bytes, at).map(|copy| (at, copy)))
}

/// The offsets of the strings `bytes` likely holds: a one-byte length of at
/// least 3 followed by that many bytes of printable UTF-8. A test replaces
/// each with [`with_huge_length`] and expects a refusal.
#[must_use]
pub fn string_lengths(bytes: &[u8]) -> Vec<usize> {
    (0..bytes.len())
        .filter(|&at| {
            let len = usize::from(bytes[at]);
            (3..=250).contains(&len)
                && bytes.get(at + 1..at + 1 + len).is_some_and(|text| {
                    std::str::from_utf8(text)
                        .is_ok_and(|text| text.chars().all(|c| !c.is_control()))
                })
        })
        .collect()
}

/// Decodes `bytes` damaged every way above, and panics unless `decode`
/// refuses every string length ([`string_lengths`]) and survives every other
/// length (refused or read, never an abort). Returns the number of string
/// lengths refused.
///
/// # Panics
///
/// When `decode` reads a damaged string length, naming where.
pub fn check_damaged_lengths<T, E>(
    bytes: &[u8],
    mut decode: impl FnMut(&[u8]) -> Result<T, E>,
) -> usize {
    let strings = string_lengths(bytes);
    for &at in &strings {
        let damaged = with_huge_length(bytes, at).expect("a string length is a varint");
        assert!(
            decode(&damaged).is_err(),
            "the string length at {at} is read"
        );
    }
    for (_, damaged) in each_length_huge(bytes) {
        let _ = decode(&damaged);
    }
    strings.len()
}

/// Panics unless `decode` refuses `bytes` cut at every length short of the
/// whole, except at `whole`: the ends of the parts a reader takes as a
/// complete older encoding. A cut to nothing is not tried: an empty section
/// is often a valid one.
///
/// # Panics
///
/// When `decode` reads a cut copy, naming where.
pub fn check_cuts<T, E>(
    bytes: &[u8],
    whole: &[usize],
    mut decode: impl FnMut(&[u8]) -> Result<T, E>,
) {
    for end in (1..bytes.len()).filter(|end| !whole.contains(end)) {
        assert!(
            decode(&bytes[..end]).is_err(),
            "the copy cut at {end} is read"
        );
    }
}

/// `bytes` with the little-endian `u64` at `at` set to [`HUGE`], or `None` where fewer than 8
/// bytes are left: a fixed-width count far past any input.
#[must_use]
pub fn with_huge_u64(bytes: &[u8], at: usize) -> Option<Vec<u8>> {
    let end = at.checked_add(8).filter(|&end| end <= bytes.len())?;
    let mut copy = bytes.to_vec();
    copy[at..end].copy_from_slice(&HUGE.to_le_bytes());
    Some(copy)
}

/// `bytes` with the LEB128 integer at `at` replaced by [`HUGE`]'s LEB128 form, or `None` where
/// no whole LEB128 of at most ten bytes starts.
#[must_use]
pub fn with_huge_leb128(bytes: &[u8], at: usize) -> Option<Vec<u8>> {
    let width = bytes
        .get(at..)?
        .iter()
        .take(10)
        .position(|byte| byte & 0x80 == 0)?
        + 1;
    let mut copy = Vec::with_capacity(bytes.len() + 9);
    copy.extend_from_slice(&bytes[..at]);
    let mut value = HUGE;
    loop {
        let low = value.to_le_bytes()[0] & 0x7f;
        value >>= 7;
        if value == 0 {
            copy.push(low);
            break;
        }
        copy.push(low | 0x80);
    }
    copy.extend_from_slice(&bytes[at + width..]);
    Some(copy)
}

/// Decodes every copy [`with_huge_u64`] and [`with_huge_leb128`] make of `bytes`, one per
/// offset, and returns how many `decode` refused: a fixed-width or LEB128 count far past any
/// input is refused or read, never allocated for (an abort fails the test).
pub fn check_huge_counts<T, E>(
    bytes: &[u8],
    mut decode: impl FnMut(&[u8]) -> Result<T, E>,
) -> usize {
    let mut refused = 0;
    for at in 0..bytes.len() {
        for damaged in [with_huge_u64(bytes, at), with_huge_leb128(bytes, at)]
            .into_iter()
            .flatten()
        {
            refused += usize::from(decode(&damaged).is_err());
        }
    }
    refused
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fixed_width_count_is_set_huge() {
        let huge = HUGE.to_le_bytes();
        assert_eq!(
            with_huge_u64(&[1; 9], 0).unwrap(),
            [&huge[..], &[1]].concat()
        );
        assert_eq!(
            with_huge_u64(&[1; 9], 1).unwrap(),
            [&[1], &huge[..]].concat()
        );
        assert_eq!(with_huge_u64(&[1; 9], 2), None, "cut short");
    }

    #[test]
    fn an_leb128_count_is_replaced_whatever_its_width() {
        let huge = [0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x10];
        assert_eq!(
            with_huge_leb128(&[0x81, 0x01, 7], 0).unwrap(),
            [&huge[..], &[7]].concat()
        );
        assert_eq!(
            with_huge_leb128(&[5, 7], 1).unwrap(),
            [&[5], &huge[..]].concat()
        );
        assert_eq!(with_huge_leb128(&[0x80], 0), None, "no last byte");
        assert_eq!(with_huge_leb128(&[0x80; 11], 0), None, "past ten bytes");
    }

    #[test]
    fn a_length_is_replaced_whatever_its_width() {
        let huge = [253, 0, 0, 0, 0, 0, 0, 0, 0x10];
        assert_eq!(
            with_huge_length(&[7, 9], 0).unwrap(),
            [&huge[..], &[9]].concat()
        );
        assert_eq!(
            with_huge_length(&[251, 1, 2, 9], 0).unwrap(),
            [&huge[..], &[9]].concat()
        );
        assert_eq!(
            with_huge_length(&[9, 252, 1, 2, 3, 4], 1).unwrap(),
            [&[9], &huge[..]].concat()
        );
        assert_eq!(with_huge_length(&[251, 1], 0), None, "cut short");
        assert_eq!(with_huge_length(&[255], 0), None);
        assert_eq!(each_length_huge(&[1, 2, 3]).count(), 3);
    }

    #[test]
    fn strings_are_found_by_their_length() {
        let mut bytes = vec![0, 2, b'n', b'o', 5];
        bytes.extend_from_slice(b"Hooli");
        bytes.extend_from_slice(&[3, 0, 1, 2]);
        assert_eq!(string_lengths(&bytes), [4]);
    }
}
