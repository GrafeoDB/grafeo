//! A growable set of rows, one bit per row of a row group.

use super::versions::VECTOR_ROWS;

#[cfg(test)]
thread_local! {
    /// The words and rows this thread read of sets (see [`take_reads`]).
    static READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The words this thread read of sets, and the rows it was given from them,
/// since the last call: a test's measure of work, the same on every machine.
#[cfg(test)]
pub(super) fn take_reads() -> usize {
    READS.take()
}

/// Counts `reads` words or rows read, in tests alone.
#[inline]
fn note_reads(reads: usize) {
    #[cfg(test)]
    READS.set(READS.get() + reads);
    #[cfg(not(test))]
    let _ = reads;
}

/// The rows of a row group that have something: a label, a value, a true
/// boolean. Grows to the highest row set; rows past its end are unset.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Bitset {
    words: Vec<u64>,
}

impl Bitset {
    /// Whether `row` is set.
    pub(super) fn get(&self, row: usize) -> bool {
        self.words
            .get(row / 64)
            .is_some_and(|word| word & (1 << (row % 64)) != 0)
    }

    /// Sets `row`.
    pub(super) fn set(&mut self, row: usize) {
        let word = row / 64;
        if word >= self.words.len() {
            self.grow(word + 1);
        }
        self.words[word] |= 1 << (row % 64);
    }

    /// Grows to `words` words: doubling up to a vector of rows, then a vector at a time, so a
    /// set regrown after [`shrink`](Self::shrink) holds less than a vector of words past its
    /// end, where doubling would hold as many as it uses. Out of line: a set grows once per 64
    /// rows, and inlined it keeps [`set`](Self::set) from inlining into every write.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, words: usize) {
        const VECTOR_WORDS: usize = VECTOR_ROWS / 64;
        if words > self.words.capacity() && words > VECTOR_WORDS {
            let vectors = words.div_ceil(VECTOR_WORDS) * VECTOR_WORDS;
            self.words.reserve_exact(vectors - self.words.len());
        }
        self.words.resize(words, 0);
    }

    /// Unsets `row`.
    pub(super) fn clear(&mut self, row: usize) {
        if let Some(word) = self.words.get_mut(row / 64) {
            *word &= !(1 << (row % 64));
        }
    }

    /// Sets `row` to `value`.
    pub(super) fn put(&mut self, row: usize, value: bool) {
        if value {
            self.set(row);
        } else {
            self.clear(row);
        }
    }

    /// Drops the words past the last row set, as a bitset built by setting
    /// its rows ends (its capacity stays).
    pub(super) fn trim(&mut self) {
        while self.words.last() == Some(&0) {
            self.words.pop();
        }
    }

    /// Drops the words past the last row set and gives back their capacity: after rows were
    /// cleared for good (`reclaim`), so a group rewritten under new ids does not keep the marks
    /// of the rows it took out (#450).
    pub(super) fn shrink(&mut self) {
        self.trim();
        if self.words.capacity() > self.words.len() {
            self.words.shrink_to_fit();
        }
    }

    /// Whether no row is set.
    pub(super) fn is_empty(&self) -> bool {
        self.words.iter().all(|word| {
            note_reads(1);
            *word == 0
        })
    }

    /// The word of rows `[64 * index, 64 * (index + 1))`, one bit per row.
    pub(super) fn word(&self, index: usize) -> u64 {
        note_reads(1);
        self.words.get(index).copied().unwrap_or(0)
    }

    /// The words, rows `[64 * i, 64 * (i + 1))` in word `i`.
    pub(super) fn words(&self) -> &[u64] {
        note_reads(self.words.len());
        &self.words
    }

    /// How many rows of `rows` are set.
    pub(super) fn count_in(&self, rows: std::ops::Range<usize>) -> usize {
        if rows.is_empty() {
            return 0;
        }
        let (first, last) = (rows.start / 64, (rows.end - 1) / 64);
        let mut count = 0;
        for (index, word) in self.words.iter().enumerate().take(last + 1).skip(first) {
            note_reads(1);
            let mut bits = *word;
            if index == first {
                bits &= u64::MAX << (rows.start % 64);
            }
            if index == last {
                bits &= u64::MAX >> (63 - (rows.end - 1) % 64);
            }
            count += bits.count_ones() as usize;
        }
        count
    }

    /// The rows of the set rows at `ranks`, ascending ranks among the set rows counted from 0, in
    /// one pass over the words: a rank past the last set row gives none.
    pub(super) fn rows_at_ranks(&self, ranks: &[u64]) -> Vec<usize> {
        let mut found = Vec::with_capacity(ranks.len());
        let mut ranks = ranks.iter().copied().peekable();
        let mut before = 0_u64;
        for (index, word) in self.words.iter().enumerate() {
            note_reads(1);
            let set = u64::from(word.count_ones());
            while let Some(&rank) = ranks.peek() {
                if rank >= before + set {
                    break;
                }
                // The (rank - before)th set bit of the word.
                let mut bits = *word;
                for _ in 0..rank - before {
                    bits &= bits - 1;
                }
                found.push(index * 64 + bits.trailing_zeros() as usize);
                ranks.next();
            }
            if ranks.peek().is_none() {
                break;
            }
            before += set;
        }
        found
    }

    /// The rows set, ascending.
    pub(super) fn rows(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(index, word)| {
            note_reads(1);
            let mut bits = *word;
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                note_reads(1);
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                Some(index * 64 + bit)
            })
        })
    }

    /// The heap bytes it holds.
    pub(super) fn heap_bytes(&self) -> usize {
        self.words.capacity() * std::mem::size_of::<u64>()
    }
}

#[cfg(test)]
mod tests {
    use super::{Bitset, VECTOR_ROWS};

    /// A set shrunk to one row and set again up to many vectors of rows holds less than a vector
    /// of words past the words it uses, where doubling would hold up to as many again (#450).
    #[test]
    fn a_set_regrown_after_a_shrink_holds_less_than_a_vector_past_its_rows() {
        let vector_bytes = VECTOR_ROWS / 8;
        let mut bits = Bitset::default();
        for rows in [
            10 * VECTOR_ROWS + 1,
            5 * VECTOR_ROWS + 70,
            17 * VECTOR_ROWS - 3,
        ] {
            bits.set(0);
            for row in 1..rows {
                bits.set(row);
            }
            let used = rows.div_ceil(64) * 8;
            assert!(
                bits.heap_bytes() < used + vector_bytes,
                "{rows} rows: {} bytes for {used}",
                bits.heap_bytes()
            );
            for row in 1..rows {
                bits.clear(row);
            }
            bits.shrink();
            assert_eq!(bits.heap_bytes(), 8, "shrunk to row 0");
        }
    }

    #[test]
    fn rows_are_set_cleared_and_listed_in_order() {
        let mut bits = Bitset::default();
        assert!(bits.is_empty());
        for row in [65_535, 0, 63, 64, 130] {
            bits.set(row);
        }
        assert!(bits.get(64) && bits.get(65_535) && !bits.get(65));
        bits.clear(63);
        bits.clear(1_000_000);
        assert_eq!(bits.rows().collect::<Vec<_>>(), [0, 64, 130, 65_535]);
        bits.put(130, false);
        bits.put(3, true);
        assert_eq!(bits.rows().collect::<Vec<_>>(), [0, 3, 64, 65_535]);
    }

    #[test]
    fn rows_in_a_range_are_counted_across_words() {
        let mut bits = Bitset::default();
        for row in [0, 3, 63, 64, 127, 128, 200] {
            bits.set(row);
        }
        for (rows, expected) in [
            (0..0, 0),
            (0..1, 1),
            (1..3, 0),
            (3..4, 1),
            (0..64, 3),
            (63..65, 2),
            (64..128, 2),
            (0..201, 7),
            (129..200, 0),
            (200..100_000, 1),
            (1_000..2_000, 0),
        ] {
            assert_eq!(bits.count_in(rows.clone()), expected, "{rows:?}");
        }
    }
}
