//! Values by row of one row group, in a page per vector of rows.
//!
//! A row group's dense per-row structures (hot property values, edge ends)
//! are indexed by row. Held as one vector from the group's first row, the
//! slots of rows cleared between live rows stay allocated until the group
//! drops, and a rewrite that takes new ids allocates more. [`GroupRows`]
//! holds a page per vector of [`VECTOR_ROWS`] rows instead: a vector without
//! a page costs nothing, and [`GroupRows::free_pages`] gives back the pages of
//! vectors left without rows, wherever they are in the group.

use super::versions::VECTOR_ROWS;

/// The first row of the vector that holds `row`.
pub(super) const fn vector_start(row: usize) -> usize {
    row - row % VECTOR_ROWS
}

/// Whether a structure that holds rows from `first_row` on gives back the
/// rows below `head`, the group's first vector with a row in any version:
/// once at least one whole vector below it is dead (both are multiples of
/// [`VECTOR_ROWS`]), so the dead slots it keeps stay under one vector. The
/// trim copies the rows it keeps, at most a group's. Adjacency offsets are
/// held so.
pub(super) const fn trims(first_row: usize, head: usize) -> bool {
    head > first_row
}

/// Values by row of one row group, a page per vector of [`VECTOR_ROWS`]
/// rows: page `v` holds the rows of vector `v` from its first row up to the
/// highest row put in it, and an empty page holds none and costs nothing.
#[derive(Debug, Clone)]
pub(super) struct GroupRows<T> {
    pages: Vec<Vec<T>>,
    /// The heap bytes of the page list and the pages, kept as they change.
    bytes: usize,
}

impl<T> Default for GroupRows<T> {
    fn default() -> Self {
        Self {
            pages: Vec::new(),
            bytes: 0,
        }
    }
}

impl<T: Clone> GroupRows<T> {
    /// The value at `row`, `None` in a vector without a page or past the
    /// highest row put in its page.
    #[inline]
    pub(super) fn get(&self, row: usize) -> Option<&T> {
        self.pages.get(row / VECTOR_ROWS)?.get(row % VECTOR_ROWS)
    }

    /// The value at `row`, which it holds.
    #[inline]
    pub(super) fn at(&self, row: usize) -> &T {
        &self.pages[row / VECTOR_ROWS][row % VECTOR_ROWS]
    }

    /// The value at `row` to change, `None` where [`get`](Self::get) has
    /// none.
    #[inline]
    pub(super) fn get_mut(&mut self, row: usize) -> Option<&mut T> {
        self.pages
            .get_mut(row / VECTOR_ROWS)?
            .get_mut(row % VECTOR_ROWS)
    }

    /// Sets the value at `row`, filling the rows of its page between the
    /// highest one held and `row` with `filler`; the first put in a vector
    /// starts its page.
    pub(super) fn put(&mut self, row: usize, value: T, filler: T) {
        let (vector, at) = (row / VECTOR_ROWS, row % VECTOR_ROWS);
        if vector >= self.pages.len() {
            let before = self.list_bytes();
            self.pages.resize_with(vector + 1, Vec::new);
            self.bytes = self.bytes - before + self.list_bytes();
        }
        let page = &mut self.pages[vector];
        let before = page.capacity();
        if at >= page.len() {
            page.resize(at, filler);
            page.push(value);
        } else {
            page[at] = value;
        }
        self.bytes += (page.capacity() - before) * std::mem::size_of::<T>();
    }

    /// The pages held, ascending, each with the first row of its vector.
    pub(super) fn pages(&self) -> impl Iterator<Item = (usize, &[T])> + '_ {
        self.pages
            .iter()
            .enumerate()
            .filter(|(_, page)| !page.is_empty())
            .map(|(vector, page)| (vector * VECTOR_ROWS, page.as_slice()))
    }

    /// The values of `row`'s page from `row` on: empty in a vector without
    /// a page or past its highest row. A word of 64 rows never crosses a
    /// page ([`VECTOR_ROWS`] is a multiple of 64).
    #[inline]
    pub(super) fn run_from(&self, row: usize) -> &[T] {
        self.pages
            .get(row / VECTOR_ROWS)
            .and_then(|page| page.get(row % VECTOR_ROWS..))
            .unwrap_or(&[])
    }

    /// Frees the pages of the vectors `vectors` names, a bit per vector; a
    /// holder left without pages holds no page list either. Returns the heap
    /// bytes freed.
    pub(super) fn free_pages(&mut self, vectors: u32) -> usize {
        let before = self.bytes;
        let mut mask = vectors;
        while mask != 0 {
            let vector = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(page) = self.pages.get_mut(vector) {
                *page = Vec::new();
            }
        }
        while self.pages.last().is_some_and(Vec::is_empty) {
            self.pages.pop();
        }
        if self.pages.is_empty() {
            self.pages = Vec::new();
        }
        self.bytes = self.list_bytes()
            + self
                .pages
                .iter()
                .map(|page| page.capacity() * std::mem::size_of::<T>())
                .sum::<usize>();
        before - self.bytes
    }

    /// The heap bytes of the page list and the pages: their capacities,
    /// which is what the process holds.
    #[inline]
    pub(super) fn heap_bytes(&self) -> usize {
        self.bytes
    }

    /// The heap bytes of the page list alone.
    fn list_bytes(&self) -> usize {
        self.pages.capacity() * std::mem::size_of::<Vec<T>>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The heap bytes by a walk of the page list and every page.
    fn walked<T>(rows: &GroupRows<T>) -> usize {
        rows.pages.capacity() * std::mem::size_of::<Vec<T>>()
            + rows
                .pages
                .iter()
                .map(|page| page.capacity() * std::mem::size_of::<T>())
                .sum::<usize>()
    }

    #[test]
    fn an_empty_holder_has_nothing_and_costs_nothing() {
        let rows = GroupRows::<u64>::default();
        assert_eq!(rows.get(0), None);
        assert_eq!(rows.get(VECTOR_ROWS * 3), None);
        assert_eq!(rows.pages().count(), 0);
        assert_eq!(rows.run_from(0), &[] as &[u64]);
        assert_eq!(rows.heap_bytes(), 0);
    }

    #[test]
    fn a_put_starts_the_page_of_its_vector_alone() {
        let mut rows = GroupRows::default();
        let row = 3 * VECTOR_ROWS + 17;
        rows.put(row, 7_u64, 0);
        assert_eq!(rows.get(row), Some(&7));
        assert_eq!(rows.get(3 * VECTOR_ROWS), Some(&0), "a filler in its page");
        assert_eq!(rows.get(3 * VECTOR_ROWS - 1), None, "no page below");
        assert_eq!(rows.get(row + 1), None, "past its highest row");
        let pages: Vec<(usize, usize)> = rows
            .pages()
            .map(|(first, values)| (first, values.len()))
            .collect();
        assert_eq!(pages, [(3 * VECTOR_ROWS, 18)], "one page, of its vector");
        assert!(
            rows.heap_bytes() < VECTOR_ROWS * std::mem::size_of::<u64>(),
            "the vectors below hold nothing"
        );
        assert_eq!(rows.heap_bytes(), walked(&rows));
    }

    #[test]
    fn a_put_below_and_above_keeps_every_value_at_its_row() {
        let mut rows = GroupRows::default();
        rows.put(3 * VECTOR_ROWS + 1, 30_u32, 9);
        rows.put(VECTOR_ROWS + 5, 10, 9);
        assert_eq!(rows.get(VECTOR_ROWS + 5), Some(&10));
        assert_eq!(rows.get(3 * VECTOR_ROWS + 1), Some(&30), "kept at its row");
        assert_eq!(rows.get(VECTOR_ROWS), Some(&9));
        assert_eq!(rows.get(2 * VECTOR_ROWS + 100), None, "no page between");
        let firsts: Vec<usize> = rows.pages().map(|(first, _)| first).collect();
        assert_eq!(firsts, [VECTOR_ROWS, 3 * VECTOR_ROWS], "ascending");
        assert_eq!(rows.heap_bytes(), walked(&rows));
    }

    #[test]
    fn a_put_past_the_end_fills_and_a_put_inside_replaces() {
        let mut rows = GroupRows::default();
        rows.put(4, String::from("Alix"), String::new());
        rows.put(9, String::from("Gus"), String::new());
        rows.put(4, String::from("Vincent"), String::new());
        assert_eq!(rows.get(4).map(String::as_str), Some("Vincent"));
        assert_eq!(rows.get(7).map(String::as_str), Some(""));
        assert_eq!(rows.get(9).map(String::as_str), Some("Gus"));
        assert_eq!(rows.get(10), None);
        assert_eq!(*rows.at(9), "Gus");
    }

    #[test]
    fn get_mut_changes_the_row_it_names() {
        let mut rows = GroupRows::default();
        rows.put(VECTOR_ROWS + 2, 1_i64, 0);
        *rows.get_mut(VECTOR_ROWS + 2).unwrap() = 5;
        assert_eq!(rows.get(VECTOR_ROWS + 2), Some(&5));
        assert!(rows.get_mut(VECTOR_ROWS - 1).is_none());
        assert!(rows.get_mut(5 * VECTOR_ROWS).is_none());
    }

    #[test]
    fn a_run_reads_the_rest_of_its_page_and_never_crosses_one() {
        let mut rows = GroupRows::default();
        for row in 0..VECTOR_ROWS + 70 {
            rows.put(row, row, 0);
        }
        assert_eq!(rows.run_from(VECTOR_ROWS - 64).len(), 64, "the last word");
        assert_eq!(rows.run_from(VECTOR_ROWS - 64)[63], VECTOR_ROWS - 1);
        assert_eq!(rows.run_from(VECTOR_ROWS)[0], VECTOR_ROWS);
        assert_eq!(rows.run_from(VECTOR_ROWS + 64).len(), 6, "a short word");
        assert_eq!(rows.run_from(VECTOR_ROWS + 128), &[] as &[usize]);
        assert_eq!(rows.run_from(3 * VECTOR_ROWS), &[] as &[usize], "no page");
    }

    /// Freeing a vector between live ones gives its page back and keeps
    /// every other value; freeing every page empties the holder whole.
    #[test]
    fn a_free_gives_back_the_pages_it_names_anywhere_in_the_group() {
        let mut rows = GroupRows::default();
        for row in 0..4 * VECTOR_ROWS {
            rows.put(row, row as u64, 0);
        }
        let before = rows.heap_bytes();
        let freed = rows.free_pages(0b0110);
        assert_eq!(
            freed,
            2 * VECTOR_ROWS * std::mem::size_of::<u64>(),
            "two full pages"
        );
        assert_eq!(rows.heap_bytes(), before - freed);
        assert_eq!(rows.heap_bytes(), walked(&rows));
        for row in (0..VECTOR_ROWS).chain(3 * VECTOR_ROWS..4 * VECTOR_ROWS) {
            assert_eq!(rows.get(row), Some(&(row as u64)), "row {row} kept");
        }
        assert_eq!(rows.get(VECTOR_ROWS), None);
        assert_eq!(rows.get(3 * VECTOR_ROWS - 1), None);
        assert_eq!(rows.free_pages(0b0110), 0, "nothing left to free there");
        rows.put(2 * VECTOR_ROWS + 3, 7, 0);
        assert_eq!(rows.get(2 * VECTOR_ROWS + 3), Some(&7), "a late put");
        assert!(rows.free_pages(u32::MAX) > 0);
        assert_eq!(rows.heap_bytes(), 0, "an emptied holder costs nothing");
        assert_eq!(rows.pages().count(), 0);
    }

    #[test]
    fn freeing_the_last_pages_shortens_the_list() {
        let mut rows = GroupRows::default();
        rows.put(1, 1_u64, 0);
        rows.put(5 * VECTOR_ROWS, 2, 0);
        rows.free_pages(1 << 5);
        assert_eq!(rows.pages.len(), 1, "the trailing empty pages go");
        assert_eq!(rows.get(1), Some(&1));
        assert_eq!(rows.heap_bytes(), walked(&rows));
    }

    #[test]
    fn a_dead_head_trims_once_one_whole_vector_is_dead() {
        assert!(!trims(0, 0), "no dead head");
        assert!(
            trims(0, VECTOR_ROWS),
            "one dead vector, whatever lives above"
        );
        assert!(trims(VECTOR_ROWS, 3 * VECTOR_ROWS));
        assert!(
            !trims(2 * VECTOR_ROWS, 2 * VECTOR_ROWS),
            "the start is the head"
        );
    }

    #[test]
    fn heap_bytes_follow_the_capacities() {
        let mut rows = GroupRows::default();
        for row in [VECTOR_ROWS + 99, 7, 3 * VECTOR_ROWS, VECTOR_ROWS + 1000] {
            rows.put(row, 1_u64, 0);
            assert_eq!(rows.heap_bytes(), walked(&rows), "after a put at {row}");
        }
        assert!(rows.heap_bytes() >= 1001 * std::mem::size_of::<u64>());
    }
}
