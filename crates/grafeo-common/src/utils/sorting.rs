//! A stable sort for short lists that are sorted rarely, one copy for every type.

use std::cmp::Ordering;

/// Sorts `items` stably, as `slice::sort_by` does, with one shared sort of their positions.
///
/// `slice::sort_by` compiles its whole sort again for every element type, about 1 KB gzipped
/// each. This one adds only the comparison and the moves. For the names of a statement, catalog
/// lists and reports, not for rows.
pub fn sort_rarely_by<T>(items: &mut [T], mut compare: impl FnMut(&T, &T) -> Ordering) {
    if items.len() < 2 {
        return; // no list of positions for a statement's one warning
    }
    let mut order = sorted_positions(items.len(), &mut |a, b| compare(&items[a], &items[b]));
    // `order[k]` is where the item that belongs at `k` stands: follow each cycle once.
    for start in 0..order.len() {
        let mut at = start;
        while order[at] != start {
            let from = std::mem::replace(&mut order[at], at);
            items.swap(at, from);
            at = from;
        }
        order[at] = at;
    }
}

#[inline(never)]
fn sorted_positions(len: usize, compare: &mut dyn FnMut(usize, usize) -> Ordering) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    order.sort_by(|&a, &b| compare(a, b));
    order
}

#[cfg(test)]
mod tests {
    use super::sort_rarely_by;

    #[test]
    fn it_sorts_as_the_standard_stable_sort() {
        for len in 0..200_u32 {
            let mut items: Vec<(u32, u32)> = (0..len).map(|i| (i * 7919 % 13, i)).collect();
            let mut expected = items.clone();
            expected.sort_by_key(|item| item.0);
            sort_rarely_by(&mut items, |a, b| a.0.cmp(&b.0));
            assert_eq!(items, expected, "{len} items");
        }
    }
}
