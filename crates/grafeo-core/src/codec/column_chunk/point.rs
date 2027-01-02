//! Point reads over the bodies of already validated column chunks: the
//! integer, boolean, float and decimal bodies and the vector body (whose
//! vectors in one chunk all have the same number of components) by position,
//! a dictionary body by its code and entry, and a body of encoded values from
//! the nearest recorded start (see [`values_step`]).

use std::ops::Range;
use std::sync::{Arc, OnceLock};

use arcstr::ArcStr;
use bytes::Bytes;
use grafeo_common::storage::{decode_value, skip_value, value_end};
use grafeo_common::types::{Decimal, Value};
use grafeo_common::utils::error::Result;

use crate::execution::operators::value_utils::ValueKinds;
use crate::graph::lpg::CompareOp;
use crate::graph::rowgroup::{Bound, RangeWalk};
use crate::graph::traits::compare_for_range;

use super::{
    BitPackedInts, BitVector, ChunkCodec, ChunkHeader, FLAG_EPOCHS, FLAG_ZONE_MAP, HEADER_LEN,
    check_bitpacked, checked_header, corrupt, end_of, presence_words, read_bitmap_body,
    read_bitpacked_body, read_f32_vector_body, read_le_words_body, read_u32, read_zone_map_body,
    take,
};

/// About how many bytes of values a read of a body of encoded values skips
/// at most (see [`values_step`]).
const SKIPPED_BYTES: usize = 256;

/// The most values of a body of encoded values that share one recorded start.
const MOST_VALUES_PER_START: usize = 64;

/// How many values of a body of `count` encoded values in `bytes` bytes share
/// one recorded start: the fewest, a power of two, whose average size adds up
/// to [`SKIPPED_BYTES`], at most [`MOST_VALUES_PER_START`]. Large or nested
/// values get a start each, small ones one per 64, and the starts stay under
/// about 1.6% of the body.
fn values_step(count: usize, bytes: usize) -> usize {
    // Every value takes at least its tag byte, so `bytes` is not 0 for a value.
    SKIPPED_BYTES
        .saturating_mul(count)
        .div_ceil(bytes.max(1))
        .next_power_of_two()
        .clamp(1, MOST_VALUES_PER_START)
}

/// The share of its whole chunk, a 64th (about 1.6%), up to which a dictionary keeps a start for
/// every entry (see [`dict_step`]).
const DICT_STARTS_SHARE: usize = 64;

/// How many of a dictionary's `entry_count` entries share one recorded start: the fewest, a
/// power of two, whose starts take about a [`DICT_STARTS_SHARE`]th of the whole `chunk` at most,
/// codes included (the start of a last, shorter stretch can go one over), and never more than
/// the rule of [`values_step`] gives the entries (what `body`, the bytes after the entry count,
/// holds before the code count and the `count` codes). So a dictionary of few entries over many
/// rows keeps a start for every entry and a read steps over none, and one just past that bound
/// keeps a start for every other entry.
fn dict_step(entry_count: usize, count: usize, body: usize, chunk: usize) -> usize {
    let starts = entry_count
        .saturating_mul(std::mem::size_of::<usize>())
        .saturating_mul(DICT_STARTS_SHARE);
    values_step(
        entry_count,
        body.saturating_sub(count.saturating_mul(4).saturating_add(4)),
    )
    .min(starts.div_ceil(chunk.max(1)).next_power_of_two())
}

/// The dictionary entry `skip` entries after the one that starts at `start` in `data` (each
/// entry its u32 length, then its UTF-8): where it starts, and its UTF-8 bytes. One walk over the
/// slice, each length read in place.
fn dict_entry(data: &[u8], start: usize, skip: usize) -> Option<(usize, &[u8])> {
    let mut rest = data.get(start..)?;
    for _ in 0..skip {
        let (length, after) = rest.split_first_chunk::<4>()?;
        rest = after.get(u32::from_le_bytes(*length) as usize..)?;
    }
    #[cfg(test)]
    ENTRIES_SKIPPED.with(|skipped| skipped.set(skipped.get() + skip));
    let at = data.len() - rest.len();
    let (length, after) = rest.split_first_chunk::<4>()?;
    Some((at, after.get(..u32::from_le_bytes(*length) as usize)?))
}

#[cfg(test)]
thread_local! {
    /// How many dictionary entries reads stepped over on this thread, for the tests of a
    /// batch's walk.
    static ENTRIES_SKIPPED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Where a batch read is in one chunk's dictionary ([`PointView::get_in`]): the last entry it
/// built, so a code at or after that one walks on from there and not from the start of its
/// stretch, and the texts it built by code while the batch asks more rows than the dictionary
/// has entries. It lives as long as its batch, and what it keeps goes with it.
#[derive(Debug, Default)]
pub(crate) struct DictCursor {
    /// The code of the last entry built, where that entry starts and where the next one does.
    last: Option<(usize, usize, usize)>,
    /// The texts built, by code, each with the chunk it was built for.
    texts: Vec<(u64, Option<ArcStr>)>,
    /// The chunk read, counted over the batch: a text kept for another one is never read.
    chunk: u64,
    /// Whether this chunk's texts are kept.
    keep: bool,
}

impl DictCursor {
    /// Starts on `view`, a chunk of a batch that asks `rows` rows. Its texts are kept by code
    /// only when its dictionary has fewer entries than that, so a batch keeps at most one text
    /// per row it asks.
    pub(crate) fn start(&mut self, view: &PointView, rows: usize) {
        self.last = None;
        self.chunk += 1;
        let entry_count = view.dict_entry_count().unwrap_or(usize::MAX);
        self.keep = entry_count < rows;
        if self.keep && self.texts.len() < entry_count {
            self.texts.resize(entry_count, (0, None));
        }
    }
}

#[derive(Debug)]
enum Body {
    Packed(BitPackedInts),
    Bitmap(BitVector),
    Float64(Bytes),
    Int64(Bytes),
    Decimal64 {
        words: Bytes,
        scale: u8,
    },
    /// The components of every vector, `dimensions` little-endian `f32`s
    /// each, the vectors in row order.
    Vector {
        components: Bytes,
        dimensions: usize,
    },
    /// A dictionary: the codes, a little-endian u32 per value, and where every
    /// `step`th entry (its u32 length, then its UTF-8) starts in the chunk's
    /// bytes ([`dict_step`]).
    Dict {
        data: Bytes,
        entries: Box<[usize]>,
        step: usize,
        codes: Bytes,
    },
    /// Values of any kind, each as the value codec writes it: where every
    /// `step`th value starts in the chunk's bytes ([`values_step`]), the
    /// kinds of the values (a null has none), and the bound a thaw of the
    /// chunk would build, its witnesses the positions of the values.
    Values {
        data: Bytes,
        starts: Box<[usize]>,
        step: usize,
        kinds: ValueKinds,
        bound: Bound,
    },
}

#[cfg(test)]
thread_local! {
    /// How many values a read of a body of encoded values decoded and
    /// skipped on this thread, for the tests of its cost.
    static VALUES_READ: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

#[derive(Debug)]
struct Presence {
    words: Bytes,
    /// Number of present rows before each 64-row word, without a sentinel.
    before: Box<[u32]>,
}

/// A shared encoded body and, for sparse chunks, a small row-rank index.
///
/// This is not a replacement for the full column-chunk validator.
#[derive(Debug)]
pub(crate) struct PointView {
    row_count: u32,
    presence: Option<Presence>,
    body: Body,
}

/// The bits of `rows`, at most 64, whose key is among `targets`, sorted.
pub(crate) fn bits_among<T: Copy, K: Copy + Ord>(
    rows: &[T],
    targets: &[K],
    key: impl Fn(T) -> K,
) -> u64 {
    fn bits_where<T: Copy>(rows: &[T], test: impl Fn(T) -> bool) -> u64 {
        let mut bits = 0;
        for (bit, value) in rows.iter().enumerate() {
            bits |= u64::from(test(*value)) << bit;
        }
        bits
    }
    match targets {
        [] => 0,
        [target] => bits_where(rows, |value| key(value) == *target),
        _ => bits_where(rows, |value| targets.binary_search(&key(value)).is_ok()),
    }
}

/// `bits`, a bit per value in order, as a bit per row of the rows `present` names.
fn at_present_rows(mut bits: u64, present: u64) -> u64 {
    let mut rows = 0;
    let mut left = present;
    while bits != 0 && left != 0 {
        let row = left.isolate_lowest_one();
        if bits & 1 != 0 {
            rows |= row;
        }
        bits >>= 1;
        left &= left - 1;
    }
    rows
}

/// Reads the presence bitmap at `*pos`, moving `*pos` past it, and past the zone map and epochs
/// after it, to the body.
fn presence_up_to_body(
    data: &Bytes,
    header: &ChunkHeader,
    row_count: u32,
    pos: &mut usize,
) -> Result<Option<Presence>> {
    let presence = if header.sparse {
        let at = *pos;
        let words = take(data, pos, presence_words(row_count) * 8)
            .ok_or_else(|| corrupt(at, "truncated presence bitmap"))?;
        let mut before = Vec::with_capacity(presence_words(row_count));
        let mut marked = 0u32;
        for word in words.as_chunks::<8>().0 {
            before.push(marked);
            marked += u64::from_le_bytes(*word).count_ones();
        }
        let tail = row_count % 64;
        if tail != 0
            && words
                .as_chunks::<8>()
                .0
                .last()
                .is_some_and(|last| u64::from_le_bytes(*last) >> tail != 0)
        {
            return Err(corrupt(at, "presence bitmap marks a row past the chunk"));
        }
        if marked != header.value_count {
            return Err(corrupt(at, "presence bitmap disagrees with value count"));
        }
        Some(Presence {
            words,
            before: before.into_boxed_slice(),
        })
    } else {
        None
    };
    past_zone_map_and_epochs(data, header, pos)?;
    Ok(presence)
}

/// Moves `*pos`, just past the presence bitmap, past the zone map and epochs after it, to the body.
fn past_zone_map_and_epochs(data: &Bytes, header: &ChunkHeader, pos: &mut usize) -> Result<()> {
    if header.flags & FLAG_ZONE_MAP != 0 {
        let at = *pos;
        read_zone_map_body(header.codec, data, pos).map_err(|error| corrupt(at, error))?;
    }
    if header.flags & FLAG_EPOCHS != 0 {
        let at = *pos;
        let epochs = read_bitpacked_body(data, pos).map_err(|error| corrupt(at, error))?;
        check_bitpacked(&epochs, header.value_count as usize)
            .map_err(|error| corrupt(at, error))?;
    }
    Ok(())
}

/// What a [`PointView`] of these bytes holds on the heap besides the bytes it shares, as
/// [`PointView::index_heap_bytes`] gives it once built: read from the counts of the layout, with
/// no value or entry walked.
fn index_heap_bytes_of(data: &Bytes, codec: u8, row_count: u32) -> Result<usize> {
    let header = checked_header(data, codec, row_count)?;
    let mut pos = HEADER_LEN;
    let ranks = if header.sparse {
        let words = presence_words(row_count);
        pos = pos.saturating_add(words * 8);
        words * std::mem::size_of::<u32>()
    } else {
        0
    };
    past_zone_map_and_epochs(data, &header, &mut pos)?;
    let at = pos;
    let count = header.value_count as usize;
    let starts = match header.codec {
        ChunkCodec::Dict => {
            let entries = read_u32(data, &mut pos).map_err(|error| corrupt(at, error))? as usize;
            entries.div_ceil(dict_step(
                entries,
                count,
                data.len().saturating_sub(pos),
                data.len(),
            ))
        }
        ChunkCodec::Values => {
            // The values follow their u32 count.
            count.div_ceil(values_step(count, data.len().saturating_sub(pos + 4)))
        }
        _ => 0,
    };
    Ok(ranks + starts * std::mem::size_of::<usize>())
}

/// A chunk's [`PointView`]. A dense chunk of fixed-size values builds it at its load, where it
/// reads the header and shares the body; a dictionary, a body of encoded values or a sparse chunk
/// builds it at its first read, so an open or a load walks none of their entries or presence
/// words. What a view holds once built is known from the start, so the account counts the same
/// before and after a read builds it.
#[derive(Debug)]
pub(crate) enum LazyPointView {
    /// Built at the load: a read finds it without a check.
    Built(PointView),
    /// Built at the first read.
    Lazy {
        view: OnceLock<PointView>,
        /// [`PointView::index_heap_bytes`] of the view to come.
        index_bytes: usize,
    },
}

impl LazyPointView {
    /// The view of `data`, a chunk its load or its encoder checked: built now for a dense chunk
    /// of fixed-size values, to come for the others.
    ///
    /// # Errors
    ///
    /// Returns corruption when the counts of the layout cannot be read.
    pub(crate) fn new(data: &Bytes, codec: u8, row_count: u32) -> Result<Self> {
        let header = checked_header(data, codec, row_count)?;
        let fixed_size = matches!(
            header.codec,
            ChunkCodec::BitPacked
                | ChunkCodec::Bitmap
                | ChunkCodec::Float64
                | ChunkCodec::RawI64
                | ChunkCodec::Decimal64
                | ChunkCodec::Float32Vector
        );
        Ok(if fixed_size && !header.sparse {
            Self::Built(PointView::from_validated(data, codec, row_count)?)
        } else {
            Self::Lazy {
                view: OnceLock::new(),
                index_bytes: index_heap_bytes_of(data, codec, row_count)?,
            }
        })
    }

    /// [`heap_bytes`](Self::heap_bytes) of the view of `data` (a checked chunk), read from the
    /// counts of its layout, with no view built.
    ///
    /// # Errors
    ///
    /// Returns corruption when the counts of the layout cannot be read.
    pub(crate) fn heap_bytes_of(data: &Bytes, codec: u8, row_count: u32) -> Result<usize> {
        Ok(std::mem::size_of::<Self>() + index_heap_bytes_of(data, codec, row_count)?)
    }

    /// The heap bytes it holds with its view, built or not, besides the bytes the view shares.
    pub(crate) fn heap_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + match self {
                Self::Built(view) => view.index_heap_bytes(),
                Self::Lazy { index_bytes, .. } => *index_bytes,
            }
    }

    /// The view of `data`, the bytes it was made for, built at the first call if the load did
    /// not build it.
    ///
    /// # Panics
    ///
    /// When the bytes build no view, which a chunk its load decoded or its encoder wrote does.
    #[inline]
    pub(crate) fn get(&self, data: &Bytes, codec: u8, row_count: u32) -> &PointView {
        match self {
            Self::Built(view) => view,
            Self::Lazy { view, index_bytes } => view.get_or_init(|| {
                let view = PointView::from_validated(data, codec, row_count)
                    .expect("a chunk its load or its encoder checked builds a point view");
                debug_assert_eq!(view.index_heap_bytes(), *index_bytes);
                view
            }),
        }
    }
}

/// The rows of word `word` of a chunk of `row_count` rows that have a value.
fn present_in_word(presence: Option<&Presence>, row_count: u32, word: usize) -> u64 {
    match presence {
        Some(presence) => presence
            .words
            .as_chunks::<8>()
            .0
            .get(word)
            .map_or(0, |bits| u64::from_le_bytes(*bits)),
        None => {
            let rows = (row_count as usize).saturating_sub(word * 64);
            if rows >= 64 {
                u64::MAX
            } else {
                (1 << rows) - 1
            }
        }
    }
}

/// Calls `found` with the offset of each row `scope` names (by the word of rows) whose value's key
/// is among `targets`, comparing only words with such a row; returns how many rows it compared.
fn find_values<T: Copy, K: Copy + Ord>(
    presence: Option<&Presence>,
    row_count: u32,
    values: &[T],
    targets: &[K],
    key: impl Fn(T) -> K,
    scope: impl Fn(usize) -> u64,
    mut found: impl FnMut(u32),
) -> usize {
    let mut compared = 0;
    let mut at = 0;
    for (word, first) in (0..presence_words(row_count)).zip((0_u32..).step_by(64)) {
        let present = present_in_word(presence, row_count, word);
        let count = present.count_ones() as usize;
        let asked = scope(word) & present;
        if asked != 0 {
            compared += asked.count_ones() as usize;
            let rows = values.get(at..at + count).unwrap_or_default();
            let mut hits = bits_among(rows, targets, &key);
            if presence.is_some() {
                hits = at_present_rows(hits, present);
            }
            hits &= asked;
            while hits != 0 {
                let bit = hits.trailing_zeros();
                hits &= hits - 1;
                found(first + bit);
            }
        }
        at += count;
    }
    compared
}

impl PointView {
    /// Builds a view after `decode_column_chunk_bytes` has successfully
    /// validated these exact bytes against this codec and row count (or
    /// over bytes equal to what `encode_column_chunk` wrote, which decode).
    ///
    /// The full decode remains mandatory: it checks value ranges, zone-map
    /// agreement and epoch contents. This constructor only reads the layout
    /// needed by point access and checks its structural bounds: a body of
    /// encoded values is walked once, each value skipped as the value codec
    /// reads it.
    ///
    /// # Errors
    ///
    /// Returns corruption when the supplied layout contradicts its header
    /// or does not fit the bytes. This does not perform full validation.
    pub(crate) fn from_validated(data: &Bytes, codec: u8, row_count: u32) -> Result<Self> {
        let header = checked_header(data, codec, row_count)?;
        let mut pos = HEADER_LEN;
        let presence = presence_up_to_body(data, &header, row_count, &mut pos)?;
        let count = header.value_count as usize;
        let at = pos;
        let body = match header.codec {
            ChunkCodec::BitPacked => {
                let packed =
                    read_bitpacked_body(data, &mut pos).map_err(|error| corrupt(at, error))?;
                check_bitpacked(&packed, count).map_err(|error| corrupt(at, error))?;
                Body::Packed(packed)
            }
            ChunkCodec::Bitmap => {
                let bits = read_bitmap_body(data, &mut pos).map_err(|error| corrupt(at, error))?;
                if bits.len() != count || bits.word_count() != count.div_ceil(64) {
                    return Err(corrupt(at, "bitmap body disagrees with value count"));
                }
                Body::Bitmap(bits)
            }
            ChunkCodec::Float64 | ChunkCodec::RawI64 | ChunkCodec::Decimal64 => {
                let scale = if header.codec == ChunkCodec::Decimal64 {
                    let scale = *data
                        .get(pos)
                        .ok_or_else(|| corrupt(pos, "truncated decimal scale"))?;
                    pos += 1;
                    Decimal::new(0, scale).map_err(|error| corrupt(at, error))?;
                    scale
                } else {
                    0
                };
                let words =
                    read_le_words_body(data, &mut pos).map_err(|error| corrupt(at, error))?;
                if words.len() / 8 != count {
                    return Err(corrupt(at, "fixed-size body disagrees with value count"));
                }
                match header.codec {
                    ChunkCodec::Float64 => Body::Float64(words),
                    ChunkCodec::RawI64 => Body::Int64(words),
                    _ => Body::Decimal64 { words, scale },
                }
            }
            ChunkCodec::Float32Vector => {
                let (dimensions, components) =
                    read_f32_vector_body(data, &mut pos).map_err(|error| corrupt(at, error))?;
                let dimensions = usize::from(dimensions);
                if dimensions == 0
                    || count
                        .checked_mul(dimensions)
                        .and_then(|components| components.checked_mul(4))
                        != Some(components.len())
                {
                    return Err(corrupt(at, "vector body disagrees with value count"));
                }
                Body::Vector {
                    components,
                    dimensions,
                }
            }
            ChunkCodec::Dict => {
                let bad = |error: &'static str| corrupt(at, error);
                let entry_count = read_u32(data, &mut pos).map_err(bad)? as usize;
                let step = dict_step(
                    entry_count,
                    count,
                    data.len().saturating_sub(pos),
                    data.len(),
                );
                // Every entry takes at least its 4-byte length.
                let mut entries = Vec::with_capacity(
                    entry_count
                        .min(data.len().saturating_sub(pos) / 4)
                        .div_ceil(step),
                );
                for entry in 0..entry_count {
                    if entry % step == 0 {
                        entries.push(pos);
                    }
                    let length = read_u32(data, &mut pos).map_err(bad)? as usize;
                    pos = end_of(data, pos, length)
                        .ok_or_else(|| bad("truncated dictionary entry"))?;
                }
                if read_u32(data, &mut pos).map_err(bad)? as usize != count {
                    return Err(bad("dictionary codes disagree with value count"));
                }
                let codes = count
                    .checked_mul(4)
                    .and_then(|length| take(data, &mut pos, length))
                    .ok_or_else(|| bad("truncated dictionary codes"))?;
                Body::Dict {
                    data: data.clone(),
                    entries: entries.into_boxed_slice(),
                    step,
                    codes,
                }
            }
            ChunkCodec::Values => {
                if read_u32(data, &mut pos).map_err(|error| corrupt(at, error))? as usize != count {
                    return Err(corrupt(at, "encoded values disagree with value count"));
                }
                // The values run to the end of the chunk (checked below).
                let step = values_step(count, data.len().saturating_sub(pos));
                let mut starts = Vec::with_capacity(count.div_ceil(step));
                // The value tags seen: one value of each is decoded for its kind.
                let (mut tags, mut kinds) = (0_u32, ValueKinds::default());
                // The bound widens as a thawed column's would, until values do
                // not order.
                let mut walk = RangeWalk::default();
                for index in 0..count {
                    if index % step == 0 {
                        starts.push(pos);
                    }
                    let start = pos;
                    pos = value_end(data, pos).map_err(|error| corrupt(start, error))?;
                    // A tag past the set's bits is read as new each time.
                    let tag = 1_u32.checked_shl(u32::from(data[start]));
                    let new_kind = tag.is_none_or(|tag| tags & tag == 0);
                    if !new_kind && walk.bound() == Bound::Any {
                        continue;
                    }
                    let value = decode_value(data, &mut start.clone())
                        .map_err(|error| corrupt(start, error))?;
                    if new_kind {
                        tags |= tag.unwrap_or(0);
                        kinds = kinds.union(ValueKinds::of(&value));
                    }
                    walk.take(start, value, compare_for_range);
                }
                Body::Values {
                    data: data.clone(),
                    starts: starts.into_boxed_slice(),
                    step,
                    kinds,
                    bound: walk.bound(),
                }
            }
        };
        if pos != data.len() {
            return Err(corrupt(pos, "bytes after the end of the values"));
        }
        Ok(Self {
            row_count,
            presence,
            body,
        })
    }

    /// Whether the row at offset `row` has a value, read from the presence
    /// bits alone; offsets outside the chunk have none.
    pub(crate) fn has(&self, row: u32) -> bool {
        self.index_of(row).is_some()
    }

    /// The index among the values of the row at offset `row`, when it has
    /// one.
    fn index_of(&self, row: u32) -> Option<usize> {
        if row >= self.row_count {
            return None;
        }
        Some(match &self.presence {
            None => row as usize,
            Some(presence) => {
                let word_index = row as usize / 64;
                let word = u64::from_le_bytes(*presence.words.as_chunks::<8>().0.get(word_index)?);
                let bit = 1u64 << (row % 64);
                if word & bit == 0 {
                    return None;
                }
                (presence.before.get(word_index)? + (word & (bit - 1)).count_ones()) as usize
            }
        })
    }

    /// How many rows compared in place, or decoded for a body with no such compare, cost what one
    /// read of [`get`](Self::get) does, as measured: a read of fewer rows than the chunk's over
    /// this goes through `get`. The other bodies have no measure of their own.
    pub(crate) fn rows_per_point_read(&self) -> usize {
        match (&self.body, &self.presence) {
            (Body::Packed(_) | Body::Int64(_), None) => 6,
            (Body::Packed(_) | Body::Int64(_), Some(_)) => 10,
            (Body::Float64(_), _) => 20,
            // Not measured: a read skips half a step on average and decodes one
            // value, where a whole decode costs one a row.
            (Body::Values { step, .. }, _) => step / 2 + 1,
            _ => 16,
        }
    }

    /// Reads a row offset; absent rows and offsets outside the chunk return `None`.
    #[inline]
    pub(crate) fn get(&self, row: u32) -> Option<Value> {
        let index = self.index_of(row)?;
        let word = |bytes: &Bytes| bytes.as_chunks::<8>().0.get(index).copied();
        match &self.body {
            Body::Packed(packed) => i64::try_from(packed.get(index)?).ok().map(Value::Int64),
            Body::Bitmap(bits) => bits.get(index).map(Value::Bool),
            Body::Float64(bytes) => Some(Value::Float64(f64::from_le_bytes(word(bytes)?))),
            Body::Int64(bytes) => Some(Value::Int64(i64::from_le_bytes(word(bytes)?))),
            Body::Decimal64 { words, scale } => {
                Decimal::new(i128::from(i64::from_le_bytes(word(words)?)), *scale)
                    .ok()
                    .map(Value::Decimal)
            }
            Body::Vector {
                components,
                dimensions,
            } => {
                let width = dimensions * 4;
                let start = index.checked_mul(width)?;
                let vector: Arc<[f32]> = components
                    .get(start..start.checked_add(width)?)?
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|component| f32::from_le_bytes(*component))
                    .collect();
                Some(Value::Vector(vector))
            }
            Body::Dict {
                data,
                entries,
                step,
                codes,
            } => {
                let code = u32::from_le_bytes(*codes.as_chunks::<4>().0.get(index)?) as usize;
                let (_, entry) = dict_entry(data, *entries.get(code / step)?, code % step)?;
                Some(Value::String(ArcStr::from(
                    std::str::from_utf8(entry).ok()?,
                )))
            }
            Body::Values {
                data, starts, step, ..
            } => {
                let mut pos = *starts.get(index / step)?;
                let skips = index % step;
                for _ in 0..skips {
                    // The build checked every value; a skip reads only tags and lengths.
                    pos = skip_value(data, pos)?;
                }
                #[cfg(test)]
                VALUES_READ.with(|read| {
                    let (decoded, skipped) = read.get();
                    read.set((decoded + 1, skipped + skips));
                });
                decode_value(data, &mut pos).ok()
            }
        }
    }

    /// [`get`](Self::get) for a batch that reads this chunk's rows one after the other, with
    /// `cursor` started on this view: a dictionary's code at or after the last one built walks on
    /// from there, and a text kept for its code is shared, not built again. Another body reads as
    /// `get` does.
    #[inline]
    pub(crate) fn get_in(&self, row: u32, cursor: &mut DictCursor) -> Option<Value> {
        let Body::Dict {
            data,
            entries,
            step,
            codes,
        } = &self.body
        else {
            return self.get(row);
        };
        let index = self.index_of(row)?;
        let code = u32::from_le_bytes(*codes.as_chunks::<4>().0.get(index)?) as usize;
        if cursor.keep
            && let Some((chunk, Some(text))) = cursor.texts.get(code)
            && *chunk == cursor.chunk
        {
            return Some(Value::String(text.clone()));
        }
        let (start, skip) = match cursor.last {
            Some((last, start, _)) if code == last => (start, 0),
            // From the entry after the last one when that is no farther than its stretch's start.
            Some((last, _, next)) if code > last && code - last - 1 <= code % step => {
                (next, code - last - 1)
            }
            _ => (*entries.get(code / step)?, code % step),
        };
        let (start, entry) = dict_entry(data, start, skip)?;
        cursor.last = Some((code, start, start + 4 + entry.len()));
        let text = ArcStr::from(std::str::from_utf8(entry).ok()?);
        if cursor.keep
            && let Some(slot) = cursor.texts.get_mut(code)
        {
            *slot = (cursor.chunk, Some(text.clone()));
        }
        Some(Value::String(text))
    }

    /// How many entries its dictionary has; `None` for another body. The build records the
    /// first entry's start right after the count, so the count is the u32 before it.
    fn dict_entry_count(&self) -> Option<usize> {
        let Body::Dict { data, entries, .. } = &self.body else {
            return None;
        };
        let Some(&first) = entries.first() else {
            return Some(0);
        };
        let count = data.get(first.checked_sub(4)?..first)?.first_chunk::<4>()?;
        Some(u32::from_le_bytes(*count) as usize)
    }

    /// Finds the rows of `scope` (by the word of rows) holding one of `integers` or of the bits
    /// `floats`, both sorted, with no `Value` built, calling `found` with each one's offset;
    /// returns how many rows it compared, or `None` for a body of another kind.
    pub(crate) fn find_numbers(
        &self,
        integers: &[i64],
        floats: &[u64],
        scope: impl Fn(usize) -> u64,
        found: impl FnMut(u32),
    ) -> Option<usize> {
        let presence = self.presence.as_ref();
        let rows = self.row_count;
        match &self.body {
            Body::Int64(words) => Some(find_values(
                presence,
                rows,
                words.as_chunks::<8>().0,
                integers,
                i64::from_le_bytes,
                scope,
                found,
            )),
            Body::Float64(words) => Some(find_values(
                presence,
                rows,
                words.as_chunks::<8>().0,
                floats,
                u64::from_le_bytes,
                scope,
                found,
            )),
            Body::Packed(packed) => {
                // A packed value is not negative, nor past the largest `Int64` (the load's check).
                let targets: Vec<u64> = integers
                    .iter()
                    .filter_map(|target| u64::try_from(*target).ok())
                    .collect();
                let scoped = (0..presence_words(rows)).any(|word| scope(word) != 0);
                if targets.is_empty() || !scoped {
                    return Some(0);
                }
                Some(find_values(
                    presence,
                    rows,
                    &packed.unpack(),
                    &targets,
                    |value| value,
                    scope,
                    found,
                ))
            }
            _ => None,
        }
    }

    /// Finds the rows of `rows` and of `scope` (by the word of rows) whose value `finds` takes, given
    /// the body's bytes and where the value starts in them, calling `found` with each one's offset;
    /// returns how many rows it compared, or `None` for a body other than encoded values. Values
    /// are skipped to, from the nearest recorded start, and built only if `finds` builds them.
    pub(crate) fn find_in_values(
        &self,
        rows: Range<u32>,
        scope: impl Fn(usize) -> u64,
        mut finds: impl FnMut(&[u8], usize) -> bool,
        mut found: impl FnMut(u32),
    ) -> Option<usize> {
        let Body::Values {
            data, starts, step, ..
        } = &self.body
        else {
            return None;
        };
        let (from, to) = (rows.start, rows.end.min(self.row_count));
        let mut compared = 0;
        // The value `at` starts at `pos`; none read yet.
        let (mut at, mut pos) = (usize::MAX, 0);
        for (word, first) in
            (from as usize / 64..(to as usize).div_ceil(64)).zip((from / 64 * 64..).step_by(64))
        {
            let mut asked =
                scope(word) & present_in_word(self.presence.as_ref(), self.row_count, word);
            while asked != 0 {
                let row = first + asked.trailing_zeros();
                asked &= asked - 1;
                let Some(index) = (from..to)
                    .contains(&row)
                    .then(|| self.index_of(row))
                    .flatten()
                else {
                    continue;
                };
                if at > index || index / step > at / step {
                    let Some(start) = starts.get(index / step) else {
                        break;
                    };
                    (at, pos) = (index / step * step, *start);
                }
                while at < index {
                    let Some(end) = skip_value(data, pos) else {
                        return Some(compared);
                    };
                    (at, pos) = (at + 1, end);
                }
                compared += 1;
                if finds(data, pos) {
                    found(row);
                }
            }
        }
        Some(compared)
    }

    /// The kinds of a body of encoded values (a null has none), `None` for
    /// any other body.
    pub(crate) fn value_kinds(&self) -> Option<ValueKinds> {
        match &self.body {
            Body::Values { kinds, .. } => Some(*kinds),
            _ => None,
        }
    }

    /// Whether a value of a body of encoded values may meet `value` by `op`,
    /// by its bound as a thawed column's answers; any other body may.
    pub(crate) fn might_match(&self, op: CompareOp, value: &Value) -> bool {
        match &self.body {
            Body::Values { data, bound, .. } => bound.might_match(op, |witness| {
                let extreme = decode_value(data, &mut witness.clone()).ok()?;
                compare_for_range(value, &extreme)
            }),
            _ => true,
        }
    }

    /// Owned index bytes, excluding shared encoded backing and inline fields:
    /// the rank index of a sparse chunk (at most 4 KiB) and the recorded starts
    /// of a dictionary's entries and of a body of encoded values.
    pub(crate) fn index_heap_bytes(&self) -> usize {
        let ranks = self
            .presence
            .as_ref()
            .map_or(0, |presence| std::mem::size_of_val(&*presence.before));
        let starts = match &self.body {
            Body::Dict { entries, .. } => std::mem::size_of_val(&**entries),
            Body::Values { starts, .. } => std::mem::size_of_val(&**starts),
            _ => 0,
        };
        ranks + starts
    }
}

/// A dictionary chunk, already validated, read in place: its entries are asked once, with no string
/// built, and its codes compared with those of the entries found.
#[derive(Debug)]
pub(crate) struct DictView {
    row_count: u32,
    presence: Option<Presence>,
    /// The codes, a little-endian u32 per value.
    codes: Bytes,
    /// The codes of the entries found, ascending.
    found: Vec<u32>,
}

impl DictView {
    /// The view of a chunk `decode_column_chunk_bytes` has validated, asking `finds` of each of its
    /// entries, by its UTF-8 bytes; `None` for another codec.
    ///
    /// # Errors
    ///
    /// Returns corruption when the layout contradicts the header or does not fit the bytes.
    pub(crate) fn read_validated(
        data: &Bytes,
        codec: u8,
        row_count: u32,
        mut finds: impl FnMut(&[u8]) -> bool,
    ) -> Result<Option<Self>> {
        let header = checked_header(data, codec, row_count)?;
        if header.codec != ChunkCodec::Dict {
            return Ok(None);
        }
        let mut pos = HEADER_LEN;
        let presence = presence_up_to_body(data, &header, row_count, &mut pos)?;
        let at = pos;
        let bad = |error: &'static str| corrupt(at, error);
        let count = read_u32(data, &mut pos).map_err(bad)?;
        let mut found = Vec::new();
        // A walk over every entry to reach the codes, so a test per entry is what it costs.
        let mut rest = data.get(pos..).unwrap_or_default();
        for code in 0..count {
            let (length, after) = rest
                .split_first_chunk::<4>()
                .ok_or_else(|| bad("truncated dictionary entry"))?;
            let (entry, after) = after
                .split_at_checked(u32::from_le_bytes(*length) as usize)
                .ok_or_else(|| bad("truncated dictionary entry"))?;
            rest = after;
            if finds(entry) {
                found.push(code);
            }
        }
        pos = data.len() - rest.len();
        let codes_count = read_u32(data, &mut pos).map_err(bad)? as usize;
        if codes_count != header.value_count as usize {
            return Err(bad("dictionary codes disagree with value count"));
        }
        let codes = take(data, &mut pos, codes_count * 4)
            .ok_or_else(|| bad("truncated dictionary codes"))?;
        Ok(Some(Self {
            row_count,
            presence,
            codes,
            found,
        }))
    }

    /// Whether no entry was found, so no row can be.
    pub(crate) fn finds_nothing(&self) -> bool {
        self.found.is_empty()
    }

    /// Calls `found` with the offset of each row of `scope` (by the word of rows) whose entry was
    /// found; returns how many rows it compared.
    pub(crate) fn find_codes(&self, scope: impl Fn(usize) -> u64, found: impl FnMut(u32)) -> usize {
        find_values(
            self.presence.as_ref(),
            self.row_count,
            self.codes.as_chunks::<4>().0,
            &self.found,
            u32::from_le_bytes,
            scope,
            found,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::column_chunk::{decode_column_chunk_bytes, encode_column_chunk};

    fn parity(rows: u32, values: &[(u32, Value)], epochs: Option<&[u64]>) -> PointView {
        let (codec, encoded) = encode_column_chunk(rows, values, epochs).unwrap();
        let data = Bytes::from(encoded);
        let decoded = decode_column_chunk_bytes(&data, codec.to_byte(), rows).unwrap();
        let view = PointView::from_validated(&data, codec.to_byte(), rows).unwrap();
        // The counts give what the built view holds.
        assert_eq!(
            index_heap_bytes_of(&data, codec.to_byte(), rows).unwrap(),
            view.index_heap_bytes()
        );
        // The view owns shared backing even after the input handle is dropped.
        drop(data);
        let mut expected = decoded.values.iter().peekable();
        for row in 0..rows {
            let want = if expected.peek().is_some_and(|(offset, _)| *offset == row) {
                expected.next().map(|(_, value)| value.clone())
            } else {
                None
            };
            match (view.get(row), want) {
                (Some(Value::Float64(actual)), Some(Value::Float64(expected))) => {
                    assert_eq!(actual.to_bits(), expected.to_bits(), "row {row}");
                }
                (Some(Value::Decimal(actual)), Some(Value::Decimal(expected))) => {
                    assert_eq!(actual.mantissa(), expected.mantissa(), "row {row}");
                    assert_eq!(actual.scale(), expected.scale(), "row {row}");
                }
                (Some(Value::Vector(actual)), Some(Value::Vector(expected))) => {
                    let bits =
                        |vector: &[f32]| vector.iter().map(|c| c.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&actual), bits(&expected), "row {row}");
                }
                (actual, expected) => assert_eq!(actual, expected, "row {row}"),
            }
        }
        assert_eq!(view.get(rows), None);
        assert_eq!(view.get(u32::MAX), None);
        for row in 0..rows {
            assert_eq!(view.has(row), view.get(row).is_some(), "row {row}");
        }
        assert!(!view.has(rows) && !view.has(u32::MAX));
        view
    }

    #[test]
    fn point_sparse_word_boundaries_and_epoch_offsets() {
        let values: Vec<_> = [0, 1, 62, 63, 64, 65, 127, 128, 65_534, 65_535]
            .into_iter()
            .map(|row| (row, Value::Int64(i64::from(row))))
            .collect();
        let epochs: Vec<_> = (0..values.len()).map(|i| i as u64 + 1).collect();
        let view = parity(65_536, &values, Some(&epochs));
        assert_eq!(view.index_heap_bytes(), 4_096);
    }

    #[test]
    fn point_fixed_codecs_match_full_decoder() {
        let cases = [
            vec![Value::Int64(0), Value::Int64(i64::MAX)],
            vec![Value::Int64(i64::MIN), Value::Int64(-1)],
            vec![Value::Bool(false), Value::Bool(true)],
            vec![Value::Float64(-0.0), Value::Float64(0.0)],
            vec![
                Value::Float64(f64::from_bits(0x7ff8_0000_0000_0123)),
                Value::Float64(f64::NEG_INFINITY),
            ],
            vec![
                Value::Decimal(Decimal::new(i128::from(i64::MIN), 17).unwrap()),
                Value::Decimal(Decimal::new(i128::from(i64::MAX), 17).unwrap()),
            ],
        ];
        for values in cases {
            let dense = [(0, values[0].clone()), (1, values[1].clone())];
            assert_eq!(parity(2, &dense, None).index_heap_bytes(), 0);
            let sparse = [(63, values[0].clone()), (65, values[1].clone())];
            assert_eq!(parity(67, &sparse, Some(&[0, 128])).index_heap_bytes(), 8);
        }
        assert_eq!(
            parity(1, &[(0, Value::Int64(0))], None).index_heap_bytes(),
            0
        );
    }

    #[test]
    fn point_random_sparse_rows_match_full_decoder() {
        let mut seed = 17u64;
        let mut values = Vec::new();
        for row in 0..1_025 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            if seed & 3 != 0 {
                values.push((row, Value::Int64(i64::try_from(seed >> 1).unwrap())));
            }
        }
        parity(1_025, &values, None);
    }

    /// A dense chunk of fixed-size values builds its view at load, so its first read builds
    /// nothing; a dictionary, values of several kinds and sparse chunks wait for their first
    /// read, so a load walks no entry. Built at load or not, the view reads every row as one
    /// built at its read does, and counts the same heap before and after that read.
    #[test]
    fn dense_fixed_size_chunks_build_their_view_at_load() {
        let all = |rows: u32, value: &dyn Fn(u32) -> Value| rows_of(rows, |_| true, value);
        let every_third =
            |rows: u32, value: &dyn Fn(u32) -> Value| rows_of(rows, |row| row % 3 == 0, value);
        let decimal = |row: u32| Value::Decimal(Decimal::new(i128::from(row) * 7, 2).unwrap());
        let names = ["Gilfoyle", "Dinesh", "Jared"];
        let cases: [(&str, u32, Vec<(u32, Value)>, ChunkCodec, bool); 10] = [
            (
                "packed",
                300,
                all(300, &|row| Value::Int64(i64::from(row))),
                ChunkCodec::BitPacked,
                true,
            ),
            (
                "raw",
                2,
                vec![(0, Value::Int64(i64::MIN)), (1, Value::Int64(i64::MAX))],
                ChunkCodec::RawI64,
                true,
            ),
            (
                "float",
                300,
                all(300, &|row| Value::Float64(f64::from(row) / 3.0)),
                ChunkCodec::Float64,
                true,
            ),
            (
                "bool",
                300,
                all(300, &|row| Value::Bool(row % 5 == 0)),
                ChunkCodec::Bitmap,
                true,
            ),
            (
                "decimal",
                300,
                all(300, &decimal),
                ChunkCodec::Decimal64,
                true,
            ),
            (
                "vector",
                300,
                all(300, &|row| {
                    vector(&[f32::from(u16::try_from(row).unwrap()), -1.0])
                }),
                ChunkCodec::Float32Vector,
                true,
            ),
            (
                "dict",
                300,
                all(300, &|row| Value::from(names[row as usize % 3])),
                ChunkCodec::Dict,
                false,
            ),
            (
                "values",
                300,
                all(300, &|row| {
                    if row % 2 == 0 {
                        Value::Int64(i64::from(row))
                    } else {
                        Value::from(format!("Hooli {row}").as_str())
                    }
                }),
                ChunkCodec::Values,
                false,
            ),
            (
                "sparse packed",
                300,
                every_third(300, &|row| Value::Int64(i64::from(row))),
                ChunkCodec::BitPacked,
                false,
            ),
            (
                "sparse float",
                300,
                every_third(300, &|row| Value::Float64(f64::from(row))),
                ChunkCodec::Float64,
                false,
            ),
        ];
        for (name, rows, values, codec, at_load) in cases {
            let (chosen, encoded) = encode_column_chunk(rows, &values, None).unwrap();
            assert_eq!(chosen, codec, "{name}");
            let data = Bytes::from(encoded);
            let lazy = LazyPointView::new(&data, codec.to_byte(), rows).unwrap();
            assert_eq!(matches!(lazy, LazyPointView::Built(_)), at_load, "{name}");
            let counted = lazy.heap_bytes();
            assert_eq!(
                LazyPointView::heap_bytes_of(&data, codec.to_byte(), rows).unwrap(),
                counted,
                "{name}: counted without a view"
            );
            let built = PointView::from_validated(&data, codec.to_byte(), rows).unwrap();
            let view = lazy.get(&data, codec.to_byte(), rows);
            for row in 0..=rows {
                assert_eq!(view.get(row), built.get(row), "{name}: row {row}");
            }
            assert_eq!(lazy.heap_bytes(), counted, "{name}: counted as built");
        }
    }

    fn vector(components: &[f32]) -> Value {
        Value::Vector(components.into())
    }

    /// A vector chunk reads each row's vector from its own components, dense
    /// or sparse, across presence words, with the bits of every component
    /// kept (negative zero, NaN payloads, infinities).
    #[test]
    fn point_vectors_match_full_decoder() {
        let odd = [
            -0.0,
            f32::from_bits(0x7fc0_0123),
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE,
        ];
        let dense = [(0, vector(&odd)), (1, vector(&[3.0, 19.0, 88.0, 1.5]))];
        let view = parity(2, &dense, None);
        assert_eq!(view.index_heap_bytes(), 0);
        let sparse: Vec<_> = [0, 63, 64, 127, 2_047]
            .into_iter()
            .map(|row| (row, vector(&[f32::from(u16::try_from(row).unwrap()), -1.0])))
            .collect();
        parity(2_048, &sparse, Some(&[3, 19, 88, 0, 1]));
        let wide: Vec<f32> = (0..1_536u16).map(f32::from).collect();
        parity(3, &[(1, vector(&wide))], None);
        parity(1, &[(0, vector(&[0.25]))], None);
    }

    /// Every row after a spatial point of each system reads its own value, whatever its kind: a
    /// read steps over the points before it.
    #[test]
    fn spatial_points_among_other_values_match_full_decoder() {
        use grafeo_common::types::{Crs, Point};

        let values: Vec<(u32, Value)> = (0..200)
            .map(|row| {
                let at = f64::from(row % 80);
                let value = match row % 6 {
                    0 => Value::Point(Point::wgs84(at, -at).unwrap()),
                    1 => Value::Int64(i64::from(row)),
                    2 => Value::Point(Point::new(Crs::Wgs84_3d, at, at, Some(35.0)).unwrap()),
                    3 => Value::String(format!("hooli campus {row}").into()),
                    4 => Value::Point(Point::cartesian(at, 1.5).unwrap()),
                    _ => Value::Point(Point::new(Crs::Cartesian3d, at, 1.0, Some(at)).unwrap()),
                };
                (row, value)
            })
            .collect();
        parity(200, &values, None);
        let only_points: Vec<_> = values
            .into_iter()
            .filter(|(_, value)| matches!(value, Value::Point(_)))
            .collect();
        parity(200, &only_points, None);
    }

    /// A vector body whose component count disagrees with its vectors is
    /// refused, not read past.
    #[test]
    fn point_vectors_refuse_a_short_body() {
        let (codec, mut encoded) = encode_column_chunk(
            2,
            &[(0, vector(&[1.0, 2.0])), (1, vector(&[3.0, 4.0]))],
            None,
        )
        .unwrap();
        // The component count sits before the last 16 bytes of components;
        // claim one more component than the body holds.
        let at = encoded.len() - 16 - 4;
        encoded[at..at + 4].copy_from_slice(&5u32.to_le_bytes());
        encoded.extend_from_slice(&0f32.to_le_bytes());
        let data = Bytes::from(encoded);
        assert!(PointView::from_validated(&data, codec.to_byte(), 2).is_err());
    }

    /// `rows` rows, the ones `kept` keeps, with the value `value(row)`.
    fn rows_of(
        rows: u32,
        kept: impl Fn(u32) -> bool,
        value: impl Fn(u32) -> Value,
    ) -> Vec<(u32, Value)> {
        (0..rows)
            .filter(|row| kept(*row))
            .map(|row| (row, value(row)))
            .collect()
    }

    /// A dictionary chunk reads each row's string from its code, dense and
    /// sparse, across presence words (rows 0, 63, 64 and the last), the empty
    /// string and non-ASCII text included; its index is one start per step of entries.
    #[test]
    fn point_dictionaries_match_full_decoder() {
        let names = ["Alix", "", "Kraków", "Gus"];
        let name = |row: u32| Value::from(names[row as usize % names.len()]);
        let (codec, _) = encode_column_chunk(3, &rows_of(3, |_| true, name), None).unwrap();
        assert_eq!(codec, ChunkCodec::Dict);
        let dense = parity(130, &rows_of(130, |_| true, name), None);
        // Four short entries share one start.
        assert_eq!(dense.index_heap_bytes(), std::mem::size_of::<usize>());
        let sparse = rows_of(
            2_048,
            |row| row % 3 != 1 || [63, 64, 2_047].contains(&row),
            name,
        );
        assert!(sparse.iter().any(|(row, _)| *row == 0));
        parity(2_048, &sparse, None);
        parity(1, &[(0, Value::from(""))], None);
    }

    /// A dictionary of distinct strings keeps one start per step of entries, by the rule of
    /// encoded values, so its index stays a small share of its body; every row reads its own
    /// entry, the first, the last and those within a step, short entries and entries of 256
    /// bytes or more (a start each).
    #[test]
    fn a_dictionary_of_distinct_strings_keeps_a_start_per_step() {
        let short = |row: u32| Value::from(format!("city {row}").as_str());
        let long = |row: u32| Value::from(format!("{row:0>300}").as_str());
        for (name, rows, value, at_most) in [
            (
                "short",
                2_000_u32,
                &short as &dyn Fn(u32) -> Value,
                2_000 / 16,
            ),
            ("long", 40, &long, 40),
        ] {
            let values = rows_of(rows, |_| true, value);
            let (codec, bytes) = encode_column_chunk(rows, &values, None).unwrap();
            assert_eq!(codec, ChunkCodec::Dict, "{name}");
            let view = parity(rows, &values, None);
            let Body::Dict { entries, step, .. } = &view.body else {
                panic!("{name}: a dictionary view");
            };
            assert_eq!(entries.len(), (rows as usize).div_ceil(*step), "{name}");
            assert!(entries.len() <= at_most, "{name}: {} starts", entries.len());
            assert!(
                view.index_heap_bytes() * 30 < bytes.len(),
                "{name}: {} index bytes for {} bytes",
                view.index_heap_bytes(),
                bytes.len()
            );
        }
    }

    /// The step and the starts of a dictionary view.
    fn dict_index(view: &PointView) -> (usize, usize) {
        let Body::Dict { entries, step, .. } = &view.body else {
            panic!("a dictionary view");
        };
        (*step, entries.len())
    }

    /// A dictionary of few entries over many rows keeps a start for every entry, so a read steps
    /// over none: 100 cities over 65,536 rows take 800 bytes of starts beside about 262 KB of
    /// chunk. Every row reads its own text, the empty one and non-ASCII ones among them, and the
    /// last entry too.
    #[test]
    fn a_small_dictionary_keeps_a_start_per_entry() {
        let mut cities: Vec<String> = (0..94).map(|city| format!("city {city}")).collect();
        cities.splice(0..0, [String::new(), "Kraków".into(), "Málaga".into()]);
        cities.extend(["København", "Göteborg", "Zürich"].map(String::from));
        assert_eq!(cities.len(), 100);
        let city = |row: u32| Value::from(cities[row as usize % cities.len()].as_str());
        let values = rows_of(65_536, |_| true, city);
        let (codec, bytes) = encode_column_chunk(65_536, &values, None).unwrap();
        assert_eq!(codec, ChunkCodec::Dict);
        let view = parity(65_536, &values, None);
        assert_eq!(dict_index(&view), (1, 100));
        assert_eq!(view.index_heap_bytes(), 100 * std::mem::size_of::<usize>());
        assert!(view.index_heap_bytes() * 64 <= bytes.len());
        assert_eq!(view.get(99), Some(Value::from("Zürich")));
        assert_eq!(view.get(100), Some(Value::from("")));
    }

    /// The step of a dictionary is 1 exactly while a start per entry takes at most a 64th of the
    /// whole chunk, codes included; just past that it is 2, the fewest entries per start that
    /// keep the starts within that 64th, not the 32 of encoded values this short. The account
    /// read from the layout matches the built view at every count. Across the boundary, the
    /// entries within and after a step and the last one read their own text.
    #[test]
    fn a_dictionary_takes_a_start_per_entry_up_to_a_64th_of_its_chunk() {
        let (mut per_entry, mut per_step) = (0, 0);
        for count in (500..=560).step_by(4) {
            let entry = |row: u32| Value::from(format!("Gus {:0>4}", row % count).as_str());
            let values = rows_of(65_536, |_| true, entry);
            let (codec, bytes) = encode_column_chunk(65_536, &values, None).unwrap();
            assert_eq!(codec, ChunkCodec::Dict);
            let view =
                PointView::from_validated(&Bytes::from(bytes.clone()), codec.to_byte(), 65_536)
                    .unwrap();
            let (step, starts) = dict_index(&view);
            assert_eq!(
                index_heap_bytes_of(&Bytes::from(bytes.clone()), codec.to_byte(), 65_536).unwrap(),
                view.index_heap_bytes(),
                "{count} entries"
            );
            let fits = count as usize * std::mem::size_of::<usize>() * 64 <= bytes.len();
            if fits {
                per_entry += 1;
                assert_eq!((step, starts), (1, count as usize), "{count} entries");
            } else {
                per_step += 1;
                assert_eq!(
                    (step, starts),
                    (2, (count as usize).div_ceil(2)),
                    "{count} entries"
                );
                assert!(
                    starts * std::mem::size_of::<usize>() * 64 <= bytes.len(),
                    "{count} entries"
                );
            }
            let step = u32::try_from(step).unwrap();
            let last = count - 1;
            for row in [0, step - 1, step, step + 1, last, count + last] {
                assert_eq!(
                    view.get(row),
                    Some(entry(row)),
                    "{count} entries, row {row}"
                );
            }
        }
        assert!(per_entry > 0 && per_step > 0, "{per_entry} and {per_step}");
    }

    /// Past the bound, a dictionary's step is the fewer of two: the power of two (not just any
    /// count) that brings its starts to about a 64th of the chunk, and the step of encoded values
    /// as long as its entries. At a start each, 1,300 short entries over 65,536 rows would take
    /// 2.4 times that 64th: step 4, where encoded values this short would give 32. 32,768 entries
    /// of 128 bytes, each over two rows, would take 3.7 times it, so step 4 by the bound, but
    /// encoded values that long give 2. Rows on either side of a step read their own text.
    #[test]
    fn a_dictionary_past_the_bound_takes_the_fewer_of_the_bound_and_the_values_step() {
        let short = |row: u32| Value::from(format!("Gus {:0>4}", row % 1_300).as_str());
        let long = |row: u32| Value::from(format!("Vincent {:0>120}", row % 32_768).as_str());
        for (entry, entries, expected) in [
            (&short as &dyn Fn(u32) -> Value, 1_300_usize, 4),
            (&long as &dyn Fn(u32) -> Value, 32_768, 2),
        ] {
            let values = rows_of(65_536, |_| true, entry);
            let (codec, bytes) = encode_column_chunk(65_536, &values, None).unwrap();
            assert_eq!(codec, ChunkCodec::Dict);
            let bytes = Bytes::from(bytes);
            let view = PointView::from_validated(&bytes, codec.to_byte(), 65_536).unwrap();
            assert_eq!(
                dict_index(&view),
                (expected, entries.div_ceil(expected)),
                "{entries} entries"
            );
            assert_eq!(
                index_heap_bytes_of(&bytes, codec.to_byte(), 65_536).unwrap(),
                view.index_heap_bytes()
            );
            let step = u32::try_from(expected).unwrap();
            for row in [step - 1, step, step + 1, 65_535] {
                assert_eq!(
                    view.get(row),
                    Some(entry(row)),
                    "{entries} entries, row {row}"
                );
            }
        }
    }

    /// A view of `rows` rows of `value`, encoded as a dictionary.
    fn dict_view(rows: u32, value: impl Fn(u32) -> Value) -> PointView {
        let values = rows_of(rows, |_| true, value);
        let (codec, bytes) = encode_column_chunk(rows, &values, None).unwrap();
        assert_eq!(codec, ChunkCodec::Dict);
        PointView::from_validated(&Bytes::from(bytes), codec.to_byte(), rows).unwrap()
    }

    /// The dictionary entries stepped over on this thread while `read` runs.
    fn skipped_by(read: impl FnOnce()) -> usize {
        let before = ENTRIES_SKIPPED.with(std::cell::Cell::get);
        read();
        ENTRIES_SKIPPED.with(std::cell::Cell::get) - before
    }

    /// 100 cities, the empty text and non-ASCII ones among them, the last `Zürich`.
    fn hundred_cities() -> Vec<String> {
        let mut cities: Vec<String> = (0..94).map(|city| format!("city {city}")).collect();
        cities.splice(0..0, [String::new(), "Kraków".into(), "Málaga".into()]);
        cities.extend(["København", "Göteborg", "Zürich"].map(String::from));
        cities
    }

    /// A batch that reads distinct texts in row order reads their codes ascending: each read goes
    /// on from where the entry before it ends and steps over no entry, where a read on its own
    /// steps over the entries before it in its stretch.
    #[test]
    fn a_batch_walks_on_from_the_last_code() {
        let name = |row: u32| Value::from(format!("Mia {row:0>4}").as_str());
        let view = dict_view(2_000, name);
        let (step, _) = dict_index(&view);
        assert!(step > 1, "distinct texts share a start: {step}");
        let mut cursor = DictCursor::default();
        cursor.start(&view, 2_000);
        let walked = skipped_by(|| {
            for row in 0..2_000 {
                assert_eq!(view.get_in(row, &mut cursor), Some(name(row)), "row {row}");
            }
        });
        assert_eq!(walked, 0);
        let alone = skipped_by(|| {
            for row in 0..2_000 {
                assert_eq!(view.get(row), Some(name(row)), "row {row}");
            }
        });
        assert_eq!(alone, (0..2_000).map(|row| row % step).sum::<usize>());
        // A code in a later stretch walks from that stretch's start, and the same code again
        // steps over nothing, with no texts kept (one row asked).
        let step = u32::try_from(step).unwrap();
        let mut cursor = DictCursor::default();
        cursor.start(&view, 1);
        assert_eq!(view.get_in(0, &mut cursor), Some(name(0)));
        let jumped = skipped_by(|| {
            assert_eq!(
                view.get_in(2 * step + 1, &mut cursor),
                Some(name(2 * step + 1))
            );
        });
        assert_eq!(jumped, 1);
        let again = skipped_by(|| {
            assert_eq!(
                view.get_in(2 * step + 1, &mut cursor),
                Some(name(2 * step + 1))
            );
        });
        assert_eq!(again, 0);
    }

    /// A batch reads its own text for codes in any order: descending, repeated, back within a
    /// stretch and across stretches, the first and the last entry, the empty text and non-ASCII
    /// ones, with texts kept and without; a row with no value or outside the chunk reads none,
    /// and another body reads as a read on its own does.
    #[test]
    fn a_batch_reads_codes_in_any_order() {
        let name = |row: u32| Value::from(format!("Mia {row:0>4}").as_str());
        let cities = hundred_cities();
        let city = |row: u32| Value::from(cities[row as usize % cities.len()].as_str());
        let names = dict_view(2_000, name);
        let (step, _) = dict_index(&names);
        let step = u32::try_from(step).unwrap();
        let orders: [Vec<u32>; 4] = [
            (0..2_000).rev().collect(),
            vec![5, 5, 5, 4, 4, 6, 6],
            vec![
                step + 3,
                1,
                step + 3,
                step + 2,
                step + 4,
                2 * step - 1,
                2 * step,
                0,
            ],
            vec![0, 1_999, 1, 1_998, step * 3 + 1, step * 3, 1_999],
        ];
        let places = dict_view(1_000, city);
        let sparse = rows_of(1_000, |row| row % 3 != 1, city);
        let (codec, bytes) = encode_column_chunk(1_000, &sparse, None).unwrap();
        assert_eq!(codec, ChunkCodec::Dict);
        let sparse =
            PointView::from_validated(&Bytes::from(bytes), codec.to_byte(), 1_000).unwrap();
        let numbers = rows_of(100, |_| true, |row| Value::Int64(i64::from(row) * 7));
        let (codec, bytes) = encode_column_chunk(100, &numbers, None).unwrap();
        let numbers = PointView::from_validated(&Bytes::from(bytes), codec.to_byte(), 100).unwrap();
        // One row asked keeps no text; 4,000 keep them for every dictionary here.
        for rows in [1, 4_000] {
            for order in &orders {
                let mut cursor = DictCursor::default();
                cursor.start(&names, rows);
                for &row in order {
                    assert_eq!(names.get_in(row, &mut cursor), Some(name(row)), "row {row}");
                }
                assert_eq!(names.get_in(2_000, &mut cursor), None);
            }
            let mut cursor = DictCursor::default();
            cursor.start(&places, rows);
            for row in [0, 100, 1, 99, 199, 0, 999, 998, 2, 0] {
                assert_eq!(
                    places.get_in(row, &mut cursor),
                    Some(city(row)),
                    "row {row}"
                );
            }
            cursor.start(&sparse, rows);
            for row in [0, 1, 2, 4, 3, 999, 997, 1_000] {
                let want = (row < 1_000 && row % 3 != 1).then(|| city(row));
                assert_eq!(sparse.get_in(row, &mut cursor), want, "sparse row {row}");
            }
            cursor.start(&numbers, rows);
            for row in [0, 99, 50, 50, 100] {
                assert_eq!(
                    numbers.get_in(row, &mut cursor),
                    numbers.get(row),
                    "number row {row}"
                );
            }
        }
    }

    /// A batch keeps the texts it built by code only while it asks more rows than the dictionary
    /// has entries: a repeated code then shares the text built first. Otherwise every read
    /// builds its own text and nothing is kept.
    #[test]
    fn a_batch_keeps_texts_only_while_it_asks_more_rows_than_the_dictionary_has_entries() {
        let cities = hundred_cities();
        let city = |row: u32| Value::from(cities[row as usize % cities.len()].as_str());
        let view = dict_view(1_000, city);
        let text = |value: Option<Value>| match value {
            Some(Value::String(text)) => text,
            other => panic!("a text: {other:?}"),
        };
        let mut cursor = DictCursor::default();
        cursor.start(&view, 100);
        let (first, again) = (
            text(view.get_in(99, &mut cursor)),
            text(view.get_in(199, &mut cursor)),
        );
        assert_eq!((first.as_str(), again.as_str()), ("Zürich", "Zürich"));
        assert!(
            !ArcStr::ptr_eq(&first, &again),
            "100 entries, 100 rows: built twice"
        );
        assert!(cursor.texts.is_empty(), "nothing kept");
        cursor.start(&view, 101);
        let (first, again) = (
            text(view.get_in(1, &mut cursor)),
            text(view.get_in(101, &mut cursor)),
        );
        assert_eq!((first.as_str(), again.as_str()), ("Kraków", "Kraków"));
        assert!(
            ArcStr::ptr_eq(&first, &again),
            "100 entries, 101 rows: shared"
        );
        assert_eq!(cursor.texts.len(), 100);
    }

    /// What a batch kept or walked in one chunk is not read for another: the same codes read each
    /// chunk's own texts, back on the first chunk too, with texts kept and without. Each chunk's
    /// first read follows a lower code read in the chunk before, whose first text has another
    /// length, so a walk left over from there would land inside an entry.
    #[test]
    fn a_batch_reads_nothing_of_another_chunk() {
        let first = dict_view(8, |row| Value::from(["Kraków", "Málaga"][row as usize % 2]));
        let second = dict_view(8, |row| {
            Value::from(["Göteborg", "Zürich"][row as usize % 2])
        });
        for rows in [1, 64] {
            let mut cursor = DictCursor::default();
            for (view, texts) in [
                (&first, ["Kraków", "Málaga"]),
                (&second, ["Göteborg", "Zürich"]),
                (&first, ["Kraków", "Málaga"]),
            ] {
                cursor.start(view, rows);
                for row in [1, 0, 1, 2, 0] {
                    assert_eq!(
                        view.get_in(row, &mut cursor),
                        Some(Value::from(texts[row as usize % 2])),
                        "{rows} rows asked, row {row}"
                    );
                }
            }
        }
    }

    /// The step and the starts of a view of encoded values.
    fn values_index(view: &PointView) -> (usize, usize) {
        let Body::Values { starts, step, .. } = &view.body else {
            panic!("a view of encoded values");
        };
        (*step, starts.len())
    }

    /// A step adds up to about 256 bytes of values: one value a start for
    /// values of 256 bytes or more, 32 for 9-byte ones, at most 64.
    #[test]
    fn a_values_step_covers_about_256_bytes() {
        assert_eq!(values_step(64, 64 * 1_000), 1);
        assert_eq!(values_step(100, 100 * 256), 1);
        assert_eq!(values_step(100, 100 * 255), 2);
        assert_eq!(values_step(100, 100 * 128), 2);
        assert_eq!(values_step(64, 64 * 9), 32);
        assert_eq!(values_step(64, 64), 64);
        assert_eq!(values_step(0, 0), 1);
    }

    /// Values of mixed kinds (strings, nulls, lists, maps, vectors of
    /// different lengths, integers) read each row's value after skipping
    /// fewer than a step of others, dense and sparse, at rows 0, 63, 64 and
    /// the last; the index is one start a step.
    #[test]
    fn point_encoded_values_match_full_decoder() {
        let value = |row: u32| match row % 7 {
            0 => Value::from(format!("Amsterdam {row}")),
            1 => Value::Null,
            2 => Value::List(vec![Value::Int64(i64::from(row)), Value::from("")].into()),
            3 => Value::from(""),
            4 => vector(&[f32::from(u16::try_from(row % 300).unwrap()); 3][..=(row as usize % 3)]),
            5 => Value::Int64(-i64::from(row)),
            _ => Value::Map(Arc::new(
                [(
                    grafeo_common::types::PropertyKey::new("city"),
                    Value::from("Prague"),
                )]
                .into_iter()
                .collect(),
            )),
        };
        let (codec, _) = encode_column_chunk(7, &rows_of(7, |_| true, value), None).unwrap();
        assert_eq!(codec, ChunkCodec::Values);
        let dense = parity(200, &rows_of(200, |_| true, value), None);
        let (step, starts) = values_index(&dense);
        assert_eq!(starts, 200_usize.div_ceil(step));
        assert_eq!(
            dense.index_heap_bytes(),
            starts * std::mem::size_of::<usize>()
        );
        let large = |row: u32| {
            let text = Value::from("x".repeat(300 + row as usize));
            match row % 2 {
                0 => text,
                _ => Value::List(vec![text].into()),
            }
        };
        let large = parity(130, &rows_of(130, |_| true, large), None);
        assert_eq!(
            values_index(&large),
            (1, 130),
            "a start for each large value"
        );
        let sparse = rows_of(
            4_096,
            |row| row % 5 < 2 || [63, 64, 4_095].contains(&row),
            value,
        );
        let epochs: Vec<u64> = (1..=sparse.len() as u64).collect();
        parity(4_096, &sparse, Some(&epochs));
        parity(1, &[(0, Value::Null)], None);
    }

    /// A read of every row of a body of encoded values decodes one value a
    /// row and skips the values before it since the last recorded start:
    /// fewer than a step a read, never the chunk.
    #[test]
    fn point_encoded_values_decode_one_value_a_row() {
        let rows = 1_000;
        let mixed = |row: u32| match row % 2 {
            0 => Value::from(format!("Gus {row}")),
            _ => Value::Int64(i64::from(row)),
        };
        let values = rows_of(rows, |_| true, mixed);
        let (codec, encoded) = encode_column_chunk(rows, &values, None).unwrap();
        assert_eq!(codec, ChunkCodec::Values);
        let view = PointView::from_validated(&Bytes::from(encoded), codec.to_byte(), rows).unwrap();
        let (step, _) = values_index(&view);
        assert!(step > 1, "small values share a start: {step}");
        VALUES_READ.with(|read| read.set((0, 0)));
        for row in 0..rows {
            let before = VALUES_READ.with(std::cell::Cell::get);
            assert_eq!(view.get(row), Some(values[row as usize].1.clone()));
            let after = VALUES_READ.with(std::cell::Cell::get);
            assert_eq!(after.0 - before.0, 1, "one value decoded for row {row}");
            assert_eq!(
                after.1 - before.1,
                row as usize % step,
                "skipped for row {row}"
            );
        }
    }

    /// A dictionary or a body of encoded values whose lengths or counts point
    /// past its bytes is refused as corruption, not read past.
    #[test]
    fn point_crafted_offsets_and_lengths_are_refused() {
        let refused = |codec: ChunkCodec, encoded: Vec<u8>, rows: u32, case: &str| {
            let error = PointView::from_validated(&Bytes::from(encoded), codec.to_byte(), rows)
                .expect_err(case);
            assert!(
                error.to_string().contains("column chunk"),
                "{case}: {error}"
            );
        };
        let names = rows_of(
            2,
            |_| true,
            |row| Value::from(["Mia", "Vincent"][row as usize]),
        );
        let (codec, dict) = encode_column_chunk(2, &names, None).unwrap();
        assert_eq!(codec, ChunkCodec::Dict);
        // The body ends with the code count and two codes; the entries lie before them.
        let codes_at = dict.len() - 12;
        let mut longer = dict.clone();
        longer[codes_at..codes_at + 4].copy_from_slice(&3u32.to_le_bytes());
        refused(codec, longer, 2, "more codes than values");
        let mut cut = dict.clone();
        cut.truncate(dict.len() - 2);
        refused(codec, cut, 2, "truncated codes");
        let entry = dict.windows(3).rposition(|bytes| bytes == b"Mia").unwrap() - 4;
        let mut past = dict.clone();
        past[entry..entry + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        refused(codec, past, 2, "an entry past the bytes");

        let mixed = [(0, Value::from("Jules")), (1, Value::Int64(3))];
        let (codec, values) = encode_column_chunk(2, &mixed, None).unwrap();
        assert_eq!(codec, ChunkCodec::Values);
        let string = values
            .windows(5)
            .rposition(|bytes| bytes == b"Jules")
            .unwrap()
            - 4;
        let mut past = values.clone();
        past[string..string + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        refused(codec, past, 2, "a string past the bytes");
        let mut bad_tag = values.clone();
        bad_tag[string - 1] = 0xFF;
        refused(codec, bad_tag, 2, "an unknown value tag");
        let mut cut = values.clone();
        cut.truncate(values.len() - 1);
        refused(codec, cut, 2, "a truncated value");
        let mut extra = values;
        extra.push(0);
        refused(codec, extra, 2, "bytes after the values");
    }
}
