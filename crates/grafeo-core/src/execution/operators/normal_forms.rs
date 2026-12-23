//! Unicode normalization ([Unicode Standard Annex #15]) for `normalize()` and `IS NORMALIZED`.
//!
//! The data is Unicode's (its licence is `LICENSE-UNICODE` in this crate), packed in
//! `normal_forms.bin`: a seventh of what tables laid out for hashing take in a WebAssembly
//! download. The first text that needs it unpacks it, once per process. The tests write that file
//! from the `unicode-normalization` crate and compare every character with it.
//!
//! [Unicode Standard Annex #15]: https://www.unicode.org/reports/tr15/

use std::borrow::Cow;
use std::slice;
use std::sync::LazyLock;

/// The version of Unicode (three bytes), then four tables, each as [`table`] reads it:
///
/// 1. the characters that decompose into two and compose from them again: those two;
/// 2. the other canonical decompositions, in full;
/// 3. the compatibility decompositions that differ from the canonical ones, in full;
/// 4. the combining classes but 0: the first character of a run, its length and its class.
///
/// Hangul syllables are in none of them: they follow from their number.
static PACKED: &[u8] = include_bytes!("normal_forms.bin");

static TABLES: LazyLock<Tables> = LazyLock::new(Tables::unpack);

const SYLLABLES: std::ops::Range<u32> = 0xAC00..0xD7A4;
const LEADS: std::ops::Range<u32> = 0x1100..0x1113;
const VOWELS: std::ops::Range<u32> = 0x1161..0x1176;
/// The trailing consonants, after [`NO_TRAIL`].
const TRAILS: std::ops::Range<u32> = 0x11A8..0x11C3;
const NO_TRAIL: u32 = 0x11A7;

/// A Unicode normalization form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NormalForm {
    Nfc,
    Nfd,
    Nfkc,
    Nfkd,
}

impl NormalForm {
    /// The form of a name in capitals, such as `NFC`.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        match name {
            "NFC" => Some(Self::Nfc),
            "NFD" => Some(Self::Nfd),
            "NFKC" => Some(Self::Nfkc),
            "NFKD" => Some(Self::Nfkd),
            _ => None,
        }
    }
}

/// `text` in the normal form `form`: borrowed when a look at its bytes shows that it is in it.
pub(crate) fn normalize(text: &str, form: NormalForm) -> Cow<'_, str> {
    // Text of bytes below this one does not change by itself: no ASCII character does in any
    // form, and none below U+0300 in NFC, whose first byte is 0xCC (later bytes are lower).
    let limit = if form == NormalForm::Nfc { 0xCC } else { 0x80 };
    let plain = |text: &str| text.bytes().position(|byte| byte >= limit);
    let Some(mut run) = plain(text) else {
        return Cow::Borrowed(text);
    };
    let mut output = Output {
        tables: &TABLES,
        composes: matches!(form, NormalForm::Nfc | NormalForm::Nfkc),
        compatible: matches!(form, NormalForm::Nfkc | NormalForm::Nfkd),
        text: String::with_capacity(text.len()),
        starter: None,
        marks: Vec::new(),
    };
    let mut rest = text;
    loop {
        let (unchanged, changed) = rest.split_at(run);
        // The last character of the run can still take a mark that follows.
        if let Some(last) = unchanged.chars().next_back() {
            output.settle();
            output.write();
            output.text.push_str(&unchanged[..run - last.len_utf8()]);
            output.decompose(last);
        }
        let mut characters = changed.chars();
        let Some(character) = characters.next() else {
            break;
        };
        output.decompose(character);
        rest = characters.as_str();
        run = plain(rest).unwrap_or(rest.len());
    }
    output.settle();
    output.write();
    Cow::Owned(output.text)
}

/// Whether `text` is in the normal form `form`.
pub(crate) fn is_normalized(text: &str, form: NormalForm) -> bool {
    normalize(text, form) == text
}

/// A character that does not decompose further.
#[derive(Clone, Copy)]
struct Piece {
    character: char,
    /// Its combining class: 0 for a starter.
    class: u8,
    /// Whether some character composes with this one after it.
    joins: bool,
}

impl Piece {
    fn starter(number: u32, joins: bool) -> Self {
        Self {
            character: character(number),
            class: 0,
            joins,
        }
    }
}

/// The text written so far, and the last starter with the marks after it.
struct Output<'a> {
    tables: &'a Tables,
    composes: bool,
    compatible: bool,
    text: String,
    starter: Option<char>,
    marks: Vec<Piece>,
}

impl Output<'_> {
    fn decompose(&mut self, character: char) {
        let number = u32::from(character);
        if SYLLABLES.contains(&number) {
            let index = number - SYLLABLES.start;
            let (vowel, trail) = (index % 588 / 28, index % 28);
            self.push(Piece::starter(LEADS.start + index / 588, false));
            self.push(Piece::starter(VOWELS.start + vowel, true));
            if trail > 0 {
                self.push(Piece::starter(NO_TRAIL + trail, true));
            }
        } else if let Some(record) = self.tables.record(number) {
            for &piece in self.tables.decomposition(record, self.compatible) {
                self.push(piece);
            }
        } else {
            self.push(Piece::starter(number, false));
        }
    }

    fn push(&mut self, piece: Piece) {
        if piece.class > 0 {
            self.marks.push(piece);
            return;
        }
        self.settle();
        if self.composes
            && piece.joins
            && self.marks.is_empty()
            && let Some(starter) = self.starter
            && let Some(composed) = self.tables.compose(starter, piece.character)
        {
            self.starter = Some(composed);
            return;
        }
        self.write();
        self.starter = Some(piece.character);
    }

    /// Orders the marks by their class, and composes the starter with those it can: a mark is out
    /// of its reach after one of the same class that stays.
    fn settle(&mut self) {
        if self.marks.is_empty() {
            return;
        }
        if !self.marks.is_sorted_by_key(|mark| mark.class) {
            // A pass for each class, of which a text has few, keeps the order within it; a stable
            // sort of its own would add more code to a WebAssembly download.
            let marks = std::mem::take(&mut self.marks);
            let mut next = marks.iter().map(|mark| mark.class).min();
            while let Some(class) = next {
                self.marks
                    .extend(marks.iter().filter(|mark| mark.class == class));
                next = marks
                    .iter()
                    .map(|mark| mark.class)
                    .filter(|other| *other > class)
                    .min();
            }
        }
        if self.composes
            && let Some(starter) = &mut self.starter
        {
            let mut last = 0;
            self.marks.retain(|mark| {
                if mark.joins
                    && last < mark.class
                    && let Some(composed) = self.tables.compose(*starter, mark.character)
                {
                    *starter = composed;
                    return false;
                }
                last = mark.class;
                true
            });
        }
    }

    /// Writes the starter and its marks.
    fn write(&mut self) {
        if let Some(starter) = self.starter.take() {
            self.text.push(starter);
        }
        for mark in self.marks.drain(..) {
            self.text.push(mark.character);
        }
    }
}

/// What a character that is no plain starter does: it decomposes, has a combining class or joins
/// the character before it.
struct Record {
    piece: Piece,
    /// Its canonical decomposition is `pieces[start..middle]` and its compatibility one, when that
    /// differs, `pieces[middle..end]`; an empty one is the character itself.
    start: u16,
    middle: u16,
    end: u16,
}

/// Which of 64 characters have a record, a bit each, and where the first of those records is.
#[derive(Clone, Copy, Default)]
struct Page {
    present: u64,
    start: u16,
}

struct Tables {
    /// In the order of their characters.
    records: Vec<Record>,
    /// A page for every 64 characters, up to the last one with a record.
    pages: Vec<Page>,
    pieces: Vec<Piece>,
    /// Each pair that composes, sorted: its second character, its first and what they compose into,
    /// of 21 bits each.
    pairs: Vec<u64>,
}

impl Tables {
    fn unpack() -> Self {
        let mut bytes = PACKED[3..].iter();
        let [composed, alone, compatible, runs] = std::array::from_fn(|_| table(&mut bytes));
        let classes: Vec<(u32, u32)> = runs
            .iter()
            .flat_map(|(first, run)| (*first..first + run[0]).map(|number| (number, run[1])))
            .collect();
        let mut pairs: Vec<u64> = composed
            .iter()
            .map(|(number, pair)| pair_key(pair[0], pair[1]) << 21 | u64::from(*number))
            .collect();
        pairs.sort_unstable();

        let piece = |number: u32| Piece {
            character: character(number),
            class: classes
                .binary_search_by_key(&number, |&(number, _)| number)
                .map_or(0, |at| {
                    u8::try_from(classes[at].1).expect("a class is a byte")
                }),
            joins: VOWELS.contains(&number)
                || TRAILS.contains(&number)
                || pairs
                    .binary_search_by_key(&number.into(), |pair| pair >> 42)
                    .is_ok(),
        };

        // As `u64`s, like the pairs, so that both take the same sort.
        let mut numbers: Vec<u64> = [&composed, &alone, &compatible]
            .into_iter()
            .flatten()
            .map(|(number, _)| *number)
            .chain(classes.iter().map(|(number, _)| *number))
            .chain(composed.iter().map(|(_, pair)| pair[1]))
            .chain(VOWELS)
            .chain(TRAILS)
            .map(u64::from)
            .collect();
        numbers.sort_unstable();
        numbers.dedup();

        let mut pieces = Vec::new();
        let records: Vec<Record> = numbers
            .into_iter()
            .map(|number| {
                let number = low_bits(number);
                let start = index(pieces.len());
                let canonical = canonical(number, &composed, &alone);
                if canonical != [number] {
                    pieces.extend(canonical.into_iter().map(piece));
                }
                let middle = index(pieces.len());
                let compatible = row(&compatible, number).unwrap_or_default();
                pieces.extend(compatible.iter().copied().map(piece));
                Record {
                    piece: piece(number),
                    start,
                    middle,
                    end: index(pieces.len()),
                }
            })
            .collect();

        // These stay for the life of the process.
        pieces.shrink_to_fit();
        let last = records
            .last()
            .map_or(0, |record| record.piece.character.into());
        let mut pages = vec![Page::default(); page_of(last) + 1];
        for (at, record) in records.iter().enumerate() {
            let number = record.piece.character.into();
            let page = &mut pages[page_of(number)];
            if page.present == 0 {
                page.start = index(at);
            }
            page.present |= 1 << (number % 64);
        }
        Self {
            records,
            pages,
            pieces,
            pairs,
        }
    }

    fn record(&self, number: u32) -> Option<&Record> {
        let page = self.pages.get(page_of(number))?;
        let bit = 1 << (number % 64);
        if page.present & bit == 0 {
            return None;
        }
        let before = (page.present & (bit - 1)).count_ones() as usize;
        Some(&self.records[usize::from(page.start) + before])
    }

    fn decomposition<'a>(&'a self, record: &'a Record, compatible: bool) -> &'a [Piece] {
        let [start, middle, end] = [record.start, record.middle, record.end].map(usize::from);
        if compatible && middle < end {
            &self.pieces[middle..end]
        } else if start < middle {
            &self.pieces[start..middle]
        } else {
            slice::from_ref(&record.piece)
        }
    }

    /// The character `first` and `second` compose into.
    fn compose(&self, first: char, second: char) -> Option<char> {
        let (lead, next) = (u32::from(first), u32::from(second));
        if LEADS.contains(&lead) && VOWELS.contains(&next) {
            let index = (lead - LEADS.start) * 588 + (next - VOWELS.start) * 28;
            return Some(character(SYLLABLES.start + index));
        }
        if SYLLABLES.contains(&lead)
            && (lead - SYLLABLES.start).is_multiple_of(28)
            && TRAILS.contains(&next)
        {
            return Some(character(lead + next - NO_TRAIL));
        }
        let key = pair_key(lead, next);
        let at = self.pairs.partition_point(|pair| pair >> 21 < key);
        let pair = self.pairs.get(at).filter(|pair| *pair >> 21 == key)?;
        Some(character(low_bits(*pair)))
    }
}

/// A character and what it decomposes into, or for a run of a combining class its length and class.
type Row = (u32, Vec<u32>);

/// Reads one table, sorted by its keys: the number of rows; each key, as the step from the one
/// before; each row's length; then the first value of every row, the second of every row that has
/// one, and so on, each as the step from the one before in its column. A step that can go down is
/// twice the step, or twice its size less one.
fn table(bytes: &mut slice::Iter<'_, u8>) -> Vec<Row> {
    let count = number(bytes);
    let mut key = 0;
    let mut rows: Vec<Row> = (0..count)
        .map(|_| {
            key += number(bytes);
            (key, Vec::new())
        })
        .collect();
    let lengths: Vec<u32> = rows.iter().map(|_| number(bytes)).collect();
    for column in 0..lengths.iter().copied().max().unwrap_or(0) {
        let mut value = 0;
        for ((_, values), length) in rows.iter_mut().zip(&lengths) {
            if column < *length {
                let step = number(bytes);
                if step.is_multiple_of(2) {
                    value += step / 2;
                } else {
                    value -= step / 2 + 1;
                }
                values.push(value);
            }
        }
    }
    rows
}

/// Reads one number: seven bits a byte, the lowest first, with the high bit set on all but the last.
fn number(bytes: &mut slice::Iter<'_, u8>) -> u32 {
    let mut number = 0;
    let mut shift = 0;
    for byte in bytes {
        number |= u32::from(byte & 0x7F) << shift;
        if *byte < 0x80 {
            break;
        }
        shift += 7;
    }
    number
}

/// The canonical decomposition of a character, in full: itself when it has none.
fn canonical(number: u32, composed: &[Row], alone: &[Row]) -> Vec<u32> {
    if let Some(pair) = row(composed, number) {
        let mut characters = canonical(pair[0], composed, alone);
        characters.push(pair[1]);
        return characters;
    }
    row(alone, number).map_or_else(|| vec![number], <[u32]>::to_vec)
}

fn row(rows: &[Row], number: u32) -> Option<&[u32]> {
    let at = rows.binary_search_by_key(&number, |(number, _)| *number);
    at.ok().map(|at| rows[at].1.as_slice())
}

/// The page of a character.
fn page_of(number: u32) -> usize {
    (number / 64) as usize
}

fn pair_key(first: u32, second: u32) -> u64 {
    u64::from(second) << 21 | u64::from(first)
}

/// The character in the lowest 21 bits, as a number.
#[allow(clippy::cast_possible_truncation, reason = "the mask leaves 21 bits")]
fn low_bits(packed: u64) -> u32 {
    (packed & 0x1F_FFFF) as u32
}

fn character(number: u32) -> char {
    char::from_u32(number).expect("the packed file and the Hangul ranges hold characters only")
}

fn index(at: usize) -> u16 {
    u16::try_from(at).expect("the packed file has fewer than 65,536 records and pieces")
}

#[cfg(test)]
mod tests {
    use super::*;
    use unicode_normalization::UnicodeNormalization;
    use unicode_normalization::char::{
        canonical_combining_class, compose, decompose_canonical, decompose_compatible,
    };

    const FORMS: [NormalForm; 4] = [
        NormalForm::Nfc,
        NormalForm::Nfd,
        NormalForm::Nfkc,
        NormalForm::Nfkd,
    ];

    /// `text` in `form`, by the crate.
    fn expected(text: &str, form: NormalForm) -> String {
        match form {
            NormalForm::Nfc => text.nfc().collect(),
            NormalForm::Nfd => text.nfd().collect(),
            NormalForm::Nfkc => text.nfkc().collect(),
            NormalForm::Nfkd => text.nfkd().collect(),
        }
    }

    fn assert_as_the_crate(text: &str) {
        for form in FORMS {
            let expected = expected(text, form);
            assert_eq!(normalize(text, form), expected, "{text:?} in {form:?}");
            assert_eq!(
                is_normalized(text, form),
                expected == text,
                "{text:?} in {form:?}"
            );
        }
    }

    fn put(bytes: &mut Vec<u8>, mut number: u32) {
        while number >= 0x80 {
            bytes.push(u8::try_from(number & 0x7F).unwrap() | 0x80);
            number >>= 7;
        }
        bytes.push(u8::try_from(number).unwrap());
    }

    /// Writes one table, as [`table`] reads it.
    fn put_table(bytes: &mut Vec<u8>, rows: &[Row]) {
        put(bytes, u32::try_from(rows.len()).unwrap());
        let mut key = 0;
        for (number, _) in rows {
            put(bytes, number - key);
            key = *number;
        }
        for (_, values) in rows {
            put(bytes, u32::try_from(values.len()).unwrap());
        }
        let columns = rows.iter().map(|(_, values)| values.len()).max().unwrap();
        for column in 0..columns {
            let mut last = 0;
            for value in rows.iter().filter_map(|(_, values)| values.get(column)) {
                if *value >= last {
                    put(bytes, (value - last) * 2);
                } else {
                    put(bytes, (last - value) * 2 - 1);
                }
                last = *value;
            }
        }
    }

    /// The packed file, from the crate's data.
    fn packed() -> Vec<u8> {
        let [mut composed, mut alone, mut compatible, mut runs]: [Vec<Row>; 4] = Default::default();
        for character in char::MIN..=char::MAX {
            let number = u32::from(character);
            let class = u32::from(canonical_combining_class(character));
            if class > 0 {
                match runs.last_mut() {
                    Some((first, run)) if *first + run[0] == number && run[1] == class => {
                        run[0] += 1;
                    }
                    _ => runs.push((number, vec![1, class])),
                }
            }
            if SYLLABLES.contains(&number) {
                continue;
            }
            let mut canonical = Vec::new();
            decompose_canonical(character, |part| canonical.push(part));
            let mut full = Vec::new();
            decompose_compatible(character, |part| full.push(part));
            if full != canonical {
                compatible.push((number, full.into_iter().map(u32::from).collect()));
            }
            if canonical == [character] {
                continue;
            }
            // The two a composed character composes from: its last part, and what the others
            // compose into.
            let (last, others) = canonical.split_last().unwrap();
            let first = others
                .iter()
                .copied()
                .map(Some)
                .reduce(|first, next| compose(first?, next?))
                .flatten();
            match first {
                Some(first) if compose(first, *last) == Some(character) => {
                    composed.push((number, vec![u32::from(first), u32::from(*last)]));
                }
                _ => alone.push((number, canonical.into_iter().map(u32::from).collect())),
            }
        }
        let (major, minor, update) = unicode_normalization::UNICODE_VERSION;
        let mut bytes = vec![major, minor, update];
        for rows in [composed, alone, compatible, runs] {
            put_table(&mut bytes, &rows);
        }
        bytes
    }

    /// A new version of the crate can bring a new version of Unicode, and then fails this test:
    /// run it once with `GRAFEO_WRITE_NORMAL_FORMS` set, which writes the file.
    #[test]
    fn the_packed_file_holds_the_crates_data() {
        let packed = packed();
        if std::env::var_os("GRAFEO_WRITE_NORMAL_FORMS").is_some() {
            let path = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/src/execution/operators/normal_forms.bin"
            );
            std::fs::write(path, &packed).unwrap();
        }
        assert!(
            packed == PACKED,
            "normal_forms.bin is not the data of Unicode {:?}: build again after a run with \
             GRAFEO_WRITE_NORMAL_FORMS=1",
            unicode_normalization::UNICODE_VERSION
        );
    }

    #[test]
    fn every_character_is_as_the_crate_has_it() {
        let characters: Vec<char> = (char::MIN..=char::MAX).collect();
        for characters in characters.chunks(256) {
            // A line feed composes with nothing, so the characters do not meet.
            let text: String = characters
                .iter()
                .flat_map(|character| [*character, '\n'])
                .collect();
            for form in FORMS {
                if normalize(&text, form) != expected(&text, form) {
                    for character in characters {
                        assert_as_the_crate(&character.to_string());
                    }
                    panic!("the characters from {:?} differ in {form:?}", characters[0]);
                }
            }
        }
    }

    /// Every pair of a character and one that can join it, alone and with a mark between them.
    #[test]
    fn every_pair_composes_as_in_the_crate() {
        for pair in &TABLES.pairs {
            let (first, second) = (
                character(low_bits(pair >> 21)),
                character(low_bits(pair >> 42)),
            );
            assert_as_the_crate(&format!("{first}{second}"));
            for mark in ['\u{334}', '\u{323}', '\u{301}', 'a'] {
                assert_as_the_crate(&format!("{first}{mark}{second}{mark}"));
            }
        }
    }

    #[test]
    fn random_texts_are_as_the_crate_has_them() {
        let mut state = 7_u64;
        let mut random = |below: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % below
        };
        let records = &TABLES.records;
        let marks: Vec<char> = records
            .iter()
            .filter(|record| record.piece.class > 0)
            .map(|record| record.piece.character)
            .collect();
        let others: Vec<char> = records
            .iter()
            .map(|record| record.piece.character)
            .collect();
        let jamo: Vec<char> = ('\u{1100}'..='\u{11FF}').collect();
        let syllables: Vec<char> = ('\u{AC00}'..='\u{AC7F}').collect();
        let ascii: Vec<char> = (' '..='~').collect();
        // Letters and symbols without a record, of two, three and four bytes.
        let plain: Vec<char> = "жщяλω北京市ไทย’€🙂🚲".chars().collect();
        assert!(plain.iter().all(|other| !others.contains(other)));
        let pools = [
            &marks, &marks, &marks, &others, &others, &jamo, &syllables, &ascii, &plain,
        ];
        for _ in 0..50_000 {
            let text: String = (0..2 + random(7))
                .map(|_| {
                    let pool = pools[random(pools.len())];
                    pool[random(pool.len())]
                })
                .collect();
            assert_as_the_crate(&text);
        }
    }

    #[test]
    fn texts_whose_order_or_place_matters() {
        for text in [
            "",
            "\u{301}",                     // a mark with nothing before it
            "\u{301}\u{323}a",             // two, in the wrong order
            "a\u{301}\u{323}",             // the wrong order: the dot below composes first
            "a\u{323}\u{301}",             // the right order
            "a\u{301}\u{301}",             // the second of a class stays
            "a\u{35D}\u{301}",             // a mark of a higher class before one that composes
            "e\u{334}\u{301}",             // one of a lower class that stays between
            "\u{1E9B}\u{323}",             // Annex #15's example, other in all four forms
            "\u{958}",                     // a composition exclusion stays decomposed in NFC
            "\u{344}",                     // so does a mark that decomposes into two
            "\u{212B}\u{2126}",            // characters that are another one in every form
            "\u{FDFA}",                    // the longest compatibility decomposition
            "\u{9C7}\u{9BE}",              // a starter that joins the one before it
            "\u{9C7}\u{334}\u{9BE}",       // and does not over a mark
            "\u{1611E}\u{1611E}\u{1611E}", // a character that joins itself
            "\u{D55C}\u{AE00}",            // Hangul syllables, with and without a trail
            "\u{1112}\u{1161}\u{11AB}",    // the same from their parts
            "\u{D558}\u{11AB}",            // a syllable takes a trail
            "\u{D55C}\u{11AB}",            // but not a second one
            "\u{D558}\u{11A7}",            // nor the number before the first trail
            "\u{1112}\u{334}\u{1161}",     // and nothing over a mark
            "caf\u{E9} \u{FB01} \u{10FFFF}\0",
        ] {
            assert_as_the_crate(text);
        }
        assert_eq!(
            normalize("a\u{301}\u{323}", NormalForm::Nfc),
            "\u{1EA1}\u{301}"
        );
        assert_eq!(normalize("\u{D558}\u{11AB}", NormalForm::Nfc), "\u{D55C}");
        assert_eq!(normalize("\u{958}", NormalForm::Nfc), "\u{915}\u{93C}");
    }

    /// More marks on one character than any script writes.
    #[test]
    fn a_long_run_of_marks_is_ordered() {
        let marks = "\u{301}\u{323}\u{334}\u{302}".repeat(20_000);
        assert_as_the_crate(&format!("a{marks}b"));
    }

    #[test]
    fn a_text_that_cannot_change_is_not_copied() {
        for form in FORMS {
            assert!(matches!(normalize("Amsterdam", form), Cow::Borrowed(_)));
        }
        let accented = "Z\u{FC}rich, K\u{F8}benhavn, \u{2BF}";
        assert!(matches!(
            normalize(accented, NormalForm::Nfc),
            Cow::Borrowed(_)
        ));
        assert_as_the_crate(accented);
    }

    #[test]
    fn a_form_is_named_in_capitals() {
        assert_eq!(NormalForm::from_name("NFKD"), Some(NormalForm::Nfkd));
        assert_eq!(NormalForm::from_name("nfc"), None);
        assert_eq!(NormalForm::from_name("NFX"), None);
    }
}
