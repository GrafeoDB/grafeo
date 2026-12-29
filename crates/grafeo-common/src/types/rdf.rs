//! RDF Terms.
//!
//! RDF terms are the building blocks of triples. There are four types:
//! - IRIs (Internationalized Resource Identifiers)
//! - Blank nodes (anonymous nodes)
//! - Literals (data values)
//! - Variables (for query patterns, not stored)

use crate::storage::log_record::TermRecord;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::Arc;

/// The error of code that meets a kind of RDF term it does not handle: a
/// kind a later release adds to [`Term`] (such as an RDF 1.2 triple term).
/// Every place outside this crate that matches on a term's kind returns it
/// for a kind it does not know, never a default value.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unsupported RDF term kind: {0}")]
pub struct UnsupportedTermKind(String);

impl UnsupportedTermKind {
    /// The error for `term`, which names it.
    #[must_use]
    pub fn of(term: &Term) -> Self {
        Self(format!("{term:?}"))
    }
}

impl From<UnsupportedTermKind> for crate::utils::error::Error {
    fn from(error: UnsupportedTermKind) -> Self {
        crate::utils::error::QueryError::unsupported(error.to_string()).into()
    }
}

/// An RDF term.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Term {
    /// An IRI (Internationalized Resource Identifier).
    Iri(Iri),
    /// A blank node (anonymous node).
    BlankNode(BlankNode),
    /// A literal value.
    Literal(Literal),
}

impl Term {
    /// The heap bytes of the term's text: the allocation of each string it
    /// holds (an IRI, a blank node's id, a literal's value, datatype and
    /// language tag). A shared datatype constant (see `TermId`) counts
    /// nothing.
    #[must_use]
    pub fn text_bytes(&self) -> usize {
        self.text_bytes_where(|_| true)
    }

    /// [`text_bytes`](Self::text_bytes) of the strings nothing else holds
    /// (by their reference counts, at the time of the call).
    #[must_use]
    pub fn unshared_text_bytes(&self) -> usize {
        self.text_bytes_where(|text| Arc::strong_count(text) == 1)
    }

    /// Whether this term holds `other`'s text, the same allocation, not a
    /// copy of it: a term cloned from the other (or the other from it).
    #[must_use]
    pub fn shares_text_with(&self, other: &Term) -> bool {
        match (self, other) {
            (Term::Iri(a), Term::Iri(b)) => Arc::ptr_eq(&a.value, &b.value),
            (Term::BlankNode(a), Term::BlankNode(b)) => Arc::ptr_eq(&a.id, &b.id),
            (Term::Literal(a), Term::Literal(b)) => Arc::ptr_eq(&a.value, &b.value),
            _ => false,
        }
    }

    fn text_bytes_where(&self, counts: impl Fn(&Arc<str>) -> bool) -> usize {
        let string = |text: &Arc<str>| {
            if counts(text) {
                (2 * std::mem::size_of::<usize>() + text.len())
                    .next_multiple_of(std::mem::align_of::<usize>())
            } else {
                0
            }
        };
        match self {
            Term::Iri(iri) => string(&iri.value),
            Term::BlankNode(blank) => string(&blank.id),
            Term::Literal(literal) => {
                let datatype = if super::term_id::is_shared_datatype(&literal.datatype) {
                    0
                } else {
                    string(&literal.datatype)
                };
                string(&literal.value) + datatype + literal.language.as_ref().map_or(0, string)
            }
        }
    }

    /// Creates an IRI term.
    #[inline]
    pub fn iri(value: impl Into<Arc<str>>) -> Self {
        Term::Iri(Iri::new(value))
    }

    /// Creates a blank node term.
    #[inline]
    pub fn blank(id: impl Into<Arc<str>>) -> Self {
        Term::BlankNode(BlankNode::new(id))
    }

    /// Creates a simple literal (xsd:string).
    #[inline]
    pub fn literal(value: impl Into<Arc<str>>) -> Self {
        Term::Literal(Literal::simple(value))
    }

    /// Creates a typed literal.
    #[inline]
    pub fn typed_literal(value: impl Into<Arc<str>>, datatype: impl Into<Arc<str>>) -> Self {
        Term::Literal(Literal::typed(value, datatype))
    }

    /// Creates a language-tagged literal.
    #[inline]
    pub fn lang_literal(value: impl Into<Arc<str>>, lang: impl Into<Arc<str>>) -> Self {
        Term::Literal(Literal::with_language(value, lang))
    }

    /// Returns true if this term is an IRI.
    #[inline]
    #[must_use]
    pub fn is_iri(&self) -> bool {
        matches!(self, Term::Iri(_))
    }

    /// Returns true if this term is a blank node.
    #[inline]
    #[must_use]
    pub fn is_blank_node(&self) -> bool {
        matches!(self, Term::BlankNode(_))
    }

    /// Returns true if this term is a literal.
    #[inline]
    #[must_use]
    pub fn is_literal(&self) -> bool {
        matches!(self, Term::Literal(_))
    }

    /// Returns the IRI if this term is an IRI.
    #[inline]
    #[must_use]
    pub fn as_iri(&self) -> Option<&Iri> {
        match self {
            Term::Iri(iri) => Some(iri),
            _ => None,
        }
    }

    /// Returns the blank node if this term is a blank node.
    #[inline]
    #[must_use]
    pub fn as_blank_node(&self) -> Option<&BlankNode> {
        match self {
            Term::BlankNode(bn) => Some(bn),
            _ => None,
        }
    }

    /// Returns the literal if this term is a literal.
    #[inline]
    #[must_use]
    pub fn as_literal(&self) -> Option<&Literal> {
        match self {
            Term::Literal(lit) => Some(lit),
            _ => None,
        }
    }
}

impl Term {
    /// The value a query reads for this term: an IRI as its text, a blank
    /// node as `_:` and its label, a numeric literal as its number (see
    /// [`Literal::numeric_value`]) and any other literal as its lexical form.
    #[must_use]
    pub fn query_value(&self) -> crate::types::Value {
        use crate::types::Value;
        match self {
            Term::Iri(iri) => Value::from(iri.as_str()),
            Term::BlankNode(node) => Value::from(format!("_:{}", node.id())),
            Term::Literal(literal) => literal
                .numeric_value()
                .unwrap_or_else(|| Value::from(literal.value())),
        }
    }

    /// The value an export to a table holds for this term: a literal of a
    /// known XSD type as its native value (see [`Literal::native_value`]),
    /// an IRI as its text, a blank node as `_:` and its label, and any other
    /// literal as its lexical form, without its language tag or datatype. An
    /// `xsd:integer` or `xsd:decimal` past the 38 digits of a decimal is its
    /// lexical form too, which is exact where its nearest float is not.
    #[must_use]
    pub fn export_value(&self) -> crate::types::Value {
        use crate::types::Value;
        match self {
            Term::Literal(literal) => match literal.native_value() {
                Some(Value::Float64(_))
                    if literal.has_numeric_datatype()
                        && literal.datatype() != Literal::XSD_DOUBLE
                        && literal.datatype() != "http://www.w3.org/2001/XMLSchema#float" =>
                {
                    Value::from(literal.value())
                }
                Some(native) => native,
                None => Value::from(literal.value()),
            },
            other => Value::from(other.lexical_text()),
        }
    }

    /// The text of this term without its kind: an IRI as itself, a blank
    /// node as `_:` and its label, a literal as its lexical form (without
    /// its language tag or datatype), so `"025"^^xsd:integer` is `025`.
    #[must_use]
    pub fn lexical_text(&self) -> String {
        match self {
            Term::Iri(iri) => iri.as_str().to_string(),
            Term::BlankNode(node) => format!("_:{}", node.id()),
            Term::Literal(literal) => literal.value().to_string(),
        }
    }

    /// Reads a term from its N-Triples string, the inverse of the term's
    /// [`Display`](fmt::Display): `Term::from_ntriples(&term.to_string())`
    /// gives `term` back for every term.
    ///
    /// The forms:
    /// - `<iri>` for IRIs: everything between the first `<` and the last `>`
    /// - `_:id` for blank nodes: everything after `_:`
    /// - `"value"` for simple literals
    /// - `"value"^^<type>` for typed literals
    /// - `"value"@lang` for language-tagged literals: everything after `@`
    ///
    /// The string is read as it is: whitespace before or after a term is
    /// refused, and whitespace inside an id, a tag or an IRI belongs to it. A
    /// literal's value is UTF-8 text with the N-Triples escapes: a backslash
    /// before `t`, `b`, `n`, `r`, `f`, `"`, `'` or a backslash stands for
    /// that character, and before `u` with 4 or `U` with 8 hexadecimal digits
    /// for the Unicode scalar value they spell. IRIs, ids, tags and datatypes
    /// have no escapes, as [`Display`](fmt::Display) writes none there.
    ///
    /// # Errors
    ///
    /// Returns a [`TermParseError`] naming what is wrong and where: an empty
    /// string, a string that starts as no term, an IRI without its closing
    /// `>`, a literal without its closing quote, an unknown or unfinished
    /// escape, an escape that spells no Unicode scalar value, or anything
    /// after a literal other than a language tag or a datatype.
    pub fn from_ntriples(s: &str) -> Result<Self, TermParseError> {
        if s.is_empty() {
            return Err(TermParseError::new(s, "an empty string"));
        }
        if let Some(rest) = s.strip_prefix('<') {
            let inner = rest
                .strip_suffix('>')
                .ok_or_else(|| TermParseError::new(s, "an IRI without its closing '>'"))?;
            return Ok(Term::Iri(Iri::new(inner)));
        }
        if let Some(id) = s.strip_prefix("_:") {
            return Ok(Term::BlankNode(BlankNode::new(id)));
        }
        if s.starts_with('"') {
            let (value, end) =
                read_literal_value(s).map_err(|reason| TermParseError::new(s, reason))?;
            let rest = &s[end..];
            return if rest.is_empty() {
                Ok(Term::Literal(Literal::simple(value)))
            } else if let Some(language) = rest.strip_prefix('@') {
                Ok(Term::Literal(Literal::with_language(value, language)))
            } else if let Some(datatype) = rest
                .strip_prefix("^^<")
                .and_then(|datatype| datatype.strip_suffix('>'))
            {
                Ok(Term::Literal(Literal::typed(value, datatype)))
            } else {
                Err(TermParseError::new(
                    s,
                    format!(
                        "text after the literal's closing quote at byte {end}, neither a \
                         language tag ('@') nor a datatype ('^^<...>')"
                    ),
                ))
            };
        }
        Err(TermParseError::new(
            s,
            "neither an IRI ('<'), a blank node ('_:') nor a literal ('\"')",
        ))
    }

    /// The term as an N-Triples, N-Quads or Turtle document writes it, so that a reader gives
    /// it back: an IRI or a datatype with [`escape_iri`], a blank node label with
    /// [`ntriples_label`]. A language tag has no escape: one that is no tag ([`is_language_tag`])
    /// is written as it is.
    #[must_use]
    pub fn document_form(&self) -> DocumentForm<'_> {
        DocumentForm(self)
    }

    /// Converts this term to its N-Triples string representation.
    ///
    /// Round-trips with [`from_ntriples`](Self::from_ntriples).
    pub fn to_ntriples(&self) -> String {
        self.to_string()
    }
}

/// A term as a document writes it (see [`Term::document_form`]).
pub struct DocumentForm<'a>(&'a Term);

impl fmt::Display for DocumentForm<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Term::Iri(iri) => write!(f, "<{}>", escape_iri(iri.as_str())),
            Term::BlankNode(node) => write!(f, "_:{}", ntriples_label(node.id())),
            Term::Literal(literal) => {
                write_lexical_form(f, literal.value())?;
                if let Some(language) = literal.language() {
                    write!(f, "@{language}")
                } else if literal.datatype() == Literal::XSD_STRING {
                    Ok(())
                } else {
                    write!(f, "^^<{}>", escape_iri(literal.datatype()))
                }
            }
        }
    }
}

/// `iri` as a document writes it between `<` and `>`: each character that an IRI in N-Triples,
/// N-Quads and Turtle may not hold as it is (a space or a control character, `<`, `>`, `"`,
/// `{`, `}`, `|`, `^`, a backtick, a backslash) as a `\u` escape, which their readers decode,
/// so every IRI is read back as it is.
#[must_use]
pub fn escape_iri(iri: &str) -> std::borrow::Cow<'_, str> {
    use std::fmt::Write as _;
    let escaped =
        |c: char| c <= ' ' || matches!(c, '<' | '>' | '"' | '{' | '}' | '|' | '^' | '`' | '\\');
    if !iri.contains(escaped) {
        return std::borrow::Cow::Borrowed(iri);
    }
    let mut written = String::with_capacity(iri.len() + 10);
    for c in iri.chars() {
        if escaped(c) {
            let _ = write!(written, "\\u{:04X}", u32::from(c));
        } else {
            written.push(c);
        }
    }
    std::borrow::Cow::Owned(written)
}

/// Whether `tag` is a language tag as N-Triples and Turtle write one (`LANGTAG`): letters,
/// then parts of letters and digits after a `-` (`en`, `en-GB`, `sgn-BE-fr`).
#[must_use]
pub fn is_language_tag(tag: &str) -> bool {
    let mut parts = tag.split('-');
    parts
        .next()
        .is_some_and(|first| !first.is_empty() && first.bytes().all(|b| b.is_ascii_alphabetic()))
        && parts.all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_alphanumeric()))
}

/// The label an N-Triples or N-Quads document writes for the blank node labelled `label`: the
/// label as it is when N-Triples allows it, otherwise a substitute (see [`turtle_label`]).
#[must_use]
pub fn ntriples_label(label: &str) -> std::borrow::Cow<'_, str> {
    document_label(label, true)
}

/// The label a Turtle document writes for the blank node labelled `label`: the label as it is
/// when Turtle allows it (as N-Triples, without `:`), otherwise a substitute: `_\u{b7}`, then the
/// label with each character a label may not hold, and each `.`, `:` and `\u{b7}`, written as
/// `\u{b7}`, its code point in hex and `\u{b7}`. A label that starts with `_\u{b7}` is
/// substituted too, so two labels are never written as one. Labels belong to their document,
/// so the graph a reader gets is the same.
#[must_use]
pub fn turtle_label(label: &str) -> std::borrow::Cow<'_, str> {
    document_label(label, false)
}

/// Whether `name` is the local part of a Turtle prefixed name as it is, without escapes or `%`
/// codes: the grammar of an N-Triples blank node label, which takes `:` anywhere.
#[must_use]
pub fn is_turtle_local_name(name: &str) -> bool {
    has_label_grammar(name, true)
}

/// Whether `c` may start a SPARQL variable or blank node label: a letter of the name grammar or
/// `_`; a variable and a label may also start with a digit.
#[must_use]
pub fn is_name_start_char(c: char) -> bool {
    is_label_start(c, false)
}

/// Whether `c` may follow the first character of a SPARQL or Turtle name: a start character, a
/// digit, `-`, `\u{b7}` or a combining mark of the name grammar. A variable takes all but `-`.
#[must_use]
pub fn is_name_char(c: char) -> bool {
    is_label_char(c, false)
}

/// Whether `label` follows the blank node label grammar of N-Triples (`colon`) or Turtle.
fn has_label_grammar(label: &str, colon: bool) -> bool {
    label
        .chars()
        .next()
        .is_some_and(|c| is_label_start(c, colon) || c.is_ascii_digit())
        && !label.ends_with('.')
        && label.chars().all(|c| is_label_char(c, colon) || c == '.')
}

fn document_label(label: &str, colon: bool) -> std::borrow::Cow<'_, str> {
    use std::fmt::Write as _;
    const MARK: char = '\u{b7}';
    if has_label_grammar(label, colon) && !label.starts_with("_\u{b7}") {
        return std::borrow::Cow::Borrowed(label);
    }
    let mut written = String::from("_\u{b7}");
    for c in label.chars() {
        if c != MARK && c != ':' && is_label_char(c, false) {
            written.push(c);
        } else {
            let _ = write!(written, "{MARK}{:x}{MARK}", u32::from(c));
        }
    }
    std::borrow::Cow::Owned(written)
}

/// A character that may start a blank node label, besides a digit, in N-Triples (`colon`),
/// which takes `:`, or in Turtle, which does not.
fn is_label_start(c: char, colon: bool) -> bool {
    c == '_'
        || (colon && c == ':')
        || c.is_ascii_alphabetic()
        || matches!(u32::from(c),
            0xC0..=0xD6 | 0xD8..=0xF6 | 0xF8..=0x2FF | 0x370..=0x37D | 0x37F..=0x1FFF
            | 0x200C..=0x200D | 0x2070..=0x218F | 0x2C00..=0x2FEF | 0x3001..=0xD7FF
            | 0xF900..=0xFDCF | 0xFDF0..=0xFFFD | 0x10000..=0xEFFFF)
}

/// A character that may follow the first of a blank node label in N-Triples (`colon`) or Turtle.
fn is_label_char(c: char, colon: bool) -> bool {
    is_label_start(c, colon)
        || c == '-'
        || c.is_ascii_digit()
        || matches!(u32::from(c), 0xB7 | 0x300..=0x36F | 0x203F..=0x2040)
}

/// Reads the value of the literal that starts `s` (with its opening quote):
/// the value with its escapes decoded, and the byte offset after the closing
/// quote. The error is the reason, with the byte offset where it applies.
fn read_literal_value(s: &str) -> Result<(String, usize), String> {
    let mut value = String::new();
    let mut chars = s.char_indices().skip(1);
    while let Some((offset, ch)) = chars.next() {
        match ch {
            '"' => return Ok((value, offset + 1)),
            '\\' => {
                let Some((_, escape)) = chars.next() else {
                    return Err(format!("an escape without its character at byte {offset}"));
                };
                let decoded = match escape {
                    't' => '\t',
                    'b' => '\x08',
                    'n' => '\n',
                    'r' => '\r',
                    'f' => '\x0c',
                    '"' => '"',
                    '\'' => '\'',
                    '\\' => '\\',
                    'u' => read_unicode_escape(&mut chars, 4, offset)?,
                    'U' => read_unicode_escape(&mut chars, 8, offset)?,
                    other => {
                        return Err(format!("an unknown escape '\\{other}' at byte {offset}"));
                    }
                };
                value.push(decoded);
            }
            other => value.push(other),
        }
    }
    Err("a literal without its closing quote".to_string())
}

/// Reads the `digits` hexadecimal digits of the escape at byte `offset` and
/// returns the character they spell.
///
/// # Errors
///
/// Returns the reason when a digit is missing, or when they spell no Unicode
/// scalar value (a surrogate, or a number above U+10FFFF).
pub fn read_unicode_escape(
    chars: &mut impl Iterator<Item = (usize, char)>,
    digits: usize,
    offset: usize,
) -> Result<char, String> {
    let mut code = 0u32;
    for _ in 0..digits {
        let digit = chars
            .next()
            .and_then(|(_, ch)| ch.to_digit(16))
            .ok_or_else(|| {
                format!("the escape at byte {offset} needs {digits} hexadecimal digits")
            })?;
        code = code * 16 + digit;
    }
    char::from_u32(code).ok_or_else(|| {
        format!(
            "the escape at byte {offset} spells U+{code:X}, which is not a Unicode scalar value"
        )
    })
}

/// The IRI that `text`, the text between an IRI's `<` and `>` in an
/// N-Triples or Turtle document (their `IRIREF`), spells: a backslash before
/// `u` with 4 or `U` with 8 hexadecimal digits stands for the Unicode scalar
/// value they spell, the only escapes an IRI has there. Text without a
/// backslash is returned as it is.
///
/// [`Term::from_ntriples`] does not decode these, as a term's own string
/// form writes none: a document parser calls this for each IRI it reads.
///
/// # Errors
///
/// Returns a [`TermParseError`] naming the escape and its byte offset: one
/// other than `\u` and `\U`, an unfinished one, or one that spells no
/// Unicode scalar value.
pub fn unescape_iri(text: &str) -> Result<std::borrow::Cow<'_, str>, TermParseError> {
    if !text.contains('\\') {
        return Ok(std::borrow::Cow::Borrowed(text));
    }
    let mut iri = String::with_capacity(text.len());
    let mut chars = text.char_indices();
    while let Some((offset, ch)) = chars.next() {
        if ch != '\\' {
            iri.push(ch);
            continue;
        }
        let decoded = match chars.next() {
            Some((_, 'u')) => read_unicode_escape(&mut chars, 4, offset),
            Some((_, 'U')) => read_unicode_escape(&mut chars, 8, offset),
            Some((_, other)) => Err(format!(
                "an escape '\\{other}' at byte {offset}, where an IRI has only '\\u' and '\\U'"
            )),
            None => Err(format!("an escape without its character at byte {offset}")),
        }
        .map_err(|reason| TermParseError::new(text, reason))?;
        iri.push(decoded);
    }
    Ok(std::borrow::Cow::Owned(iri))
}

/// The IRI that `reference`, an IRI as a document or a query writes it, stands for under the
/// base IRI `base`: the reference resolution of RFC 3986, section 5.2, without normalization, as
/// Turtle and SPARQL define it. An absolute IRI is returned as it is, and so is a relative one
/// when `base` itself is not absolute.
///
/// ```
/// use grafeo_common::types::rdf::resolve_iri;
///
/// let base = "http://example.org/people/alix";
/// assert_eq!(resolve_iri(base, "gus"), "http://example.org/people/gus");
/// assert_eq!(resolve_iri(base, "../cities"), "http://example.org/cities");
/// assert_eq!(resolve_iri(base, "#name"), "http://example.org/people/alix#name");
/// assert_eq!(resolve_iri(base, "https://grafeo.dev/"), "https://grafeo.dev/");
/// ```
#[must_use]
pub fn resolve_iri<'a>(base: &str, reference: &'a str) -> std::borrow::Cow<'a, str> {
    let (None, Some(scheme)) = (scheme_of(reference), scheme_of(base)) else {
        return std::borrow::Cow::Borrowed(reference);
    };
    let (base_authority, base_path, base_query, _) = iri_parts(&base[scheme.len() + 1..]);
    let (authority, path, query, fragment) = iri_parts(reference);
    let (authority, path, query) = if authority.is_some() {
        (authority, without_dot_segments(path), query)
    } else if path.is_empty() {
        (base_authority, base_path.to_string(), query.or(base_query))
    } else {
        let merged = if path.starts_with('/') {
            path.to_string()
        } else if base_authority.is_some() && base_path.is_empty() {
            format!("/{path}")
        } else {
            let directory = base_path.rfind('/').map_or(0, |slash| slash + 1);
            format!("{}{path}", &base_path[..directory])
        };
        (base_authority, without_dot_segments(&merged), query)
    };
    let mut iri = format!("{scheme}:");
    for (mark, part) in [
        ("//", authority),
        ("", Some(path.as_str())),
        ("?", query),
        ("#", fragment),
    ] {
        if let Some(part) = part {
            iri.push_str(mark);
            iri.push_str(part);
        }
    }
    std::borrow::Cow::Owned(iri)
}

/// The scheme of `iri` (`http`), if it has one: it is then absolute.
fn scheme_of(iri: &str) -> Option<&str> {
    let end = iri.find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')))?;
    (iri[end..].starts_with(':') && iri.starts_with(|c: char| c.is_ascii_alphabetic()))
        .then(|| &iri[..end])
}

/// The authority, path, query and fragment of `iri`, which has no scheme.
fn iri_parts(iri: &str) -> (Option<&str>, &str, Option<&str>, Option<&str>) {
    let (rest, fragment) = part_after(iri, '#');
    let (rest, query) = part_after(rest, '?');
    match rest.strip_prefix("//") {
        Some(rest) => {
            let end = rest.find('/').unwrap_or(rest.len());
            (Some(&rest[..end]), &rest[end..], query, fragment)
        }
        None => (None, rest, query, fragment),
    }
}

/// `text` up to the first `mark`, and what follows it if it has one.
fn part_after(text: &str, mark: char) -> (&str, Option<&str>) {
    match text.split_once(mark) {
        Some((before, after)) => (before, Some(after)),
        None => (text, None),
    }
}

/// `path` without its `.` and `..` segments (RFC 3986, section 5.2.4).
fn without_dot_segments(path: &str) -> String {
    let mut input = path;
    let mut output = String::with_capacity(path.len());
    while !input.is_empty() {
        if let Some(rest) = input
            .strip_prefix("../")
            .or_else(|| input.strip_prefix("./"))
        {
            input = rest;
        } else if input.starts_with("/./") {
            input = &input[2..];
        } else if input == "/." {
            input = "/";
        } else if input.starts_with("/../") || input == "/.." {
            input = if input.len() > 3 { &input[3..] } else { "/" };
            output.truncate(output.rfind('/').unwrap_or(0));
        } else if matches!(input, "." | "..") {
            input = "";
        } else {
            let start = usize::from(input.starts_with('/'));
            let end = input[start..]
                .find('/')
                .map_or(input.len(), |slash| start + slash);
            output.push_str(&input[..end]);
            input = &input[end..];
        }
    }
    output
}

/// How many characters of a refused string a [`TermParseError`] shows.
const EXCERPT_CHARS: usize = 64;

/// A string that [`Term::from_ntriples`] does not read as a term: what is
/// wrong, and the start of the string.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("not an N-Triples term ({reason}): {excerpt:?}")]
pub struct TermParseError {
    /// What is wrong, with the byte offset where it applies.
    reason: String,
    /// The string, cut after [`EXCERPT_CHARS`] characters.
    excerpt: String,
}

impl TermParseError {
    /// The error for `text`, which is not a term for `reason`.
    fn new(text: &str, reason: impl Into<String>) -> Self {
        let mut excerpt: String = text.chars().take(EXCERPT_CHARS).collect();
        if excerpt.len() < text.len() {
            excerpt.push_str("...");
        }
        Self {
            reason: reason.into(),
            excerpt,
        }
    }
}

impl fmt::Display for Term {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Term::Iri(iri) => write!(f, "{}", iri),
            Term::BlankNode(bn) => write!(f, "{}", bn),
            Term::Literal(lit) => write!(f, "{}", lit),
        }
    }
}

/// An IRI (Internationalized Resource Identifier).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Iri {
    /// The IRI string.
    value: Arc<str>,
}

impl Iri {
    /// Creates a new IRI.
    #[inline]
    pub fn new(value: impl Into<Arc<str>>) -> Self {
        Self {
            value: value.into(),
        }
    }

    /// Returns the IRI string.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.value
    }

    /// Returns the local name (part after last # or /).
    #[must_use]
    pub fn local_name(&self) -> &str {
        if let Some(pos) = self.value.rfind('#') {
            &self.value[pos + 1..]
        } else if let Some(pos) = self.value.rfind('/') {
            &self.value[pos + 1..]
        } else {
            &self.value
        }
    }

    /// Returns the namespace (part before local name).
    #[must_use]
    pub fn namespace(&self) -> &str {
        if let Some(pos) = self.value.rfind('#') {
            &self.value[..=pos]
        } else if let Some(pos) = self.value.rfind('/') {
            &self.value[..=pos]
        } else {
            ""
        }
    }
}

impl fmt::Display for Iri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<{}>", self.value)
    }
}

impl From<&str> for Iri {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for Iri {
    fn from(s: String) -> Self {
        Self::new(s)
    }
}

/// A blank node (anonymous node).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlankNode {
    /// The blank node identifier.
    id: Arc<str>,
}

impl BlankNode {
    /// Creates a new blank node with the given identifier.
    #[inline]
    pub fn new(id: impl Into<Arc<str>>) -> Self {
        Self { id: id.into() }
    }

    /// Returns the blank node identifier.
    #[inline]
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// A label that no other blank node has, made for one that a load or a query creates:
    /// `g`, 16 hex digits of a number drawn once per process (with the process id mixed in, so
    /// two processes forked after the draw differ), and a counter in hex. Only letters and
    /// digits, so a label made from it with `_` or `-` and more text is new too.
    #[must_use]
    pub fn fresh_label() -> String {
        use std::sync::OnceLock;
        use std::sync::atomic::{AtomicU64, Ordering};
        static RUN: OnceLock<u64> = OnceLock::new();
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let run = *RUN.get_or_init(crate::utils::random::next_u64);
        #[cfg(not(target_arch = "wasm32"))]
        let run = run ^ u64::from(std::process::id());
        format!("g{run:016x}{:x}", NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

impl fmt::Display for BlankNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "_:{}", self.id)
    }
}

/// An RDF literal (data value).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "LiteralFields")]
pub struct Literal {
    /// The lexical form (string value).
    value: Arc<str>,
    /// The datatype IRI (e.g., xsd:string, xsd:integer).
    datatype: Arc<str>,
    /// Optional language tag (e.g., "en", "de"), in lowercase (see
    /// [`Literal::with_language`]).
    language: Option<Arc<str>>,
}

/// The fields of a [`Literal`] as serde reads them, before the tag is put in
/// lowercase: the same shape, so the encoding does not change.
#[derive(Deserialize)]
struct LiteralFields {
    value: Arc<str>,
    datatype: Arc<str>,
    language: Option<Arc<str>>,
}

impl From<LiteralFields> for Literal {
    fn from(fields: LiteralFields) -> Self {
        Self {
            value: fields.value,
            datatype: fields.datatype,
            language: fields.language.map(lowercase_tag),
        }
    }
}

/// A language tag in lowercase: tags compare without case (BCP 47), and
/// RDF 1.2 keeps them in lowercase, so the same tag is the same term.
fn lowercase_tag(tag: Arc<str>) -> Arc<str> {
    if tag.bytes().any(|byte| byte.is_ascii_uppercase()) {
        Arc::from(tag.to_ascii_lowercase())
    } else {
        tag
    }
}

impl Literal {
    /// XSD namespace.
    pub const XSD: &'static str = "http://www.w3.org/2001/XMLSchema#";

    /// RDF namespace.
    pub const RDF: &'static str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";

    /// xsd:string datatype IRI.
    pub const XSD_STRING: &'static str = "http://www.w3.org/2001/XMLSchema#string";

    /// xsd:integer datatype IRI.
    pub const XSD_INTEGER: &'static str = "http://www.w3.org/2001/XMLSchema#integer";

    /// xsd:decimal datatype IRI.
    pub const XSD_DECIMAL: &'static str = "http://www.w3.org/2001/XMLSchema#decimal";

    /// xsd:double datatype IRI.
    pub const XSD_DOUBLE: &'static str = "http://www.w3.org/2001/XMLSchema#double";

    /// xsd:float datatype IRI.
    pub const XSD_FLOAT: &'static str = "http://www.w3.org/2001/XMLSchema#float";

    /// xsd:boolean datatype IRI.
    pub const XSD_BOOLEAN: &'static str = "http://www.w3.org/2001/XMLSchema#boolean";

    /// xsd:dateTime datatype IRI.
    pub const XSD_DATETIME: &'static str = "http://www.w3.org/2001/XMLSchema#dateTime";

    /// rdf:langString datatype IRI.
    pub const RDF_LANG_STRING: &'static str =
        "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString";

    /// Creates a simple string literal.
    #[inline]
    pub fn simple(value: impl Into<Arc<str>>) -> Self {
        Self {
            value: value.into(),
            datatype: Self::XSD_STRING.into(),
            language: None,
        }
    }

    /// Creates a typed literal.
    #[inline]
    pub fn typed(value: impl Into<Arc<str>>, datatype: impl Into<Arc<str>>) -> Self {
        Self {
            value: value.into(),
            datatype: datatype.into(),
            language: None,
        }
    }

    /// Creates a language-tagged literal. The tag is kept in lowercase, as
    /// RDF 1.2 does: tags compare without case, so `"Pomme"@FR` is the term
    /// `"Pomme"@fr`.
    #[inline]
    pub fn with_language(value: impl Into<Arc<str>>, language: impl Into<Arc<str>>) -> Self {
        Self {
            value: value.into(),
            datatype: Self::RDF_LANG_STRING.into(),
            language: Some(lowercase_tag(language.into())),
        }
    }

    /// Creates an integer literal.
    #[inline]
    pub fn integer(value: i64) -> Self {
        Self::typed(value.to_string(), Self::XSD_INTEGER)
    }

    /// Creates a double literal.
    #[inline]
    pub fn double(value: f64) -> Self {
        Self::typed(value.to_string(), Self::XSD_DOUBLE)
    }

    /// Creates a boolean literal.
    #[inline]
    pub fn boolean(value: bool) -> Self {
        Self::typed(if value { "true" } else { "false" }, Self::XSD_BOOLEAN)
    }

    /// Returns the lexical form.
    #[inline]
    #[must_use]
    pub fn value(&self) -> &str {
        &self.value
    }

    /// Returns the datatype IRI.
    #[inline]
    #[must_use]
    pub fn datatype(&self) -> &str {
        &self.datatype
    }

    /// Returns the language tag, if any.
    #[inline]
    #[must_use]
    pub fn language(&self) -> Option<&str> {
        self.language.as_deref()
    }

    /// Returns true if this is a simple string literal.
    #[inline]
    #[must_use]
    pub fn is_simple(&self) -> bool {
        self.datatype.as_ref() == Self::XSD_STRING && self.language.is_none()
    }

    /// Returns true if this literal has a language tag.
    #[inline]
    #[must_use]
    pub fn is_lang_string(&self) -> bool {
        self.language.is_some()
    }

    /// Attempts to parse the literal as an integer.
    #[must_use]
    pub fn as_integer(&self) -> Option<i64> {
        self.value.parse().ok()
    }

    /// Attempts to parse the literal as a double.
    #[must_use]
    pub fn as_double(&self) -> Option<f64> {
        self.value.parse().ok()
    }

    /// Attempts to parse the literal as a boolean.
    #[must_use]
    pub fn as_boolean(&self) -> Option<bool> {
        match self.value.as_ref() {
            "true" | "1" => Some(true),
            "false" | "0" => Some(false),
            _ => None,
        }
    }

    /// The number a numeric literal stands for: an `xsd:integer`, or an
    /// integer type XSD derives from it (`xsd:int`, `xsd:long`,
    /// `xsd:nonNegativeInteger` and the others), as an `Int64` when it fits;
    /// an `xsd:decimal` as a `Decimal` with its scale; an `xsd:double` or
    /// `xsd:float` as a `Float64`. `None` for another datatype, and for a
    /// lexical form that is not one of the type (`"abc"^^xsd:integer`).
    #[must_use]
    pub fn numeric_value(&self) -> Option<crate::types::Value> {
        use crate::types::{Decimal, Value};
        let name = self
            .datatype
            .strip_prefix("http://www.w3.org/2001/XMLSchema#")?;
        let text = self.value.trim();
        match name {
            "integer" | "int" | "long" | "short" | "byte" | "nonNegativeInteger"
            | "positiveInteger" | "negativeInteger" | "nonPositiveInteger" | "unsignedLong"
            | "unsignedInt" | "unsignedShort" | "unsignedByte" => {
                text.parse::<i64>().ok().map(Value::Int64)
            }
            "decimal" => Decimal::parse(text).ok().map(Value::Decimal),
            "double" | "float" => text.parse::<f64>().ok().map(Value::Float64),
            _ => None,
        }
    }

    /// Whether the literal's datatype is a numeric type of XPath, whatever
    /// its text: `xsd:integer` and the types derived from it,
    /// `xsd:decimal`, `xsd:float` and `xsd:double`.
    #[must_use]
    pub fn has_numeric_datatype(&self) -> bool {
        let datatype = self.datatype();
        self.language.is_none()
            && (crate::types::rdf_order::XSD_INTEGER_TYPES.contains(&datatype)
                || [
                    Self::XSD_DECIMAL,
                    Self::XSD_DOUBLE,
                    "http://www.w3.org/2001/XMLSchema#float",
                ]
                .contains(&datatype))
    }

    /// The value of the literal as a query computes with it: an
    /// `xsd:integer` or a type derived from it as an `Int64` (a `Decimal`
    /// past the `i64` range), an `xsd:decimal` as a `Decimal`, an
    /// `xsd:double` or `xsd:float` as a `Float64`, an `xsd:boolean` as a
    /// `Bool`, a simple literal or an `xsd:string` as a `String`, an
    /// `xsd:date`, `xsd:dateTime`, `xsd:time` or `xsd:duration` as its
    /// temporal value. `None` for a tagged literal, a literal of another
    /// datatype, and a literal whose text is not of its type
    /// (`"abc"^^xsd:integer`).
    #[must_use]
    pub fn native_value(&self) -> Option<crate::types::Value> {
        use crate::types::{Date, Duration, Time, Value};
        if self.language.is_some() {
            return None;
        }
        if self.datatype.as_ref() == Self::XSD_STRING {
            return Some(Value::from(self.value.as_ref()));
        }
        let name = self
            .datatype
            .strip_prefix("http://www.w3.org/2001/XMLSchema#")?;
        let text = self.value.trim();
        match name {
            "integer" | "int" | "long" | "short" | "byte" | "nonNegativeInteger"
            | "positiveInteger" | "negativeInteger" | "nonPositiveInteger" | "unsignedLong"
            | "unsignedInt" | "unsignedShort" | "unsignedByte" => integer_value(text),
            "decimal" => decimal_value(text),
            "double" | "float" => double_value(text).map(Value::Float64),
            "boolean" => match text {
                "true" | "1" => Some(Value::Bool(true)),
                "false" | "0" => Some(Value::Bool(false)),
                _ => None,
            },
            "date" => Date::parse(text).map(Value::Date),
            "dateTime" => datetime_value(text),
            "time" => Time::parse(text).map(Value::Time),
            "duration" | "dayTimeDuration" | "yearMonthDuration" => {
                Duration::parse(text).map(Value::Duration)
            }
            _ => None,
        }
    }
}

/// An `xsd:integer` lexical form: an optional sign and digits.
fn integer_value(text: &str) -> Option<crate::types::Value> {
    use crate::types::{Decimal, Value};
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    match text.parse::<i64>() {
        Ok(integer) => Some(Value::Int64(integer)),
        // XPath integers are unbounded: past i64 as an integral decimal.
        Err(_) => Decimal::parse(text).ok().map(Value::Decimal),
    }
}

/// An `xsd:decimal` lexical form: an optional sign, digits and at most one
/// point, no exponent.
fn decimal_value(text: &str) -> Option<crate::types::Value> {
    use crate::types::{Decimal, Value};
    let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
    let valid = unsigned.bytes().any(|byte| byte.is_ascii_digit())
        && unsigned
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'.')
        && unsigned.bytes().filter(|&byte| byte == b'.').count() <= 1;
    if !valid {
        return None;
    }
    match Decimal::parse(text) {
        Ok(decimal) => Some(Value::Decimal(decimal)),
        // More than 38 digits: still a number, the nearest double.
        Err(_) => text.parse::<f64>().ok().map(Value::Float64),
    }
}

/// An `xsd:double` lexical form: a decimal with an optional exponent, `INF`,
/// `+INF`, `-INF` or `NaN`.
fn double_value(text: &str) -> Option<f64> {
    match text {
        "INF" | "+INF" => return Some(f64::INFINITY),
        "-INF" => return Some(f64::NEG_INFINITY),
        "NaN" => return Some(f64::NAN),
        _ => {}
    }
    let valid = text.bytes().any(|byte| byte.is_ascii_digit())
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'+' | b'-' | b'.' | b'e' | b'E'));
    if valid {
        text.parse::<f64>().ok()
    } else {
        None
    }
}

/// An `xsd:dateTime`: zoned when it has an offset, local otherwise.
fn datetime_value(text: &str) -> Option<crate::types::Value> {
    use crate::types::{Date, Time, Timestamp, Value, ZonedDatetime};
    if let Some(zoned) = ZonedDatetime::parse(text) {
        return Some(Value::ZonedDatetime(zoned));
    }
    let pos = text.find('T')?;
    let date = Date::parse(&text[..pos])?;
    let time = Time::parse(&text[pos + 1..])?;
    if time.offset_seconds().is_some() {
        return None;
    }
    Timestamp::checked_from_date_time(date, time).map(Value::Timestamp)
}

/// `value` as a literal's quoted lexical form, with its escapes.
fn write_lexical_form(f: &mut fmt::Formatter<'_>, value: &str) -> fmt::Result {
    write!(f, "\"")?;
    for ch in value.chars() {
        match ch {
            '"' => write!(f, "\\\"")?,
            '\\' => write!(f, "\\\\")?,
            '\n' => write!(f, "\\n")?,
            '\r' => write!(f, "\\r")?,
            '\t' => write!(f, "\\t")?,
            _ => write!(f, "{ch}")?,
        }
    }
    write!(f, "\"")
}

impl fmt::Display for Literal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_lexical_form(f, &self.value)?;

        if let Some(ref lang) = self.language {
            write!(f, "@{}", lang)
        } else if self.datatype.as_ref() != Self::XSD_STRING {
            write!(f, "^^<{}>", self.datatype)
        } else {
            Ok(())
        }
    }
}

/// A term as a log record or a change set stores it: every part kept as
/// it is, so [`Term::from`] the record gives the term back.
impl From<&Term> for TermRecord {
    fn from(term: &Term) -> Self {
        match term {
            Term::Iri(iri) => Self::Iri(iri.as_str().to_string()),
            Term::BlankNode(blank) => Self::Blank(blank.id().to_string()),
            Term::Literal(literal) => Self::Literal {
                value: literal.value.to_string(),
                datatype: literal.datatype.to_string(),
                language: literal.language.as_deref().map(ToString::to_string),
            },
        }
    }
}

/// The term a log record or a change set stores.
impl From<&TermRecord> for Term {
    fn from(record: &TermRecord) -> Self {
        match record {
            TermRecord::Iri(iri) => Self::iri(iri.as_str()),
            TermRecord::Blank(id) => Self::blank(id.as_str()),
            TermRecord::Literal {
                value,
                datatype,
                language,
            } => Self::Literal(Literal {
                value: value.as_str().into(),
                datatype: datatype.as_str().into(),
                language: language.as_deref().map(|tag| lowercase_tag(tag.into())),
            }),
        }
    }
}

/// Term fixtures shared by the tests of this crate and of grafeo-core.
#[cfg(any(test, feature = "testing-rdf-terms"))]
#[doc(hidden)]
pub mod testing {
    use super::{Literal, Term};

    /// `~` stands for a backslash in the N-Triples strings of these tests.
    #[must_use]
    pub fn escaped(text: &str) -> String {
        text.replace('~', "\\")
    }

    /// Terms whose N-Triples strings hold non-ASCII text, every character
    /// `Display` escapes, and whitespace that belongs to the term.
    #[must_use]
    pub fn unusual_terms() -> Vec<Term> {
        vec![
            Term::literal("Kraków"),
            Term::literal("Ámsterdam"),
            Term::literal("🚲 naar Amsterdam"),
            Term::literal("阿姆斯特丹"),
            Term::lang_literal("アムステルダム", "ja"),
            Term::lang_literal("Praha", "cs"),
            Term::lang_literal("Berlin", "de-DE"),
            Term::lang_literal(" Paris ", "fr "),
            Term::lang_literal("", ""),
            Term::typed_literal("1030", Literal::XSD_INTEGER),
            Term::typed_literal("Kraków", "http://example.org/types/miasto"),
            Term::typed_literal("Gus", "http://example.org/a>b"),
            Term::literal("Gus \"de bus\"\nAmsterdam\r\t\\"),
            Term::literal("\x08\x0c'"),
            Term::literal(escaped("~u00F3 stays six characters")),
            Term::literal(""),
            Term::literal("  Mia  "),
            Term::blank("b0"),
            Term::blank("b0 "),
            Term::blank(" Vincent"),
            Term::blank("jules@paris"),
            Term::blank("Kraków"),
            Term::blank(""),
            Term::iri("http://example.org/Kraków"),
            Term::iri("http://example.org/a b"),
            Term::iri("http://example.org/<a>"),
            Term::iri(""),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{escaped, unusual_terms};
    use super::*;

    /// Two labels give two document labels: the mark is escaped too, so a label that holds the
    /// escape of another (`a\u{b7}3a\u{b7}b` beside `a:b`) stays apart from it on a reload.
    #[test]
    fn a_label_holding_an_escape_stays_apart_from_the_escaped_label() {
        for colon in [false, true] {
            let escaped = document_label("a:b c", colon);
            let holding = document_label("a\u{b7}3a\u{b7}b c", colon);
            assert_eq!(
                holding, "_\u{b7}a\u{b7}b7\u{b7}3a\u{b7}b7\u{b7}b\u{b7}20\u{b7}c",
                "colon {colon}"
            );
            assert_ne!(escaped, holding, "colon {colon}");
        }
    }

    #[test]
    fn a_document_writes_every_iri_with_its_escapes() {
        for (iri, written) in [
            ("http://ex.org/a", "http://ex.org/a"),
            ("Krak\u{f3}w", "Krak\u{f3}w"),
            ("a>b", "a\\u003Eb"),
            ("a b", "a\\u0020b"),
            ("a\\b", "a\\u005Cb"),
            ("a\nb\u{7f}", "a\\u000Ab\u{7f}"),
            (
                "<\"{}|^`",
                "\\u003C\\u0022\\u007B\\u007D\\u007C\\u005E\\u0060",
            ),
        ] {
            assert_eq!(escape_iri(iri), written, "{iri:?}");
            assert_eq!(
                Term::iri(iri).document_form().to_string(),
                format!("<{written}>")
            );
            assert_eq!(
                Term::typed_literal("1", iri).document_form().to_string(),
                format!("\"1\"^^<{written}>")
            );
            assert_eq!(unescape_iri(written).unwrap(), iri, "read back");
        }
        assert_eq!(
            Term::lang_literal("a\"b", "en").document_form().to_string(),
            "\"a\\\"b\"@en"
        );
    }

    #[test]
    fn a_document_writes_a_label_it_cannot_hold_under_one_of_its_own() {
        for label in [
            "b0",
            "0",
            "_a",
            "a-b",
            "a.b",
            "\u{e9}\u{e9}n",
            "a\u{b7}b",
            "a\u{300}",
        ] {
            assert_eq!(ntriples_label(label), label);
            assert_eq!(turtle_label(label), label);
        }
        assert_eq!(ntriples_label("a:b"), "a:b");
        assert_eq!(turtle_label("a:b"), "_\u{b7}a\u{b7}3a\u{b7}b");
        let odd = [
            "", "-a", ".a", "a.", "a b", "a\u{a0}b", "a<b", "a>b", "a\"b", "a\\b", "\u{d7}", ":a",
            "\u{b7}a", "_\u{b7}a", "_\u{b7}",
        ];
        let mut written = std::collections::HashSet::new();
        for label in odd.iter().chain(&["a:b", "b0", "_a", "a\u{b7}3a\u{b7}b"]) {
            for form in [ntriples_label(label), turtle_label(label)] {
                assert!(
                    form.chars().all(|c| is_label_char(c, true) || c == '.')
                        && !form.ends_with('.')
                        && form.chars().next().is_some_and(|c| is_label_start(c, true)),
                    "{label:?} is written {form:?}"
                );
            }
            assert!(
                written.insert(turtle_label(label)),
                "{label:?}: two labels as one"
            );
        }
        for label in odd {
            assert!(turtle_label(label).starts_with("_\u{b7}"), "{label:?}");
            // N-Triples labels may hold a colon anywhere, Turtle labels nowhere.
            let kept = label.starts_with(':');
            assert_eq!(ntriples_label(label) == *label, kept, "{label:?}");
        }
        assert_eq!(ntriples_label("a:b"), "a:b");
    }

    #[test]
    fn a_language_tag_has_letters_then_parts_of_letters_and_digits() {
        for tag in ["en", "en-GB", "sgn-BE-fr", "x-1"] {
            assert!(is_language_tag(tag), "{tag:?}");
        }
        for tag in ["", "1en", "en-", "-en", "en--GB", "en GB", "e.n", "\u{e9}"] {
            assert!(!is_language_tag(tag), "{tag:?}");
        }
    }

    #[test]
    fn a_fresh_label_is_new_and_written_as_it_is() {
        let labels: std::collections::HashSet<String> =
            (0..10_000).map(|_| BlankNode::fresh_label()).collect();
        assert_eq!(labels.len(), 10_000);
        for label in &labels {
            assert!(label.bytes().all(|b| b.is_ascii_alphanumeric()), "{label}");
            assert_eq!(ntriples_label(label), *label);
            assert_eq!(turtle_label(label), *label);
        }
    }

    #[test]
    fn an_unsupported_term_kind_is_an_error_that_names_the_term() {
        let error = UnsupportedTermKind::of(&Term::iri("http://example.org/a"));
        let message = error.to_string();
        assert!(
            message.starts_with("unsupported RDF term kind: "),
            "{message}"
        );
        assert!(message.contains("http://example.org/a"), "{message}");
        let error = crate::utils::error::Error::from(error);
        assert_eq!(error.error_code().as_str(), "GRAFEO-Q004", "{error}");
        assert!(
            error.to_string().contains("unsupported RDF term kind"),
            "{error}"
        );
    }
    use crate::types::{Decimal, Value};

    #[test]
    fn numeric_literals_read_as_numbers_of_their_type() {
        const XSD: &str = "http://www.w3.org/2001/XMLSchema#";
        let typed = |text: &str, name: &str| Term::typed_literal(text, format!("{XSD}{name}"));
        for (term, expected) in [
            (typed("30", "integer"), Value::Int64(30)),
            (typed("-7", "int"), Value::Int64(-7)),
            (typed("019", "long"), Value::Int64(19)),
            (typed("5", "nonNegativeInteger"), Value::Int64(5)),
            (typed("255", "unsignedByte"), Value::Int64(255)),
            (
                typed("2.50", "decimal"),
                Value::Decimal(Decimal::parse("2.50").unwrap()),
            ),
            (typed("1.5E0", "double"), Value::Float64(1.5)),
            (typed("0.25", "float"), Value::Float64(0.25)),
            (typed("INF", "double"), Value::Float64(f64::INFINITY)),
            // An ill-typed literal, and an integer past i64, keep their text.
            (typed("abc", "integer"), Value::from("abc")),
            (
                typed("99999999999999999999", "integer"),
                Value::from("99999999999999999999"),
            ),
            (typed("1e3", "decimal"), Value::from("1e3")),
            // Other datatypes, plain literals, IRIs and blank nodes.
            (typed("true", "boolean"), Value::from("true")),
            (Term::literal("30"), Value::from("30")),
            (Term::iri("http://ex.org/a"), Value::from("http://ex.org/a")),
            (Term::blank("b0"), Value::from("_:b0")),
        ] {
            assert_eq!(term.query_value(), expected, "{term}");
        }
        let decimal = typed("2.50", "decimal").query_value();
        assert_eq!(format!("{decimal:?}"), "Decimal(2.50)", "the scale is kept");
    }

    #[test]
    fn test_iri_creation() {
        let iri = Iri::new("http://example.org/resource");
        assert_eq!(iri.as_str(), "http://example.org/resource");
        assert_eq!(iri.local_name(), "resource");
        assert_eq!(iri.namespace(), "http://example.org/");
    }

    #[test]
    fn test_iri_with_fragment() {
        let iri = Iri::new("http://xmlns.com/foaf/0.1#Person");
        assert_eq!(iri.local_name(), "Person");
        assert_eq!(iri.namespace(), "http://xmlns.com/foaf/0.1#");
    }

    #[test]
    fn test_blank_node() {
        let bn = BlankNode::new("b0");
        assert_eq!(bn.id(), "b0");
        assert_eq!(bn.to_string(), "_:b0");
    }

    #[test]
    fn test_simple_literal() {
        let lit = Literal::simple("Hello");
        assert_eq!(lit.value(), "Hello");
        assert_eq!(lit.datatype(), Literal::XSD_STRING);
        assert!(lit.is_simple());
        assert!(!lit.is_lang_string());
    }

    /// XSD has no seconds in an offset: such a literal is ill-typed, with no
    /// value.
    #[test]
    fn an_offset_with_seconds_is_no_xsd_value() {
        let has_value = |text: &str, name: &str| {
            Literal::typed(text, format!("http://www.w3.org/2001/XMLSchema#{name}"))
                .native_value()
                .is_some()
        };
        for (text, name) in [("12:34:56", "time"), ("2024-03-15T12:34:56", "dateTime")] {
            assert!(has_value(&format!("{text}+02:05"), name), "{name}");
            assert!(!has_value(&format!("{text}+02:05:59"), name), "{name}");
        }
    }

    #[test]
    fn test_typed_literal() {
        let lit = Literal::integer(42);
        assert_eq!(lit.value(), "42");
        assert_eq!(lit.datatype(), Literal::XSD_INTEGER);
        assert_eq!(lit.as_integer(), Some(42));
    }

    #[test]
    fn test_lang_literal() {
        let lit = Literal::with_language("Bonjour", "fr");
        assert_eq!(lit.value(), "Bonjour");
        assert_eq!(lit.language(), Some("fr"));
        assert!(lit.is_lang_string());
    }

    /// A tag is kept in lowercase, however it is written or read back, so
    /// the same tag in another case is the same term (RDF 1.2).
    #[test]
    fn a_language_tag_is_kept_in_lowercase() {
        let upper = Term::lang_literal("Pomme", "FR-be");
        assert_eq!(upper, Term::lang_literal("Pomme", "fr-BE"));
        assert_eq!(
            upper.as_literal().and_then(Literal::language),
            Some("fr-be")
        );
        assert_eq!(
            Term::from_ntriples(r#""Pomme"@FR"#).unwrap(),
            Term::lang_literal("Pomme", "fr")
        );
        let record = TermRecord::from(&upper);
        assert_eq!(Term::from(&record), upper, "a WAL record");

        // serde reads a tag another writer kept in its case.
        #[derive(Serialize)]
        struct Written<'a> {
            value: &'a str,
            datatype: &'a str,
            language: Option<&'a str>,
        }
        let config = bincode::config::standard();
        let bytes = bincode::serde::encode_to_vec(
            Written {
                value: "Pomme",
                datatype: Literal::RDF_LANG_STRING,
                language: Some("NL"),
            },
            config,
        )
        .unwrap();
        let (read, _): (Literal, usize) =
            bincode::serde::decode_from_slice(&bytes, config).unwrap();
        assert_eq!(read.language(), Some("nl"));
        let again = bincode::serde::encode_to_vec(&read, config).unwrap();
        let (back, _): (Literal, usize) =
            bincode::serde::decode_from_slice(&again, config).unwrap();
        assert_eq!(back, read, "the encoding is the derived one");
    }

    #[test]
    fn every_term_prints_and_parses_back_as_itself() {
        for term in unusual_terms() {
            let text = term.to_string();
            assert_eq!(Term::from_ntriples(&text), Ok(term.clone()), "{text}");
        }
    }

    #[test]
    fn ntriples_escapes_decode_to_their_characters() {
        let cases = [
            (
                r#""~t~b~n~r~f~"~'~~""#,
                Term::literal("\t\x08\n\r\x0c\"'\\"),
            ),
            (r#""Krak~u00F3w""#, Term::literal("Kraków")),
            (r#""Krak~u00f3w""#, Term::literal("Kraków")),
            (
                r#""~U0001F6B2 naar Berlin""#,
                Term::literal("🚲 naar Berlin"),
            ),
            (r#""Krak~u00F3w"@pl"#, Term::lang_literal("Kraków", "pl")),
            (
                r#""~u0031030"^^<http://www.w3.org/2001/XMLSchema#integer>"#,
                Term::typed_literal("1030", Literal::XSD_INTEGER),
            ),
        ];
        for (text, term) in cases {
            assert_eq!(Term::from_ntriples(&escaped(text)), Ok(term), "{text}");
        }
    }

    #[test]
    fn iri_escapes_decode_to_their_characters_and_refuse_the_rest() {
        assert!(matches!(
            unescape_iri("http://example.org/Kraków"),
            Ok(std::borrow::Cow::Borrowed("http://example.org/Kraków"))
        ));
        assert_eq!(
            unescape_iri(&escaped("http://example.org/Krak~u00F3w/~U0001F6B2")).unwrap(),
            "http://example.org/Kraków/🚲"
        );
        for (text, reason) in [
            (
                "a~nb",
                "an escape '~n' at byte 1, where an IRI has only '~u' and '~U'",
            ),
            ("ab~", "an escape without its character at byte 2"),
            ("~u00F", "the escape at byte 0 needs 4 hexadecimal digits"),
            ("~u+0F3", "the escape at byte 0 needs 4 hexadecimal digits"),
            (
                "~uDFFF",
                "the escape at byte 0 spells U+DFFF, which is not a Unicode scalar value",
            ),
        ] {
            let text = escaped(text);
            assert_eq!(
                unescape_iri(&text).unwrap_err().to_string(),
                format!("not an N-Triples term ({}): {text:?}", escaped(reason)),
                "{text}"
            );
        }
    }

    /// The examples of RFC 3986, section 5.4, and what they leave out: a base without a path,
    /// with a fragment or without an authority, text that is not ASCII, and no base to resolve
    /// against.
    #[test]
    fn a_relative_iri_resolves_as_rfc_3986_does() {
        for (reference, iri) in [
            ("g:h", "g:h"),
            ("g", "http://a/b/c/g"),
            ("./g", "http://a/b/c/g"),
            ("g/", "http://a/b/c/g/"),
            ("/g", "http://a/g"),
            ("//g", "http://g"),
            ("?y", "http://a/b/c/d;p?y"),
            ("g?y", "http://a/b/c/g?y"),
            ("#s", "http://a/b/c/d;p?q#s"),
            ("g#s", "http://a/b/c/g#s"),
            ("g?y#s", "http://a/b/c/g?y#s"),
            (";x", "http://a/b/c/;x"),
            ("g;x", "http://a/b/c/g;x"),
            ("g;x?y#s", "http://a/b/c/g;x?y#s"),
            ("", "http://a/b/c/d;p?q"),
            (".", "http://a/b/c/"),
            ("./", "http://a/b/c/"),
            ("..", "http://a/b/"),
            ("../", "http://a/b/"),
            ("../g", "http://a/b/g"),
            ("../..", "http://a/"),
            ("../../", "http://a/"),
            ("../../g", "http://a/g"),
            ("../../../g", "http://a/g"),
            ("../../../../g", "http://a/g"),
            ("/./g", "http://a/g"),
            ("/../g", "http://a/g"),
            ("g.", "http://a/b/c/g."),
            (".g", "http://a/b/c/.g"),
            ("g..", "http://a/b/c/g.."),
            ("..g", "http://a/b/c/..g"),
            ("./../g", "http://a/b/g"),
            ("./g/.", "http://a/b/c/g/"),
            ("g/./h", "http://a/b/c/g/h"),
            ("g/../h", "http://a/b/c/h"),
            ("g;x=1/./y", "http://a/b/c/g;x=1/y"),
            ("g;x=1/../y", "http://a/b/c/y"),
            ("g?y/./x", "http://a/b/c/g?y/./x"),
            ("g?y/../x", "http://a/b/c/g?y/../x"),
            ("g#s/./x", "http://a/b/c/g#s/./x"),
            ("g#s/../x", "http://a/b/c/g#s/../x"),
            ("http:g", "http:g"),
            // An absolute IRI is the one written, its dot segments too.
            ("http://b/../c", "http://b/../c"),
            ("g/h:i", "http://a/b/c/g/h:i"),
            ("Kraków", "http://a/b/c/Kraków"),
            ("//Kraków/é/..", "http://Kraków/"),
        ] {
            assert_eq!(
                resolve_iri("http://a/b/c/d;p?q", reference),
                iri,
                "{reference}"
            );
        }
        for (base, reference, iri) in [
            ("http://a", "g", "http://a/g"),
            ("http://a", "", "http://a"),
            ("http://a?q", "g", "http://a/g"),
            ("http://a/b#old", "#new", "http://a/b#new"),
            ("http://a/b#old", "", "http://a/b"),
            ("http://a/b?c/d", "g", "http://a/g"),
            ("urn:people:alix", "#name", "urn:people:alix#name"),
            ("urn:people/alix", "gus", "urn:people/gus"),
            ("urn:people", "gus", "urn:gus"),
            ("file:///tmp/people.ttl", "cities", "file:///tmp/cities"),
            ("people/alix", "gus", "gus"),
            ("", "gus", "gus"),
            ("1http://a/", "gus", "gus"),
        ] {
            assert_eq!(
                resolve_iri(base, reference),
                iri,
                "{reference} under {base}"
            );
        }
    }

    #[test]
    fn whitespace_belongs_to_the_term() {
        assert_eq!(Term::from_ntriples("_:b0 "), Ok(Term::blank("b0 ")));
        assert_ne!(Term::from_ntriples("_:b0 "), Term::from_ntriples("_:b0"));
        assert_eq!(
            Term::from_ntriples("\"Praha\"@cs "),
            Ok(Term::lang_literal("Praha", "cs "))
        );
        for text in [
            " <http://example.org/alix>",
            "<http://example.org/alix> ",
            "\"Alix\" ",
            " _:b0",
        ] {
            assert!(Term::from_ntriples(text).is_err(), "{text:?}");
        }
    }

    #[test]
    fn strings_that_are_no_term_are_refused_with_the_reason() {
        let neither = r#"neither an IRI ('<'), a blank node ('_:') nor a literal ('"')"#;
        let after = "text after the literal's closing quote at byte 6, neither a language tag \
                     ('@') nor a datatype ('^^<...>')";
        let four = "the escape at byte 1 needs 4 hexadecimal digits";
        let cases = [
            ("", "an empty string"),
            ("Alix", neither),
            ("_", neither),
            ("<<not a term", "an IRI without its closing '>'"),
            ("<http://example.org/alix", "an IRI without its closing '>'"),
            (r#""Alix"#, "a literal without its closing quote"),
            (r#""Alix~"#, "an escape without its character at byte 5"),
            (r#""Alix"x"#, after),
            (r#""Alix"^^<http://www.w3.org/2001/XMLSchema#string"#, after),
            (r#""~x""#, "an unknown escape '~x' at byte 1"),
            (r#""~u00F""#, four),
            (r#""~u00G3""#, four),
            (r#""~u+0F3""#, four),
            (
                r#""~U0001F6B""#,
                "the escape at byte 1 needs 8 hexadecimal digits",
            ),
            (
                r#""~uD800""#,
                "the escape at byte 1 spells U+D800, which is not a Unicode scalar value",
            ),
            (
                r#""~U00110000""#,
                "the escape at byte 1 spells U+110000, which is not a Unicode scalar value",
            ),
        ];
        for (text, reason) in cases {
            let text = escaped(text);
            let error = Term::from_ntriples(&text).unwrap_err().to_string();
            assert_eq!(
                error,
                format!("not an N-Triples term ({}): {text:?}", escaped(reason)),
                "{text}"
            );
        }
        // A long string is shown by its start only.
        let long = format!("\"{}", "Gus ".repeat(1000));
        let error = Term::from_ntriples(&long).unwrap_err().to_string();
        assert!(
            error.contains("closing quote") && error.len() < 160,
            "{error}"
        );
        assert!(error.ends_with("Gus...\""), "{error}");
    }

    #[test]
    fn test_term_display() {
        assert_eq!(
            Term::iri("http://example.org").to_string(),
            "<http://example.org>"
        );
        assert_eq!(Term::blank("b0").to_string(), "_:b0");
        assert_eq!(Term::literal("Hello").to_string(), "\"Hello\"");
        assert_eq!(
            Term::lang_literal("Bonjour", "fr").to_string(),
            "\"Bonjour\"@fr"
        );
        assert_eq!(
            Term::typed_literal("42", Literal::XSD_INTEGER).to_string(),
            "\"42\"^^<http://www.w3.org/2001/XMLSchema#integer>"
        );
    }
}
