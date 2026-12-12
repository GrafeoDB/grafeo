//! The container format page lists every section type and chunk kind this
//! release knows, each in its table row with its byte.

use grafeo_common::storage::{ChunkKind, SectionType};

/// The tracked page of the `.grafeo` container format.
const PAGE: &str = include_str!("../../../docs/internals/storage/container-format.md");

/// `TimeIndex` as the page names a section type: `TIME_INDEX`.
fn screaming(name: &str) -> String {
    let mut out = String::new();
    for (at, c) in name.chars().enumerate() {
        if at > 0 && c.is_ascii_uppercase() {
            out.push('_');
        }
        out.push(c.to_ascii_uppercase());
    }
    out
}

#[test]
fn the_format_page_lists_every_section_type_and_chunk_kind() {
    let sections: Vec<String> = (0..=u8::MAX)
        .filter_map(|byte| {
            SectionType::from_u8(byte)
                .map(|kind| format!("| {byte} | `{}` |", screaming(&format!("{kind:?}"))))
        })
        .collect();
    let chunks: Vec<String> = (0..=u8::MAX)
        .filter_map(|byte| {
            ChunkKind::from_byte(byte).map(|kind| format!("| {byte} | `{kind:?}` |"))
        })
        .collect();
    assert!(
        sections.len() >= 10 && chunks.len() >= 6,
        "{sections:?} {chunks:?}"
    );
    let missing: Vec<&String> = sections
        .iter()
        .chain(&chunks)
        .filter(|row| !PAGE.lines().any(|line| line.starts_with(row.as_str())))
        .collect();
    assert!(
        missing.is_empty(),
        "rows missing from container-format.md: {missing:?}"
    );
}
