//! A condition in a pattern (a property map or an element WHERE) may read a name
//! that is not bound where it stands: of the row, in the pattern of a subquery
//! (`EXISTS { MATCH (t {k: p.k}) WHERE t.v > p.v }`), or one the pattern comes
//! to later (`OPTIONAL MATCH (x {k: p.k})-[:R]->(p)`). It read null there, so the
//! pattern matched nothing: a DELETE after such a `NOT EXISTS`, or of what the
//! OPTIONAL MATCH found nothing for, deleted every row's node. The rows are held
//! against those of the same condition in the WHERE of a second MATCH.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main subquery_patterns_read_the_row::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::collections::HashMap;

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// The rows of `query` with `$one` as 1, sorted.
fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<Value>> {
    let parameters = query
        .contains("$one")
        .then(|| HashMap::from([("one".to_string(), Value::Int64(1))]));
    let mut rows = db
        .execute_language(query, language, parameters)
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
        .rows()
        .to_vec();
    rows.sort_by_key(|row| format!("{row:?}"));
    rows
}

/// Four nodes in a ring of `R` edges with two chords and a loop, every second
/// one a `P`, the others a `Q`.
fn ring() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:N:P {k: 1}), (b:N:Q {k: 2}), (c:N:P {k: 3}), (d:N:Q {k: 4}), \
         (a)-[:R {w: 1}]->(b), (b)-[:R {w: 2}]->(c), (c)-[:R {w: 3}]->(a), \
         (a)-[:R {w: 4}]->(d), (d)-[:R {w: 5}]->(d), (c)-[:R {w: 6}]->(b)",
    )
    .unwrap();
    db
}

/// Patterns with a condition that reads the row's `p`, `i` or `a` (`p.k`).
const PATTERNS: [&str; 30] = [
    "(t:N {k: p.k})",
    "(t:N {k: a})",
    "(t:N {k: p.k + $one})",
    "(t:N {k: p.k})-[:R]->(u)",
    "(t)-[:R]->(u {k: p.k})",
    "(t)-[:R {w: p.k}]->(u)",
    "(t)-[:R {w: a}]->(i)",
    "(t {k: p.k})-[:R]->(i)",
    "(t)-[:R]->()-[:R]->(u {k: a})",
    "(p)-[:R]->(t {k: a + 1})",
    "(p)-[:R {w: p.k}]->(t)",
    "(i)-[:R]->(t {k: p.k})",
    "(t {k: p.k})-[:R*1..2]->(u)",
    // The condition in either of two patterns that share nothing, or start at the row
    "(t {k: p.k}), (i)",
    "(t {k: p.k}), (i:Q)",
    "(i), (t {k: p.k})",
    "(t), (u {k: p.k})",
    "(t {k: p.k}), (u {k: i.k})",
    "(t {k: p.k}), (p)-[:R]->(u)",
    "(p)-[:R]->(t), (u {k: p.k})",
    // In either of two or three patterns that meet
    "(t)-[:R]->(u), (u)-[:R]->(v {k: p.k})",
    "(t)-[:R]->(u), (u)-[:R {w: a}]->(v)",
    "(t)-[:R]->(u), (u)-[:R*1..2]->(v {k: p.k})",
    "(t {k: p.k})-[:R]->(u), (u)-[:R]->(v)",
    "(t)-[:R]->(u), (u)-[:R]->(v), (v)-[:R]->(x {k: p.k})",
    "(t)-[:R]->(u), (u)-[:R]->(i {k: p.k})",
    // In a second MATCH of the body
    "(t {k: p.k}) MATCH (t)-[:R]->(u)",
    "(t)-[:R]->(u) MATCH (u {k: p.k})",
    "(t) MATCH (u {k: p.k})",
    "(t:N {k: a}), (r:N {k: p.k})",
];

/// The same with an element WHERE, which Cypher does not have here.
const ELEMENT_WHERE: [&str; 7] = [
    "(t:N WHERE t.k = p.k)",
    "(t:N WHERE t.k > p.k)-[:R]->(u)",
    "(t)-[r:R WHERE r.w = p.k]->(u)",
    "(t)-[r:R WHERE r.w > p.k]->(i)",
    "(t)-[:R]->(u), (u)-[:R]->(v WHERE v.k >= p.k AND v.k <> i.k)",
    // It reads the row in a subquery of its own
    "(t)-[:R]->(u), (u)-[:R]->(v WHERE EXISTS { MATCH (v)-[:R]->(p) })",
    "(t), (u WHERE NOT EXISTS { MATCH (x {k: p.k})-[:R]->(u) })",
];

const CONDITIONS: [&str; 8] = [
    "",
    " WHERE t.k > p.k - 1",
    " WHERE t.k > i.k",
    " WHERE t.k >= a",
    " WHERE p.k = 1",
    " WHERE t.k = 1",
    " WHERE i.k < 4 AND t.k >= p.k",
    " WHERE t.k <> $one",
];

#[test]
fn a_subquery_keeps_the_rows_its_pattern_matches_as_a_second_match() {
    let db = ring();
    let outer = "MATCH (i:N), (p:P) WITH i, p, p.k AS a";
    let returned = "RETURN i.k AS i, p.k AS p";
    type Keeps = fn(&[Value], bool) -> bool;
    let tests: [(&str, &str, Keeps); 7] = [
        ("EXISTS {", "}", |_, matched| matched),
        ("NOT EXISTS {", "}", |_, matched| !matched),
        ("i.k = 4 OR EXISTS {", "}", |row, matched| {
            row[0] == Value::Int64(4) || matched
        }),
        ("p.k = 3 AND EXISTS {", "}", |row, matched| {
            row[1] == Value::Int64(3) && matched
        }),
        ("COUNT {", "} > 0", |_, matched| matched),
        ("COUNT {", "} = 0", |_, matched| !matched),
        // One subquery inside another
        (
            "EXISTS { MATCH (z:N) WHERE z.k = p.k AND EXISTS {",
            "} }",
            |_, matched| matched,
        ),
    ];
    for language in LANGUAGES {
        let every = rows(&db, language, &format!("{outer} {returned}"));
        assert_eq!(every.len(), 8);
        let element_where: &[&str] = if language == "gql" {
            &ELEMENT_WHERE
        } else {
            &[]
        };
        for pattern in PATTERNS.iter().chain(element_where) {
            for condition in CONDITIONS {
                let body = format!("MATCH {pattern}{condition}");
                let matched = rows(&db, language, &format!("{outer} {body} {returned}"));
                for (before, after, keeps) in tests {
                    let query = format!("{outer} WHERE {before} {body} {after} {returned}");
                    let expected: Vec<_> = every
                        .iter()
                        .filter(|row| keeps(row, matched.contains(row)))
                        .cloned()
                        .collect();
                    assert_eq!(
                        rows(&db, language, &query),
                        expected,
                        "{language} `{query}`"
                    );
                }
                // How many matches each row has
                let counted = |row: &Vec<Value>| {
                    let matches = matched.iter().filter(|other| *other == row).count();
                    let mut row = row.clone();
                    row.push(Value::Int64(i64::try_from(matches).unwrap()));
                    row
                };
                let expected: Vec<_> = every.iter().map(counted).collect();
                let mut counts = vec![format!("COUNT {{ {body} }}")];
                if language == "gql" {
                    counts.push(format!("VALUE {{ {body} RETURN count(*) AS n }}"));
                }
                for count in counts {
                    let query = format!("{outer} {returned}, {count} AS c");
                    assert_eq!(
                        rows(&db, language, &query),
                        expected,
                        "{language} `{query}`"
                    );
                }
            }
        }
    }
}

/// A repeated part of several edges gives its own names to what follows it in the body, and
/// the row's stay known there: held against the same edges written out. They were null, so a
/// `DELETE` with a `NOT EXISTS` took every node.
#[test]
fn a_repeated_part_in_a_body_keeps_the_row_around_it() {
    let path = || {
        let db = GrafeoDB::new_in_memory();
        db.execute(
            "INSERT (:N:P {k: 1, v: 1})-[:F]->(:N {k: 2, v: 2})-[:F]->(:N:P {k: 3, v: 3}) \
             -[:F]->(:N {k: 4})-[:F]->(:N:P {k: 5, v: 5})-[:F]->(:N {k: 6, v: 6})",
        )
        .unwrap();
        db
    };
    let two = "()-[:F]->()-[:F]->()";
    let patterns = [
        (format!("(s)({two}){{1}}(t)"), "(s)-[:F]->()-[:F]->(t)"),
        (
            "(s)((x)-[:F]->(y)-[:F]->(z)){2}(t)".to_string(),
            "(s)-[:F]->()-[:F]->()-[:F]->()-[:F]->(t)",
        ),
        (format!("({two}){{1}}"), two),
        (format!("(n)({two}){{1}}(t)"), "(n)-[:F]->()-[:F]->(t)"),
        (format!("(s)({two}){{1}}(n)"), "(s)-[:F]->()-[:F]->(n)"),
        (
            "(s)(()-[:F]->()){2}(t)".to_string(),
            "(s)-[:F]->()-[:F]->(t)",
        ),
    ];
    let conditions = [
        ("MATCH (n:N)", " WHERE n.v < 3"),
        ("MATCH (n:N)", " WHERE n.v IS NULL"),
        ("MATCH (n:N)", " WHERE n IS LABELED P"),
        ("MATCH (n:N)", " WHERE n.v = 1 OR n.k = 4"),
        ("MATCH (n:N)", " WHERE s.k < n.k"),
        ("MATCH (n:N)", " WHERE t.k > n.k AND n.v > 1"),
        ("MATCH (n:N)", " MATCH (n)-[:F]->(q)"),
        ("MATCH (n:N)", " MATCH (n)-[:F]->(q) WHERE q.k = t.k"),
        ("FOR j IN [2, 4] MATCH (n:N)", " WHERE n.k < j"),
        ("MATCH (n:N) LET j = n.k + 1", " WHERE s.k = j"),
        ("MATCH (n:N), (m:N)", " WHERE t.k = m.k AND n.v > 3"),
    ];
    let places = [
        "FILTER EXISTS { @ } RETURN n.k AS k",
        "FILTER NOT EXISTS { @ } RETURN n.k AS k",
        "FILTER COUNT { @ } > 0 RETURN n.k AS k",
        "RETURN n.k AS k, EXISTS { @ } AS e, COUNT { @ } AS c",
        "RETURN n.k AS k, VALUE { @ RETURN count(*) } AS c",
        "RETURN n.k AS k, VALUE { @ RETURN n.k + 1 LIMIT 1 } AS c",
        "FILTER EXISTS { @ } DETACH DELETE n",
        "FILTER NOT EXISTS { @ } DETACH DELETE n",
    ];
    let mut wrong = Vec::new();
    for (repeated, written_out) in &patterns {
        let has = |name: &str| written_out.contains(&format!("({name})"));
        for (outer, condition) in conditions.iter().filter(|(_, condition)| {
            ["s", "t"]
                .iter()
                .all(|n| has(n) || !condition.contains(&format!("{n}.k")))
        }) {
            for place in places {
                let query = |pattern: &str| {
                    let body = format!("MATCH {pattern}{condition}");
                    format!("{outer} {}", place.replace('@', &body))
                };
                let of = |query: &str| {
                    let db = path();
                    let found = rows(&db, "gql", query);
                    (found, rows(&db, "gql", "MATCH (n) RETURN n.k AS k"))
                };
                let (found, expected) = (of(&query(repeated)), of(&query(written_out)));
                if found != expected {
                    wrong.push(format!(
                        "`{}`: {found:?}, not {expected:?}",
                        query(repeated)
                    ));
                }
            }
        }
        // The same in the condition of an OPTIONAL MATCH
        if has("t") {
            let optional = |pattern: &str| {
                format!(
                    "MATCH (n:N) OPTIONAL MATCH {pattern} \
                     WHERE EXISTS {{ MATCH (t)-[:F]->(q) WHERE q.k > n.k + 3 }} \
                     RETURN n.k AS n, t.k AS t"
                )
            };
            let query = optional(repeated);
            let db = path();
            let (found, expected) = (
                rows(&db, "gql", &query),
                rows(&db, "gql", &optional(written_out)),
            );
            if found != expected {
                wrong.push(format!("`{query}`: {found:?}, not {expected:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The same with a range: the rows of every length together. With no repetition the first
/// node is the last one, which is the row's.
#[test]
fn a_repeated_part_with_a_range_in_a_body_keeps_the_row_around_it() {
    let path = || {
        let db = GrafeoDB::new_in_memory();
        db.execute(
            "INSERT (:N {k: 1})-[:F]->(:N {k: 2})-[:F]->(:N {k: 3})-[:F]->(:N {k: 4}) \
             -[:F]->(:N {k: 5})-[:F]->(:N {k: 6})",
        )
        .unwrap();
        db
    };
    // Each range, and its two lengths written out
    let ranges = [
        (
            "(s)(()-[:F]->()-[:F]->()){1,2}(t)",
            [
                "(s)-[:F]->()-[:F]->(t) WHERE ",
                "(s)-[:F]->()-[:F]->()-[:F]->()-[:F]->(t) WHERE ",
            ],
            [
                "n.k < 3",
                "s.k > 1 AND s.k < n.k",
                "t.k = n.k + 1",
                "t.k > 4 AND n.k > 1",
            ],
        ),
        (
            "(s)(()-[:F]->()-[:F]->()){0,1}(n)",
            ["(s) WHERE s.k = n.k AND ", "(s)-[:F]->()-[:F]->(n) WHERE "],
            ["n.k < 3", "s.k < n.k", "s.k = n.k AND n.k > 2", "s.k = 2"],
        ),
    ];
    for (range, lengths, conditions) in ranges {
        for condition in conditions {
            let body = format!("{{ MATCH {range} WHERE {condition} }}");
            let [one, two] = lengths.map(|length| format!("{{ MATCH {length}{condition} }}"));
            let pairs = [
                (
                    format!("MATCH (n:N) RETURN n.k AS k, COUNT {body} AS c"),
                    format!("MATCH (n:N) RETURN n.k AS k, COUNT {one} + COUNT {two} AS c"),
                ),
                (
                    format!("MATCH (n:N) FILTER EXISTS {body} RETURN n.k AS k"),
                    format!("MATCH (n:N) FILTER EXISTS {one} OR EXISTS {two} RETURN n.k AS k"),
                ),
                (
                    format!("MATCH (n:N) FILTER NOT EXISTS {body} DETACH DELETE n"),
                    format!(
                        "MATCH (n:N) FILTER NOT EXISTS {one} AND NOT EXISTS {two} DETACH DELETE n"
                    ),
                ),
            ];
            for (query, written_out) in &pairs {
                let of = |query: &str| {
                    let db = path();
                    let found = rows(&db, "gql", query);
                    (found, rows(&db, "gql", "MATCH (n) RETURN n.k AS k"))
                };
                let expected = of(written_out);
                assert!((1..=6).contains(&expected.1.len()), "`{written_out}`");
                assert_eq!(of(query), expected, "`{query}`");
            }
        }
    }
}

/// The only condition of the query, wherever it stands: a plan without one skips the step that
/// moves conditions.
#[test]
fn the_only_condition_of_a_query_reads_the_names_it_needs_wherever_it_stands() {
    let db = ring();
    let int = |value: i64| Value::Int64(value);
    let of_row = "MATCH (x {k: p.k + 2})-[:R]->(p)";
    let of_later = "MATCH (x {k: t.k + 1})-[:R]->(t)";
    let cases = [
        (
            format!("MATCH (p:P) {of_row} RETURN p.k, x.k"),
            vec![vec![int(1), int(3)]],
        ),
        (
            format!("MATCH (p:P) OPTIONAL {of_row} RETURN p.k, x.k"),
            vec![vec![int(1), int(3)], vec![int(3), Value::Null]],
        ),
        (
            format!("MATCH (p:P) CALL (p) {{ {of_row} RETURN x.k AS k }} RETURN p.k, k"),
            vec![vec![int(1), int(3)]],
        ),
        (
            format!("MATCH (x:Q) RETURN x.k AS k UNION ALL MATCH (p:P) {of_row} RETURN x.k AS k"),
            vec![vec![int(2)], vec![int(3)], vec![int(4)]],
        ),
        (
            format!("MATCH (p:P) RETURN p.k, COUNT {{ {of_row} }} AS c"),
            vec![vec![int(1), int(1)], vec![int(3), int(0)]],
        ),
        (
            format!("MATCH (p:P) RETURN p.k, COUNT {{ {of_later} }} AS c"),
            vec![vec![int(1), int(1)], vec![int(3), int(1)]],
        ),
        (
            format!("MATCH (p:P) RETURN p.k, EXISTS {{ {of_later} }} AS e"),
            vec![
                vec![int(1), Value::Bool(true)],
                vec![int(3), Value::Bool(true)],
            ],
        ),
    ];
    for (query, expected) in cases {
        for language in LANGUAGES {
            assert_eq!(
                rows(&db, language, &query),
                expected,
                "{language} `{query}`"
            );
        }
    }
}

/// A condition that would raise runs after the one written before it, which keeps the rows it
/// raises on away: in a ring of 1, 2 and 3, `v.k - p.k + 1` is 0 only where `v.k` is not `p.k`.
#[test]
fn a_condition_that_may_raise_stays_behind_the_one_written_before_it() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (a:N {k: 1})-[:R]->(b:N {k: 2})-[:R]->(:N {k: 3})-[:R]->(a)")
        .unwrap();
    let expected = [1, 2, 3].map(|k| vec![Value::Int64(k), Value::Int64(1)]);
    let raising = "6 / (v.k - p.k + 1) > 5";
    for (language, body) in [
        ("gql", format!("(v WHERE v.k = p.k AND {raising})")),
        ("gql", format!("(v WHERE v.k = p.k) WHERE {raising}")),
        ("gql", format!("(v {{k: p.k}}) WHERE {raising}")),
        ("cypher", format!("(v {{k: p.k}}) WHERE {raising}")),
    ] {
        let query = format!(
            "MATCH (p:N) RETURN p.k AS k, COUNT {{ MATCH (t)-[:R]->(u), (u)-[:R]->{body} }} AS c"
        );
        assert_eq!(
            rows(&db, language, &query),
            expected,
            "{language} `{query}`"
        );
        let query = format!(
            "MATCH (p:N) WHERE EXISTS {{ MATCH (t)-[:R]->(u), (u)-[:R]->{body} }} RETURN p.k AS k"
        );
        assert_eq!(rows(&db, language, &query).len(), 3, "{language} `{query}`");
    }
    // In an OPTIONAL MATCH that comes to the row's node last
    for (language, start) in [
        ("gql", format!("(v WHERE v.k = p.k AND {raising})")),
        ("gql", format!("(v {{k: p.k}} WHERE {raising})")),
    ] {
        let query = format!(
            "MATCH (p:N) OPTIONAL MATCH {start}-[:R]->()-[:R]->()-[:R]->(p) RETURN p.k AS k, v.k AS v"
        );
        let expected = [1, 2, 3].map(|k| vec![Value::Int64(k), Value::Int64(k)]);
        assert_eq!(
            rows(&db, language, &query),
            expected,
            "{language} `{query}`"
        );
    }
    // One that reads no name of the row: 6 / 0 where `v` is 3, which is not this row's node
    let body =
        "MATCH (t)-[:R]->(u), (u)-[:R]->(v {k: p.k})-[:R]->(x WHERE 6 / (x.k - v.k + 2) > 0)";
    for test in [
        format!("COUNT {{ {body} }} = 1"),
        format!("EXISTS {{ {body} }}"),
    ] {
        let query = format!("MATCH (p:N {{k: 1}}) WHERE {test} RETURN p.k AS k");
        assert_eq!(
            rows(&db, "gql", &query),
            [vec![Value::Int64(1)]],
            "`{query}`"
        );
    }
}

/// Patterns with a place (`@`) for a condition, which the property map there
/// writes, and the WHERE that says the same.
const PLACED: [(&str, &str, &str); 24] = [
    ("(x@)-[:R]->(p)", "{k: p.k - 1}", "x.k = p.k - 1"),
    ("(p)<-[:R]-(x@)", "{k: p.k - 1}", "x.k = p.k - 1"),
    ("(x@)-[:R]-(p)", "{k: p.k + 1}", "x.k = p.k + 1"),
    ("(x@)-[:R]->()-[:R]->(p)", "{k: p.k}", "x.k = p.k"),
    ("(x@)-[:R*1..3]->(p)", "{k: p.k}", "x.k = p.k"),
    ("(x@)-[:R]->(i)-[:R]->(p)", "{k: p.k}", "x.k = p.k"),
    ("(x)-[r:R@]->(p)", "{w: p.k + 1}", "r.w = p.k + 1"),
    ("(x@)-[:R]->(p)", "{k: i.k}", "x.k = i.k"),
    // Of an edge of the row, which the pattern goes through
    ("(x@)-[e]->(p)", "{k: e.w}", "x.k = e.w"),
    ("(x@)-[e]->(y)", "{k: e.w}", "x.k = e.w"),
    // Of two names, one bound in the pattern and one not
    (
        "(x@)-[:R]->(p)",
        "{k: p.k - 1, w: i.w}",
        "x.k = p.k - 1 AND x.w = i.w",
    ),
    (
        "(x@)-[:R]->(p)",
        "{k: p.k - i.k + 1}",
        "x.k = p.k - i.k + 1",
    ),
    // In one of two patterns
    ("(x@), (p)", "{k: p.k}", "x.k = p.k"),
    ("(p), (x@)", "{k: p.k}", "x.k = p.k"),
    ("(a), (a)-[:R]->(x@)", "{k: p.k}", "x.k = p.k"),
    (
        "(a), (a)-[:R]->(x@)<-[:R]-(p)",
        "{k: p.k + 1}",
        "x.k = p.k + 1",
    ),
    (
        "(a)-[:R]->(x@), (x)-[:R]->(p)",
        "{k: p.k - 1}",
        "x.k = p.k - 1",
    ),
    ("(a)-[:R]->(b), (b)-[:R]->(x@)", "{k: p.k}", "x.k = p.k"),
    ("(a)-[:R]->(b), (b)-[r:R@]->(x)", "{w: p.k}", "r.w = p.k"),
    ("t = (x@)-[:R]->(p)", "{k: p.k - 1}", "x.k = p.k - 1"),
    (
        "t = (a)-[:R]->(x@), (x)-[:R]->(p)",
        "{k: p.k - 1}",
        "x.k = p.k - 1",
    ),
    (
        "t = (a)-[:R]->(x@), u = (x)-[:R]->(p)",
        "{k: p.k - 1}",
        "x.k = p.k - 1",
    ),
    // Of a node that only the pattern binds, which a MATCH refuses
    ("(x@)-[:R]->(y)", "{k: y.k - 1}", "x.k = y.k - 1"),
    ("(x@)-[:R]->(y)-[:R]->(z)", "{k: z.k}", "x.k = z.k"),
];

/// The same with conditions that only an element WHERE can write.
const PLACED_WHERE: [(&str, &str); 12] = [
    // True for the null that it read
    ("(x@)<-[:R]-(p)", "p.k IS NULL"),
    ("(f), (x@)-[:R]-(f)<-[:R]-(p)", "f.k IS NULL"),
    ("(x@), (p)-[:R]->(y)", "p.k IS NULL"),
    // In a subquery
    ("(x@)-[:R]->(p)", "EXISTS { MATCH (x)-[:R]->(i) }"),
    ("(a), (a)-[:R]->(x@)", "NOT EXISTS { MATCH (x)-[:R]->(p) }"),
    ("(x@)", "EXISTS { MATCH (x)-[:R]->(p) }"),
    (
        "(a)-[:R]->(b), (b)-[:R]->(x@)",
        "EXISTS { MATCH (x)-[:R]->(p) }",
    ),
    ("(x@)", "COUNT { MATCH (x)-[:R]->(y)-[:R]->(p) } = 1"),
    // In one that names what the pattern comes to later, and the row has already
    ("(x@)-[:R]->(p)", "EXISTS { MATCH (x)-[:R]->()-[:R]->(p) }"),
    (
        "(a), (a)-[:R]->(x@)-[:R]->(p)",
        "EXISTS { MATCH (x)-[:R]->()-[:R]->(p) }",
    ),
    ("(a), (c), (c)-[:R]->(x@)", "EXISTS { MATCH (x)-[:R]->(a) }"),
    // That reads the row alone
    ("(x@)", "EXISTS { MATCH (:Q) WHERE p.k < 2 }"),
];

/// A pattern matches the same rows with a condition in it as with that
/// condition in its WHERE: in a MATCH, an OPTIONAL MATCH and every subquery.
#[test]
fn a_condition_in_a_pattern_holds_as_it_does_in_the_where() {
    let db = ring();
    let outer = "MATCH (i:N)-[e:R]->(), (p:P)";
    let returned = "RETURN i.k AS i, e.w AS e, p.k AS p";
    for language in LANGUAGES {
        let every = rows(&db, language, &format!("{outer} {returned}"));
        assert_eq!(every.len(), 12);
        let mut cases: Vec<(String, String, &str)> = PLACED
            .iter()
            .map(|(pattern, map, condition)| {
                (
                    pattern.replace('@', &format!(" {map}")),
                    pattern.replace('@', ""),
                    *condition,
                )
            })
            .collect();
        if language == "gql" {
            let element_where = PLACED
                .iter()
                .map(|(pattern, _, condition)| (pattern, condition))
                .chain(
                    PLACED_WHERE
                        .iter()
                        .map(|(pattern, condition)| (pattern, condition)),
                );
            cases.extend(element_where.map(|(pattern, condition)| {
                let placed = pattern.replace('@', &format!(" WHERE {condition}"));
                (placed, pattern.replace('@', ""), *condition)
            }));
        }
        for (placed, plain, condition) in &cases {
            let matched = rows(
                &db,
                language,
                &format!("{outer} MATCH {plain} WHERE {condition} {returned}, x.k AS x"),
            );
            let matches = |row: &[Value]| matched.iter().filter(|other| other[..3] == *row).count();
            let kept = |keep: &dyn Fn(usize) -> bool| -> Vec<_> {
                every
                    .iter()
                    .filter(|row| keep(matches(row)))
                    .cloned()
                    .collect()
            };
            let counted: Vec<_> = every
                .iter()
                .map(|row| {
                    let count = Value::Int64(i64::try_from(matches(row)).unwrap());
                    [row.as_slice(), &[count]].concat()
                })
                .collect();
            let mut optional = matched.clone();
            optional.extend(
                kept(&|found| found == 0)
                    .iter()
                    .map(|row| [row.as_slice(), &[Value::Null]].concat()),
            );
            optional.sort_by_key(|row| format!("{row:?}"));
            let mut tests = vec![
                (
                    format!("OPTIONAL MATCH {placed} {returned}, x.k AS x"),
                    optional,
                ),
                (
                    format!("WHERE EXISTS {{ MATCH {placed} }} {returned}"),
                    kept(&|found| found > 0),
                ),
                (
                    format!("WHERE NOT EXISTS {{ MATCH {placed} }} {returned}"),
                    kept(&|found| found == 0),
                ),
                (
                    format!("WHERE i.k = 9 OR EXISTS {{ MATCH {placed} }} {returned}"),
                    kept(&|found| found > 0),
                ),
                (
                    format!("{returned}, COUNT {{ MATCH {placed} }} AS c"),
                    counted.clone(),
                ),
                (
                    format!(
                        "CALL (i, e, p) {{ MATCH {placed} RETURN count(*) AS c }} {returned}, c"
                    ),
                    counted,
                ),
            ];
            // A MATCH refuses a name that is bound nowhere before the condition
            if condition.contains(" y.k") || condition.contains(" z.k") {
                tests.retain(|(query, _)| query.contains("EXISTS {") || query.contains("COUNT {"));
            } else {
                tests.push((
                    format!("MATCH {placed} {returned}, x.k AS x"),
                    matched.clone(),
                ));
            }
            for (test, expected) in tests {
                let query = format!("{outer} {test}");
                assert_eq!(
                    rows(&db, language, &query),
                    expected,
                    "{language} `{query}`"
                );
            }
        }
    }
}

/// A name that a subquery binds is a variable of its own: a later clause that
/// binds the same name (`t`) binds another one. Each query is held against
/// itself with the name in the subquery changed.
///
/// Not covered: a subquery that reads a name only a later clause binds, as in
/// `WHERE EXISTS { MATCH (x)-[:R]->(c) WHERE c.k = b.k } MATCH (b)`. That name
/// is bound nowhere where it is written, so no answer is the right one.
#[test]
fn a_name_a_subquery_binds_is_not_the_one_a_later_clause_binds() {
    let graph = "INSERT (:City {n: 'Prague'}), (b:P {n: 'b'}), (:P {n: 'a'})-[:R]->(b), \
                 (:P {n: 'c'})-[:R]->(b), (:P {n: 't'})-[:R]->(b)";
    let tests = [
        "COUNT { MATCH (@:City) } = 1",
        "COUNT { MATCH (@:City) } = 0",
        "EXISTS { MATCH (@:City) }",
        "NOT EXISTS { MATCH (@:City) }",
        "a.n = 'x' OR EXISTS { MATCH (@:City) }",
        "a.n = 'x' OR NOT EXISTS { MATCH (@:City) }",
        "EXISTS { MATCH (a)-[:R]->(@) }",
        "NOT EXISTS { MATCH (@)-[:R]->(a) }",
        "EXISTS { MATCH (a) WHERE NOT EXISTS { MATCH (@)-[:R]->(a) } }",
    ];
    // The later clause binds the name by a scan, an expand and a join
    let first = [
        ("MATCH (a {n: 'a'})", "MATCH (t:P)"),
        ("MATCH (a {n: 'a'})", "MATCH (a)-[:R]->(t)"),
        (
            "MATCH (a {n: 'a'})-[:R]->(b)",
            "MATCH (c)-[:R]->(b), (t)-[:R]->(b)",
        ),
        ("MATCH (a {n: 'a'})", "OPTIONAL MATCH (a)-[:R]->(t)"),
    ];
    for language in LANGUAGES {
        for test in tests {
            for (before, later) in first {
                // Only a condition in the element may stand before another MATCH in a body
                let mut clauses = vec![(format!("{before} WHERE {test} {later}"), false)];
                if language == "gql" {
                    let element = before
                        .replace("(a {n: 'a'})", &format!("(a WHERE a.n = 'a' AND ({test}))"));
                    clauses.push((format!("{element} {later}"), true));
                }
                for (clause, in_a_body) in clauses {
                    let read = |name: &str| {
                        let db = GrafeoDB::new_in_memory();
                        db.execute(graph).unwrap();
                        let clause = clause.replace('@', name);
                        let found = rows(&db, language, &format!("{clause} RETURN a.n, t.n"));
                        let within = in_a_body.then(|| {
                            let query = format!(
                                "MATCH (z:City) RETURN COUNT {{ {clause} }} AS c, EXISTS {{ {clause} }} AS e"
                            );
                            rows(&db, language, &query)
                        });
                        db.execute_language(&format!("{clause} DETACH DELETE t"), language, None)
                            .unwrap();
                        let left = rows(&db, language, "MATCH (x) RETURN x.n");
                        (found, within, left)
                    };
                    assert_eq!(read("t"), read("other"), "{language} `{clause}`");
                }
            }
        }
    }
}

/// The same with rows written out, for each way an expression binds a name.
#[test]
fn a_name_bound_inside_a_condition_stays_inside_it() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {k: 1}), (b:P {k: 2}), (c:P {k: 3}), (:Q {k: 4}), \
         (a)-[:R]->(b), (a)-[:R]->(c), (b)-[:R]->(c)",
    )
    .unwrap();
    let later = "MATCH (x)-[:R]->(b) RETURN x.k, b.k";
    for (language, query, expected) in [
        (
            "both",
            format!("MATCH (x:P) WHERE COUNT {{ MATCH (x)-[:R]->(b) }} = 2 {later}"),
            [(1, 2), (1, 3)].as_slice(),
        ),
        (
            "both",
            format!("MATCH (x:P) WHERE any(b IN [1] WHERE b = x.k) {later}"),
            &[(1, 2), (1, 3)],
        ),
        (
            "cypher",
            format!("MATCH (x:P) WHERE size([(x)-[:R]->(b) WHERE b.k = 2 | b.k]) = 1 {later}"),
            &[(1, 2), (1, 3)],
        ),
        (
            "gql",
            "MATCH (d WHERE EXISTS { MATCH (d)<-[:R]-(a {k: 1}) }) MATCH (d)<-[:R]-(a) \
             RETURN a.k, d.k"
                .to_string(),
            &[(1, 2), (1, 3), (2, 3)],
        ),
        (
            "both",
            "MATCH (a) WHERE NOT EXISTS { MATCH (t:Q) } MATCH (a)-[:R]->(t) RETURN a.k, t.k"
                .to_string(),
            &[],
        ),
    ] {
        let expected: Vec<_> = expected
            .iter()
            .map(|(left, right)| vec![Value::Int64(*left), Value::Int64(*right)])
            .collect();
        for run in LANGUAGES {
            if language == "both" || language == run {
                assert_eq!(rows(&db, run, &query), expected, "{run} `{query}`");
            }
        }
    }
}

/// A name that a CALL imports stays the row's in the whole body, also after a
/// WITH that does not name it: there the subquery reads the row's `t`, which
/// is no city, and a name of its own finds the one city.
#[test]
fn an_imported_name_in_a_condition_is_the_rows_after_a_with_too() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:City {n: 'Prague'}), (b:P {n: 'b'}), (:P {n: 'a'})-[:R]->(b), (:P {n: 't'})-[:R]->(b)",
    )
    .unwrap();
    let start = "MATCH (a {n: 'a'})";
    for body in [
        format!("WITH 1 AS one {start}"),
        format!("WITH t {start}"),
        format!("WITH t AS s {start}"),
        format!("{start} WITH a MATCH (a)"),
        format!("{start} WITH a, count(*) AS m MATCH (a)"),
    ] {
        for (name, found) in [("t", 0), ("other", 1)] {
            let query = format!(
                "MATCH (t:P) CALL (t) {{ {body} WHERE COUNT {{ MATCH ({name}:City) }} = 1 \
                 MATCH (a)-[:R]->(t) RETURN count(*) AS c }} RETURN t.n, c"
            );
            let expected = [("a", 0), ("b", found), ("t", 0)]
                .map(|(name, count)| vec![Value::String(name.into()), Value::Int64(count)]);
            for language in LANGUAGES {
                assert_eq!(
                    rows(&db, language, &query),
                    expected,
                    "{language} `{query}`"
                );
            }
        }
    }
}

/// The opposite of the test above: a clause gives the import's name a new value, which ends the
/// import, and a `WITH` then leaves the name out. A subquery after it has a `t` of its own.
#[test]
fn a_name_in_a_condition_is_not_an_import_that_got_a_new_value() {
    let create = "INSERT (:City {n: 'Prague'}), (b:P {n: 'b'}), (:P {n: 'a'})-[:R]->(b), (:P {n: 't'})-[:R]->(b)";
    let nodes = |names: &[&str]| -> Vec<Vec<Value>> {
        names
            .iter()
            .map(|name| vec![Value::String((*name).into())])
            .collect()
    };
    let text = |rest: &str| format!("WITH 1 AS one MATCH (a {{n: 'a'}}) {rest}");
    for (languages, call, head) in [
        (&LANGUAGES[..], "CALL (t) { WITH 7 AS t", ""),
        (&LANGUAGES[..], "CALL (t) { WITH 7 AS t, 1 AS two", ""),
        (&LANGUAGES[..], "CALL (t) { WITH count(*) AS t", ""),
        (&LANGUAGES[..], "CALL { WITH t WITH 7 AS t", ""),
        (&LANGUAGES[..], "CALL { WITH * WITH 7 AS t", ""),
        (&["cypher"][..], "CALL (*) { WITH 7 AS t", ""),
        (&["cypher"][..], "CALL (t) {", "UNWIND [7] AS t"),
        (&["gql"][..], "CALL (t) {", "FOR t IN [7]"),
        (&["gql"][..], "CALL (t) {", "LET t = 7"),
    ] {
        // One city: `= 0` is false and `= 1` true, whatever the subquery calls it.
        for (count, found, left) in [
            (0, 0, nodes(&["Prague", "a", "b", "t"])),
            (1, 3, nodes(&["Prague", "a", "t"])),
        ] {
            for (language, name) in languages
                .iter()
                .flat_map(|language| ["t", "other"].map(|name| (*language, name)))
            {
                let body = text(&format!(
                    "WHERE COUNT {{ MATCH ({name}:City) }} = {count} MATCH (a)-[:R]->(t)"
                ));
                let start = format!("MATCH (t:P) {call} {head} {body}");
                let db = GrafeoDB::new_in_memory();
                db.execute(create).unwrap();
                let read = format!("{start} RETURN count(*) AS c }} RETURN sum(c) AS s");
                assert_eq!(
                    rows(&db, language, &read),
                    [[Value::Int64(found)]],
                    "{language} `{read}`"
                );
                let delete =
                    format!("{start} DETACH DELETE t RETURN count(*) AS c }} RETURN sum(c) AS s");
                db.execute_language(&delete, language, None)
                    .unwrap_or_else(|error| panic!("{language} `{delete}`: {error}"));
                assert_eq!(
                    rows(&db, language, "MATCH (x) RETURN x.n"),
                    left,
                    "{language} `{delete}`"
                );
            }
        }
    }
}

/// The people an OPTIONAL MATCH finds nothing for, and what it finds for the
/// others, written: the condition reads the row's `p`, which the pattern ends in.
#[test]
fn a_write_after_such_an_optional_match_changes_the_right_nodes_only() {
    let people = "INSERT (alix:Person {name: 'Alix', home: 'Oslo'}), (gus:Person {name: 'Gus', home: 'Oslo'}), \
                  (mia:Person {name: 'Mia', home: 'Prague'}), (alix)-[:KNOWS]->(gus), (mia)-[:KNOWS]->(gus)";
    let text = |value: &str| Value::String(value.into());
    let mut patterns = vec![
        ("gql", "(x {home: p.home})-[:KNOWS]->(p)"),
        ("cypher", "(x {home: p.home})-[:KNOWS]->(p)"),
        ("gql", "(x WHERE x.home = p.home)-[:KNOWS]->(p)"),
    ];
    patterns
        .extend(LANGUAGES.map(|language| (language, "(x)-[:KNOWS]->(p) WHERE x.home = p.home")));
    for (language, pattern) in patterns {
        let after = |statement: &str| {
            let db = GrafeoDB::new_in_memory();
            db.execute(people).unwrap();
            let statement = format!("MATCH (p:Person) OPTIONAL MATCH {pattern} {statement}");
            db.execute_language(&statement, language, None)
                .unwrap_or_else(|error| panic!("{language} `{statement}`: {error}"));
            rows(&db, language, "MATCH (p:Person) RETURN p.name, p.fan")
        };
        assert_eq!(
            after("WITH p, count(x) AS n WHERE n = 0 DETACH DELETE p"),
            [[text("Gus"), Value::Null]],
            "{language} `{pattern}`"
        );
        assert_eq!(
            after("SET p.fan = x.name"),
            [
                [text("Alix"), Value::Null],
                [text("Gus"), text("Alix")],
                [text("Mia"), Value::Null],
            ],
            "{language} `{pattern}`"
        );
    }
}

/// The writes that went wrong: the people left after a DELETE of those for
/// whom the subquery finds a match, and of those for whom it finds none.
#[test]
fn a_write_after_such_a_subquery_changes_the_matched_nodes_only() {
    let people = "INSERT (alix:Person {id: 1, name: 'Alix', age: 30, joined: 2010}), \
                  (:Person {id: 2, name: 'Alix', age: 31, joined: 2011}), \
                  (gus:Person {id: 3, name: 'Gus', age: 25, joined: 2012}), \
                  (mia:Person {id: 4, name: 'Mia', age: 28, joined: 2020}), \
                  (alix)-[:KNOWS {since: 2012}]->(gus), (gus)-[:KNOWS {since: 2010}]->(mia)";
    for language in LANGUAGES {
        for (body, found) in [
            // An older person of the same name
            (
                "MATCH (q:Person {name: p.name}) WHERE q.age > p.age",
                [1].as_slice(),
            ),
            (
                "MATCH (q:Person {name: p.name}) WHERE q.age >= p.age + $one",
                &[1],
            ),
            // An edge from the year the person joined, to one who is not younger
            (
                "MATCH (q:Person)-[:KNOWS {since: p.joined}]->(r) WHERE r.age >= p.age",
                &[3],
            ),
            // The end of two edges
            (
                "MATCH (q)-[:KNOWS]->(r), (r)-[:KNOWS]->(s {age: p.age})",
                &[4],
            ),
        ] {
            for (test, matched) in [
                (format!("EXISTS {{ {body} }}"), true),
                (format!("NOT EXISTS {{ {body} }}"), false),
                (format!("COUNT {{ {body} }} > 0"), true),
                (format!("COUNT {{ {body} }} = 0"), false),
            ] {
                let changed = |id: &i64| found.contains(id) == matched;
                for (write, left) in [
                    (
                        "DETACH DELETE p",
                        (1..=4).filter(|id| !changed(id)).collect::<Vec<i64>>(),
                    ),
                    (
                        "SET p.id = p.id + 10",
                        (1..=4)
                            .map(|id| if changed(&id) { id + 10 } else { id })
                            .collect(),
                    ),
                ] {
                    let db = GrafeoDB::new_in_memory();
                    db.execute(people).unwrap();
                    let statement = format!("MATCH (p:Person) WHERE {test} {write}");
                    rows(&db, language, &statement);
                    let mut ids: Vec<_> = rows(&db, language, "MATCH (p:Person) RETURN p.id")
                        .into_iter()
                        .map(|row| row[0].as_int64().unwrap())
                        .collect();
                    ids.sort_unstable();
                    let mut left = left;
                    left.sort_unstable();
                    assert_eq!(ids, left, "{language} `{statement}`");
                }
            }
        }
    }
}

/// A condition on the first node of a pattern may read what comes later in it: an edge, the node at
/// the other end, the path. It holds as in the WHERE, in a body and in a statement.
#[test]
fn a_condition_on_the_first_node_reads_the_later_names_of_its_pattern() {
    let data = "INSERT (d:D {k: 1})-[:R {w: 1}]->(m:M {k: 3}), (d)-[:R {w: 4}]->(m), \
                (m)-[:R {w: 4}]->(:B {k: 2}), (:D {k: 9})-[:R {w: 1}]->(:M {k: 5})";
    let new_db = || {
        let db = GrafeoDB::new_in_memory();
        db.execute(data).unwrap();
        db
    };
    // How many matches the body has for the D with 1 and for the one with 9
    for (languages, pattern, counts) in [
        ("gql", "(d WHERE e.w = 4)-[e:R]->(b:M)", [1, 0]),
        ("gql", "(d WHERE b.k = 3)-[e:R]->(b:M)", [2, 0]),
        ("gql", "(d)-[e:R]->(m WHERE f.w = 4)-[f:R]->(b:B)", [2, 0]),
        ("gql cypher", "(d {k: b.k - 2})-[e:R]->(b:M)", [2, 0]),
        ("gql cypher", "(d {k: e.w})-[e:R]->(b:M)", [1, 0]),
        ("gql", "p = (d WHERE length(p) = 1)-[e:R]->(b:M)", [2, 1]),
    ] {
        for language in languages.split(' ') {
            let want = [(1, counts[0]), (9, counts[1])]
                .map(|(k, count)| vec![Value::Int64(k), Value::Int64(count)]);
            let mut counted = vec![format!("COUNT {{ MATCH {pattern} }}")];
            if language == "gql" {
                counted.push(format!("VALUE {{ MATCH {pattern} RETURN count(*) }}"));
            }
            for body in counted {
                let query = format!("MATCH (d:D) RETURN d.k AS k, {body} AS c");
                assert_eq!(
                    rows(&new_db(), language, &query),
                    want,
                    "{language} `{query}`"
                );
            }

            let query = format!("MATCH {pattern} RETURN d.k");
            let each: Vec<_> = ((0..counts[0]).map(|_| [Value::Int64(1)]))
                .chain((0..counts[1]).map(|_| [Value::Int64(9)]))
                .collect();
            assert_eq!(
                rows(&new_db(), language, &query),
                each,
                "{language} `{query}`"
            );

            // GQL does not run a path variable in an EXISTS yet
            if pattern.starts_with("p =") {
                continue;
            }
            for (test, left) in [("EXISTS", 9), ("NOT EXISTS", 1)] {
                let db = new_db();
                let statement =
                    format!("MATCH (d:D) WHERE {test} {{ MATCH {pattern} }} DETACH DELETE d");
                rows(&db, language, &statement);
                assert_eq!(
                    rows(&db, language, "MATCH (d:D) RETURN d.k"),
                    [[Value::Int64(left)]],
                    "{language} `{statement}`"
                );
            }
        }
    }
}

/// In SPARQL a FILTER in a nested group reads the variables of its group only
/// (SPARQL 1.1, 18.2.2): it stays there, where the variable outside is unbound.
#[cfg(all(feature = "sparql", feature = "triple-store"))]
#[test]
fn a_filter_in_a_nested_sparql_group_does_not_read_the_group_around_it() {
    let db = GrafeoDB::new_in_memory();
    db.execute_sparql(
        "INSERT DATA { <http://ex.org/a> <http://ex.org/x> 1 . <http://ex.org/b> <http://ex.org/y> 1 }",
    )
    .unwrap();
    for (query, count) in [
        (
            "SELECT ?s ?t { ?s <http://ex.org/x> ?x { ?t <http://ex.org/y> ?y FILTER(?y = ?x) } }",
            0,
        ),
        (
            "SELECT ?s ?t { ?s <http://ex.org/x> ?x . ?t <http://ex.org/y> ?y FILTER(?y = ?x) }",
            1,
        ),
    ] {
        let found = db.execute_sparql(query).unwrap();
        assert_eq!(found.rows().len(), count, "`{query}`");
    }
}

/// Conditions whose subquery names an element that the same MATCH binds later:
/// the language, the pattern with the condition in it, and the two apart.
const NAMES_A_LATER_ELEMENT: [(&str, &str, &str, &str); 35] = [
    (
        "gql",
        "((d)-[:R]->(b)-[:R]->(c) WHERE EXISTS { MATCH (a:P) }), (c)-[:R]->(a)",
        "(d)-[:R]->(b)-[:R]->(c), (c)-[:R]->(a)",
        "EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "((d WHERE EXISTS { MATCH (a:P) })-[:R]->(b)-[:R]->(c) WHERE d.k > 0), (b)-[:R]->(a)",
        "(d)-[:R]->(b)-[:R]->(c), (b)-[:R]->(a)",
        "d.k > 0 AND EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "((d)-[e:R]->(b) WHERE e.w > 1 AND EXISTS { MATCH (a:P) }), (b)-[:R]->(a)",
        "(d)-[e:R]->(b), (b)-[:R]->(a)",
        "e.w > 1 AND EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "((d) WHERE EXISTS { MATCH (a:P) }), (d)-[:R]->(a)",
        "((d)), (d)-[:R]->(a)",
        "EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "((d)-[:R]->(b) WHERE EXISTS { MATCH (a:P) }), (b)-[:R]->(a)",
        "((d)-[:R]->(b)), (b)-[:R]->(a)",
        "EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "((d)-[e:R]->(b) WHERE EXISTS { MATCH (a:P) }), (b)-[:R]->(a)",
        "((d)-[e:R]->(b)), (b)-[:R]->(a)",
        "EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "((d)-[:R]->(b) WHERE COUNT { MATCH (a)-[:R {w: 3}]->() } = 1), (b)-[:R]->(a)",
        "((d)-[:R]->(b)), (b)-[:R]->(a)",
        "COUNT { MATCH (a)-[:R {w: 3}]->() } = 1",
    ),
    (
        "gql",
        "(((d)-[:R]->(b) | (d)<-[:R]-(b)) WHERE EXISTS { MATCH (a:P) }), (b)-[:R]->(a)",
        "((d)-[:R]->(b) | (d)<-[:R]-(b)), (b)-[:R]->(a)",
        "EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "((d WHERE EXISTS { MATCH (a:P) })-[:R]->(b)-[:R]->(c)), (c)-[:R]->(a)",
        "((d)-[:R]->(b)-[:R]->(c)), (c)-[:R]->(a)",
        "EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "((d WHERE EXISTS { MATCH (a:P) })-[:R]->{1,2}(b) WHERE d.k > 0), (b)-[:R]->(a)",
        "(d)-[:R]->{1,2}(b), (b)-[:R]->(a)",
        "d.k > 0 AND EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "((d WHERE EXISTS { MATCH (a:P) })-[:R]->(b)), (b)-[:R]->(a)",
        "((d)-[:R]->(b)), (b)-[:R]->(a)",
        "EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "((d WHERE EXISTS { MATCH (a:P) })-[:R]->(b) WHERE b.k > 1), (b)-[:R]->(a)",
        "((d)-[:R]->(b)), (b)-[:R]->(a)",
        "b.k > 1 AND EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "(p = (d WHERE EXISTS { MATCH (a:P) })-[:R]->(b)), (b)-[:R]->(a)",
        "(p = (d)-[:R]->(b)), (b)-[:R]->(a)",
        "EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "((d WHERE EXISTS { MATCH (a:P) }) WHERE d.k > 1), (d)-[:R]->(a)",
        "((d)), (d)-[:R]->(a)",
        "d.k > 1 AND EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "(d WHERE EXISTS { MATCH (a:P) })<-[:R]-(a)",
        "(d)<-[:R]-(a)",
        "EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "(d WHERE NOT EXISTS { MATCH (a:P) })<-[:R]-(a)",
        "(d)<-[:R]-(a)",
        "NOT EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "(d WHERE d.k = 9 OR EXISTS { MATCH (a:P) })<-[:R]-(a)",
        "(d)<-[:R]-(a)",
        "d.k = 9 OR EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "(d WHERE EXISTS { MATCH (d)-[:R]->(a) })<-[:R]-(a)",
        "(d)<-[:R]-(a)",
        "EXISTS { MATCH (d)-[:R]->(a) }",
    ),
    (
        "gql",
        "(d WHERE EXISTS { MATCH ()-[e {w: 4}]->() })<-[e:R]-(a)",
        "(d)<-[e:R]-(a)",
        "EXISTS { MATCH ()-[e {w: 4}]->() }",
    ),
    (
        "gql",
        "(d)-[e:R WHERE EXISTS { MATCH (b:P) }]->(b)",
        "(d)-[e:R]->(b)",
        "EXISTS { MATCH (b:P) }",
    ),
    (
        "gql",
        "(d WHERE EXISTS { MATCH (b:P) })-[:R]->{1,2}(b)",
        "(d)-[:R]->{1,2}(b)",
        "EXISTS { MATCH (b:P) }",
    ),
    (
        "gql",
        "(d)-[e:R WHERE EXISTS { MATCH (b)-[:R]->(:P) }]->{1,2}(b)",
        "(d)-[e:R]->{1,2}(b)",
        "EXISTS { MATCH (b)-[:R]->(:P) }",
    ),
    (
        "gql",
        "(d WHERE EXISTS { MATCH (a:P) })-[:R]->(b)-[:R]->(a)",
        "(d)-[:R]->(b)-[:R]->(a)",
        "EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "(d WHERE EXISTS { MATCH (a:P) })-[:R]->(b), (b)-[:R]->(a)",
        "(d)-[:R]->(b), (b)-[:R]->(a)",
        "EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "(d WHERE EXISTS { MATCH (a:P) }), (a)",
        "(d), (a)",
        "EXISTS { MATCH (a:P) }",
    ),
    (
        "gql",
        "(a)-[:R]->(b), (d WHERE EXISTS { MATCH (b:P) })-[:R]->(b)",
        "(a)-[:R]->(b), (d)-[:R]->(b)",
        "EXISTS { MATCH (b:P) }",
    ),
    (
        "gql",
        "(d WHERE EXISTS { MATCH (z:Q WHERE EXISTS { MATCH (z)-[:R]->(a) }) })<-[:R]-(a)",
        "(d)<-[:R]-(a)",
        "EXISTS { MATCH (z:Q WHERE EXISTS { MATCH (z)-[:R]->(a) }) }",
    ),
    (
        "both",
        "(d {k: COUNT { MATCH (a)-[:R]->() }})<-[:R]-(a)",
        "(d)<-[:R]-(a)",
        "d.k = COUNT { MATCH (a)-[:R]->() }",
    ),
    (
        "both",
        "(d)-[e:R {w: COUNT { MATCH (b)-[:R]->() }}]->(b)",
        "(d)-[e:R]->(b)",
        "e.w = COUNT { MATCH (b)-[:R]->() }",
    ),
    (
        "both",
        "(d {k: COUNT { MATCH (a)-[:R]->() }})-[:R]->(b)<-[:R]-(a)",
        "(d)-[:R]->(b)<-[:R]-(a)",
        "d.k = COUNT { MATCH (a)-[:R]->() }",
    ),
    (
        "both",
        "(a)-[:R]->(b), (d {k: COUNT { MATCH (b)-[:R]->() }})-[:R]->(b)",
        "(a)-[:R]->(b), (d)-[:R]->(b)",
        "d.k = COUNT { MATCH (b)-[:R]->() }",
    ),
    (
        "both",
        "(d {k: COUNT { MATCH (a)-[:R]->() }}), (d)-[:R]->(a)",
        "(d), (d)-[:R]->(a)",
        "d.k = COUNT { MATCH (a)-[:R]->() }",
    ),
    (
        "gql",
        "ANY SHORTEST (d WHERE EXISTS { MATCH (b:P) })-[:R]->+(b)",
        "ANY SHORTEST (d)-[:R]->+(b)",
        "EXISTS { MATCH (b:P) }",
    ),
    (
        "gql",
        "ANY (d WHERE EXISTS { MATCH (b:P) })-[:R]->{1,3}(b)",
        "ANY (d)-[:R]->{1,3}(b)",
        "EXISTS { MATCH (b:P) }",
    ),
    (
        "cypher",
        "s = shortestPath((d {k: COUNT { MATCH (b)-[:R]->() }})-[:R*]->(b))",
        "s = shortestPath((d)-[:R*]->(b))",
        "d.k = COUNT { MATCH (b)-[:R]->() }",
    ),
];

/// A name in a subquery of a condition in a pattern is the element of that
/// name of the MATCH, wherever in it the element is bound, as it is in the
/// WHERE of the MATCH.
#[test]
fn a_subquery_in_a_pattern_names_the_elements_of_the_whole_match() {
    let db = ring();
    for (languages, placed, plain, condition) in NAMES_A_LATER_ELEMENT {
        let names: Vec<_> = ["d", "b", "a"]
            .into_iter()
            .filter(|name| plain.contains(&format!("({name}")))
            .map(|name| format!("{name}.k AS {name}"))
            .collect();
        let names = names.join(", ");
        for (before, after) in [
            ("MATCH ", format!(" RETURN {names}")),
            (
                "MATCH (i:N) OPTIONAL MATCH ",
                format!(" RETURN i.k AS i, {names}"),
            ),
            (
                "MATCH (a:N) OPTIONAL MATCH ",
                " RETURN a.k AS a, d.k AS d".to_string(),
            ),
            (
                "MATCH (d:N) RETURN d.k AS d, COUNT { MATCH ",
                " } AS c".to_string(),
            ),
            (
                "MATCH (i:N) WHERE NOT EXISTS { MATCH ",
                " } RETURN i.k AS i".to_string(),
            ),
        ] {
            let query = format!("{before}{placed}{after}");
            let apart = format!("{before}{plain} WHERE {condition}{after}");
            for language in LANGUAGES {
                if languages == "both" || languages == language {
                    assert_eq!(
                        rows(&db, language, &query),
                        rows(&db, language, &apart),
                        "{language} `{query}`"
                    );
                }
            }
        }
    }
}

/// In a union of path patterns the condition holds for the rows of its side.
#[test]
fn a_subquery_in_one_side_of_a_union_names_the_elements_of_that_side() {
    let db = ring();
    let returned = "RETURN d.k AS d, a.k AS a";
    let mut expected = rows(
        &db,
        "gql",
        &format!("MATCH (d)<-[:R]-(a) WHERE EXISTS {{ MATCH (a:P) }} {returned}"),
    );
    expected.extend(rows(&db, "gql", &format!("MATCH (d)-[:R]->(a) {returned}")));
    expected.sort_by_key(|row| format!("{row:?}"));
    let query =
        format!("MATCH (d WHERE EXISTS {{ MATCH (a:P) }})<-[:R]-(a) |+| (d)-[:R]->(a) {returned}");
    assert_eq!(rows(&db, "gql", &query), expected);
}

/// `(1)-[:R]->(2)-[:R]->(3)-[:S]->(4)`, the odd ones `:P`, the others `:N`.
fn odd_and_even() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {k: 1}), (b:N {k: 2}), (c:P {k: 3}), (d:N {k: 4}), \
         (a)-[:R]->(b), (b)-[:R]->(c), (c)-[:S]->(d)",
    )
    .unwrap();
    db
}

/// A side of a union has no variable of another side (ISO/IEC 39075:2024 4.11.4, 16.3), so a
/// pattern in its subquery that uses the name of one makes a variable of its own: the query gives
/// the rows, and a `DELETE` leaves the nodes, of the same query with a name of nobody.
#[test]
fn a_subquery_in_one_side_of_a_union_has_its_own_variable_for_a_name_of_another_side() {
    let run = |query: &str| {
        let db = odd_and_even();
        let given = db.execute(query);
        let given = given.unwrap_or_else(|error| panic!("`{query}`: {error}"));
        let mut given = given.rows().to_vec();
        given.sort_by_key(|row| format!("{row:?}"));
        (
            given,
            rows(&db, "gql", "MATCH (n) RETURN n.k AS k ORDER BY k"),
        )
    };
    let mut results = std::collections::HashSet::new();
    for side in [
        "(d WHERE EXISTS { MATCH (#:P {k: 1}) })-[:R]->(b)",
        "(d WHERE EXISTS { MATCH (d)-[:R]->(#:P) })-[:R]->(b)",
        "(d WHERE NOT EXISTS { MATCH (d)-[:R]->(#:P) })-[:R]->(b)",
        "(d WHERE EXISTS { MATCH (d)-[:R]->(#) WHERE #.k > 2 })-[:R]->(b)",
        "(d WHERE EXISTS { MATCH (d)-[#:R]->(:P) })-[:R]->(b)",
        "(d WHERE EXISTS { MATCH (d)-[:R]->(m) WHERE EXISTS { MATCH (m)-[:R]->(#) } })-[:R]->(b)",
        "(d)-[:R]->(b WHERE NOT EXISTS { MATCH (b)-[:R]->(#:P) })",
        "(d)-[:R WHERE COUNT { MATCH (d)-[:R]->(#:P) } > 0]->(b)",
        "(d WHERE VALUE { MATCH (d)-[:R]->(#:P) RETURN count(*) } > 0)-[:R]->(b)",
        "(d {k: COUNT { MATCH (#:P)-[:R]->() }})-[:R]->(b)",
        "((d)-[:R]->(b) WHERE EXISTS { MATCH (d)-[:R]->(#:P) })",
        "((d)-[:R]->(b) WHERE a.k IS NULL AND EXISTS { MATCH (d)-[:R]->(#:P) })",
        "((d)-[:R]->(b) WHERE a.k = 4 OR EXISTS { MATCH (d)-[:R]->(#:P) })",
        "((d)-[:R]->(b) WHERE a.k = 4 OR NOT EXISTS { MATCH (d)-[:R]->(#:P) })",
        "((d)-[:R]->(b) WHERE a.k = 4 OR COUNT { MATCH (d)-[:R]->(#:P) } = 1)",
        "((d)-[:R]->(b) WHERE a.k = 4 OR COUNT { MATCH (d)-[]->(#) } = 1)",
        "((d)-[:R]->(b) WHERE coalesce(a.k, 1) = COUNT { MATCH (d)-[:R]->(#:P) })",
        "((d)-[:R]->(b) WHERE CASE WHEN a IS NULL THEN EXISTS { MATCH (d)-[:R]->(#:P) } END)",
        "((d)-[:R]->(b) WHERE any(x IN [1, 2] WHERE a.k = x OR x = COUNT { MATCH (d)-[:R]->(#:P) }))",
        "((d)-[:R]->(b) WHERE any(# IN [1, 2] WHERE # = COUNT { MATCH (d)-[:R]->(m) }))",
        "((d)-[:R]->(b) WHERE any(# IN [COUNT { MATCH (d)-[:R]->(#:P) }, a.k] WHERE # = 1))",
        "((d)-[:R]->(b) WHERE [# IN [1, 2] | # + COUNT { MATCH (d)-[:R]->(m) }][0] = 2)",
        "((d)-[:R]->(b) WHERE reduce(# = 0, x IN [1, 2] | # + x + COUNT { MATCH (d)-[:R]->(m) }) = 5)",
        "((d)-[:R]->(b) WHERE reduce(s = 0, # IN [1, 2] | s + # + COUNT { MATCH (d)-[:R]->(m) }) = 5)",
        "((d)-[:R]->(b) WHERE reduce(# = COUNT { MATCH (d)-[:R]->(#:P) }, x IN [1, a.k] | # + coalesce(x, 1)) = 3)",
        "((d WHERE EXISTS { MATCH (d)-[:R]->(#:P) })-[:R]->(b)){1,2}",
        "((d)-[:R]->(b) WHERE EXISTS { MATCH (d)-[:R]->(#:P) }){1,2}",
        "((d)-[:R]->(b) WHERE a.k = 4 OR EXISTS { MATCH (d)-[:R]->(#:P) }){1,2}",
        "((d WHERE EXISTS { MATCH (d)-[:R]->(#:P) })-[:R]->(b) |+| (d)-[:R]->(m))",
    ] {
        for union in ["|", "|+|"] {
            for patterns in [
                format!("MATCH {side} {union} (d)-[:S]->(a)"),
                format!("MATCH (d)-[:S]->(a) {union} {side}"),
                format!("MATCH {side} {union} (d)-[:S]->(a) {union} (d)-[:S]->(c)"),
                format!("MATCH ({side} {union} (d)-[:S]->(a))"),
                format!("MATCH (y:P {{k: 1}}) OPTIONAL MATCH {side} {union} (d)-[:S]->(a)"),
            ] {
                for end in [
                    "RETURN size(COLLECT_LIST(a.k)) AS n, count(*) AS c",
                    "DETACH DELETE d",
                ] {
                    // The `d` of a repeated part is a list, which no `DELETE` takes
                    if side.ends_with("{1,2}") && end.starts_with("DETACH") {
                        continue;
                    }
                    let query = format!("{patterns} {end}");
                    let other_name = run(&query.replace('#', "z"));
                    assert_eq!(run(&query.replace('#', "a")), other_name, "`{query}`");
                    results.insert(format!("{other_name:?}"));
                }
            }
        }
    }
    assert!(results.len() > 5, "{results:?}");
}

/// A name of the rows before the `MATCH` is that variable in the subquery of a side, whatever
/// another side binds, and what a side reads of another one is no variable of it.
#[test]
fn a_subquery_in_one_side_of_a_union_reads_the_row_and_nothing_of_another_side() {
    for (condition, left) in [
        ("EXISTS { MATCH (d)-[:R]->(a) }", &[1, 3, 4][..]),
        ("NOT EXISTS { MATCH (d)-[:R]->(a) }", &[2, 3, 4]),
    ] {
        for side in [
            format!("(d WHERE {condition})-[:R]->(b)"),
            format!("((d)-[:R]->(b) WHERE {condition})"),
        ] {
            for patterns in [
                format!("{side} | (d)-[:S]->(a)"),
                format!("(d)-[:S]->(a) |+| {side}"),
            ] {
                let db = odd_and_even();
                let query = format!("MATCH (a:P {{k: 3}}) MATCH {patterns} DETACH DELETE d");
                rows(&db, "gql", &query);
                let expected: Vec<_> = left.iter().map(|&k| vec![Value::Int64(k)]).collect();
                let kept = rows(&db, "gql", "MATCH (n) RETURN n.k AS k ORDER BY k");
                assert_eq!(kept, expected, "`{query}`");
            }
        }
    }
    let db = odd_and_even();
    let refused = |patterns: &str, code: &str| {
        for end in ["RETURN d.k", "DETACH DELETE d"] {
            let query = format!("MATCH {patterns} {end}");
            let error = db.execute(&query).expect_err(&query).to_string();
            assert!(
                error.contains(code) && error.contains("'a'"),
                "`{query}`: {error}"
            );
        }
    };
    for side in [
        "(d WHERE a.k IS NULL)-[:R]->(b)",
        "(d {k: a.k})-[:R]->(b)",
        "((d WHERE a.k IS NULL)-[:R]->(b))",
        "(d WHERE EXISTS { MATCH (x:P) WHERE x.k = a.k })-[:R]->(b)",
        "(d WHERE NOT EXISTS { MATCH (d)-[:R]->(x WHERE x.k = a.k) })-[:R]->(b)",
        "((d)-[:R]->(b) WHERE EXISTS { MATCH (x:P) WHERE x.k = a.k })",
    ] {
        for union in ["|", "|+|"] {
            refused(&format!("{side} {union} (d)-[:S]->(a)"), "GRAFEO-Q002");
            refused(&format!("(d)-[:S]->(a) {union} {side}"), "GRAFEO-Q002");
        }
    }
    // What the MATCH binds beside the union, too, is an element the condition may name
    refused(
        "(d WHERE EXISTS { MATCH (a:P) })-[:R]->(b) |+| (d)-[:S]->(a), (a)<-[:S]-(c)",
        "GRAFEO-Q004",
    );
    assert_eq!(
        rows(&db, "gql", "MATCH (n) RETURN count(*) AS c"),
        [[Value::Int64(4)]]
    );
}

/// The `WHERE` of a side in parentheses reads null for what only another side binds, as
/// the rows of that side have it, and so does the `WHERE` of the whole `MATCH`.
#[test]
fn the_where_of_one_side_of_a_union_reads_null_for_what_only_another_side_binds() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {k: 1}), (b:N {k: 2}), (c:P {k: 3}), (d:N {k: 4}), \
         (a)-[:R]->(b), (b)-[:R]->(c), (c)-[:S]->(d)",
    )
    .unwrap();
    for (side, of_the_side) in [
        ("((d)-[:R]->(b) WHERE a IS NULL)", &[1, 2][..]),
        ("((d)-[:R]->(b) WHERE a.k IS NULL AND d.k = 1)", &[1]),
        ("((d)-[:R]->(b) WHERE coalesce(a.k, d.k) = 2)", &[2]),
        ("((d)-[:R]->(b) WHERE a.k = 4)", &[]),
        ("((d)-[:R]->(b) WHERE NOT a.k = 4)", &[]),
        ("((d)-[:R]->(m)-[:R]->(b) WHERE a.k IS NULL)", &[1]),
        ("(d)(()-[:R]->() WHERE a.k IS NULL){1,2}()", &[1, 1, 2]),
        ("(d)(()-[:R]->() WHERE a.k = 4){1,2}()", &[]),
        (
            "((d)-[:R]->(b) WHERE any(a IN [1, 2] WHERE a = d.k))",
            &[1, 2],
        ),
        // A subquery with names of its own
        (
            "((d)-[:R]->(b) WHERE a.k IS NULL AND EXISTS { MATCH (z:N) })",
            &[1, 2],
        ),
    ] {
        let expected: Vec<Vec<Value>> = of_the_side
            .iter()
            .map(|&d| vec![Value::Int64(d), Value::Null])
            .chain([vec![Value::Int64(3), Value::Int64(4)]])
            .collect();
        for patterns in [
            format!("{side} |+| (d)-[:S]->(a)"),
            format!("(d)-[:S]->(a) |+| {side}"),
        ] {
            let query = format!("MATCH {patterns} RETURN d.k AS d, a.k AS a");
            assert_eq!(rows(&db, "gql", &query), expected, "`{query}`");
        }
    }
    // A name of the rows before the MATCH has their value on every side
    let query = "MATCH (a:P {k: 1}) MATCH (d WHERE EXISTS { MATCH (a)-[:R]->(d) })-[:R]->(b) \
                 |+| (d)-[:S]->(a) RETURN d.k AS d, a.k AS a";
    assert_eq!(
        rows(&db, "gql", query),
        [[Value::Int64(2), Value::Int64(1)]]
    );
    for union in ["|", "|+|"] {
        let query = format!(
            "MATCH (d)-[:R]->(b) {union} (d)-[:S]->(a) WHERE a IS NULL RETURN d.k AS d, b.k AS b"
        );
        assert_eq!(
            rows(&db, "gql", &query),
            [
                [Value::Int64(1), Value::Int64(2)],
                [Value::Int64(2), Value::Int64(3)]
            ],
            "`{query}`"
        );
    }
}

/// An `INSERT` of a node with a pattern in parentheses beside it is an error: it
/// inserted the node alone.
#[test]
fn an_insert_with_a_pattern_in_parentheses_beside_a_node_is_an_error() {
    let db = GrafeoDB::new_in_memory();
    let query = "INSERT (a:Z)((x)-[:R]->(y))";
    db.execute(query).expect_err(query);
    assert_eq!(
        rows(&db, "gql", "MATCH (n) RETURN count(*) AS c"),
        [[Value::Int64(0)]]
    );
}

/// A condition on an end of a path search waits for the other end: it keeps
/// the paths of one pair of ends and drops those of another.
#[test]
fn a_condition_on_an_end_of_a_path_search_keeps_or_drops_a_pair_of_ends() {
    let db = ring();
    for search in ["ANY", "ANY SHORTEST", "ALL SHORTEST", "SHORTEST 2"] {
        let query = format!(
            "MATCH {search} (d:N {{k: 1}} WHERE EXISTS {{ MATCH (b:P) }})-[:R]->{{1,2}}(b) \
             RETURN d.k, b.k"
        );
        assert_eq!(
            rows(&db, "gql", &query),
            [[Value::Int64(1), Value::Int64(3)]],
            "`{query}`"
        );
        let every = format!("MATCH {search} (d:N {{k: 1}})-[:R]->{{1,2}}(b) RETURN DISTINCT b.k");
        assert_eq!(rows(&db, "gql", &every).len(), 3, "`{every}`");
    }
}

/// A path search checks its edges and inner nodes before it binds what comes
/// after it, and its ends hold for all its paths. A side of a union of
/// patterns has no element the MATCH binds outside the union.
#[test]
fn a_name_that_cannot_be_known_where_the_condition_holds_is_an_error() {
    let db = ring();
    for (language, query) in [
        (
            "gql",
            "MATCH ANY SHORTEST (d)-[e:R WHERE EXISTS { MATCH (a)-[:R]->() }]->(a)-[:R]->(b) RETURN d.k",
        ),
        (
            "gql",
            "MATCH ANY SHORTEST (d)-[:R WHERE EXISTS { MATCH (a)-[:R]->() }]->+(b), (a)-[:R]->(b) RETURN d.k",
        ),
        (
            "gql",
            "MATCH ANY SHORTEST (d WHERE EXISTS { MATCH (a:P) })-[:R]->(a)-[:R]->(b) RETURN d.k",
        ),
        (
            "gql",
            "MATCH ANY SHORTEST (d)-[a:R]->+(b {k: COUNT { MATCH ()-[a]->() }}) RETURN d.k",
        ),
        (
            "gql",
            "MATCH ((d WHERE EXISTS { MATCH (a:P) })<-[:R]-(b) | (d)-[:R]->(b)), (d)-[:R]->(a) RETURN d.k",
        ),
        (
            "gql",
            "MATCH ANY a = (d)-[:R]->+(b WHERE length(a) = 1) RETURN d.k",
        ),
        (
            "gql",
            "MATCH ANY SHORTEST (d WHERE a.w = 4)-[a:R]->(b) RETURN d.k",
        ),
        (
            "gql",
            "MATCH (s) ((d)-[:R]->(b)-[:R]->(c) WHERE d.k < a.k){1,1} (t), (t)-[:R]->(a) RETURN t.k",
        ),
        (
            "gql",
            "MATCH (s) ((d)-[:R]->(b) WHERE EXISTS { MATCH (a:P) }){1,2} (t), (t)-[:R]->(a) RETURN t.k",
        ),
        (
            "gql",
            "MATCH (s) ((d)-[:R]->(b) WHERE d.k < a.k){2} (t), (t)-[:R]->(a) RETURN t.k",
        ),
        (
            "gql",
            "MATCH (s) ((d)-[:R]->(b WHERE EXISTS { MATCH (a:P) })){1,2} (t), (t)-[:R]->(a) RETURN t.k",
        ),
        (
            "cypher",
            "MATCH s = shortestPath((d {k: COUNT { MATCH ()-[a]->() }})-[a:R]->(b)) RETURN d.k",
        ),
        (
            "cypher",
            "MATCH s = shortestPath((d)-[:R* {w: COUNT { MATCH (a)-[:R]->() }}]->(b)), (a)-[:R]->(b) RETURN d.k",
        ),
    ] {
        let error = db
            .execute_language(query, language, None)
            .expect_err(query)
            .to_string();
        assert!(
            error.contains("GRAFEO-Q004") && error.contains("reads 'a'"),
            "{language} `{query}`: {error}"
        );
    }
}

/// The `WHERE` of a parenthesized pattern reads what stands before it, also in
/// each repetition. It also reads what the MATCH binds later, which was null in the body of a
/// subquery, so a `DELETE` of the rows without a match removed every node; in a repeated pattern
/// that is an error.
#[test]
fn the_where_of_a_parenthesized_pattern_reads_the_names_before_it() {
    let db = ring();
    for (placed, apart) in [
        (
            "MATCH (b)-[:R]->(a), ((d)-[:R]->(b) WHERE d.k < a.k) RETURN d.k, b.k, a.k",
            "MATCH (b)-[:R]->(a), (d)-[:R]->(b) WHERE d.k < a.k RETURN d.k, b.k, a.k",
        ),
        (
            "MATCH (b)-[:R]->(a), (s) ((d)-[:R]->() WHERE d.k < a.k){2} (b) RETURN b.k, a.k",
            "MATCH (b)-[:R]->(a), (d)-[:R]->(m)-[:R]->(b) WHERE d.k < a.k AND m.k < a.k RETURN b.k, a.k",
        ),
        (
            "MATCH (a:N {k: 3}) MATCH (s) ((d)-[:R]->() WHERE d.k < a.k){1,2} (b) RETURN b.k",
            "MATCH (s) ((d)-[:R]->() WHERE d.k < 3){1,2} (b) RETURN b.k",
        ),
    ] {
        assert_eq!(
            rows(&db, "gql", placed),
            rows(&db, "gql", apart),
            "`{placed}`"
        );
    }
    for (condition, of_the_step) in [("d.k < a.k", "x.k < a.k"), ("e.w < a.k", "e.w < a.k")] {
        let refused = format!(
            "MATCH (d) WHERE NOT EXISTS {{ MATCH (d) ((x)-[e:R]->() WHERE {of_the_step}){{1,1}} (b), \
             (b)-[:R]->(a) }} DETACH DELETE d"
        );
        let error = db.execute(&refused).expect_err(&refused).to_string();
        assert!(
            error.contains("GRAFEO-Q00") && error.contains("'a'"),
            "`{refused}`: {error}"
        );
        assert_eq!(rows(&db, "gql", "MATCH (d) RETURN d.k").len(), 4);
        // Nodes 1 (over 2 to 3) and 3 (over 1 to 4) have such a way, 2 and 4 have none
        let pattern = format!("MATCH ((d)-[e:R]->(b) WHERE {condition}), (b)-[:R]->(a)");
        for (query, left) in [
            (format!("{pattern} DETACH DELETE d"), [2, 4]),
            (
                format!("MATCH (d) WHERE NOT EXISTS {{ {pattern} }} DETACH DELETE d"),
                [1, 3],
            ),
        ] {
            let db = ring();
            db.execute(&query).unwrap();
            assert_eq!(
                rows(&db, "gql", "MATCH (d) RETURN d.k"),
                left.map(|k| [Value::Int64(k)]),
                "`{query}`"
            );
        }
    }
}

/// Without a quantifier the variables of a parenthesized pattern are single
/// nodes and edges, whatever it holds besides (ISO/IEC 39075:2024 16.7).
#[test]
fn a_parenthesized_pattern_without_a_quantifier_is_the_pattern_in_it() {
    let db = ring();
    for (placed, apart) in [
        (
            "((d)-[e:R]->(b) WHERE d.k > 1) RETURN d.k, b.k, e.w",
            "(d)-[e:R]->(b) WHERE d.k > 1 RETURN d.k, b.k, e.w",
        ),
        (
            "((d)-[e:R]->(b) WHERE e.w > 1 AND d.k > 1) RETURN d.k, b.k, e.w",
            "(d)-[e:R]->(b) WHERE e.w > 1 AND d.k > 1 RETURN d.k, b.k, e.w",
        ),
        (
            "((d)-[e:R]->(b) WHERE d.k > 1) WHERE e.w > 2 RETURN d.k, e.w",
            "(d)-[e:R]->(b) WHERE d.k > 1 AND e.w > 2 RETURN d.k, e.w",
        ),
        (
            "((d)-[e:R]->(b)-[f:R]->(c) WHERE d.k > 1) RETURN d.k, e.w, b.k, f.w, c.k",
            "(d)-[e:R]->(b)-[f:R]->(c) WHERE d.k > 1 RETURN d.k, e.w, b.k, f.w, c.k",
        ),
        (
            "(TRAIL (d)-[e:R]->(b)-[f:R]->(c)) RETURN d.k, e.w, b.k, f.w, c.k",
            "TRAIL (d)-[e:R]->(b)-[f:R]->(c) RETURN d.k, e.w, b.k, f.w, c.k",
        ),
        (
            "(p = (d)-[e:R]->(b)-[f:R]->(c)) RETURN length(p), e.w, b.k, f.w",
            "p = (d)-[e:R]->(b)-[f:R]->(c) RETURN length(p), e.w, b.k, f.w",
        ),
        (
            "(p = (d)-[e:R]->(b) WHERE e.w > 2 AND length(p) = 1) RETURN d.k, e.w",
            "(d)-[e:R]->(b) WHERE e.w > 2 RETURN d.k, e.w",
        ),
        (
            "(p = (d)-[:R]->(b)-[:R]->(c) WHERE length(p) = 2) RETURN d.k, b.k, c.k",
            "(d)-[:R]->(b)-[:R]->(c) RETURN d.k, b.k, c.k",
        ),
        (
            "p = ((d)-[:R]->(b)-[:R]->(c) WHERE length(p) = 2) RETURN d.k, b.k, c.k",
            "(d)-[:R]->(b)-[:R]->(c) RETURN d.k, b.k, c.k",
        ),
        (
            "p = (((d)-[:R]->(b) WHERE length(p) = 1) | (d)<-[:R]-(b)) RETURN d.k, b.k",
            "((d)-[:R]->(b) | (d)<-[:R]-(b)) RETURN d.k, b.k",
        ),
        (
            "(b)-[:R]->(a), ((d)-[:R]->(b)-[:R]->(c) WHERE d.k > 0) RETURN a.k, d.k, b.k, c.k",
            "(b)-[:R]->(a), (d)-[:R]->(b)-[:R]->(c) RETURN a.k, d.k, b.k, c.k",
        ),
        (
            "((d)-[:R]->(b)-[:R]->(c) WHERE d.k > 0) MATCH (b)-[:R]->(a) RETURN a.k, d.k, b.k, c.k",
            "(d)-[:R]->(b)-[:R]->(c) MATCH (b)-[:R]->(a) RETURN a.k, d.k, b.k, c.k",
        ),
        // Beside another node
        (
            "(d)(()-[e:R]->() WHERE e.w > 2)(b) RETURN d.k, e.w, b.k",
            "(d)-[e:R]->(b) WHERE e.w > 2 RETURN d.k, e.w, b.k",
        ),
        (
            "(:P)((d)-[e:R]->(b))(:Q) RETURN d.k, e.w, b.k",
            "(d:P)-[e:R]->(b:Q) RETURN d.k, e.w, b.k",
        ),
        (
            "(d)((:P)-[:R]->()-[:R]->()) RETURN d.k",
            "(d:P)-[:R]->()-[:R]->() RETURN d.k",
        ),
        ("(d)(({k: 1})) RETURN d.k", "(d {k: 1}) RETURN d.k"),
        ("(d)((x)-[:R]->(y)) RETURN d.k", "(d)-[:R]->(y) RETURN d.k"),
        // With one, lists as before
        (
            "((d)-[e:R]->(b) WHERE d.k > 1){1,1} RETURN d[0].k, size(e), b[0].k",
            "(d)-[e:R]->{1,1}(b) WHERE d.k > 1 RETURN d.k, size(e), b.k",
        ),
        (
            "(p = (d)-[:R]->()-[:R]->(b) WHERE length(p) = 2){1,1} RETURN d[0].k, b[0].k",
            "(d)-[:R]->()-[:R]->(b) RETURN d.k, b.k",
        ),
    ] {
        assert_eq!(
            rows(&db, "gql", &format!("MATCH {placed}")),
            rows(&db, "gql", &format!("MATCH {apart}")),
            "`{placed}`"
        );
    }
}

/// A node beside a repeated pattern is not repeated: its condition may name an
/// element that comes later in the MATCH.
#[test]
fn a_node_beside_a_repeated_pattern_names_a_later_element() {
    let db = ring();
    for (placed, apart) in [
        (
            "(d WHERE EXISTS { MATCH (a:P) })((x)-[:R]->(y)){2}(b), (b)-[:R]->(a)",
            "(d)-[:R]->{2}(b), (b)-[:R]->(a) WHERE EXISTS { MATCH (a:P) }",
        ),
        (
            "(d)((x)-[:R]->(y)){1,2}(b WHERE NOT EXISTS { MATCH (a:P) }), (b)-[:R]->(a)",
            "(d)-[:R]->{1,2}(b), (b)-[:R]->(a) WHERE NOT EXISTS { MATCH (a:P) }",
        ),
        (
            "(d {k: COUNT { MATCH (a:P) }})((x)-[:R]->(y)){2}(b), (b)-[:R]->(a)",
            "(d)-[:R]->{2}(b), (b)-[:R]->(a) WHERE d.k = COUNT { MATCH (a:P) }",
        ),
        (
            "(d WHERE EXISTS { MATCH (b:P) })((x)-[:R]->(y)-[:R]->(z)){1,2}(b), (b)-[:R]->(a)",
            "(d)((x)-[:R]->(y)-[:R]->(z)){1,2}(b), (b)-[:R]->(a) WHERE EXISTS { MATCH (b:P) }",
        ),
    ] {
        let read =
            |pattern: &str| rows(&db, "gql", &format!("MATCH {pattern} RETURN d.k, b.k, a.k"));
        assert_eq!(read(placed), read(apart), "`{placed}`");
    }
}

/// A node beside a parenthesized pattern without a quantifier, and the first or
/// the last node of that pattern, are one node, which then has both names.
#[test]
fn a_node_beside_a_parenthesized_pattern_has_both_names() {
    let db = ring();
    for (placed, apart) in [
        (
            "(s)((d)-[e:R]->(b))(t) RETURN s.k, d.k, e.w, b.k, t.k",
            "(d)-[e:R]->(b) RETURN d.k, d.k AS x, e.w, b.k, b.k AS y",
        ),
        (
            "(s:P)((d WHERE d.k > 1)-[e:R]->(b))(t:Q {k: 2}) RETURN s.k, d.k, e.w, b.k, t.k",
            "(d:P)-[e:R]->(b:Q {k: 2}) WHERE d.k > 1 RETURN d.k, d.k AS x, e.w, b.k, b.k AS y",
        ),
        (
            "(s)((d)-[e:R]->(b)-[f:R]->(c) WHERE d.k < c.k) RETURN s.k, e.w, f.w, c.k",
            "(d)-[e:R]->(b)-[f:R]->(c) WHERE d.k < c.k RETURN d.k, e.w, f.w, c.k",
        ),
        (
            "(s)((d:P))(t) RETURN s.k, d.k, t.k",
            "(d:P) RETURN d.k, d.k AS x, d.k AS y",
        ),
        (
            "(s)((d)-[e:R]->(b))(t WHERE t.k > s.k) RETURN e.w",
            "(d)-[e:R]->(b) WHERE b.k > d.k RETURN e.w",
        ),
        // The path starts and ends at one node
        (
            "(s)((d)-[e:R]->(b))(s) RETURN s.k, e.w",
            "(d)-[e:R]->(d) RETURN d.k, e.w",
        ),
        (
            "p = (s)((d)-[e:R]->(b)-[:R]->(c))(t) RETURN length(p), s.k, t.k",
            "p = (d)-[e:R]->(b)-[:R]->(c) RETURN length(p), d.k, c.k",
        ),
        // A name the rows have
        (
            "(d:P) MATCH (s)((d)-[e:R]->(b))(t) RETURN s.k, e.w, t.k",
            "(d:P)-[e:R]->(b) RETURN d.k, e.w, b.k",
        ),
        (
            "(s:P) MATCH (s)((d)-[e:R]->(b))(t) RETURN d.k, e.w, t.k",
            "(d:P)-[e:R]->(b) RETURN d.k, e.w, b.k",
        ),
        (
            "(t:Q), (s:P) MATCH (s)((d)-[e:R]->(b))(t) RETURN d.k, e.w, b.k",
            "(d:P)-[e:R]->(b:Q) RETURN d.k, e.w, b.k",
        ),
        (
            "(s), (d) MATCH (s)((d)-[e:R]->(b))(t) RETURN s.k, e.w, t.k",
            "(d)-[e:R]->(b) RETURN d.k, e.w, b.k",
        ),
        // Parts of one MATCH
        (
            "(b)-[f:R]->(a), (s)((d)-[e:R]->(b))(t) RETURN s.k, e.w, t.k, f.w",
            "(b)-[f:R]->(a), (d)-[e:R]->(b) RETURN d.k, e.w, b.k, f.w",
        ),
        (
            "DIFFERENT EDGES (s)((d)-[e:R]->(b))(t), (t)-[f:R]->(c) RETURN s.k, e.w, f.w",
            "DIFFERENT EDGES (d)-[e:R]->(b), (b)-[f:R]->(c) RETURN d.k, e.w, f.w",
        ),
        (
            "(n) OPTIONAL MATCH (n)((d)-[e:R {w: 1}]->(b))(t) RETURN n.k, e.w, t.k",
            "(n) OPTIONAL MATCH (n)-[e:R {w: 1}]->(b) RETURN n.k, e.w, b.k",
        ),
    ] {
        assert_eq!(
            rows(&db, "gql", &format!("MATCH {placed}")),
            rows(&db, "gql", &format!("MATCH {apart}")),
            "`{placed}`"
        );
    }
}

/// Parts of more than one path, without a node beside them.
const PARTS: [&str; 5] = [
    "((()-[:R]->()){2}){1}",
    "((()-[:R]->()){1,2}){1}",
    "(()-[:R]->() | ()-[:R]->()-[:R]->()){1}",
    "(()-[:R]->() |+| ()-[:R]->()-[:R]->()){1}",
    "(()-[:R]->() | ()-[:R]->()-[:R]->())",
];

/// A node beside a parenthesized union or a repeated pattern in parentheses that asks nothing, and
/// whose name nothing reads, changes nothing.
#[test]
fn a_node_that_asks_nothing_beside_several_parts_changes_nothing() {
    let db = ring();
    for part in PARTS {
        let alone = rows(&db, "gql", &format!("MATCH {part} RETURN count(*) AS c"));
        assert_ne!(alone, [[Value::Int64(0)]], "`{part}`");
        for (before, behind, rest) in [
            ("()", "()", "RETURN count(*) AS c"),
            ("()", "", "RETURN count(*) AS c"),
            ("(s)", "(t)", "RETURN count(*) AS c"),
            ("(s)", "", "RETURN count(*) AS c"),
            ("(s)", "()", "RETURN count(*) AS c"),
            ("()", "(t)", "RETURN DISTINCT count(*) AS c"),
            (
                "(`a node`)",
                "(ss)",
                "RETURN count(*) AS c, 's' AS s NEXT RETURN c",
            ),
            ("(s)", "(t)", ", (n:P {k: 1}) RETURN count(*) AS c"),
        ] {
            let query = format!("MATCH {before}{part}{behind} {rest}");
            assert_eq!(rows(&db, "gql", &query), alone, "`{query}`");
        }
    }
}

/// Every other node there is refused, before anything is written: its label, its condition or its
/// name would be left out.
#[test]
fn a_node_that_asks_something_beside_several_parts_is_refused() {
    let db = ring();
    let store = |db: &GrafeoDB| rows(db, "gql", "MATCH (n) RETURN n.k AS k, labels(n) AS l");
    let before = store(&db);
    for part in PARTS {
        let around = if part.contains('|') {
            "write the node in each branch"
        } else {
            "leave them out"
        };
        for query in [
            "MATCH (s:P)#(t) RETURN count(*) AS c",
            "MATCH (s IS P)#(t) RETURN count(*) AS c",
            "MATCH (s)#(t:P) RETURN count(*) AS c",
            "MATCH (:P)# RETURN count(*) AS c",
            "MATCH ({k: 1})#() RETURN count(*) AS c",
            "MATCH (s WHERE s.k = 1)#(t) RETURN count(*) AS c",
            // A name that stands elsewhere: after it, before it, around it
            "MATCH (s)#(s) RETURN count(*) AS c",
            "MATCH (s)#(t) WHERE s.k = 1 RETURN count(*) AS c",
            "MATCH (s)#(t) RETURN `s`.k AS c",
            "MATCH (s)#(t), (s)-[:R]->(n) RETURN count(*) AS c",
            "MATCH (s)#(t) MATCH (t)-[:R]->(n) RETURN count(*) AS c",
            "MATCH (s:P) MATCH (s)#(t) RETURN count(*) AS c",
            "MATCH (s:P) MATCH (`s`)#(t) RETURN count(*) AS c",
            "MATCH (s:P) WHERE NOT EXISTS { MATCH (s)#(t) } DETACH DELETE s",
            "MATCH (s:P) CALL (s) { MATCH (s)#(t) RETURN count(*) AS c } RETURN c",
            "MATCH (s)#(t) DETACH DELETE t",
            "MATCH (s)#(t) SET s.k = 0",
            // Every name is returned
            "MATCH (s)#(t) RETURN *",
            "MATCH (s)#(t) RETURN DISTINCT *",
            "MATCH (s)#(t) RETURN /* all */ *",
            "MATCH (s)#(t) WITH * RETURN count(*) AS c",
            "MATCH (s)#(t) WITH DISTINCT * RETURN count(*) AS c",
            "SELECT * FROM MATCH (s)#(t)",
        ] {
            let query = query.replace('#', part);
            let error = db
                .execute(&query)
                .err()
                .unwrap_or_else(|| panic!("`{query}` ran"))
                .to_string();
            assert!(error.contains(around), "`{query}`: {error}");
            assert_eq!(store(&db), before, "`{query}`");
        }
    }
}

/// What the errors say to write has the rows of the node they refuse.
#[test]
fn the_ways_around_a_node_beside_several_parts_ask_it() {
    let db = ring();
    for (around, apart) in [
        ("(s:P) (()-[:R]->()){2} (t)", "(s:P)-[:R]->()-[:R]->(t)"),
        (
            "((s:P)-[:R]->() |+| (s:P)-[:R]->()-[:R]->())",
            "(s:P)-[:R]->{1,2}()",
        ),
        // The two sides are different paths, so the set keeps them all
        (
            "((s:P)-[:R]->() | (s:P)-[:R]->()-[:R]->())",
            "(s:P)-[:R]->{1,2}()",
        ),
    ] {
        // The second reads the name, which the refused forms could not
        for result in ["count(*) AS c", "s.k AS k"] {
            let read =
                |pattern: &str| rows(&db, "gql", &format!("MATCH {pattern} RETURN {result}"));
            let found = read(around);
            assert!(!found.is_empty(), "`{around}` {result}");
            assert_eq!(found, read(apart), "`{around}` {result}");
        }
    }
}

/// A SQL/PGQ pattern follows the same rule: a name in `COLUMNS` counts, and `SELECT *` is of the
/// table's columns.
#[test]
#[cfg(feature = "sql-pgq")]
fn a_node_beside_several_parts_in_a_graph_table() {
    let db = ring();
    let query = |columns: &str| {
        format!(
            "SELECT * FROM GRAPH_TABLE (MATCH (s) ((()-[:R]->()){{2}}){{1}} (t), (n:P {{k: 1}}) \
             COLUMNS ({columns}))"
        )
    };
    let alone = rows(&db, "gql", "MATCH (()-[:R]->()){2} RETURN count(*) AS c");
    let found = rows(&db, "sql", &query("n.k AS k"));
    assert_eq!(alone, [[Value::Int64(i64::try_from(found.len()).unwrap())]]);
    for columns in ["s.k AS k", "\"s\".k AS k"] {
        let error = db.session().execute_sql(&query(columns)).unwrap_err();
        assert!(
            error.to_string().contains("leave them out"),
            "{columns}: {error}"
        );
    }
}

/// The same before a write: a condition on the edge read a list, so it was
/// null for every row.
#[test]
fn a_write_after_a_parenthesized_pattern_reads_its_edge() {
    let db = ring();
    db.execute(
        "MATCH (d) WHERE NOT EXISTS { MATCH ((d)-[e:R]->(b) WHERE d.k > 0) WHERE e.w > 0 } \
         DETACH DELETE d",
    )
    .unwrap();
    assert_eq!(rows(&db, "gql", "MATCH (d) RETURN d.k").len(), 4);
    db.execute("MATCH ((d {k: 1})-[e:R]->(b {k: 2}) WHERE d.k > 0) SET b.t = e.w")
        .unwrap();
    assert_eq!(
        rows(&db, "gql", "MATCH (b {k: 2}) RETURN b.t"),
        [[Value::Int64(1)]]
    );
    // The part beside a node was not read at all
    db.execute("INSERT (:Alone {k: 9})").unwrap();
    db.execute("MATCH (d)((x)-[:R]->(y)) DETACH DELETE d")
        .unwrap();
    assert_eq!(
        rows(&db, "gql", "MATCH (d) RETURN d.k"),
        [[Value::Int64(9)]]
    );
}

/// An edge keeps its own quantifier in parentheses with a `WHERE`, a path
/// name or a path mode, and below a quantifier of the pattern.
#[test]
fn an_edge_in_a_parenthesized_pattern_keeps_its_quantifier() {
    let db = ring();
    for (placed, apart) in [
        (
            "((d)-[:R]->{1,2}(b) WHERE d.k > 1)",
            "(d)-[:R]->{1,2}(b) WHERE d.k > 1",
        ),
        (
            "((d)-[e:R]->{1,2}(b) WHERE size(e) = 2)",
            "(d)-[e:R]->{1,2}(b) WHERE size(e) = 2",
        ),
        ("(p = (d)-[:R]->{2}(b))", "(d)-[:R]->{2}(b)"),
        ("(TRAIL (d)-[:R]->+(b))", "TRAIL (d)-[:R]->+(b)"),
        (
            "((d)-[:R]->?(b) WHERE b.k > 1)",
            "(d)-[:R]->{0,1}(b) WHERE b.k > 1",
        ),
        ("(d)(()-[:R]->{2}()){2}(b)", "(d)-[:R]->{4}(b)"),
        ("TRAIL (d)(()-[:R]->{1,1}())+(b)", "TRAIL (d)-[:R]->+(b)"),
        ("(d)((x)-[:R]->{2}(y)){1,1}(b)", "(d)-[:R]->{2}(b)"),
    ] {
        let read = |pattern: &str| rows(&db, "gql", &format!("MATCH {pattern} RETURN d.k, b.k"));
        assert_eq!(read(placed), read(apart), "`{placed}`");
    }
}

/// The writes that went wrong: only the people who live in Oslo leave, and
/// only the city Alix lives in is seen.
#[test]
fn a_write_after_such_a_pattern_changes_the_matched_nodes_only() {
    let text = |value: &str| Value::String(value.into());
    for (language, write, left) in [
        (
            "gql",
            "MATCH (x:Person WHERE EXISTS { MATCH (c {name: 'Oslo'}) })-[:LIVES_IN]->(c) DETACH DELETE x",
            vec!["Mia", "Oslo", "Prague"],
        ),
        (
            "gql",
            "MATCH (d:City WHERE EXISTS { MATCH (a {name: 'Alix'}) })<-[:LIVES_IN]-(a) DETACH DELETE d",
            vec!["Alix", "Mia", "Prague"],
        ),
        (
            "cypher",
            "MATCH (x:Person {homes: COUNT { MATCH (c {name: 'Oslo'}) }})-[:LIVES_IN]->(c) DETACH DELETE x",
            vec!["Mia", "Oslo", "Prague"],
        ),
    ] {
        let db = GrafeoDB::new_in_memory();
        db.execute(
            "INSERT (:Person {name: 'Alix', homes: 1})-[:LIVES_IN]->(:City {name: 'Oslo'}), \
             (:Person {name: 'Mia', homes: 1})-[:LIVES_IN]->(:City {name: 'Prague'})",
        )
        .unwrap();
        db.execute_language(write, language, None)
            .unwrap_or_else(|error| panic!("{language} `{write}`: {error}"));
        let left: Vec<_> = left.into_iter().map(|name| vec![text(name)]).collect();
        assert_eq!(
            rows(&db, language, "MATCH (n) RETURN n.name"),
            left,
            "{language} `{write}`"
        );
    }
}

/// A subquery that reads a property of a later element and has another later
/// element in its own pattern, with the rows a search by hand gives. Where only
/// the property was read, the subquery's `c` was any node, and a DELETE took
/// nodes that the condition does not hold for.
#[test]
fn a_subquery_names_one_later_element_and_reads_another() {
    let create = "INSERT (a:P {k: 1}), (d:P {k: 2, v: 7}), (c:P {k: 3, v: 1}), (z:P {k: 7, v: 7}), \
                  (a)-[:R {k: 7, v: 1}]->(d), (c)-[:R {k: 1, v: 1}]->(d), (d)-[:R {k: 7, v: 1}]->(z)";
    let db = GrafeoDB::new_in_memory();
    db.execute(create).unwrap();
    let cases: [(&str, &str, &str, &[&[i64]]); 5] = [
        (
            "(a@)-[]->(d)<-[]-(c)",
            "a WHERE EXISTS { MATCH (c {v: d.v}) }",
            "a.k, d.k, c.k",
            &[&[2, 7, 2]],
        ),
        (
            "(a@)-[]->(d)<-[]-(c)",
            "a WHERE NOT EXISTS { MATCH (c {v: d.v}) }",
            "a.k, d.k, c.k",
            &[&[1, 2, 1], &[1, 2, 3], &[3, 2, 1], &[3, 2, 3]],
        ),
        (
            "(f@)<-[]-(b), (c)",
            "f WHERE EXISTS { MATCH (c {v: b.k}) }",
            "f.k, b.k, c.k",
            &[&[2, 1, 3]],
        ),
        (
            "(f@)-[e1 {v: 1}]-()",
            "f WHERE EXISTS { MATCH ({v: e1.k})-[]-()<-[e1]-() }",
            "f.k, e1.k",
            &[&[1, 7], &[2, 1], &[2, 7], &[2, 7], &[3, 1], &[7, 7]],
        ),
        (
            "(f@), (d)-[]->(b)",
            "f WHERE EXISTS { MATCH (b) WHERE b.v = d.v }",
            "f.k, d.k, b.k",
            &[&[1, 2, 7], &[2, 2, 7], &[3, 2, 7], &[7, 2, 7]],
        ),
    ];
    for (pattern, asked, returned, expected) in cases {
        let expected: Vec<Vec<Value>> = expected
            .iter()
            .map(|row| row.iter().copied().map(Value::Int64).collect())
            .collect();
        let condition = &asked[1..];
        for query in [
            format!(
                "MATCH {} RETURN {returned}",
                pattern.replace('@', condition)
            ),
            format!(
                "MATCH {}{condition} RETURN {returned}",
                pattern.replace('@', "")
            ),
        ] {
            assert_eq!(rows(&db, "gql", &query), expected, "`{query}`");
        }
    }
    // The first node of the first pattern goes: node 2 alone, or nodes 1 and 3.
    for (condition, left) in [
        ("EXISTS { MATCH (c {v: d.v}) }", [1, 3, 7].as_slice()),
        ("NOT EXISTS { MATCH (c {v: d.v}) }", [2, 7].as_slice()),
    ] {
        let db = GrafeoDB::new_in_memory();
        db.execute(create).unwrap();
        let delete = format!("MATCH (a WHERE {condition})-[]->(d)<-[]-(c) DETACH DELETE a");
        db.execute(&delete).unwrap();
        let left: Vec<_> = left.iter().map(|k| vec![Value::Int64(*k)]).collect();
        assert_eq!(rows(&db, "gql", "MATCH (n) RETURN n.k"), left, "`{delete}`");
    }
}

/// A subquery in a pattern after a comma that names an element of the pattern before it,
/// in a triangle: node 3 has an edge to node 1 and none from it. The subquery had an `a`
/// of its own, any node, so the DELETE took node 3.
#[test]
fn a_subquery_names_an_element_of_the_pattern_before_the_comma() {
    let triangle = || {
        let db = GrafeoDB::new_in_memory();
        db.execute(
            "INSERT (a:P {k: 1})-[:R]->(b:P {k: 2})-[:R]->(c:P {k: 3})-[:R]->(a), (:P {k: 4})",
        )
        .unwrap();
        db
    };
    for (condition, kept) in [
        ("EXISTS { MATCH (a)-->(c) }", false),
        ("EXISTS { MATCH (c)-->(a) }", true),
        ("NOT EXISTS { MATCH (a)-->(c) }", true),
        ("COUNT { MATCH (a)-->(c) } = 0", true),
    ] {
        let matched = format!("MATCH (a:P {{k: 1}})-->(b), (b)-->(c WHERE {condition})");
        let db = triangle();
        let expected = if kept {
            vec![[Value::Int64(3)]]
        } else {
            vec![]
        };
        assert_eq!(
            rows(&db, "gql", &format!("{matched} RETURN c.k")),
            expected,
            "`{matched}`"
        );
        db.execute(&format!("{matched} DETACH DELETE c")).unwrap();
        let left: &[i64] = if kept { &[1, 2, 4] } else { &[1, 2, 3, 4] };
        let left: Vec<_> = left.iter().map(|k| [Value::Int64(*k)]).collect();
        assert_eq!(
            rows(&db, "gql", "MATCH (n) RETURN n.k"),
            left,
            "`{matched}`"
        );
    }
}

/// The variable of a list expression is its own, also with the name of an
/// element of the MATCH: the condition reads nothing the MATCH binds later.
#[test]
fn a_list_variable_with_the_name_of_an_element_is_not_that_element() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (d:D {k: 1, l: [2]})-[:R {w: 1}]->(b:B {k: 2, l: [2]}), (b)-[:S]->(:C {k: 3})",
    )
    .unwrap();
    let lists = [
        "any(@ IN z.l WHERE @ = 2)",
        "size([@ IN z.l WHERE @ = 2 | @]) = 1",
        "reduce(@ = 0, y IN z.l | @ + y) = 2",
        "reduce(y = 0, @ IN z.l | y + @) = 2",
    ];
    for list in lists {
        let read = |name: &str| list.replace('@', name);
        // Outside a subquery the condition reads the list of its own element
        let of = |element: &str, name: &str| read(name).replace("z.l", &format!("{element}.l"));
        for (language, query, expected) in [
            (
                "gql",
                format!(
                    "MATCH ANY (d:D)-[e:R]->(b:B WHERE {}) RETURN d.k, b.k",
                    of("b", "e")
                ),
                vec![1, 2],
            ),
            (
                "gql",
                format!(
                    "MATCH ((d:D WHERE {})-[:R]->(b) | (d:D)-[:R]->(b)), (b)-[:S]->(c) \
                     RETURN d.k, b.k, c.k",
                    of("d", "c")
                ),
                vec![1, 2, 3],
            ),
            (
                "gql",
                format!(
                    "MATCH ((d:D WHERE EXISTS {{ MATCH (z:B) WHERE {} }})-[:R]->(b) | (d:D)-[:R]->(b)), \
                     (b)-[:S]->(c) RETURN d.k, b.k, c.k",
                    read("c")
                ),
                vec![1, 2, 3],
            ),
            (
                "gql",
                format!(
                    "MATCH ANY SHORTEST (d:D WHERE EXISTS {{ MATCH (z:B) WHERE {} }})-[e:R]->(b:B) \
                     RETURN d.k, b.k",
                    read("e")
                ),
                vec![1, 2],
            ),
            (
                "cypher",
                format!(
                    "MATCH s = shortestPath((d:D {{k: COUNT {{ MATCH (z:B) WHERE {} }}}})-[e:R]->(b:B)) \
                     RETURN d.k, b.k",
                    read("e")
                ),
                vec![1, 2],
            ),
        ] {
            let expected: Vec<_> = expected.into_iter().map(Value::Int64).collect();
            assert_eq!(
                rows(&db, language, &query),
                [expected],
                "{language} `{query}`"
            );
        }
    }
}

/// Bodies of patterns with commas between them: each `@` is a condition on the row's `d`.
const BEHIND_A_COMMA: [&str; 21] = [
    "MATCH (c), () (()-[g WHERE @]->()-[]->()){1,2} (c)",
    "MATCH (c), () (()-[g WHERE @]->()-[]->()){2} (c)",
    "MATCH (c), () (()-[]->()-[g WHERE @]->()){1,2} (c)",
    "MATCH (c), () (()-[g]->(x)-[]->() WHERE @){1,2} (c)",
    "MATCH (c), () (()-[g WHERE @]->{1,2}()){1,2} (c)",
    "MATCH (c), TRAIL () (()-[g WHERE @]->()-[]->()){1,2} (c)",
    "MATCH (c), (c) (()-[g WHERE @]->()-[]->()){1,2} ()",
    "MATCH () (()-[g WHERE @]->()-[]->()){1,2} (c), (c)",
    "MATCH (c), ((x WHERE @)-[]->(c) | (x WHERE @)<-[]-(c))",
    "MATCH (c), (x WHERE @)-[]->(c)",
    // Read before the comma only, and on both sides
    "MATCH (c WHERE @), () (()-[g]->()-[]->()){1,2} (c)",
    "MATCH (c WHERE @), () (()-[g WHERE @]->()-[]->()){1,2} (c)",
    // Two commas: the condition in the second, the third or both
    "MATCH (c), () (()-[g WHERE @]->()-[]->()){1,2} (c), (c)-[]->(z)",
    "MATCH (c), (c)-[]->(z), () (()-[g WHERE @]->()-[]->()){1,2} (z)",
    "MATCH (c), () (()-[g WHERE @]->()-[]->()){1,2} (c), ((x WHERE @)-[]->(c) | (x)<-[]-(c))",
    // No name in common
    "MATCH (c), () (()-[g WHERE @]->()-[]->()){1,2} ()",
    "MATCH (c), ((x WHERE @)-[]->(y) | (x WHERE @)<-[]-(y))",
    // Nothing of the row
    "MATCH (c), () (()-[g]->()-[]->()){1,2} (c)",
    // One and two levels deeper
    "MATCH (c) OPTIONAL MATCH (e), () (()-[g WHERE @]->()-[]->()){1,2} (e)",
    "MATCH (c) WHERE NOT EXISTS { MATCH (e), () (()-[g WHERE @]->()-[]->()){1,2} (e) }",
    "MATCH (c) WHERE EXISTS { MATCH (e) WHERE COUNT { \
     MATCH (f), ((x WHERE @)-[]->(f) | (x WHERE c.k = 1 AND @)<-[]-(f)) } > 1 }",
];

/// The same with the row's node in the body, bound on either side of the comma.
const WITH_THE_NODE: [&str; 5] = [
    "MATCH (d)-[]->(c), () (()-[g WHERE @]->()-[]->()){1,2} (c)",
    "MATCH (c), (d) (()-[g WHERE @]->()-[]->()){1,2} (c)",
    "MATCH (c), ((d)-[]->(c) | (d WHERE @)<-[]-(c))",
    "MATCH (c) ((x WHERE @)-[]->()){1,2} (d)",
    "MATCH (c), (c) (()-[]->() WHERE @){1,2} (d)",
];

/// A pattern behind a comma reads the row that the subquery or the OPTIONAL MATCH runs for:
/// with a repeated part or a union there, the row's names were null. The rows wanted are those
/// of the body as a statement, with the condition written as what it is for the row.
#[test]
fn a_condition_behind_a_comma_reads_the_row() {
    let db = ring();
    let nodes = ["d.k = 2", "d.k <> 9", "d.k IS NULL"];
    let values = ["d = 2", "d <> 9", "d IS NULL"];
    let ring_nodes = [Some(1), Some(2), Some(3), Some(4)];
    for (row, key, d, conditions, bodies) in [
        (
            "MATCH (d:N)",
            "d.k",
            ring_nodes,
            nodes,
            [&BEHIND_A_COMMA[..], &WITH_THE_NODE].concat(),
        ),
        (
            "MATCH (a:N) OPTIONAL MATCH (a)-[:R {w: 1}]->(d)",
            "a.k",
            [Some(2), None, None, None],
            nodes,
            [&BEHIND_A_COMMA[..], &WITH_THE_NODE].concat(),
        ),
        (
            // Equal rows each have their own matches, and no more
            "FOR d IN [2, 2, null, 1] WITH ORDINALITY i",
            "i",
            [Some(2), Some(2), None, Some(1)],
            values,
            BEHIND_A_COMMA.to_vec(),
        ),
    ] {
        for body in bodies {
            for (which, condition) in conditions.into_iter().enumerate() {
                let count = |d: Option<i64>| {
                    let holds = [d == Some(2), d.is_some(), d.is_none()][which];
                    let body = body.replace('@', if holds { "1 = 1" } else { "1 = 2" });
                    let node = match d {
                        _ if !body.contains("(d") => String::new(),
                        Some(k) => format!("MATCH (d:N {{k: {k}}})"),
                        None => return Value::Int64(0),
                    };
                    let query = format!("{node} {body} RETURN count(*) AS n");
                    rows(&db, "gql", &query)[0][0].clone()
                };
                let expected: Vec<Vec<Value>> = (1..)
                    .zip(d)
                    .map(|(key, d)| vec![Value::Int64(key), count(d)])
                    .collect();
                let keys = |matched: bool| -> Vec<Vec<Value>> {
                    (expected.iter())
                        .filter(|row| (row[1] != Value::Int64(0)) == matched)
                        .map(|row| row[..1].to_vec())
                        .collect()
                };
                let body = body.replace('@', condition);
                let counted = format!("{body} RETURN count(*) AS n");
                let mut forms = vec![
                    (
                        format!("{row} CALL (d) {{ {counted} }} RETURN {key} AS key, n"),
                        expected.clone(),
                    ),
                    (
                        format!("{row} LET n = VALUE {{ {counted} }} RETURN {key} AS key, n"),
                        expected.clone(),
                    ),
                    (
                        format!("{row} RETURN {key} AS key, COUNT {{ {body} }} AS n"),
                        expected.clone(),
                    ),
                    (
                        format!("{row} FILTER EXISTS {{ {body} }} RETURN {key} AS key"),
                        keys(true),
                    ),
                    (
                        format!("{row} FILTER NOT EXISTS {{ {body} }} RETURN {key} AS key"),
                        keys(false),
                    ),
                ];
                if body.matches("MATCH").count() == 1 {
                    forms.push((
                        format!("{row} OPTIONAL {body} RETURN {key} AS key, count(c) AS n"),
                        expected.clone(),
                    ));
                }
                for (query, expected) in forms {
                    assert_eq!(rows(&db, "gql", &query), expected, "`{query}`");
                }
            }
        }
    }
}

/// The writes that went wrong: every node left, also the second, for which the pattern
/// behind the comma has a match.
#[test]
fn a_delete_after_a_condition_behind_a_comma_keeps_the_matched_node() {
    for (part, repeated) in [
        ("(()-[g WHERE d.k = 2]->()-[]->())", "{1,2}"),
        ("(()-[g WHERE d.k = 2]->()-[]->())", "{2}"),
        ("(()-[g WHERE d.k = 2]->{1,2}())", "{1}"),
        ("(()-[g WHERE d.k = 2]->{1,2}())", "{1,2}"),
        ("(()-[g WHERE d.k = 2]->{1,2}())", "{2}"),
    ] {
        let pattern = format!("MATCH (c), () {part}{repeated} (c)");
        for query in [
            format!("MATCH (d) WHERE NOT EXISTS {{ {pattern} }} DETACH DELETE d"),
            format!("MATCH (d) WHERE COUNT {{ {pattern} }} = 0 DETACH DELETE d"),
            format!(
                "MATCH (d) OPTIONAL {pattern} WITH d, count(c) AS n FILTER n = 0 DETACH DELETE d"
            ),
        ] {
            let db = GrafeoDB::new_in_memory();
            db.execute(
                "INSERT (:P {k: 1})-[:R]->(:P {k: 2})-[:R]->(:P {k: 3})-[:R]->(:P {k: 4})\
                 -[:R]->(:P {k: 5})",
            )
            .unwrap();
            db.execute(&query).unwrap();
            assert_eq!(
                rows(&db, "gql", "MATCH (n) RETURN n.k"),
                [[Value::Int64(2)]],
                "`{query}`"
            );
        }
    }
}

/// A pattern with a condition on `d` in a part, and `d` itself after that part, with the ways
/// to write the condition: each `@` is one.
const NAMED_AFTER_THE_PART: [&str; 9] = [
    "(c) (()-[]->() WHERE @){1} (), (d)",
    "(c) (()-[]->() WHERE @){2} (e), (d)",
    "(c) (()-[]->()-[]->() WHERE @){1,2} (e), (d)",
    "(c) (()-[g WHERE @]->()){2} (e), (d)-[]-()",
    "(c) (()-[]->(x WHERE @)){1,2} (e), (d)-[]->(z)",
    "(c), (()-[]->() WHERE @){2}, (d)",
    "(c), (()-[]->() WHERE @){2}, (d), (d)-[]->(c)",
    "(c), ((x WHERE @)-[]->(c) | (x WHERE @)<-[]-(c)), (d)",
    "(c), (c) (()-[g WHERE @]->()-[]->()){1,2} (e), (e)-[]->(d)",
];

/// A condition in a part may read a name of the row around a subquery or an OPTIONAL MATCH, also
/// where the pattern has that node only after the part: it was refused as a name the pattern
/// binds later. The rows wanted are those of the pattern as a statement, with `d` first in it.
#[test]
fn a_condition_reads_the_node_of_the_row_that_its_pattern_names_later() {
    let db = ring();
    for (row, d) in [
        ("MATCH (d:N)", [Some(1), Some(2), Some(3), Some(4)]),
        (
            "MATCH (a:N) OPTIONAL MATCH (a)-[:R {w: 1}]->(d)",
            [Some(2), None, None, None],
        ),
    ] {
        let key = if row.contains("(a:N)") { "a.k" } else { "d.k" };
        for pattern in NAMED_AFTER_THE_PART {
            for (condition, holds) in [("d.k = 2", [2].as_slice()), ("d.k <> 3", &[1, 2, 4])] {
                let count = |d: Option<i64>| {
                    let Some(k) = d else {
                        return Value::Int64(0);
                    };
                    let holds = if holds.contains(&k) { "1 = 1" } else { "1 = 2" };
                    let pattern = pattern.replace('@', holds);
                    let query =
                        format!("MATCH (d:N {{k: {k}}}) MATCH {pattern} RETURN count(*) AS n");
                    rows(&db, "gql", &query)[0][0].clone()
                };
                let expected: Vec<Vec<Value>> = (1..)
                    .zip(d)
                    .map(|(key, d)| vec![Value::Int64(key), count(d)])
                    .collect();
                let found: Vec<Vec<Value>> = (expected.iter())
                    .filter(|row| row[1] != Value::Int64(0))
                    .map(|row| row[..1].to_vec())
                    .collect();
                let pattern = pattern.replace('@', condition);
                let body = format!("MATCH {pattern}");
                for (query, expected) in [
                    (
                        format!("{row} FILTER EXISTS {{ {body} }} RETURN {key}"),
                        &found,
                    ),
                    (
                        // The row's `d` two levels up
                        format!(
                            "{row} FILTER EXISTS {{ MATCH (q {{k: 1}}) WHERE EXISTS {{ {body} }} }} \
                             RETURN {key}"
                        ),
                        &found,
                    ),
                    (format!("{row} RETURN {key}, COUNT {{ {body} }}"), &expected),
                    (
                        format!("{row} LET n = VALUE {{ {body} RETURN count(*) }} RETURN {key}, n"),
                        &expected,
                    ),
                    (
                        format!(
                            "{row} LET n = VALUE {{ {body} RETURN count(*) + 0 AS n }} \
                             RETURN {key}, n"
                        ),
                        &expected,
                    ),
                    (
                        format!("{row} CALL (d) {{ {body} RETURN count(*) AS n }} RETURN {key}, n"),
                        &expected,
                    ),
                    (
                        format!("{row} OPTIONAL {body} RETURN {key}, count(c)"),
                        &expected,
                    ),
                ] {
                    assert_eq!(&rows(&db, "gql", &query), expected, "`{query}`");
                }
            }
        }
    }
}

/// The writes: the second node alone has a match, so it alone stays.
#[test]
fn a_delete_keeps_the_node_that_such_a_condition_holds_for() {
    let pattern = "MATCH (c) (()-[]->() WHERE d.k = 2){1} (), (d)";
    for query in [
        format!("MATCH (d) WHERE NOT EXISTS {{ {pattern} }} DETACH DELETE d"),
        format!("MATCH (d) OPTIONAL {pattern} WITH d, count(c) AS n FILTER n = 0 DETACH DELETE d"),
        format!(
            "MATCH (d) OPTIONAL MATCH (q {{k: 1}} WHERE EXISTS {{ {pattern} }}) \
             WITH d, count(q) AS n FILTER n = 0 DETACH DELETE d"
        ),
    ] {
        let db = ring();
        db.execute(&query).unwrap();
        assert_eq!(
            rows(&db, "gql", "MATCH (n) RETURN n.k"),
            [[Value::Int64(2)]],
            "`{query}`"
        );
    }
}

/// A name that only the same MATCH binds, after the part, is refused as before, also where a row
/// around it binds other names, and before anything is written.
#[test]
fn a_condition_does_not_read_a_node_only_its_own_match_binds_later() {
    let db = ring();
    for pattern in NAMED_AFTER_THE_PART {
        let body = format!("MATCH {}", pattern.replace('@', "d.k = 2"));
        for query in [
            format!("{body} RETURN d.k"),
            format!("MATCH (q) {body} RETURN d.k"),
            format!("MATCH (q) OPTIONAL {body} RETURN d.k"),
            format!("MATCH (q) WHERE EXISTS {{ {body} }} RETURN q.k"),
            format!("MATCH (q) RETURN COUNT {{ {body} }}"),
            format!("MATCH (q) CALL (q) {{ {body} RETURN count(*) AS n }} RETURN n"),
            // The row has a `d`, but the body does not import it
            format!("MATCH (d) CALL () {{ {body} RETURN count(*) AS n }} RETURN n"),
            format!("MATCH (d) WITH d.k AS k MATCH (q) WHERE EXISTS {{ {body} }} RETURN k"),
            format!("MATCH (q) WHERE NOT EXISTS {{ {body} }} DETACH DELETE q"),
        ] {
            let error = db.execute(&query).expect_err(&query).to_string();
            assert!(
                error.contains("reads 'd', which the MATCH binds outside it"),
                "`{query}`: {error}"
            );
        }
    }
    assert_eq!(rows(&db, "gql", "MATCH (n) RETURN n.k").len(), 4);
}

/// The key of each node of the ring and how many matches `pattern` has with it as `d`, its
/// condition true for the keys in `holds` alone.
fn matches_per_node(db: &GrafeoDB, pattern: &str, holds: &[i64]) -> Vec<Vec<Value>> {
    (1..=4)
        .map(|k| {
            let holds = if holds.contains(&k) { "1 = 1" } else { "1 = 2" };
            let pattern = pattern.replace('@', holds);
            let query = format!("MATCH (d:N {{k: {k}}}) MATCH {pattern} RETURN count(*) AS n");
            vec![Value::Int64(k), rows(db, "gql", &query)[0][0].clone()]
        })
        .collect()
}

/// The same without a subquery: the clause's own rows bind the node, or the subquery stands in
/// the WHERE of another element of the MATCH that binds it.
#[test]
fn a_clause_reads_the_node_of_its_rows_that_its_pattern_names_later() {
    let db = ring();
    for pattern in NAMED_AFTER_THE_PART {
        for (condition, holds) in [("d.k = 2", [2].as_slice()), ("d.k <> 3", &[1, 2, 4])] {
            let expected = matches_per_node(&db, pattern, holds);
            let matched: Vec<Vec<Value>> = (expected.iter())
                .filter(|row| row[1] != Value::Int64(0))
                .cloned()
                .collect();
            let found: Vec<Vec<Value>> = matched.iter().map(|row| row[..1].to_vec()).collect();
            // One optional row for each node with a match, or for each without
            let [with, without] = [true, false].map(|wanted| -> Vec<Vec<Value>> {
                (expected.iter())
                    .map(|row| {
                        let matches = row[1] != Value::Int64(0);
                        vec![row[0].clone(), Value::Int64((matches == wanted).into())]
                    })
                    .collect()
            });
            let body = format!("MATCH {}", pattern.replace('@', condition));
            for (query, expected) in [
                (format!("MATCH (d:N) {body} RETURN d.k, count(*)"), &matched),
                (
                    format!("MATCH (d:N) WITH d {body} RETURN d.k, count(*)"),
                    &matched,
                ),
                (
                    format!("MATCH (d:N) RETURN d NEXT {body} RETURN d.k, count(*)"),
                    &matched,
                ),
                (
                    format!("MATCH (d:N) CALL {{ {body} RETURN count(*) AS n }} RETURN d.k, n"),
                    &expected,
                ),
                (
                    format!("MATCH (q {{k: 1}} WHERE EXISTS {{ {body} }}), (d:N) RETURN d.k"),
                    &found,
                ),
                (
                    format!("MATCH (d:N), (q {{k: 1}} WHERE EXISTS {{ {body} }}) RETURN d.k"),
                    &found,
                ),
                (
                    format!(
                        "MATCH (d:N) OPTIONAL MATCH (q {{k: 1}} WHERE EXISTS {{ {body} }}) \
                         RETURN d.k, count(q)"
                    ),
                    &with,
                ),
                (
                    format!(
                        "MATCH (d:N) OPTIONAL MATCH (q {{k: 1}} WHERE NOT EXISTS {{ {body} }}) \
                         RETURN d.k, count(q)"
                    ),
                    &without,
                ),
            ] {
                assert_eq!(&rows(&db, "gql", &query), expected, "`{query}`");
            }
        }
    }
}

/// SQL/PGQ takes its patterns from GQL, so the same holds for a subquery in the WHERE of an
/// element and for an OPTIONAL MATCH of a GRAPH_TABLE.
#[cfg(feature = "sql-pgq")]
#[test]
fn a_condition_in_a_graph_table_reads_the_node_its_pattern_names_later() {
    let db = ring();
    for pattern in NAMED_AFTER_THE_PART {
        for (condition, holds) in [("d.k = 2", [2].as_slice()), ("d.k <> 3", &[1, 2, 4])] {
            let expected = matches_per_node(&db, pattern, holds);
            let keys = |matched: bool| -> Vec<Vec<Value>> {
                (expected.iter())
                    .filter(|row| (row[1] != Value::Int64(0)) == matched)
                    .map(|row| row[..1].to_vec())
                    .collect()
            };
            let (found, missing) = (keys(true), keys(false));
            let twice: Vec<Vec<Value>> = (found.iter())
                .flat_map(|row| [row.clone(), row.clone()])
                .collect();
            let body = format!("MATCH {}", pattern.replace('@', condition));
            let nodes = |test: &str| {
                format!("SELECT k FROM GRAPH_TABLE (MATCH (d:N WHERE {test}) COLUMNS (d.k AS k))")
            };
            let exists = format!("EXISTS {{ {body} }}");
            for (query, expected) in [
                (nodes(&exists), &found),
                (nodes(&format!("NOT {exists}")), &missing),
                (nodes(&format!("COUNT {{ {body} }} > 0")), &found),
                (nodes(&format!("COUNT {{ {body} }} = 0")), &missing),
                (
                    nodes(&format!("VALUE {{ {body} RETURN count(*) }} = 0")),
                    &missing,
                ),
                (
                    // The row's `d` two levels up
                    nodes(&format!("EXISTS {{ MATCH (q {{k: 1}} WHERE {exists}) }}")),
                    &found,
                ),
                (
                    format!("{} UNION ALL {}", nodes(&exists), nodes(&exists)),
                    &twice,
                ),
                (
                    format!(
                        "SELECT k, COUNT(c) AS n FROM GRAPH_TABLE (MATCH (d:N) OPTIONAL {body} \
                         COLUMNS (d.k AS k, c.k AS c)) GROUP BY k"
                    ),
                    &expected,
                ),
            ] {
                assert_eq!(&rows(&db, "sql", &query), expected, "`{query}`");
            }
        }
        // A name that only the same MATCH binds, after the part, is refused as before
        let body = format!("MATCH {}", pattern.replace('@', "d.k = 2"));
        let inner = format!("(MATCH (q WHERE EXISTS {{ {body} }}) COLUMNS (q.k AS k))");
        for query in [
            format!("SELECT k FROM GRAPH_TABLE ({body} COLUMNS (d.k AS k))"),
            format!("SELECT k FROM GRAPH_TABLE (MATCH (q) OPTIONAL {body} COLUMNS (d.k AS k))"),
            format!("SELECT k FROM GRAPH_TABLE {inner}"),
            // The other side of the union has a `d`
            format!(
                "SELECT k FROM GRAPH_TABLE (MATCH (d) COLUMNS (d.k AS k)) UNION ALL \
                 SELECT k FROM GRAPH_TABLE {inner}"
            ),
        ] {
            let error = db
                .execute_language(&query, "sql", None)
                .expect_err(&query)
                .to_string();
            assert!(
                error.contains("reads 'd', which the MATCH binds outside it"),
                "`{query}`: {error}"
            );
        }
    }
}

/// How many nodes each of the two rings of [`long_rings`] has.
const RING: usize = 130;

/// Two rings of 130 nodes with `k` 1, but for the last node of the second one, which has 2, and
/// three nodes `C` with `k` 1, 2 and none. An `A` starts each ring, and the second one has
/// others 20 and 100 nodes further on.
fn long_rings() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:C {k: 1}), (:C {k: 2}), (:C)").unwrap();
    for ring in 1..=2 {
        let nodes: Vec<String> = (0..RING)
            .map(|i| {
                let label = match (ring, i) {
                    (_, 0) | (2, 20 | 100) => "N:A",
                    _ => "N",
                };
                let k = if (ring, i) == (2, RING - 1) { 2 } else { 1 };
                format!("(r{i}:{label} {{ring: {ring}, i: {i}, k: {k}}})")
            })
            .collect();
        let edges: Vec<String> = (0..RING)
            .map(|i| format!("(r{i})-[:E]->(r{})", (i + 1) % RING))
            .collect();
        db.execute(&format!(
            "INSERT {}, {}",
            nodes.join(", "),
            edges.join(", ")
        ))
        .unwrap();
    }
    db
}

/// `size` hops behind commas from `a`, whose nodes meet `condition` (`#`: the node).
fn hops_behind_commas(size: usize, condition: &str) -> String {
    (0..size)
        .map(|i| {
            let from = i
                .checked_sub(1)
                .map_or("a".to_string(), |i| format!("b{i}"));
            let condition = condition.replace('#', &format!("b{i}"));
            format!("({from})-[:E]->(b{i} WHERE {condition})")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// An EXISTS with more patterns that read the row than one plan for all rows may hold runs per
/// row, and finds the same.
#[test]
fn an_exists_of_any_number_of_patterns_finds_the_same_rows() {
    let db = long_rings();
    let mut routes = Vec::new();
    for size in [2, 19, 40, 60, 63, 64, 90, 110] {
        // The hops from a node of the second ring reach its last one after `RING - 1 - i`
        let found: Vec<(i64, i64)> = [(1, 0), (2, 0), (2, 20), (2, 100)]
            .into_iter()
            .filter(|&(ring, i)| ring == 1 || i + size < RING - 1)
            .map(|(ring, i)| (ring, i64::try_from(i).unwrap()))
            .collect();
        assert!(size < 40 || (2..4).contains(&found.len()), "{size}");
        let body = hops_behind_commas(size, "#.k = c.k");
        let mut expected = [Vec::new(), Vec::new()];
        for (ring, i) in [(1, 0), (2, 0), (2, 20), (2, 100)] {
            for (at, k) in [(0, Value::Int64(1)), (1, Value::Int64(2)), (2, Value::Null)] {
                let holds = at == 0 && found.contains(&(ring, i));
                expected[usize::from(!holds)].push(vec![Value::Int64(ring), Value::Int64(i), k]);
            }
        }
        for (test, mut expected) in ["EXISTS", "NOT EXISTS"].into_iter().zip(expected) {
            expected.sort_by_key(|row| format!("{row:?}"));
            let query = format!(
                "MATCH (a:A), (c:C) WHERE {test} {{ MATCH {body} }} \
                 RETURN a.ring AS ring, a.i AS i, c.k AS k"
            );
            assert_eq!(rows(&db, "gql", &query), expected, "{test}, {size}");
            let plan = format!("{:?}", rows(&db, "gql", &format!("EXPLAIN {query}")));
            routes.push((
                size,
                plan.contains("Join (Semi)") || plan.contains("Join (Anti)"),
            ));
        }
    }
    // One run for all rows below the line, one per row past it
    assert!(
        routes.iter().all(|&(size, once)| once == (size < 63)),
        "{routes:?}"
    );
    // A body whose conditions stay where they are keeps the one run at any size
    let body = hops_behind_commas(118, "#.k = 1");
    let query = format!("MATCH (a:A), (c:C) WHERE EXISTS {{ MATCH {body} }} RETURN a.i AS i");
    let plan = format!("{:?}", rows(&db, "gql", &format!("EXPLAIN {query}")));
    assert!(plan.contains("Join (Semi)"), "{plan}");
    assert_eq!(rows(&db, "gql", &query).len(), 3 * 2);
}

/// The writes: a DELETE after such a NOT EXISTS keeps the nodes that have a match.
#[test]
fn a_delete_after_a_not_exists_of_many_patterns_keeps_the_matched_nodes() {
    for size in [60, 64] {
        let db = long_rings();
        let body = hops_behind_commas(size, "#.k = c.k");
        db.execute(&format!(
            "MATCH (a:A), (c:C {{k: 1}}) WHERE NOT EXISTS {{ MATCH {body} }} DETACH DELETE a"
        ))
        .unwrap();
        let left = rows(&db, "gql", "MATCH (a:A) RETURN a.ring AS ring, a.i AS i");
        let node = |ring, i| vec![Value::Int64(ring), Value::Int64(i)];
        assert_eq!(left, [node(1, 0), node(2, 0), node(2, 20)], "{size}");
    }
}
