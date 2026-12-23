//! A GQL datetime literal whose time carries a displacement is a zoned datetime that keeps it
//! (ISO/IEC 39075 21.2 Syntax Rule 65, General Rule 15), `Z` being the displacement +00:00; one
//! without a displacement stays a local datetime. It is the value the deprecated
//! `ZONED DATETIME '...'` gives for the same text, so the deprecation's named replacement works.
//! A stored zoned literal keeps its offset through a reopen, read in GQL and in Cypher.
//! A temporal literal whose text gives no value fails its statement before anything runs, in the
//! graph pattern of SQL/PGQ too.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main temporal_literals::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

// ISO: GV39, GV40

use grafeo_common::types::{Date, Value, ZonedDatetime};
use grafeo_engine::GrafeoDB;

/// The zoned value `text` is, as `ZonedDatetime::parse` reads it.
fn zoned(text: &str) -> Value {
    Value::ZonedDatetime(ZonedDatetime::parse(text).unwrap_or_else(|| panic!("{text} parses")))
}

/// The one row `query` returns.
fn row(db: &GrafeoDB, query: &str) -> Vec<Value> {
    let result = db
        .execute(query)
        .unwrap_or_else(|error| panic!("{query}: {error}"));
    assert_eq!(result.rows().len(), 1, "{query}: one row");
    result.rows()[0].clone()
}

/// Each displacement is kept: the value is the zoned datetime of the text, at that offset, its
/// hour the local one written, and its text as written (`Z` for a zero displacement, `-00:00`
/// included).
#[test]
fn a_datetime_literal_with_a_displacement_keeps_it() {
    let db = GrafeoDB::new_in_memory();
    let cases = [
        (
            "2024-01-01T10:00:00+01:00",
            3_600,
            "2024-01-01T10:00:00+01:00",
        ),
        (
            "2024-01-01T10:00:00-05:30",
            -19_800,
            "2024-01-01T10:00:00-05:30",
        ),
        (
            "2024-01-01T10:00:00+14:00",
            50_400,
            "2024-01-01T10:00:00+14:00",
        ),
        ("2024-01-01T10:00:00Z", 0, "2024-01-01T10:00:00Z"),
        ("2024-01-01T10:00:00-00:00", 0, "2024-01-01T10:00:00Z"),
        (
            "2024-01-01T10:00:00.123456+01:00",
            3_600,
            "2024-01-01T10:00:00.123456+01:00",
        ),
    ];
    let mut wrong = Vec::new();
    for (text, offset, display) in cases {
        let got = row(
            &db,
            &format!(
                "RETURN DATETIME '{text}' AS v, hour(DATETIME '{text}') AS h, \
                 CAST(DATETIME '{text}' AS STRING) AS s, \
                 DATETIME '{text}' IS TYPED ZONED DATETIME AS z"
            ),
        );
        let want = [
            zoned(text),
            Value::Int64(10),
            Value::from(display),
            Value::Bool(true),
        ];
        if got != want {
            wrong.push(format!("DATETIME '{text}': {got:?}, want {want:?}"));
        }
        if let Value::ZonedDatetime(value) = &got[0]
            && value.offset_seconds() != offset
        {
            wrong.push(format!(
                "DATETIME '{text}': offset {}, want {offset}",
                value.offset_seconds()
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The control: without a displacement the literal stays a local datetime, at midnight for a
/// date alone.
#[test]
fn a_datetime_literal_without_a_displacement_stays_local() {
    let db = GrafeoDB::new_in_memory();
    for text in ["2024-01-01T10:00:00", "2024-01-01T10:00", "2024-01-01"] {
        let got = row(
            &db,
            &format!(
                "RETURN DATETIME '{text}' IS TYPED ZONED DATETIME AS z, \
                 DATETIME '{text}' = datetime('{text}') AS same"
            ),
        );
        assert_eq!(
            got,
            [Value::Bool(false), Value::Bool(true)],
            "DATETIME '{text}' is the local datetime() of the text"
        );
        assert!(
            matches!(
                row(&db, &format!("RETURN DATETIME '{text}' AS v"))[0],
                Value::Timestamp(_)
            ),
            "DATETIME '{text}' is a local datetime value"
        );
    }
}

/// The components of a zoned literal are the local ones written, not those of its instant at
/// UTC: half past midnight at +01:00 is hour 0 of the 15th, on the date 2024-03-15.
#[test]
fn a_zoned_literal_has_the_components_written() {
    let db = GrafeoDB::new_in_memory();
    let text = "2024-03-15T00:30:00+01:00";
    let got = row(
        &db,
        &format!(
            "RETURN hour(DATETIME '{text}') AS h, day(DATETIME '{text}') AS d, \
             CAST(DATETIME '{text}' AS DATE) AS date"
        ),
    );
    assert_eq!(
        got,
        [
            Value::Int64(0),
            Value::Int64(15),
            Value::Date(Date::parse("2024-03-15").unwrap()),
        ]
    );
}

/// `DATETIME '...'` with a displacement is the replacement the deprecation of
/// `ZONED DATETIME '...'` names: for the same text both give one value and one text, and only
/// the deprecated form warns (01X01).
#[test]
fn the_zoned_form_and_its_replacement_give_one_value() {
    let db = GrafeoDB::new_in_memory();
    for text in ["2024-01-01T10:00:00+01:00", "2024-01-01T10:00:00Z"] {
        let query = format!(
            "RETURN ZONED DATETIME '{text}' AS zoned, DATETIME '{text}' AS replacement, \
             CAST(ZONED DATETIME '{text}' AS STRING) = CAST(DATETIME '{text}' AS STRING) AS text"
        );
        let result = db
            .execute(&query)
            .unwrap_or_else(|error| panic!("{query}: {error}"));
        let got = &result.rows()[0];
        assert_eq!(got[0], got[1], "{text}: one value");
        assert_eq!(got[1], zoned(text), "{text}: the zoned value");
        assert_eq!(got[2], Value::Bool(true), "{text}: one text");
        let warnings: Vec<&str> = result.warnings().iter().map(|w| w.code.as_str()).collect();
        assert_eq!(
            warnings,
            ["01X01"],
            "{text}: the deprecated form alone warns"
        );

        let alone = db
            .execute(&format!("RETURN DATETIME '{text}' AS v"))
            .unwrap();
        assert!(
            alone.warnings().is_empty(),
            "{text}: the replacement raises nothing: {:?}",
            alone.warnings()
        );
    }
}

/// A zoned literal written to a property keeps its offset: read back in GQL and in Cypher, in
/// the open database and after a close and a reopen.
#[cfg(feature = "grafeo-file")]
#[test]
fn a_stored_zoned_literal_keeps_its_offset_through_a_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lisbon.grafeo");
    let plus_one = "2024-01-01T10:00:00+01:00";
    let utc = "2024-01-01T10:00:00Z";
    let want = vec![
        vec![Value::from("Alix"), zoned(plus_one)],
        vec![Value::from("Gus"), zoned(utc)],
    ];
    // Zoned values compare by their instant: the offsets are compared on their own.
    let offsets = |rows: &[Vec<Value>]| -> Vec<Option<i32>> {
        rows.iter()
            .map(|row| match &row[1] {
                Value::ZonedDatetime(at) => Some(at.offset_seconds()),
                _ => None,
            })
            .collect()
    };
    assert_eq!(offsets(&want), [Some(3_600), Some(0)]);
    let read = |db: &GrafeoDB, what: &str| {
        let gql = db
            .execute("MATCH (e:Event) RETURN e.who AS who, e.at AS at ORDER BY who")
            .unwrap();
        assert_eq!(gql.rows(), want, "{what}, GQL");
        assert_eq!(offsets(gql.rows()), offsets(&want), "{what}, GQL offsets");
        let cypher = db
            .execute_cypher("MATCH (e:Event) RETURN e.who AS who, e.at AS at ORDER BY who")
            .unwrap();
        assert_eq!(cypher.rows(), want, "{what}, Cypher");
        assert_eq!(
            offsets(cypher.rows()),
            offsets(&want),
            "{what}, Cypher offsets"
        );
    };

    let db = GrafeoDB::open(&path).unwrap();
    db.execute(&format!(
        "INSERT (:Event {{who: 'Alix', at: DATETIME '{plus_one}'}}), \
         (:Event {{who: 'Gus', at: DATETIME '{utc}'}})"
    ))
    .unwrap();
    read(&db, "open");
    db.close().unwrap();
    drop(db);

    let db = GrafeoDB::open(&path).unwrap();
    read(&db, "reopened");
    db.close().unwrap();
}

/// The catalog's error text writes a datetime as the query writes it: the `DATETIME '...'`
/// in a G2000 message reads back as the same value, offset kept (ISO/IEC 39075 21.2 SR 65).
#[test]
fn the_catalog_error_text_reads_back_as_the_same_value() {
    let db = GrafeoDB::new_in_memory();
    // A local value is refused by a ZONED DATETIME property and the other way round, so each
    // case writes into the type that refuses it.
    db.execute("CREATE NODE TYPE Local (at LOCAL DATETIME)")
        .unwrap();
    db.execute("CREATE NODE TYPE Zoned (at ZONED DATETIME)")
        .unwrap();
    let local = |text: &str| row(&db, &format!("RETURN DATETIME '{text}'"))[0].clone();
    let cases: [(&str, &str, Value); 5] = [
        ("2026-10-05T10:30:00", "Zoned", local("2026-10-05T10:30:00")),
        (
            "2026-10-05T10:30:00.25",
            "Zoned",
            local("2026-10-05T10:30:00.25"),
        ),
        (
            "2026-10-05T10:30:00+02:00",
            "Local",
            zoned("2026-10-05T10:30:00+02:00"),
        ),
        (
            "2026-10-05T10:30:00Z",
            "Local",
            zoned("2026-10-05T10:30:00Z"),
        ),
        (
            "2026-10-05T10:30:00-05:30",
            "Local",
            zoned("2026-10-05T10:30:00-05:30"),
        ),
    ];
    for (text, label, want) in cases {
        let error = db
            .execute(&format!("INSERT (:{label} {{at: DATETIME '{text}'}})"))
            .expect_err("the property type refuses the value");
        let message = error.to_string();
        let needle = "got DATETIME '";
        let start = message.find(needle).unwrap_or_else(|| {
            panic!("the message names the value as a query writes it: {message}")
        }) + needle.len();
        let end = message[start..]
            .find('\'')
            .map(|at| start + at)
            .expect("the written text closes");
        let written = &message[start..end];
        assert_eq!(
            row(&db, &format!("RETURN DATETIME '{written}'")),
            vec![want.clone()],
            "the message's text reads back as the value ({text})"
        );
    }
}

/// The GQLSTATUS and the message `query` fails with.
fn failure(
    result: grafeo_common::utils::error::Result<grafeo_engine::database::QueryResult>,
) -> (String, String) {
    let error = match result {
        Ok(result) => panic!("no error, but {:?}", result.rows()),
        Err(error) => error,
    };
    let status = grafeo_common::utils::GqlStatus::from(&error);
    (status.as_str().to_string(), error.to_string())
}

/// Per kind of literal: a text it reads, and texts that give no value of it, the last two its own
/// readable text with a space before and after.
const LITERALS: [(&str, &str, &[&str]); 7] = [
    (
        "DATE",
        "2024-01-15",
        &[
            "",
            "Gus",
            "2024",
            "2024-W30-2",
            "2024-13-01",
            "2023-02-29",
            "2024-+1-15",
            "2024-01-15x",
            "2024-01-15T10:00:00",
            " 2024-01-15",
            "2024-01-15 ",
        ],
    ),
    (
        "TIME",
        "14:30:00+01:00",
        &[
            "",
            "Gus",
            "1430",
            "25:00:00",
            "14:60",
            "14:30:00+19:00",
            "14:30:00+02:05:59",
            "14:30:00 x",
            " 14:30:00+01:00",
            "14:30:00+01:00 ",
        ],
    ),
    (
        "DATETIME",
        "2024-01-15T14:30:00",
        &[
            "",
            "Gus",
            "2024-01-15 14:30:00",
            "2024-01-15T",
            "T14:30:00",
            "2024-02-30T14:30:00",
            "2024-01-15T24:00:00",
            "300000-01-01T00:00:00",
            "300000-01-01",
            " 2024-01-15T14:30:00",
            "2024-01-15T14:30:00 ",
        ],
    ),
    (
        "TIMESTAMP",
        "2024-01-15T14:30:00Z",
        &[
            "Gus",
            "2024-13-15T14:30:00Z",
            "300000-01-01T00:00:00Z",
            " 2024-01-15T14:30:00Z",
            "2024-01-15T14:30:00Z ",
        ],
    ),
    (
        "ZONED DATETIME",
        "2024-01-15T14:30:00+01:00",
        &[
            "Gus",
            "2024-01-15",
            "2024-01-15T14:30:00",
            "2024-13-15T14:30:00+01:00",
            "300000-01-01T00:00:00+01:00",
            " 2024-01-15T14:30:00+01:00",
            "2024-01-15T14:30:00+01:00 ",
        ],
    ),
    (
        "ZONED TIME",
        "14:30:00+01:00",
        &[
            "Gus",
            "14:30:00",
            "25:00:00+01:00",
            " 14:30:00+01:00",
            "14:30:00+01:00 ",
        ],
    ),
    (
        "DURATION",
        "P1DT2H",
        &[
            "",
            "Gus",
            "P",
            "1 day",
            "P1D junk",
            "P1DT",
            "P+1D",
            "P2.5W",
            "P999999999999999999999999Y",
            " P1DT2H",
            "P1DT2H ",
        ],
    ),
];

/// Text that gives no value fails: 42000, and 22G0H for a duration (ISO/IEC 39075 21.2). The
/// message names the literal and shows one that is read. The next statement is not affected, its
/// warnings neither.
#[test]
fn a_literal_without_a_value_fails_its_statement() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    for (kind, readable, texts) in LITERALS {
        let status = if kind == "DURATION" { "22G0H" } else { "42000" };
        let read = session
            .execute(&format!("RETURN {kind} '{readable}' AS v"))
            .unwrap_or_else(|error| panic!("{kind} '{readable}': {error}"));
        assert!(
            !matches!(read.rows()[0][0], Value::String(_) | Value::Null),
            "{kind} '{readable}': {:?}",
            read.rows()
        );
        // One literal under two names.
        let named = if kind == "TIMESTAMP" {
            "DATETIME"
        } else {
            kind
        };
        for text in texts {
            let (code, message) = failure(session.execute(&format!("RETURN {kind} '{text}' AS v")));
            assert_eq!(code, status, "{kind} '{text}': {message}");
            assert!(
                message.contains(&format!("{named} '{text}' cannot be read")),
                "{message}"
            );
            // The literal the message shows is itself read.
            let shown = message.split("as in ").nth(1).expect("an example");
            for example in shown.split(" or ") {
                session
                    .execute(&format!("RETURN {example} AS v"))
                    .unwrap_or_else(|error| panic!("{example}: {error}"));
            }
            let after = session.execute("RETURN 1 AS one").unwrap();
            assert!(after.warnings().is_empty(), "{kind} '{text}'");
        }
    }
    let (_, message) = failure(session.execute("RETURN DATE 'Gus''s' AS v"));
    assert!(
        message.contains("DATE 'Gus''s' cannot be read"),
        "{message}"
    );
}

/// The literal is read before the statement runs, so it fails where no row reaches it, each time
/// the statement is given.
#[test]
fn a_literal_without_a_value_fails_where_no_row_reaches_it() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    session.execute("INSERT (:Person {name: 'Gus'})").unwrap();
    for query in [
        "RETURN CASE WHEN false THEN DATE '2024-13-01' ELSE 1 END AS v",
        "EXPLAIN MATCH (p:Person) WHERE p.born < DATE '2024-13-01' RETURN p.name",
        "MATCH (n:Nobody) RETURN DATE '2024-13-01' AS v",
        "MATCH (n:Nobody {born: DATE '2024-13-01'}) RETURN n.name AS v",
        "MATCH (p:Person) WHERE false AND p.born = DATE '2024-13-01' RETURN p.name AS v",
        "MATCH (p:Person) RETURN p.name AS v ORDER BY DATE '2024-13-01'",
        "MATCH (p:Person) WHERE EXISTS { MATCH (p)-[k:KNOWS]->() WHERE k.since = DATE '2024-13-01' } RETURN p.name AS v",
        "LET unused = [DATE '2024-13-01'] RETURN 1 AS v",
        "RETURN {born: DATE '2024-13-01'} AS v",
        "FOR d IN [DATE '2024-01-15', DATE '2024-13-01'] RETURN d AS v",
    ] {
        for _ in 0..2 {
            let (code, message) = failure(session.execute(query));
            assert_eq!(code, "42000", "{query}: {message}");
            assert!(message.contains("DATE '2024-13-01'"), "{query}: {message}");
        }
    }
    let query =
        "MATCH (p:Person) WHERE p.name = $name AND p.born = DATE '2024-13-01' RETURN p.name";
    for name in ["Gus", "Alix"] {
        let parameters = std::collections::HashMap::from([("name".to_string(), Value::from(name))]);
        let (code, message) = failure(session.execute_with_params(query, parameters));
        assert_eq!(code, "42000", "{message}");
    }
}

/// A write with such a literal writes nothing, not even the rows before it, and the transaction
/// it was given in goes on.
#[test]
fn a_write_with_a_literal_without_a_value_writes_nothing() {
    let db = GrafeoDB::new_in_memory();
    let mut session = db.session();
    session
        .execute("INSERT (:Event {name: 'first', at: DATE '2024-01-15'})")
        .unwrap();
    session.begin_transaction().unwrap();
    session
        .execute("INSERT (:Event {name: 'second', at: DATE '2024-01-16'})")
        .unwrap();
    for (query, status) in [
        (
            "INSERT (:Event {name: 'bad', at: DATE '2024-13-01'})",
            "42000",
        ),
        (
            "INSERT (:Event {name: 'good'}), (:Event {name: 'bad', at: TIME '25:00'})",
            "42000",
        ),
        (
            "MATCH (e:Event) SET e.name = 'changed', e.at = DATE '2024-13-01'",
            "42000",
        ),
        ("MATCH (e:Event) SET e.takes = DURATION '1 day'", "22G0H"),
        ("MATCH (e:Event) SET e = {at: DATE '2024-13-01'}", "42000"),
        ("MATCH (e:Event {at: DATE '2024-13-01'}) DELETE e", "42000"),
    ] {
        let (code, message) = failure(session.execute(query));
        assert_eq!(code, status, "{query}: {message}");
    }
    session
        .execute("INSERT (:Event {name: 'third', at: DATE '2024-01-17'})")
        .unwrap();
    session.commit().unwrap();
    let date = |text: &str| Value::Date(Date::parse(text).unwrap());
    let rows = session
        .execute(
            "MATCH (e:Event) RETURN e.name AS name, e.at AS at, e.takes AS takes ORDER BY name",
        )
        .unwrap();
    assert_eq!(
        rows.rows(),
        [
            vec![Value::from("first"), date("2024-01-15"), Value::Null],
            vec![Value::from("second"), date("2024-01-16"), Value::Null],
            vec![Value::from("third"), date("2024-01-17"), Value::Null],
        ]
    );
}

/// A stored procedure keeps its body as text, so a database whose procedure holds such a literal
/// opens, and the call fails.
#[cfg(all(feature = "grafeo-file", feature = "algos"))]
#[test]
fn a_procedure_with_a_literal_without_a_value_fails_at_the_call() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("procedure.grafeo");
    let db = GrafeoDB::open(&path).unwrap();
    db.execute("INSERT (:Event {name: 'first'})").unwrap();
    db.execute(
        "CREATE PROCEDURE late() RETURNS (name STRING) \
         AS { MATCH (e:Event) WHERE e.at = DATE '2024-13-01' RETURN e.name AS name }",
    )
    .unwrap();
    db.close().unwrap();
    drop(db);

    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(
        row(&db, "MATCH (e:Event) RETURN e.name AS name"),
        [Value::from("first")]
    );
    let (code, message) = failure(db.execute("CALL late()"));
    assert_eq!(code, "42000", "{message}");
    assert!(message.contains("DATE '2024-13-01'"), "{message}");
    db.close().unwrap();
}

/// `TIMESTAMP '...'` is the literal `DATETIME '...'` is (ISO/IEC 39075 21.2), and a `t` splits a
/// date from a time as a `T` does, with and without an offset.
#[test]
fn a_timestamp_literal_is_the_datetime_literal() {
    let db = GrafeoDB::new_in_memory();
    for (text, local) in [
        ("2024-01-15T14:30:00", true),
        ("2024-01-15", true),
        ("2024-01-15T14:30:00Z", false),
        ("2024-01-15T14:30:00.25-05:30", false),
    ] {
        let lower = text.replace('T', "t");
        let query = format!(
            "RETURN DATETIME '{text}' AS a, TIMESTAMP '{text}' AS b, DATETIME '{lower}' AS c, \
             timestamp '{lower}' AS d"
        );
        let got = row(&db, &query);
        assert_eq!(matches!(got[0], Value::Timestamp(_)), local, "{query}");
        // Zoned values compare by their instant, their texts with the offset.
        let shown: Vec<String> = got.iter().map(ToString::to_string).collect();
        assert!(
            shown.iter().all(|value| *value == shown[0]),
            "{query}: {shown:?}"
        );
        assert!(got.iter().all(|value| *value == got[0]), "{query}: {got:?}");
    }
    // The name alone is still a name.
    let named = row(&db, "LET timestamp = 1 RETURN timestamp AS v");
    assert_eq!(named, [Value::Int64(1)]);
}

/// `CAST` and the constructors read a small `t` as the literal does, with and without an offset.
#[test]
fn a_small_t_splits_a_text_that_is_cast_or_constructed() {
    let db = GrafeoDB::new_in_memory();
    for text in ["2024-01-15T14:30:00", "2024-01-15T14:30:00.25-05:30"] {
        let lower = text.replace('T', "t");
        for (read, in_cypher) in [
            ("CAST('?' AS DATETIME)", false),
            ("CAST('?' AS LOCALDATETIME)", false),
            ("CAST('?' AS ZONED DATETIME)", false),
            ("datetime('?')", true),
            ("localdatetime('?')", true),
            ("zoned_datetime('?')", false),
        ] {
            let query = |text: &str| format!("RETURN {} AS v", read.replace('?', text));
            let [upper] = <[Value; 1]>::try_from(row(&db, &query(text))).unwrap();
            assert!(!upper.is_null(), "{}", query(text));
            assert_eq!(row(&db, &query(&lower)), [upper], "{}", query(&lower));
            if in_cypher {
                let of = |text: &str| db.execute_cypher(&query(text)).unwrap().rows().to_vec();
                assert!(!of(text)[0][0].is_null(), "{} in Cypher", query(text));
                assert_eq!(of(&lower), of(text), "{} in Cypher", query(&lower));
            }
        }
    }
}

/// Cypher has no temporal literals, nor has SQL/PGQ outside the pattern of a `GRAPH_TABLE`: the
/// text after the name is a syntax error.
#[test]
fn cypher_and_the_columns_of_sql_have_no_temporal_literals() {
    let db = GrafeoDB::new_in_memory();
    for (kind, readable, _) in LITERALS {
        let literal = format!("{kind} '{readable}'");
        let (code, message) = failure(db.execute_cypher(&format!("RETURN {literal} AS v")));
        assert_eq!(code, "42001", "{literal} in Cypher: {message}");
        #[cfg(feature = "sql-pgq")]
        {
            let query = format!("SELECT * FROM GRAPH_TABLE (MATCH (n) COLUMNS ({literal} AS v))");
            let (code, message) = failure(db.execute_sql(&query));
            assert_eq!(code, "42001", "{literal} in SQL/PGQ: {message}");
        }
    }
}

/// The pattern of a `GRAPH_TABLE` is read as GQL reads one, temporal literals included: in a
/// property map and in an element's `WHERE`, a readable one finds its row and an unreadable one
/// fails the statement. A `CAST` to `DURATION` there fails as GQL's does.
#[cfg(feature = "sql-pgq")]
#[test]
fn the_pattern_of_a_graph_table_reads_temporal_literals() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Event {name: 'first', at: DATE '2024-03-15', takes: DURATION 'P1D', note: '1 day'})")
        .unwrap();
    db.execute("INSERT (:Event {name: 'second', at: DATE '2024-03-16', takes: DURATION 'P2D'})")
        .unwrap();
    db.execute("INSERT (:Note {name: 'third', note: 'P2D'})")
        .unwrap();
    let query = |element: &str| {
        format!("SELECT * FROM GRAPH_TABLE (MATCH {element} COLUMNS (e.name AS name))")
    };
    for (element, name) in [
        ("(e:Event {at: DATE '2024-03-15'})", "first"),
        ("(e:Event WHERE e.at = DATE '2024-03-15')", "first"),
        ("(e:Event {takes: DURATION 'P2D'})", "second"),
        ("(e:Event WHERE e.takes = DURATION 'P2D')", "second"),
        (
            "(e:Note WHERE CAST(e.note AS DURATION) = DURATION 'P2D')",
            "third",
        ),
    ] {
        let query = query(element);
        let result = db
            .execute_sql(&query)
            .unwrap_or_else(|error| panic!("{query}: {error}"));
        assert_eq!(result.rows(), [vec![Value::from(name)]], "{query}");
    }
    for (element, status, names) in [
        (
            "(e:Event {at: DATE '2024-13-01'})",
            "42000",
            "DATE '2024-13-01'",
        ),
        (
            "(e:Event WHERE e.at = DATE '2024-13-01')",
            "42000",
            "DATE '2024-13-01'",
        ),
        (
            "(e:Event {takes: DURATION '1 day'})",
            "22G0H",
            "DURATION '1 day'",
        ),
        (
            "(e:Event WHERE e.takes = DURATION '1 day')",
            "22G0H",
            "DURATION '1 day'",
        ),
        (
            "(e:Event WHERE CAST(e.note AS DURATION) = DURATION 'P1D')",
            "22G0H",
            "1 day",
        ),
    ] {
        let query = query(element);
        let (code, message) = failure(db.execute_sql(&query));
        assert_eq!(code, status, "{query}: {message}");
        assert!(message.contains(names), "{query}: {message}");
    }
}

/// The first and the last datetime are the values their texts and maps give, in GQL and in
/// Cypher; one microsecond beyond, a text gives no value. With an offset, the local time and the
/// UTC instant both count.
#[test]
fn the_first_and_last_datetime_are_read_and_the_next_are_not() {
    use grafeo_common::types::Timestamp;
    let db = GrafeoDB::new_in_memory();
    for (micros, text, beyond) in [
        (
            i64::MIN,
            "-290308-12-21T19:59:05.224192",
            "-290308-12-21T19:59:05.224191",
        ),
        (
            i64::MAX,
            "294247-01-10T04:00:54.775807",
            "294247-01-10T04:00:54.775808",
        ),
    ] {
        let local = Timestamp::from_micros(micros);
        let zoned = Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(local, 0));
        let local = Value::Timestamp(local);
        assert_eq!(
            row(
                &db,
                &format!(
                    "RETURN DATETIME '{text}' AS a, CAST(DATETIME '{text}' AS STRING) AS b, DATETIME '{text}Z' AS c"
                )
            ),
            [local.clone(), Value::from(text), zoned.clone()]
        );
        let query = format!("RETURN localdatetime('{text}') AS a, datetime('{text}Z') AS b");
        let result = db.execute_cypher(&query).unwrap();
        assert_eq!(result.rows(), [vec![local, zoned]], "{query}");

        for zone in ["", "Z"] {
            let query = format!("RETURN DATETIME '{beyond}{zone}' AS v");
            let (code, message) = failure(db.execute(&query));
            assert_eq!(code, "42000", "{query}: {message}");
        }
        let query = format!(
            "RETURN localdatetime('{beyond}') IS NULL AS a, datetime('{beyond}Z') IS NULL AS b"
        );
        let result = db.execute_cypher(&query).unwrap();
        assert_eq!(
            result.rows(),
            [vec![Value::Bool(true), Value::Bool(true)]],
            "{query}"
        );
    }
    for (text, held) in [
        ("294247-01-10T04:00:54+01:00", true),
        // Only the instant is past the last one, then only the local time.
        ("294247-01-10T04:00:54-01:00", false),
        ("294247-01-10T04:00:55+01:00", false),
        ("294247-01-09T23:59:59-18:00", false),
        ("-290308-12-21T20:00:00-01:00", true),
        ("-290308-12-21T20:00:00+01:00", false),
        ("-290308-12-21T19:59:05-01:00", false),
    ] {
        let query = format!("RETURN CAST(DATETIME '{text}' AS STRING) AS v");
        if held {
            assert_eq!(row(&db, &query), [Value::from(text)], "{query}");
        } else {
            let (code, message) = failure(db.execute(&query));
            assert_eq!(code, "42000", "{query}: {message}");
        }
    }
}

/// The first and the last datetime, given as parameters, are stored, opened and read, and a
/// constructor makes the same value of each.
#[cfg(feature = "grafeo-file")]
#[test]
fn a_stored_first_and_last_datetime_are_read_and_built_again() {
    use grafeo_common::types::Timestamp;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("far.grafeo");
    let first = Timestamp::from_micros(i64::MIN);
    let last = Timestamp::from_micros(i64::MAX);
    let late = Timestamp::from_micros((106_751_990 * 86_400 + 86_399) * 1_000_000);
    let zoned = |instant, offset| {
        Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(instant, offset))
    };
    let stored = [
        ("first", Value::Timestamp(first)),
        ("first zoned", zoned(first, 0)),
        ("last", Value::Timestamp(last)),
        ("last zoned", zoned(last, 0)),
        ("late", Value::Timestamp(late)),
        ("late zoned", zoned(late, 3_600)),
    ];
    let read = |db: &GrafeoDB, what: &str| {
        let query = "MATCH (e:Event) RETURN e.name AS name, e.at AS at ORDER BY name";
        for (language, result) in [
            ("GQL", db.execute(query).unwrap()),
            ("Cypher", db.execute_cypher(query).unwrap()),
        ] {
            let want: Vec<Vec<Value>> = stored
                .iter()
                .map(|(name, at)| vec![Value::from(*name), at.clone()])
                .collect();
            assert_eq!(result.rows(), want, "{what}, {language}");
        }
        for (name, at) in &stored {
            let is_zoned = matches!(at, Value::ZonedDatetime(_));
            let (in_gql, in_cypher) = if is_zoned {
                ("zoned_datetime", "datetime")
            } else {
                ("local_datetime", "localdatetime")
            };
            let query = |constructor: &str| {
                format!(
                    "MATCH (e:Event {{name: '{name}'}}) \
                     RETURN {constructor}(e.at) AS a, {constructor}({{datetime: e.at}}) AS b"
                )
            };
            let built = [vec![at.clone(), at.clone()]];
            assert_eq!([row(db, &query(in_gql))], built, "{what}, {name}, GQL");
            let result = db.execute_cypher(&query(in_cypher)).unwrap();
            assert_eq!(result.rows(), built, "{what}, {name}, Cypher");
        }
        assert_eq!(
            row(
                db,
                "MATCH (e:Event {name: 'late'}) RETURN CAST(e.at AS STRING) AS text, year(e.at) AS year, e.at = DATETIME '294247-01-09T23:59:59' AS same"
            ),
            [
                Value::from("294247-01-09T23:59:59"),
                Value::Int64(294_247),
                Value::Bool(true)
            ],
            "{what}"
        );
        assert_eq!(
            row(
                db,
                "MATCH (e:Event {name: 'late zoned'}) RETURN CAST(e.at AS STRING) AS text"
            ),
            [Value::from("294247-01-10T00:59:59+01:00")],
            "{what}"
        );
    };

    let db = GrafeoDB::open(&path).unwrap();
    for (name, at) in &stored {
        let parameters = std::collections::HashMap::from([
            ("name".to_string(), Value::from(*name)),
            ("at".to_string(), at.clone()),
        ]);
        db.execute_with_params("INSERT (:Event {name: $name, at: $at})", parameters)
            .unwrap();
    }
    read(&db, "open");
    db.close().unwrap();
    drop(db);

    let db = GrafeoDB::open(&path).unwrap();
    read(&db, "reopened");
    db.close().unwrap();
}
