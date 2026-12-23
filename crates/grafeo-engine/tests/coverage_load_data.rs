//! Tests for LOAD DATA edge cases and CSV/JSONL coverage gaps.
//!
//! Targets: load_data.rs (61.77%), parser.rs LOAD DATA syntax
//!
//! ```bash
//! cargo test -p grafeo-engine --features full --test main coverage_load_data::
//! ```

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;
use std::io::Write;

fn temp_file(name: &str, content: &str) -> String {
    let dir = std::env::temp_dir().join("grafeo_test_load");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    let mut f = std::fs::File::create(&path).unwrap();
    f.write_all(content.as_bytes()).unwrap();
    path.to_string_lossy().replace('\\', "/")
}

// ---------------------------------------------------------------------------
// CSV with BOM (exercises BOM-stripping in open_text)
// ---------------------------------------------------------------------------

#[test]
fn test_csv_with_utf8_bom() {
    let csv = "\u{feff}name,score\nAlix,95\nGus,88";
    let path = temp_file("bom_test.csv", csv);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS row RETURN row.name AS name ORDER BY row.name"
        ))
        .unwrap();
    assert_eq!(r.rows().len(), 2);
    assert_eq!(r.rows()[0][0], Value::String("Alix".into()));
    assert_eq!(r.rows()[1][0], Value::String("Gus".into()));
}

// ---------------------------------------------------------------------------
// CSV without headers (exercises List branch)
// ---------------------------------------------------------------------------

#[test]
fn test_csv_without_headers_returns_list() {
    let csv = "Alix,30\nGus,25\n";
    let path = temp_file("no_headers.csv", csv);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT CSV AS row RETURN row[0] AS name"
        ))
        .unwrap();
    assert_eq!(r.rows().len(), 2);
    assert_eq!(r.rows()[0][0], Value::String("Alix".into()));
}

// ---------------------------------------------------------------------------
// CSV with Windows line endings (\r\n)
// ---------------------------------------------------------------------------

#[test]
fn test_csv_windows_line_endings() {
    let csv = "name,city\r\nAlix,Amsterdam\r\nGus,Berlin\r\n";
    let path = temp_file("crlf.csv", csv);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS row RETURN row.name AS n ORDER BY row.name"
        ))
        .unwrap();
    assert_eq!(r.rows().len(), 2);
    assert_eq!(r.rows()[0][0], Value::String("Alix".into()));
}

// ---------------------------------------------------------------------------
// CSV with quoted fields containing commas and newlines
// ---------------------------------------------------------------------------

#[test]
fn test_csv_quoted_commas() {
    let csv = "name,bio\n\"Alix\",\"likes cats, dogs\"\n\"Gus\",\"quiet\"\n";
    let path = temp_file("quoted.csv", csv);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS row RETURN row.bio AS bio ORDER BY row.name"
        ))
        .unwrap();
    assert_eq!(r.rows()[0][0], Value::String("likes cats, dogs".into()));
}

#[test]
fn csv_quoted_line_breaks_keep_exact_rows_and_values() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("multiline.csv");
    std::fs::write(
        &file,
        "name,bio\r\nAlix,\"first\r\n\r\nsaid \"\"hi\"\"\"\r\nGus,quiet",
    )
    .unwrap();
    let path = file.to_string_lossy().replace('\\', "/");
    let db = GrafeoDB::new_in_memory();
    let check = |language: &str, query: &str| {
        for _ in 0..2 {
            let result = db.execute_language(query, language, None).unwrap();
            assert_eq!(
                result.rows(),
                &[
                    vec![
                        Value::String("Alix".into()),
                        Value::String("first\r\n\r\nsaid \"hi\"".into())
                    ],
                    vec![Value::String("Gus".into()), Value::String("quiet".into())],
                ],
                "{language}"
            );
        }
    };
    check(
        "gql",
        &format!(
            "LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS row \
         RETURN row.name, row.bio ORDER BY row.name"
        ),
    );
    #[cfg(feature = "cypher")]
    check(
        "cypher",
        &format!(
            "LOAD CSV WITH HEADERS FROM '{path}' AS row \
         RETURN row.name, row.bio ORDER BY row.name"
        ),
    );
}

#[test]
fn csv_unterminated_quotes_report_the_field_starting_line() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("unterminated.csv");
    let path = file.to_string_lossy().replace('\\', "/");
    let db = GrafeoDB::new_in_memory();
    for (content, line) in [
        ("\u{feff}\"unfinished\nheader", 1),
        ("name,bio\r\nAlix,ok\r\n\r\nGus,\"unfinished\r\nlast", 4),
    ] {
        std::fs::write(&file, content).unwrap();
        let check = |language: &str, query: &str| {
            let error = db.execute_language(query, language, None).unwrap_err();
            assert!(
                error.to_string().contains(&format!(
                    "unterminated quoted field starting at line {line}"
                )),
                "{language}: {error}"
            );
        };
        check(
            "gql",
            &format!("LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS row RETURN row"),
        );
        #[cfg(feature = "cypher")]
        check(
            "cypher",
            &format!("LOAD CSV WITH HEADERS FROM '{path}' AS row RETURN row"),
        );
    }
}

// ---------------------------------------------------------------------------
// CSV with empty file (headers only, no data rows)
// ---------------------------------------------------------------------------

#[test]
fn test_csv_headers_only() {
    let csv = "name,age\n";
    let path = temp_file("empty_data.csv", csv);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS row RETURN row.name AS name"
        ))
        .unwrap();
    assert_eq!(r.rows().len(), 0);
}

// ---------------------------------------------------------------------------
// CSV with pipe delimiter
// ---------------------------------------------------------------------------

#[test]
fn test_csv_pipe_delimiter() {
    let csv = "name|score\nAlix|100\nGus|85\n";
    let path = temp_file("pipe.csv", csv);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS row FIELDTERMINATOR '|' RETURN row.score AS s ORDER BY row.name"
        ))
        .unwrap();
    assert_eq!(r.rows().len(), 2);
    assert_eq!(r.rows()[0][0], Value::String("100".into()));
}

// ---------------------------------------------------------------------------
// CSV with semicolon delimiter
// ---------------------------------------------------------------------------

#[test]
fn test_csv_semicolon_delimiter() {
    let csv = "name;city\nAlix;Amsterdam\nGus;Berlin\n";
    let path = temp_file("semicolon.csv", csv);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS row FIELDTERMINATOR ';' RETURN row.city AS c ORDER BY row.name"
        ))
        .unwrap();
    assert_eq!(r.rows()[0][0], Value::String("Amsterdam".into()));
    assert_eq!(r.rows()[1][0], Value::String("Berlin".into()));
}

// ---------------------------------------------------------------------------
// JSONL with blank lines interspersed
// ---------------------------------------------------------------------------

#[test]
#[cfg(feature = "jsonl-import")]
fn test_jsonl_blank_lines() {
    let jsonl = "{\"name\":\"Alix\"}\n\n{\"name\":\"Gus\"}\n\n";
    let path = temp_file("blanks.jsonl", jsonl);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT JSONL AS row RETURN row.name AS name ORDER BY row.name"
        ))
        .unwrap();
    assert_eq!(r.rows().len(), 2);
}

// ---------------------------------------------------------------------------
// JSONL with nested objects
// ---------------------------------------------------------------------------

#[test]
#[cfg(feature = "jsonl-import")]
fn test_jsonl_nested_objects() {
    let jsonl = "{\"name\":\"Alix\",\"address\":{\"city\":\"Amsterdam\",\"zip\":\"1011\"}}\n";
    let path = temp_file("nested.jsonl", jsonl);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT JSONL AS row RETURN row.name AS name"
        ))
        .unwrap();
    assert_eq!(r.rows().len(), 1);
    assert_eq!(r.rows()[0][0], Value::String("Alix".into()));
}

// ---------------------------------------------------------------------------
// JSONL with arrays
// ---------------------------------------------------------------------------

#[test]
#[cfg(feature = "jsonl-import")]
fn test_jsonl_arrays() {
    let jsonl = "{\"name\":\"Alix\",\"tags\":[\"rust\",\"graph\"]}\n";
    let path = temp_file("arrays.jsonl", jsonl);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT JSONL AS row RETURN row.name AS name"
        ))
        .unwrap();
    assert_eq!(r.rows().len(), 1);
}

// ---------------------------------------------------------------------------
// JSONL with null and boolean values
// ---------------------------------------------------------------------------

#[test]
#[cfg(feature = "jsonl-import")]
fn test_jsonl_null_and_bool() {
    let jsonl = "{\"name\":\"Alix\",\"active\":true,\"note\":null}\n{\"name\":\"Gus\",\"active\":false,\"note\":\"hello\"}\n";
    let path = temp_file("null_bool.jsonl", jsonl);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT JSONL AS row RETURN row.active AS a, row.note AS n ORDER BY row.name"
        ))
        .unwrap();
    assert_eq!(r.rows().len(), 2);
    assert_eq!(r.rows()[0][0], Value::Bool(true));
    assert_eq!(r.rows()[0][1], Value::Null);
    assert_eq!(r.rows()[1][0], Value::Bool(false));
}

// ---------------------------------------------------------------------------
// File not found error
// ---------------------------------------------------------------------------

#[test]
fn test_load_data_file_not_found() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session.execute(
        "LOAD DATA FROM '/does/not/exist/data.csv' FORMAT CSV WITH HEADERS AS row RETURN row",
    );
    assert!(r.is_err());
}

// ---------------------------------------------------------------------------
// CSV + INSERT (exercises the operator in mutation context)
// ---------------------------------------------------------------------------

#[test]
fn test_csv_insert_nodes() {
    let csv = "name,age\nVincent,40\nJules,35\n";
    let path = temp_file("insert_nodes.csv", csv);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS row INSERT (:Person {{name: row.name}})"
        ))
        .unwrap();
    let r = session
        .execute("MATCH (p:Person) RETURN p.name AS name ORDER BY name")
        .unwrap();
    assert_eq!(r.rows().len(), 2);
    assert_eq!(r.rows()[0][0], Value::String("Jules".into()));
    assert_eq!(r.rows()[1][0], Value::String("Vincent".into()));
}

// ---------------------------------------------------------------------------
// NDJSON alias (should work same as JSONL)
// ---------------------------------------------------------------------------

#[test]
#[cfg(feature = "jsonl-import")]
fn test_ndjson_alias() {
    let jsonl = "{\"name\":\"Mia\"}\n{\"name\":\"Butch\"}\n";
    let path = temp_file("ndjson.jsonl", jsonl);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT NDJSON AS row RETURN row.name AS name ORDER BY row.name"
        ))
        .unwrap();
    assert_eq!(r.rows().len(), 2);
}

// ---------------------------------------------------------------------------
// Malformed CSV input (T3-08)
// ---------------------------------------------------------------------------

#[test]
fn test_csv_fewer_columns_than_header() {
    // Row has fewer columns than header: should still parse (missing columns become empty)
    let csv = "name,score,grade\nAlix,95\nGus,88,A";
    let path = temp_file("fewer_cols.csv", csv);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS row RETURN row"
        ))
        .unwrap();
    assert_eq!(r.rows().len(), 2, "both rows should be returned");
}

#[test]
fn test_csv_more_columns_than_header() {
    // Row has more columns than header: extra columns should be handled gracefully
    let csv = "name,score\nAlix,95,extra_value\nGus,88";
    let path = temp_file("more_cols.csv", csv);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS row RETURN row"
        ))
        .unwrap();
    assert_eq!(r.rows().len(), 2, "both rows should be returned");
}

#[test]
fn test_csv_empty_file() {
    let csv = "";
    let path = temp_file("empty.csv", csv);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS row RETURN row"
        ))
        .unwrap();
    assert_eq!(r.rows().len(), 0, "empty CSV should return no rows");
}

#[test]
#[cfg(feature = "jsonl-import")]
fn test_jsonl_invalid_json_line() {
    let jsonl = "{\"name\":\"Alix\"}\n{invalid json}\n{\"name\":\"Gus\"}";
    let path = temp_file("invalid.jsonl", jsonl);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session.execute(&format!(
        "LOAD DATA FROM '{path}' FORMAT JSONL AS row RETURN row.name AS name"
    ));
    // Invalid JSON line should cause an error
    assert!(r.is_err(), "invalid JSON line should produce an error");
    let err = r.unwrap_err().to_string();
    assert!(
        err.contains("JSON") || err.contains("parse"),
        "error should mention JSON parsing, got: {err}"
    );
}

#[test]
fn test_csv_only_newlines() {
    let csv = "\n\n\n";
    let path = temp_file("only_newlines.csv", csv);
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    let r = session
        .execute(&format!(
            "LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS row RETURN row"
        ))
        .unwrap();
    assert_eq!(r.rows().len(), 0, "newlines-only CSV should return no rows");
}

// ---------------------------------------------------------------------------
// A load after another clause
// ---------------------------------------------------------------------------

/// A load joins the file's rows to each row before it, and what the clauses
/// before it write is written, in Cypher as in GQL.
#[cfg(feature = "cypher")]
mod after_another_clause {
    use grafeo_common::types::Value;
    use grafeo_engine::GrafeoDB;
    use grafeo_engine::database::QueryResult;

    const BOTH: [&str; 2] = ["gql", "cypher"];

    /// The files a statement names as `LOAD two`, `LOAD headers` and
    /// `LOAD nothing`: two rows (`i` 1 and 2), a header alone and no bytes.
    const FILES: [(&str, &str); 3] = [("two", "i\n1\n2\n"), ("headers", "i\n"), ("nothing", "")];

    /// Runs `statement` on a new database with `nodes` nodes `:W` (`i` from 1).
    /// `LOAD <file> AS` and `CREATE` are written as `language` has them.
    fn attempt(
        nodes: i64,
        language: &str,
        statement: &str,
    ) -> (GrafeoDB, grafeo_common::utils::error::Result<QueryResult>) {
        let dir = tempfile::tempdir().unwrap();
        let mut query = statement.to_string();
        if language == "gql" {
            query = query.replace("CREATE", "INSERT");
        }
        for (name, content) in FILES {
            let file = dir.path().join(name);
            std::fs::write(&file, content).unwrap();
            let path = file.to_string_lossy().replace('\\', "/");
            let load = match language {
                "gql" => format!("LOAD DATA FROM '{path}' FORMAT CSV WITH HEADERS AS"),
                _ => format!("LOAD CSV WITH HEADERS FROM '{path}' AS"),
            };
            query = query.replace(&format!("LOAD {name} AS"), &load);
        }
        let db = GrafeoDB::new_in_memory();
        db.execute(&format!(
            "UNWIND range(1, {nodes}) AS i INSERT (:W {{i: i}})"
        ))
        .unwrap();
        let result = db.execute_language(&query, language, None);
        (db, result)
    }

    /// The rows of `statement`, each one integer, on three `:W` nodes.
    fn run(language: &str, statement: &str) -> (GrafeoDB, Vec<i64>) {
        let (db, result) = attempt(3, language, statement);
        let result = result.unwrap_or_else(|error| panic!("{language}: {statement}: {error}"));
        let rows = integers(result.rows(), statement);
        (db, rows)
    }

    fn integers(rows: &[Vec<Value>], query: &str) -> Vec<i64> {
        rows.iter()
            .map(|row| match row.as_slice() {
                [Value::Int64(value)] => *value,
                other => panic!("{query}: {other:?} is not one integer"),
            })
            .collect()
    }

    /// What `query` counts in `db`.
    fn count(db: &GrafeoDB, query: &str) -> i64 {
        integers(db.execute(query).unwrap().rows(), query)[0]
    }

    #[test]
    fn each_row_before_it_meets_each_row_of_the_file() {
        for (statement, expected) in [
            (
                "MATCH (n:W) LOAD two AS row RETURN n.i * 10 + toInteger(row.i) AS k ORDER BY k",
                &[11, 12, 21, 22, 31, 32][..],
            ),
            // The rows count also where nothing reads the clause before.
            (
                "MATCH (n:W) LOAD two AS row RETURN toInteger(row.i) AS k ORDER BY k",
                &[1, 1, 1, 2, 2, 2],
            ),
            (
                "UNWIND [1, 2] AS x LOAD two AS row \
                 RETURN x * 10 + toInteger(row.i) AS k ORDER BY k",
                &[11, 12, 21, 22],
            ),
            (
                "MATCH (n:W) WITH n.i AS x LOAD two AS row \
                 RETURN x * 10 + toInteger(row.i) AS k ORDER BY k",
                &[11, 12, 21, 22, 31, 32],
            ),
            (
                "LOAD two AS a LOAD two AS b \
                 RETURN toInteger(a.i) * 10 + toInteger(b.i) AS k ORDER BY k",
                &[11, 12, 21, 22],
            ),
            // A clause after the load reads the file's row and the row before.
            (
                "MATCH (n:W {i: 3}) LOAD two AS row MATCH (m:W {i: toInteger(row.i)}) \
                 RETURN n.i * 10 + m.i AS k ORDER BY k",
                &[31, 32],
            ),
            (
                "MATCH (n:W) LOAD two AS row WITH n, row WHERE n.i = toInteger(row.i) \
                 RETURN n.i * 10 + toInteger(row.i) AS k ORDER BY k",
                &[11, 22],
            ),
            // A subquery's load keeps the variables it imports.
            (
                "MATCH (n:W) CALL (n) { LOAD two AS row RETURN n.i * 10 + toInteger(row.i) AS k } \
                 RETURN k ORDER BY k",
                &[11, 12, 21, 22, 31, 32],
            ),
        ] {
            for language in BOTH {
                assert_eq!(
                    run(language, statement).1,
                    expected,
                    "{language}: {statement}"
                );
            }
        }
    }

    #[test]
    fn no_rows_before_it_or_in_the_file_give_no_rows() {
        for statement in [
            "MATCH (n:W {i: 99}) LOAD two AS row RETURN toInteger(row.i) AS k",
            "UNWIND [] AS x LOAD two AS row RETURN toInteger(row.i) AS k",
            "MATCH (n:W) LOAD headers AS row RETURN n.i AS k",
            "MATCH (n:W) LOAD nothing AS row RETURN n.i AS k",
            "LOAD two AS a LOAD headers AS b RETURN toInteger(a.i) AS k",
            "LOAD headers AS a LOAD two AS b RETURN toInteger(b.i) AS k",
        ] {
            for language in BOTH {
                assert_eq!(
                    run(language, statement).1,
                    [0; 0],
                    "{language}: {statement}"
                );
            }
        }
    }

    #[test]
    fn the_writes_before_it_are_written() {
        let created = "MATCH (a:A) RETURN count(a) AS c";
        for (statement, rows, check, expected) in [
            (
                "CREATE (:A) LOAD two AS row RETURN toInteger(row.i) AS k ORDER BY k",
                &[1, 2][..],
                created,
                1,
            ),
            (
                "CREATE (:A) WITH 1 AS one LOAD two AS row \
                 RETURN one * 10 + toInteger(row.i) AS k ORDER BY k",
                &[11, 12],
                created,
                1,
            ),
            (
                "MATCH (n:W) SET n.v = 9 LOAD two AS row \
                 RETURN n.v * 10 + toInteger(row.i) AS k ORDER BY k",
                &[91, 91, 91, 92, 92, 92],
                "MATCH (n:W {v: 9}) RETURN count(n) AS c",
                3,
            ),
            (
                "MATCH (n:W) DETACH DELETE n LOAD two AS row \
                 RETURN toInteger(row.i) AS k ORDER BY k",
                &[1, 1, 1, 2, 2, 2],
                "MATCH (n:W) RETURN count(n) AS c",
                0,
            ),
            // Also when the file has no rows, and when the statement needs
            // only one of them.
            (
                "CREATE (:A) LOAD headers AS row RETURN toInteger(row.i) AS k",
                &[],
                created,
                1,
            ),
            (
                "CREATE (:A) LOAD nothing AS row RETURN toInteger(row.i) AS k",
                &[],
                created,
                1,
            ),
            (
                "MATCH (n:W) CREATE (:A) LOAD two AS row RETURN 1 AS k LIMIT 1",
                &[1],
                created,
                3,
            ),
        ] {
            for language in BOTH {
                let (db, found) = run(language, statement);
                assert_eq!(found, rows, "{language}: {statement}");
                assert_eq!(count(&db, check), expected, "{language}: {statement}");
            }
        }
    }

    #[test]
    fn a_read_after_it_sees_what_the_writes_before_it_wrote() {
        for (nodes, statement, expected) in [
            (
                3,
                "CREATE (:W {i: 4}) LOAD two AS row MATCH (m:W) RETURN count(*) AS k",
                &[8][..],
            ),
            // More rows before and after the load than one chunk holds. The
            // WHERE leaves one of them, so that the MATCH reads the nodes once.
            (
                5000,
                "MATCH (n:W) WITH n, n.i AS x SET n.v = 9 LOAD two AS row \
                 WITH x, row WHERE x < toInteger(row.i) \
                 MATCH (m:W {i: 5000}) RETURN m.v AS k",
                &[9],
            ),
        ] {
            for language in BOTH {
                let (_, result) = attempt(nodes, language, statement);
                assert_eq!(
                    integers(result.unwrap().rows(), statement),
                    expected,
                    "{language}: {statement}"
                );
            }
        }
    }

    #[test]
    fn a_write_after_it_runs_for_each_joined_row() {
        for (statement, a, b) in [
            (
                "MATCH (n:W) CREATE (:A) LOAD two AS row CREATE (:B {i: toInteger(row.i)})",
                3,
                6,
            ),
            (
                "MATCH (n:W {i: 99}) LOAD two AS row CREATE (:B {i: toInteger(row.i)})",
                0,
                0,
            ),
            (
                "CREATE (:A) LOAD headers AS row CREATE (:B {i: toInteger(row.i)})",
                1,
                0,
            ),
        ] {
            for language in BOTH {
                let (db, _) = run(language, statement);
                for (label, expected) in [("A", a), ("B", b)] {
                    let query = format!("MATCH (n:{label}) RETURN count(n) AS c");
                    assert_eq!(count(&db, &query), expected, "{language}: {statement}");
                }
                assert_eq!(
                    count(&db, "MATCH (n:B {i: 1}) RETURN count(n) AS c"),
                    b / 2,
                    "{language}: {statement}"
                );
            }
        }
    }

    /// The columns a `WITH` leaves out are gone for the load too, though its
    /// `WHERE` read them.
    #[test]
    fn a_with_that_filters_on_a_variable_it_leaves_out() {
        let statement = "MATCH (n:W) WITH n.i AS x WHERE n.i > 1 LOAD two AS row \
                         RETURN x * 10 + toInteger(row.i) AS k ORDER BY k";
        assert_eq!(run("cypher", statement).1, [21, 22, 31, 32]);
    }

    /// A row variable that gives a name again stands for the file's row from
    /// there on, and a write to it does not reach the node the name had.
    #[test]
    fn the_row_variable_gives_a_name_again() {
        let statement = "UNWIND [7, 8] AS m LOAD two AS m RETURN toInteger(m.i) AS k ORDER BY k";
        assert_eq!(run("cypher", statement).1, [1, 1, 2, 2]);
        let statement = "MATCH (m:W) LOAD two AS m WITH m RETURN toInteger(m.i) AS k ORDER BY k";
        assert_eq!(run("cypher", statement).1, [1, 1, 1, 2, 2, 2]);
        // A procedure yields the name the load gives again.
        let statement = "CALL db.labels() YIELD label LOAD two AS label \
                         RETURN toInteger(label.i) AS k ORDER BY k";
        assert_eq!(run("cypher", statement).1, [1, 2]);
        // In a subquery the import has the name before the load, and ends there.
        let statement = "MATCH (m:W) CALL (m) { LOAD two AS m RETURN toInteger(m.i) AS k } \
                         RETURN k ORDER BY k";
        assert_eq!(run("cypher", statement).1, [1, 1, 1, 2, 2, 2]);
        let statement = "MATCH (m:W) CALL (m) { LOAD two AS m WITH 1 AS x RETURN m AS k } RETURN k";
        for language in BOTH {
            let error = attempt(3, language, statement).1.unwrap_err();
            assert!(
                error.to_string().to_lowercase().contains("undefined"),
                "{language}: {error}"
            );
        }
        // Whatever the statement answers for a map, the nodes are not its target.
        for language in BOTH {
            let (db, _) = attempt(3, language, "MATCH (m:W) LOAD two AS m DETACH DELETE m");
            assert_eq!(
                count(&db, "MATCH (n:W) RETURN count(n) AS c"),
                3,
                "{language}"
            );
            let (db, _) = attempt(3, language, "MATCH (m:W) LOAD two AS m SET m.v = 1");
            let written = "MATCH (n:W {v: 1}) RETURN count(n) AS c";
            assert_eq!(count(&db, written), 0, "{language}");
        }
    }
}
