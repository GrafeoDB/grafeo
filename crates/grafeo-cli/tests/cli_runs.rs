//! The `grafeo` binary, run as a user runs it: one process per command, each
//! opening and closing the database file.
//!
//! #308: a text index made by one command answers `text_match` in the next.
//! #267: `grafeo backup full` and `grafeo backup restore-to-epoch` give back
//! exactly the people of the backup's epoch, and `grafeo backup incremental`
//! extends the chain. The tests check what the commands wrote through the
//! engine, and read the CLI's own output only for which rows a query returned.
//!
//! ```bash
//! cargo test -p grafeo-cli --all-features --test main cli_runs::
//! ```

use std::path::Path;

use grafeo_common::storage::{ChunkKind, SectionType};
use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// Runs the `grafeo` binary with `args`; its standard output, after
/// checking that it succeeded.
fn grafeo(args: &[&str]) -> String {
    let temp = tempfile::tempdir().unwrap();
    let output = crate::grafeo_command(temp.path())
        .args(args)
        .output()
        .expect("run grafeo");
    assert!(
        output.status.success(),
        "grafeo {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

/// The rows `grafeo --format json query` printed for `query`.
#[cfg(feature = "text-index")]
fn query_rows(db: &Path, query: &str) -> Vec<serde_json::Value> {
    let out = grafeo(&["--format", "json", "query", db.to_str().unwrap(), query]);
    match serde_json::from_str(&out) {
        Ok(serde_json::Value::Array(rows)) => rows,
        other => panic!("`{query}` printed {out:?}: {other:?}"),
    }
}

fn names(db: &Path) -> Vec<Value> {
    let db = GrafeoDB::open_read_only(db).unwrap();
    db.execute("MATCH (p:Person) RETURN p.name AS name ORDER BY name")
        .unwrap()
        .rows()
        .iter()
        .map(|row| row[0].clone())
        .collect()
}

fn strings(values: &[&str]) -> Vec<Value> {
    values.iter().map(|value| Value::from(*value)).collect()
}

/// #308 through the CLI: documents and a text index written by separate
/// commands, then `text_match` in a new process finds the document, and a
/// document written after the index is found too.
#[cfg(feature = "text-index")]
#[test]
fn a_text_index_made_by_one_command_answers_the_next() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("docs.grafeo");
    let path = db.to_str().unwrap();
    grafeo(&["init", path]);
    grafeo(&[
        "query",
        path,
        "INSERT (:Doc {title: 'Canals', body: 'boats on the canals of Amsterdam'}), \
         (:Doc {title: 'Bridges', body: 'bridges over the river in Prague'})",
    ]);
    grafeo(&[
        "query",
        path,
        "CREATE INDEX doc_body FOR (d:Doc) ON (d.body) USING TEXT",
    ]);
    let search = "MATCH (d:Doc) WHERE text_match(d.body, 'canals') RETURN d.title AS t";
    assert_eq!(
        query_rows(&db, search),
        [serde_json::json!({"t": "Canals"})]
    );

    grafeo(&[
        "query",
        path,
        "INSERT (:Doc {title: 'Gondolas', body: 'gondolas on the canals of Venice'})",
    ]);
    let ordered = "MATCH (d:Doc) WHERE text_match(d.body, 'canals') RETURN d.title AS t ORDER BY t";
    assert_eq!(
        query_rows(&db, ordered),
        [
            serde_json::json!({"t": "Canals"}),
            serde_json::json!({"t": "Gondolas"})
        ]
    );
    let db = GrafeoDB::open_read_only(&db).unwrap();
    assert_eq!(
        db.text_search("Doc", "body", "canals", 5, None)
            .unwrap()
            .len(),
        2,
        "the index the CLI made holds both documents"
    );
}

/// The epoch the newest full backup in `backups` ends at.
fn latest_full_epoch(backups: &Path) -> String {
    GrafeoDB::read_backup_manifest(backups)
        .unwrap()
        .unwrap()
        .latest_full()
        .unwrap()
        .end_epoch
        .as_u64()
        .to_string()
}

/// #267 through the CLI: two full backups, each restored to its epoch by
/// `grafeo backup restore-to-epoch`, give back exactly the people of that
/// epoch.
#[test]
fn full_backups_restore_to_their_epochs() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("people.grafeo");
    let backups = dir.path().join("backups");
    let (path, backups_arg) = (db.to_str().unwrap(), backups.to_str().unwrap());
    grafeo(&["init", path]);
    grafeo(&["query", path, "INSERT (:Person {name: 'Alix'})"]);
    grafeo(&["backup", "full", path, "-o", backups_arg]);
    let alix = latest_full_epoch(&backups);
    grafeo(&["query", path, "INSERT (:Person {name: 'Gus'})"]);
    grafeo(&["backup", "full", path, "-o", backups_arg]);
    let gus = latest_full_epoch(&backups);

    for (epoch, expected) in [(&alix, &["Alix"][..]), (&gus, &["Alix", "Gus"][..])] {
        let restored = dir.path().join(format!("restored-{epoch}.grafeo"));
        grafeo(&[
            "backup",
            "restore-to-epoch",
            backups_arg,
            "--epoch",
            epoch,
            "-o",
            restored.to_str().unwrap(),
        ]);
        assert_eq!(names(&restored), strings(expected), "epoch {epoch}");
    }
    assert_eq!(names(&db), strings(&["Alix", "Gus"]), "the database itself");
}

/// #267 through the CLI: `grafeo backup incremental` after `grafeo backup
/// full`, each in its own process, extends the chain, and the restore to
/// its epoch has every person.
#[test]
fn an_incremental_backup_extends_the_chain() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("people.grafeo");
    let backups = dir.path().join("backups");
    let (path, backups_arg) = (db.to_str().unwrap(), backups.to_str().unwrap());
    grafeo(&["init", path]);
    grafeo(&["query", path, "INSERT (:Person {name: 'Alix'})"]);
    grafeo(&["backup", "full", path, "-o", backups_arg]);
    grafeo(&["query", path, "INSERT (:Person {name: 'Gus'})"]);
    grafeo(&["backup", "incremental", path, "-o", backups_arg]);
    let manifest = GrafeoDB::read_backup_manifest(&backups).unwrap().unwrap();
    let last = manifest
        .segments
        .last()
        .unwrap()
        .end_epoch
        .as_u64()
        .to_string();
    let restored = dir.path().join("restored.grafeo");
    grafeo(&[
        "backup",
        "restore-to-epoch",
        backups_arg,
        "--epoch",
        &last,
        "-o",
        restored.to_str().unwrap(),
    ]);
    assert_eq!(names(&restored), strings(&["Alix", "Gus"]));
}

/// #744 through the CLI: `grafeo backup restore-to-epoch` checks the full backup's checksum, as it
/// checks an incremental one's. A flipped byte in the full backup fails the command, says the file is
/// damaged and names it, and writes no database; the intact chain restores.
#[test]
fn a_damaged_full_backup_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("people.grafeo");
    let backups = dir.path().join("backups");
    let (path, backups_arg) = (db.to_str().unwrap(), backups.to_str().unwrap());
    grafeo(&["init", path]);
    grafeo(&["query", path, "INSERT (:Person {name: 'Alix'})"]);
    grafeo(&["backup", "full", path, "-o", backups_arg]);
    let epoch = latest_full_epoch(&backups);
    let full = GrafeoDB::read_backup_manifest(&backups)
        .unwrap()
        .unwrap()
        .latest_full()
        .unwrap()
        .filename
        .clone();
    let temp = tempfile::tempdir().unwrap();
    let restore = |out: &Path| {
        crate::grafeo_command(temp.path())
            .args([
                "backup",
                "restore-to-epoch",
                backups_arg,
                "--epoch",
                &epoch,
                "-o",
                out.to_str().unwrap(),
            ])
            .output()
            .expect("run grafeo")
    };
    let intact = dir.path().join("intact.grafeo");
    assert!(restore(&intact).status.success());
    assert_eq!(names(&intact), strings(&["Alix"]));

    let file = backups.join(&full);
    let mut bytes = std::fs::read(&file).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 0x5A;
    std::fs::write(&file, bytes).unwrap();
    let damaged = dir.path().join("damaged.grafeo");
    let output = restore(&damaged);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "the restore failed: {stderr}");
    assert!(
        stderr.contains("damaged") && stderr.contains(&full),
        "it says the file is damaged and names it: {stderr}"
    );
    assert!(!damaged.exists(), "no database written");
}

/// `grafeo validate` reads the whole file: a flipped byte in a property value fails the command,
/// which names the file as damaged and never calls it valid, in every output format. The sound file
/// is valid.
#[test]
fn a_damaged_property_is_not_valid() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("repositories.grafeo");
    let path = file.to_str().unwrap();
    grafeo(&["init", path]);
    // The damaged name is neither the first nor the last, so no summary of the column has it.
    grafeo(&[
        "query",
        path,
        "INSERT (:Repository {name: 'Anton'}), (:Repository {name: 'Middle-Out'}), \
         (:Repository {name: 'Nucleus'})",
    ]);
    let temp = tempfile::tempdir().unwrap();
    let validate = |format: &str| {
        crate::grafeo_command(temp.path())
            .args(["--format", format, "validate", path])
            .output()
            .expect("run grafeo")
    };
    let formats = ["table", "json", "csv"];
    for format in formats {
        assert!(validate(format).status.success(), "{format}: a sound file");
    }

    let mut bytes = std::fs::read(&file).unwrap();
    let name = b"Middle-Out";
    let places: Vec<usize> = (0..bytes.len() - name.len())
        .filter(|&at| bytes[at..].starts_with(name))
        .collect();
    assert!(!places.is_empty(), "the file holds the name as it reads");
    for at in places {
        bytes[at] ^= 0x5A;
    }
    std::fs::write(&file, bytes).unwrap();
    for format in formats {
        let output = validate(format);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{format}: {stdout}{stderr}");
        assert!(
            !stdout.contains("is valid") && !stdout.contains("\"valid\": true"),
            "{format}: {stdout}"
        );
        assert!(
            stderr.contains("GRAFEO-S002") && stderr.contains("repositories.grafeo"),
            "{format}: {stderr}"
        );
    }
}

/// `grafeo validate` on a file whose counts, value ranges and list lengths are damaged: the data is
/// whole, so the file is valid, and each output format has the warning, also with `--quiet`.
#[test]
fn damaged_statistics_are_a_warning_of_validate() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("repositories.grafeo");
    let path = file.to_str().unwrap();
    grafeo(&["init", path]);
    grafeo(&["query", path, "INSERT (:Repository {name: 'Nucleus'})"]);
    let db = GrafeoDB::open_read_only(&file).unwrap();
    #[expect(deprecated, reason = "the chunks are the manager's alone")]
    let manager = db.file_manager().expect("a database with a file");
    let streams: Vec<u64> = manager
        .read_image(|image| {
            let rows = image
                .section_source(SectionType::LpgStore)
                .expect("the section of the rows");
            let chunks = rows.chunks().iter().enumerate();
            Ok(chunks
                .filter(|(_, chunk)| chunk.kind == ChunkKind::Stream)
                .map(|(at, _)| rows.place(at).expect("a chunk of the file").offset)
                .collect())
        })
        .unwrap();
    drop(manager);
    db.close().unwrap();
    assert_eq!(streams.len(), 3, "the counts, the ranges and the lists");
    let mut bytes = std::fs::read(&file).unwrap();
    for offset in streams {
        bytes[usize::try_from(offset).unwrap()] ^= 0x5A;
    }
    std::fs::write(&file, bytes).unwrap();

    for format in ["table", "json", "csv"] {
        let out = grafeo(&["--format", format, "--quiet", "validate", path]);
        assert_eq!(
            out.matches("DAMAGED_STATISTICS").count(),
            1,
            "{format}: {out}"
        );
        match format {
            "table" => assert!(out.contains("Database is valid"), "{out}"),
            "json" => assert!(out.contains("\"valid\": true"), "{out}"),
            _ => assert!(!out.contains("\nerror,"), "{out}"),
        }
    }
}

/// `--format json` prints each row as an object of JSON values, its keys in
/// the order of the columns: numbers, booleans and null as themselves,
/// strings without the quotes of their display text, lists as arrays, a
/// date as its text.
#[test]
fn json_output_keeps_value_types_and_column_order() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("people.grafeo");
    let path = db.to_str().unwrap();
    grafeo(&["init", path]);
    grafeo(&[
        "query",
        path,
        "INSERT (:Person {name: 'Alix', age: 30, score: 1.5, active: true, \
         tags: ['canals', 'bridges'], born: DATE '1988-03-19'})",
    ]);
    let query = "MATCH (p:Person) RETURN p.name AS name, p.age AS age, p.score AS score, \
                 p.active AS active, p.tags AS tags, p.born AS born, p.missing AS missing";
    let out = grafeo(&["--format", "json", "query", path, query]);
    let rows: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(
        rows,
        serde_json::json!([{
            "name": "Alix",
            "age": 30,
            "score": 1.5,
            "active": true,
            "tags": ["canals", "bridges"],
            "born": "1988-03-19",
            "missing": null
        }])
    );
    let at = |key: &str| out.find(&format!("\"{key}\"")).unwrap();
    assert!(
        at("name") < at("age") && at("age") < at("score") && at("born") < at("missing"),
        "the keys follow the columns: {out}"
    );
}

/// `--format csv` writes each value as its text: a string as it is, quoted
/// only when it holds a comma or a quote, and a date as its value.
#[test]
fn csv_output_writes_values_as_their_text() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("people.grafeo");
    let path = db.to_str().unwrap();
    grafeo(&["init", path]);
    grafeo(&[
        "query",
        path,
        "INSERT (:Person {name: 'Alix', age: 30, born: DATE '1988-03-19'}), \
         (:Person {name: 'Gus, Jr.', age: 25, born: DATE '1999-12-31'})",
    ]);
    let out = grafeo(&[
        "--format",
        "csv",
        "query",
        path,
        "MATCH (p:Person) RETURN p.name AS name, p.age AS age, p.born AS born ORDER BY age",
    ]);
    assert_eq!(
        out.replace("\r\n", "\n"),
        "name,age,born\n\"Gus, Jr.\",25,1999-12-31\nAlix,30,1988-03-19\n"
    );
}

/// `grafeo index list` names an index as `CREATE INDEX` named it, as
/// `SHOW INDEXES` does.
#[test]
fn index_list_shows_the_name_the_index_was_created_with() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("people.grafeo");
    let path = db.to_str().unwrap();
    grafeo(&["init", path]);
    grafeo(&["query", path, "INSERT (:Person {name: 'Alix'})"]);
    grafeo(&[
        "query",
        path,
        "CREATE INDEX person_name FOR (p:Person) ON (p.name)",
    ]);
    let out = grafeo(&["--format", "json", "index", "list", path]);
    let indexes: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(indexes[0]["name"], "person_name", "{out}");
    assert_eq!(indexes[0]["target"], "Person:name", "{out}");
    assert_eq!(indexes.as_array().unwrap().len(), 1, "{out}");
}

/// Runs the `grafeo` binary with `args`: its standard output and standard
/// error, after checking that it succeeded.
fn grafeo_streams(args: &[&str]) -> (String, String) {
    let temp = tempfile::tempdir().unwrap();
    let output = crate::grafeo_command(temp.path())
        .args(args)
        .output()
        .expect("run grafeo");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "grafeo {args:?} failed: {stderr}");
    (String::from_utf8(output.stdout).unwrap(), stderr)
}

/// `stdout` as JSON, failing the test with the command and its output.
fn parsed(args: &[&str], stdout: &str) -> serde_json::Value {
    serde_json::from_str(stdout)
        .unwrap_or_else(|error| panic!("grafeo {args:?} printed no JSON ({error}): {stdout:?}"))
}

/// With `--format json` every command prints JSON on stdout and nothing
/// else, the status lines of the commands that act go to stderr, and `-q`
/// removes those lines and keeps the results.
#[test]
fn every_command_prints_json_on_stdout_with_status_on_stderr() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("people.grafeo");
    let backups = dir.path().join("backups");
    let csv = dir.path().join("people.csv");
    let jsonl = dir.path().join("people.jsonl");
    let dump = dir.path().join("dump.jsonl");
    let copy = dir.path().join("copy.grafeo");
    let restored = dir.path().join("restored.grafeo");
    let loaded = dir.path().join("loaded.grafeo");
    std::fs::write(&csv, "name\nMia\n").unwrap();
    std::fs::write(&jsonl, "{\"name\": \"Butch\"}\n").unwrap();
    let p = |path: &Path| path.to_str().unwrap().to_string();
    let (path, backups_arg) = (p(&db), p(&backups));

    // Each command, with what its JSON must hold (`None`: any JSON value).
    let mut commands: Vec<(Vec<String>, Option<serde_json::Value>)> = vec![
        (vec!["init".into(), path.clone()], None),
        (
            vec![
                "query".into(),
                path.clone(),
                "INSERT (:Person {name: 'Alix'})".into(),
            ],
            Some(serde_json::json!([])),
        ),
        (
            vec![
                "query".into(),
                path.clone(),
                "MATCH (p:Person) RETURN p.name AS name".into(),
            ],
            Some(serde_json::json!([{"name": "Alix"}])),
        ),
        (vec!["info".into(), path.clone()], None),
        (vec!["stats".into(), path.clone()], None),
        (vec!["schema".into(), path.clone()], None),
        (vec!["validate".into(), path.clone()], None),
        (
            vec!["index".into(), "list".into(), path.clone()],
            Some(serde_json::json!([])),
        ),
        (vec!["index".into(), "stats".into(), path.clone()], None),
        (vec!["wal".into(), "status".into(), path.clone()], None),
        (
            vec!["wal".into(), "checkpoint".into(), path.clone()],
            Some(serde_json::json!({"database": path.clone(), "checkpointed": true})),
        ),
        (
            vec![
                "import".into(),
                "csv".into(),
                p(&csv),
                "--path".into(),
                path.clone(),
                "--label".into(),
                "Person".into(),
            ],
            Some(
                serde_json::json!({"file": p(&csv), "database": path.clone(), "label": "Person", "nodes": 1}),
            ),
        ),
        (
            vec![
                "import".into(),
                "jsonl".into(),
                p(&jsonl),
                "--path".into(),
                path.clone(),
                "--label".into(),
                "Person".into(),
            ],
            Some(
                serde_json::json!({"file": p(&jsonl), "database": path.clone(), "label": "Person", "nodes": 1}),
            ),
        ),
        (
            vec![
                "backup".into(),
                "full".into(),
                path.clone(),
                "-o".into(),
                backups_arg.clone(),
            ],
            None,
        ),
        (
            vec![
                "query".into(),
                path.clone(),
                "INSERT (:Person {name: 'Gus'})".into(),
            ],
            None,
        ),
        (
            vec![
                "backup".into(),
                "incremental".into(),
                path.clone(),
                "-o".into(),
                backups_arg.clone(),
            ],
            None,
        ),
        (
            vec!["backup".into(), "status".into(), backups_arg.clone()],
            None,
        ),
        (
            vec![
                "backup".into(),
                "create".into(),
                path.clone(),
                "-o".into(),
                p(&copy),
            ],
            Some(serde_json::json!({"database": path.clone(), "backup": p(&copy)})),
        ),
        (
            vec![
                "data".into(),
                "dump".into(),
                path.clone(),
                "-o".into(),
                p(&dump),
            ],
            Some(serde_json::json!({"output": p(&dump), "nodes": 4, "edges": 0})),
        ),
        (
            vec!["data".into(), "load".into(), p(&dump), p(&loaded)],
            Some(serde_json::json!({"database": p(&loaded), "nodes": 4, "edges": 0})),
        ),
        (
            vec!["compact".into(), path.clone(), "--dry-run".into()],
            None,
        ),
    ];
    let restore = vec!["backup".into(), "restore".into(), p(&copy), p(&restored)];
    commands.push((
        restore,
        Some(serde_json::json!({"backup": p(&copy), "database": p(&restored)})),
    ));

    for (args, expected) in &commands {
        let mut full: Vec<&str> = vec!["--format", "json"];
        full.extend(args.iter().map(String::as_str));
        let (stdout, _) = grafeo_streams(&full);
        let value = parsed(&full, &stdout);
        if let Some(expected) = expected {
            assert_eq!(&value, expected, "grafeo {full:?}");
        }
    }

    // The backup records, and a restore to the incremental's epoch.
    let (stdout, stderr) = grafeo_streams(&["--format", "json", "backup", "status", &backups_arg]);
    let status = parsed(&["backup", "status"], &stdout);
    assert_eq!(status["segments"][0]["kind"], "full", "{status}");
    assert_eq!(status["segments"][1]["kind"], "incremental", "{status}");
    assert_eq!(stderr, "", "backup status prints no status line");
    let epoch = status["segments"][1]["end_epoch"]
        .as_u64()
        .unwrap()
        .to_string();
    let (stdout, stderr) = grafeo_streams(&[
        "--format",
        "json",
        "backup",
        "restore-to-epoch",
        &backups_arg,
        "--epoch",
        &epoch,
        "-o",
        &p(&dir.path().join("at-epoch.grafeo")),
    ]);
    assert_eq!(
        parsed(&["backup", "restore-to-epoch"], &stdout)["epoch"],
        epoch.parse::<u64>().unwrap()
    );
    assert!(
        stderr.contains(&format!("Database restored to epoch {epoch}")),
        "the status line goes to stderr: {stderr:?}"
    );

    // -q keeps the results and drops the status lines.
    let (stdout, stderr) = grafeo_streams(&[
        "--format",
        "json",
        "-q",
        "query",
        &path,
        "MATCH (p:Person) RETURN p.name AS name ORDER BY name",
    ]);
    assert_eq!(
        parsed(&["-q", "query"], &stdout),
        serde_json::json!([
            {"name": "Alix"},
            {"name": "Butch"},
            {"name": "Gus"},
            {"name": "Mia"}
        ])
    );
    assert_eq!(stderr, "");
    let (stdout, stderr) = grafeo_streams(&[
        "--format",
        "json",
        "-q",
        "backup",
        "full",
        &path,
        "-o",
        &backups_arg,
    ]);
    assert_eq!(parsed(&["-q", "backup", "full"], &stdout)["kind"], "full");
    assert_eq!(stderr, "", "-q drops the status lines");
    let (stdout, stderr) = grafeo_streams(&["--format", "json", "-q", "info", &path]);
    assert!(parsed(&["-q", "info"], &stdout).is_object());
    assert_eq!(stderr, "");
}

/// In a table the results go to stdout and the row count to stderr; `-q`
/// keeps the table and drops the count.
#[test]
fn a_table_keeps_results_on_stdout_and_the_row_count_on_stderr() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("people.grafeo");
    let path = db.to_str().unwrap();
    grafeo(&["init", path]);
    grafeo(&["query", path, "INSERT (:Person {name: 'Alix'})"]);
    let query = "MATCH (p:Person) RETURN p.name AS name";
    let (stdout, stderr) = grafeo_streams(&["--format", "table", "query", path, query]);
    assert!(stdout.contains("Alix"), "{stdout}");
    assert!(!stdout.contains("1 row"), "{stdout}");
    assert!(stderr.contains("1 row"), "{stderr}");
    let (stdout, stderr) = grafeo_streams(&["--format", "table", "-q", "query", path, query]);
    assert!(stdout.contains("Alix"), "{stdout}");
    assert_eq!(stderr, "");
}

/// An error names what failed and why: the whole chain of causes, not only
/// the outermost context.
#[test]
fn an_error_shows_its_cause() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("broken.grafeo");
    std::fs::write(&file, "text, not a database, long enough for a header").unwrap();
    let temp = tempfile::tempdir().unwrap();
    let output = crate::grafeo_command(temp.path())
        .args(["info", file.to_str().unwrap()])
        .output()
        .expect("run grafeo");
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("Failed to open database at") && stderr.contains("not a Grafeo database"),
        "{stderr}"
    );
}

/// The two Arrow IPC streams of an Arrow dump (nodes, then edges), each after
/// its length as four little-endian bytes: per stream, its column names and
/// each column's values as the `Debug` text of the array.
#[cfg(feature = "arrow-export")]
fn arrow_dump(file: &Path) -> Vec<Vec<(String, String)>> {
    let bytes = std::fs::read(file).unwrap();
    let mut rest = bytes.as_slice();
    let mut streams = Vec::new();
    while !rest.is_empty() {
        let (length, tail) = rest.split_at(4);
        let length = usize::try_from(u32::from_le_bytes(length.try_into().unwrap())).unwrap();
        let (stream, tail) = tail.split_at(length);
        rest = tail;
        let reader = arrow_ipc::reader::StreamReader::try_new(stream, None).unwrap();
        let mut columns = Vec::new();
        for batch in reader {
            let batch = batch.unwrap();
            for (field, column) in batch.schema().fields().iter().zip(batch.columns()) {
                columns.push((field.name().clone(), format!("{column:?}")));
            }
        }
        streams.push(columns);
    }
    streams
}

/// #254 through the CLI: `grafeo data dump --export-format arrow` writes each
/// structural column once, with the node's and edge's own ids and ends, and
/// keeps a property named like one without the underscore (`id`, `source`);
/// a property named like a structural column (`_id`, `_source`) is left out
/// rather than repeating the column.
#[cfg(feature = "arrow-export")]
#[test]
fn an_arrow_dump_keeps_each_structural_column_once() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("graph.grafeo");
    let (alix, gus) = {
        let db = GrafeoDB::open(&db_path).unwrap();
        let alix = db
            .create_node_with_props(
                &["Person"],
                [
                    ("name", Value::from("Alix")),
                    ("id", Value::from("custom")),
                    ("_id", Value::Int64(999)),
                ],
            )
            .unwrap();
        let gus = db
            .create_node_with_props(&["Person"], [("name", Value::from("Gus"))])
            .unwrap();
        db.create_edge_with_props(
            alix,
            gus,
            "CALLS",
            [
                ("source", Value::from("jdt")),
                ("_source", Value::Int64(999)),
                ("weight", Value::Float64(0.5)),
            ],
        )
        .unwrap();
        db.close().unwrap();
        (alix.as_u64(), gus.as_u64())
    };
    let out = dir.path().join("graph.arrow");
    grafeo(&[
        "data",
        "dump",
        db_path.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
        "--export-format",
        "arrow",
    ]);

    let streams = arrow_dump(&out);
    assert_eq!(streams.len(), 2, "a node stream and an edge stream");
    let names = |stream: &[(String, String)]| -> Vec<String> {
        stream.iter().map(|(name, _)| name.clone()).collect()
    };
    let column = |stream: &[(String, String)], name: &str| -> String {
        stream
            .iter()
            .find(|(column, _)| column == name)
            .unwrap_or_else(|| panic!("no column {name}"))
            .1
            .clone()
    };
    let (nodes, edges) = (&streams[0], &streams[1]);
    assert_eq!(names(nodes), ["_id", "_labels", "id", "name"]);
    assert_eq!(
        names(edges),
        ["_id", "_source", "_target", "_type", "source", "weight"]
    );
    // Each column holds the entities' own values, the structural ones their
    // ids and ends, never the 999 of a property named like them.
    let (alix, gus) = (alix.to_string(), gus.to_string());
    assert_eq!(values(&column(nodes, "_id")), [alix.as_str(), gus.as_str()]);
    assert_eq!(values(&column(nodes, "id")), ["\"custom\"", "null"]);
    assert_eq!(values(&column(nodes, "name")), ["\"Alix\"", "\"Gus\""]);
    assert_eq!(values(&column(edges, "_source")), [alix.as_str()]);
    assert_eq!(values(&column(edges, "_target")), [gus.as_str()]);
    assert_eq!(values(&column(edges, "_type")), ["\"CALLS\""]);
    assert_eq!(values(&column(edges, "source")), ["\"jdt\""]);
    assert_eq!(values(&column(edges, "weight")), ["0.5"]);
}

/// The values of a flat array's `Debug` text, which lists them one per line
/// inside brackets, indented and each with a trailing comma.
#[cfg(feature = "arrow-export")]
fn values(debug: &str) -> Vec<&str> {
    debug
        .lines()
        .filter(|line| line.starts_with("  "))
        .map(|line| line.trim().trim_end_matches(','))
        .collect()
}
