//! A failed open writes nothing (#846): once the open has built its handle, an error of any later
//! step drops the handle without closing it, so the file keeps its bytes and the WAL stays, and
//! the next open reads everything, a stored procedure only the WAL holds included.
//!
//! The steps after the handle is built, each ending in a `?`: retiring a sidecar WAL the open does
//! not continue, opening the WAL, folding in the embeddings an older build spilled, refusing a
//! stored procedure the configuration registers a procedure in place of, following the change
//! feed's cursor, and the open's own checkpoints (an RDF upgrade, a new file's configuration).
//! The refusal fails with its real cause; the others fail by injection after their own work
//! (`testing-statement-injection`). A new step joins this list and the test's.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main failed_open_writes_nothing::
//! ```

#![cfg(all(feature = "gql", feature = "grafeo-file", feature = "wal"))]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use grafeo_common::testing::child_process;
use grafeo_common::types::Value;
use grafeo_common::utils::error::Result;
use grafeo_engine::procedures::{
    AlgorithmResult, ExternalAccess, GraphAccess, ParameterDef, Prepared, Procedure,
    ProcedureContext,
};
use grafeo_engine::{Config, GrafeoDB};

const PATH_VAR: &str = "GRAFEO_FAILED_OPEN_PATH";

/// `myapp.labels`, a name the database also holds a stored procedure under.
struct Labels;

impl Procedure for Labels {
    fn name(&self) -> &str {
        "myapp.labels"
    }

    fn description(&self) -> &str {
        "A procedure of the tests"
    }

    fn parameters(&self) -> &[ParameterDef] {
        &[]
    }

    fn external_access(&self) -> ExternalAccess {
        ExternalAccess::None
    }

    fn graph_access(&self) -> GraphAccess {
        GraphAccess::Reads
    }

    fn output_columns(&self) -> Vec<String> {
        vec!["label".to_string()]
    }

    fn compute(&self, _ctx: &ProcedureContext<'_>, _params: &Prepared) -> Result<AlgorithmResult> {
        Ok(AlgorithmResult::new(self.output_columns()))
    }
}

fn sidecar(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.wal", path.display()))
}

/// A database whose writer stopped without closing it: its node and its stored procedure are in
/// the WAL only.
fn left_with_a_wal(dir: &tempfile::TempDir) -> PathBuf {
    let path = dir.path().join("lisbon.grafeo");
    let output = child_process::output(
        grafeo_common::child_test!("write_then_stop_child").env(PATH_VAR, &path),
    )
    .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("written"), "the child: {stdout}");
    assert!(
        sidecar(&path).exists(),
        "a writer that stops leaves its WAL"
    );
    path
}

/// Child-process entry for the tests below; a no-op when run directly. It exits without dropping
/// the database, so nothing closes it.
#[test]
fn write_then_stop_child() {
    let Ok(path) = std::env::var(PATH_VAR) else {
        return;
    };
    let db = GrafeoDB::open(&path).unwrap();
    db.execute("INSERT (:Person {name: 'Shosanna'})").unwrap();
    db.execute(
        "CREATE PROCEDURE `myapp.labels`() RETURNS (label STRING) AS { RETURN 'stored' AS label }",
    )
    .unwrap();
    println!("written");
    std::mem::forget(db);
}

/// The failed open left the file as it was and the WAL in place, and an open without the cause
/// reads the node and the stored procedure.
fn assert_wrote_nothing(path: &Path, before: &[u8], what: &str) {
    assert!(
        std::fs::read(path).unwrap() == before,
        "{what}: the file keeps its bytes"
    );
    assert!(sidecar(path).exists(), "{what}: the WAL stays");
    let db = GrafeoDB::open(path).unwrap();
    let rows = |query: &str| db.execute(query).unwrap().rows().to_vec();
    assert_eq!(
        rows("MATCH (p:Person) RETURN p.name"),
        vec![vec![Value::from("Shosanna")]],
        "{what}"
    );
    assert_eq!(
        rows("CALL myapp.labels() YIELD label RETURN label"),
        vec![vec![Value::from("stored")]],
        "{what}"
    );
    db.close().unwrap();
}

#[test]
fn an_open_refused_for_a_registered_procedure_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = left_with_a_wal(&dir);
    let before = std::fs::read(&path).unwrap();
    let error = GrafeoDB::with_config(Config::persistent(&path).with_procedure(Arc::new(Labels)))
        .err()
        .expect("the open with the registration fails")
        .to_string();
    assert!(error.contains("stored procedure 'myapp.labels'"), "{error}");
    assert_wrote_nothing(&path, &before, "refused");
}

#[cfg(feature = "testing-statement-injection")]
#[test]
fn an_open_that_fails_after_any_step_writes_nothing() {
    use grafeo_common::testing::statement_failure::with_open_step_failure;

    for step in [
        "open:sidecar_retired",
        "open:wal_opened",
        "open:legacy_spill_folded",
        "open:cdc_cursor_followed",
        "open:checkpointed",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = left_with_a_wal(&dir);
        let before = std::fs::read(&path).unwrap();
        let error = with_open_step_failure(step, || GrafeoDB::open(&path))
            .err()
            .unwrap_or_else(|| panic!("{step}: the open fails"))
            .to_string();
        assert!(error.contains(step), "{step}: {error}");
        assert_wrote_nothing(&path, &before, step);
    }
}
