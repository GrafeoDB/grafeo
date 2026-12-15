//! Procedures registered on a database's configuration (#802): `Config::with_procedure` adds a
//! procedure of one's own, called by its whole name (`CALL myapp.labels()`) beside the built-in
//! ones, in every query language.
//!
//! The oracle: `myapp.labels`, registered here, answers as `grafeo.labels` does, which it
//! delegates to; a call of it goes through the checks a built-in one does, and fails as a
//! built-in fails. Each test is a case of the issue's table, numbered as there.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main registered_procedures::
//! ```

#![cfg(feature = "gql")]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use grafeo_common::types::Value;
use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind, Result};
use grafeo_common::utils::gqlstatus::GqlStatus;
use grafeo_engine::procedures::{
    AlgorithmResult, BuiltinProcedures, ExternalAccess, GraphAccess, ParameterDef, Prepared,
    Procedure, ProcedureContext, Ticker,
};
use grafeo_engine::{Config, GrafeoDB};

/// What a registered procedure does when it runs.
#[derive(Clone)]
enum Work {
    /// Answers as the built-in procedure it wraps.
    Delegate,
    /// Answers with columns other than those it declares.
    OtherColumns,
    /// Answers with a row of one value too few.
    ShortRow,
    /// Fails with an error of this kind.
    Fails(QueryErrorKind),
    /// Panics.
    Panics,
    /// Polls a ticker for this many units of work, then answers as it delegates.
    Polls(usize),
    /// Answers with this many rows of a long string.
    Rows(usize),
    /// Waits at the barrier twice (the call has started; a commit was made), then answers.
    Waits(Arc<Barrier>),
}

/// A procedure of one's own: `name`, with the parameters, the columns and the answers of the
/// built-in procedure `inner` (by default `grafeo.labels`).
struct Registered {
    name: &'static str,
    inner: Arc<dyn Procedure>,
    graph: GraphAccess,
    external: ExternalAccess,
    work: Work,
    /// How many times it ran.
    runs: Arc<AtomicUsize>,
}

impl Registered {
    fn new(name: &'static str) -> Self {
        Self::wrapping(name, &["grafeo", "labels"])
    }

    /// A procedure named `name` with the parameters, columns and answers of the built-in
    /// procedure `builtin` (its name's parts).
    fn wrapping(name: &'static str, builtin: &[&str]) -> Self {
        let parts: Vec<String> = builtin.iter().map(|part| (*part).to_string()).collect();
        Self {
            name,
            inner: BuiltinProcedures::new()
                .get(&parts)
                .unwrap_or_else(|| panic!("no built-in {builtin:?}")),
            graph: GraphAccess::Reads,
            external: ExternalAccess::None,
            work: Work::Delegate,
            runs: Arc::default(),
        }
    }

    fn with_work(mut self, work: Work) -> Self {
        self.work = work;
        self
    }

    fn arc(self) -> Arc<dyn Procedure> {
        Arc::new(self)
    }
}

impl Procedure for Registered {
    fn name(&self) -> &str {
        self.name
    }

    fn description(&self) -> &str {
        "A procedure of the tests"
    }

    fn parameters(&self) -> &[ParameterDef] {
        self.inner.parameters()
    }

    fn external_access(&self) -> ExternalAccess {
        self.external
    }

    fn graph_access(&self) -> GraphAccess {
        self.graph
    }

    fn output_columns(&self) -> Vec<String> {
        self.inner.output_columns()
    }

    fn compute(&self, ctx: &ProcedureContext<'_>, params: &Prepared) -> Result<AlgorithmResult> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        match &self.work {
            Work::Delegate => self.inner.compute(ctx, params),
            Work::OtherColumns => {
                let mut result = AlgorithmResult::new(vec!["name".into()]);
                result.add_row(vec![Value::from("Person")]);
                Ok(result)
            }
            Work::ShortRow => {
                let mut result = AlgorithmResult::new(self.output_columns());
                result.add_row(Vec::new());
                Ok(result)
            }
            Work::Fails(kind) => Err(Error::from(QueryError::new(
                *kind,
                "the procedure of the tests failed",
            ))),
            Work::Panics => panic!("the procedure of the tests panicked"),
            Work::Polls(units) => {
                let mut ticker = Ticker::new();
                for _ in 0..*units {
                    ticker.tick()?;
                }
                self.inner.compute(ctx, params)
            }
            Work::Rows(rows) => {
                let mut result = AlgorithmResult::new(self.output_columns());
                for _ in 0..*rows {
                    result.add_row(vec![Value::from("x".repeat(64).as_str())]);
                }
                Ok(result)
            }
            Work::Waits(barrier) => {
                barrier.wait();
                barrier.wait();
                self.inner.compute(ctx, params)
            }
        }
    }
}

/// A database with `procedures` registered.
fn with(procedures: impl IntoIterator<Item = Arc<dyn Procedure>>) -> GrafeoDB {
    let config = procedures
        .into_iter()
        .fold(Config::in_memory(), Config::with_procedure);
    GrafeoDB::with_config(config).expect("the registrations are valid")
}

/// A database with `myapp.labels` registered, holding a Person and a City.
fn people() -> GrafeoDB {
    let db = with([Registered::new("myapp.labels").arc()]);
    db.execute("INSERT (:Person {name: 'Alix'}), (:City {name: 'Amsterdam'})")
        .unwrap();
    db
}

/// The rows of `result`, as text: a string as it is, without quotes.
fn rows(result: Result<grafeo_engine::database::QueryResult>) -> Result<Vec<Vec<String>>> {
    let text = |value: &Value| match value {
        Value::String(text) => text.to_string(),
        other => other.to_string(),
    };
    result.map(|result| {
        result
            .rows()
            .iter()
            .map(|row| row.iter().map(text).collect())
            .collect()
    })
}

/// The error of the open of a database with `procedure` registered.
fn refused_open(procedure: Arc<dyn Procedure>) -> String {
    match GrafeoDB::with_config(Config::in_memory().with_procedure(procedure)) {
        Ok(_) => panic!("the open passed"),
        Err(error) => error.to_string(),
    }
}

/// The GQLSTATUS of `error`.
fn status(error: &Error) -> String {
    GqlStatus::from(error).as_str().to_string()
}

/// 1: `CALL myapp.labels()` answers as `grafeo.labels`, with and without YIELD, in GQL, in
/// Cypher (backticked and unquoted) and in SQL/PGQ.
#[test]
fn a_registered_procedure_answers_as_its_oracle_in_every_language() {
    let db = people();
    let session = db.session();
    let mut calls: Vec<(&str, &str, &str)> = vec![
        ("gql", "CALL myapp.labels()", "CALL grafeo.labels()"),
        (
            "gql",
            "CALL myapp.labels() YIELD label RETURN label ORDER BY label",
            "CALL grafeo.labels() YIELD label RETURN label ORDER BY label",
        ),
    ];
    #[cfg(feature = "cypher")]
    calls.extend([
        ("cypher", "CALL myapp.labels()", "CALL grafeo.labels()"),
        ("cypher", "CALL `myapp.labels`()", "CALL grafeo.labels()"),
        (
            "cypher",
            "CALL myapp.labels() YIELD label RETURN label ORDER BY label",
            "CALL grafeo.labels() YIELD label RETURN label ORDER BY label",
        ),
        (
            "cypher",
            "CALL `myapp.labels`() YIELD label RETURN label ORDER BY label",
            "CALL grafeo.labels() YIELD label RETURN label ORDER BY label",
        ),
    ]);
    #[cfg(feature = "sql-pgq")]
    calls.extend([
        ("sql", "CALL myapp.labels()", "CALL grafeo.labels()"),
        (
            "sql",
            "CALL myapp.labels() YIELD label",
            "CALL grafeo.labels() YIELD label",
        ),
    ]);
    for (language, call, oracle) in calls {
        let run = |query: &str| match language {
            #[cfg(feature = "cypher")]
            "cypher" => session.execute_cypher(query),
            #[cfg(feature = "sql-pgq")]
            "sql" => session.execute_sql(query),
            _ => session.execute(query),
        };
        let got = rows(run(call)).unwrap_or_else(|error| panic!("{language}: {call}: {error}"));
        assert_eq!(got, rows(run(oracle)).unwrap(), "{language}: {call}");
        assert_eq!(got.len(), 2, "{language}: {call}");
    }
}

/// 2: a name without a namespace, or in a built-in namespace in any case, fails the open,
/// naming the rule.
#[test]
fn a_name_in_a_reserved_namespace_or_without_one_fails_the_open() {
    let error = refused_open(Registered::new("labels").arc());
    assert!(
        error.contains("'labels'") && error.contains("namespace"),
        "{error}"
    );
    for name in ["grafeo.x", "GRAFEO.x", "db.x", "Db.x", "search.x"] {
        let error = refused_open(Registered::new(name).arc());
        assert!(
            error.contains(&format!("'{name}'")) && error.contains("reserved"),
            "{name}: {error}"
        );
    }
}

/// 3: `search.text` is reserved in every build, also one without `text-index` (the facade's
/// `edge` profile test runs it there).
#[test]
fn search_is_reserved_in_every_build() {
    let error = refused_open(Registered::new("search.text").arc());
    assert!(error.contains("reserved"), "{error}");
}

/// 4: a part of the name that is no identifier fails the open.
#[test]
fn a_part_that_is_no_identifier_fails_the_open() {
    for name in ["myapp..x", ".x", "x.", "my-app.x", "1app.x"] {
        let error = refused_open(Registered::new(name).arc());
        assert!(
            error.contains(&format!("'{name}'")) && error.contains("identifier"),
            "{name}: {error}"
        );
    }
}

/// 5: a name registered twice, or two that differ only in case, fail the open.
#[test]
fn a_name_registered_twice_or_in_another_case_fails_the_open() {
    for second in ["myapp.labels", "MyApp.Labels"] {
        let config = Config::in_memory()
            .with_procedure(Registered::new("myapp.labels").arc())
            .with_procedure(Registered::new(second).arc());
        let error = GrafeoDB::with_config(config)
            .err()
            .unwrap_or_else(|| panic!("{second}: the open passed"))
            .to_string();
        assert!(error.contains(&format!("'{second}'")), "{second}: {error}");
        let rule = if second == "myapp.labels" {
            "twice"
        } else {
            "only in case"
        };
        assert!(error.contains(rule), "{second}: {error}");
    }
}

/// 6: names match exactly: `MyApp.Labels` is an unknown procedure, with the listing hint.
#[test]
fn a_name_in_another_case_is_an_unknown_procedure() {
    let db = people();
    let error = db.execute("CALL MyApp.Labels()").unwrap_err();
    assert_eq!(status(&error), "42002", "{error}");
    assert!(
        error.to_string().contains("CALL grafeo.procedures()"),
        "{error}"
    );
}

/// 7: `CREATE PROCEDURE` of a registered name: it exists, `IF NOT EXISTS` does nothing, `OR
/// REPLACE` is refused, and inside a transaction it exists too.
#[test]
fn create_procedure_of_a_registered_name_is_refused() {
    let db = people();
    let body = "() RETURNS (label STRING) AS { RETURN 'stored' AS label }";
    let error = db
        .execute(&format!("CREATE PROCEDURE `myapp.labels`{body}"))
        .unwrap_err();
    assert!(error.to_string().contains("already exists"), "{error}");

    db.execute(&format!(
        "CREATE PROCEDURE IF NOT EXISTS `myapp.labels`{body}"
    ))
    .unwrap();
    let error = db
        .execute(&format!("CREATE OR REPLACE PROCEDURE `myapp.labels`{body}"))
        .unwrap_err();
    assert!(error.to_string().contains("registered"), "{error}");

    let mut session = db.session();
    session.begin_transaction().unwrap();
    let error = session
        .execute(&format!("CREATE PROCEDURE `myapp.labels`{body}"))
        .unwrap_err();
    assert!(error.to_string().contains("already exists"), "{error}");
    session.rollback().unwrap();

    // The registered procedure still answers.
    assert_eq!(
        rows(db.execute("CALL myapp.labels()")).unwrap(),
        rows(db.execute("CALL grafeo.labels()")).unwrap()
    );
}

/// 8: `DROP PROCEDURE` of a registered name is refused, naming it as registered.
#[test]
fn drop_procedure_of_a_registered_name_is_refused() {
    let db = people();
    for statement in [
        "DROP PROCEDURE `myapp.labels`",
        "DROP PROCEDURE IF EXISTS `myapp.labels`",
    ] {
        let error = db.execute(statement).unwrap_err();
        assert!(
            error.to_string().contains("'myapp.labels' is registered"),
            "{statement}: {error}"
        );
    }
    assert_eq!(rows(db.execute("CALL myapp.labels()")).unwrap().len(), 2);
}

/// 9: a file that holds a stored `myapp.labels` does not open with the registration, naming
/// both; without it, the stored one runs.
#[cfg(feature = "grafeo-file")]
#[test]
fn a_stored_procedure_of_a_registered_name_fails_the_open() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stored.grafeo");
    {
        let db = GrafeoDB::with_config(Config::persistent(&path)).unwrap();
        db.execute(
            "CREATE PROCEDURE `myapp.labels`() RETURNS (label STRING) AS { RETURN 'stored' AS \
             label }",
        )
        .unwrap();
        db.close().unwrap();
    }
    let error = GrafeoDB::with_config(
        Config::persistent(&path).with_procedure(Registered::new("myapp.labels").arc()),
    )
    .err()
    .expect("the open with the registration fails")
    .to_string();
    assert!(
        error.contains("stored procedure 'myapp.labels'")
            && error.contains("registers the procedure 'myapp.labels'"),
        "{error}"
    );

    let db = GrafeoDB::with_config(Config::persistent(&path)).unwrap();
    assert_eq!(
        rows(db.execute("CALL myapp.labels() YIELD label RETURN label")).unwrap(),
        vec![vec!["stored".to_string()]]
    );
    db.close().unwrap();
}

/// 10: a stored procedure whose body calls `myapp.labels()` answers as the oracle where it is
/// registered, and fails at the call where it is not.
#[test]
fn a_stored_body_calls_a_registered_procedure() {
    let create = "CREATE PROCEDURE `myapp.count_labels`() RETURNS (n INT64) AS { CALL \
                  myapp.labels() YIELD label RETURN count(label) AS n }";
    let db = people();
    db.execute(create).unwrap();
    assert_eq!(
        rows(db.execute("CALL myapp.count_labels() YIELD n RETURN n")).unwrap(),
        rows(db.execute("CALL grafeo.labels() YIELD label RETURN count(label) AS n")).unwrap()
    );

    let bare = GrafeoDB::new_in_memory();
    bare.execute(create).unwrap();
    let error = bare
        .execute("CALL myapp.count_labels() YIELD n RETURN n")
        .unwrap_err();
    assert_eq!(status(&error), "42002", "{error}");
    assert!(error.to_string().contains("myapp.labels"), "{error}");
}

/// 11: a procedure that declares it writes the graph fails the open.
#[test]
fn a_procedure_that_writes_fails_the_open() {
    let mut writes = Registered::new("myapp.writes");
    writes.graph = GraphAccess::Writes;
    let error = refused_open(writes.arc());
    assert!(
        error.contains("'myapp.writes'") && error.contains("writes the graph"),
        "{error}"
    );
}

/// 12: a procedure that reads outside the database is refused on a session without external
/// access, before planning: called directly, through a stored body, and under `EXPLAIN`.
#[test]
fn a_procedure_that_reaches_outside_is_refused_without_external_access() {
    use grafeo_engine::auth::{Identity, Role};

    let mut outside = Registered::new("myapp.fetch");
    outside.external = ExternalAccess::Reads;
    let runs = Arc::clone(&outside.runs);
    let db = with([outside.arc()]);
    db.execute(
        "CREATE PROCEDURE `myapp.through`() RETURNS (label STRING) AS { CALL myapp.fetch() \
         YIELD label RETURN label }",
    )
    .unwrap();
    let session = db.session_with_identity(Identity::new("deriva", [Role::ReadWrite]));
    for statement in [
        "CALL myapp.fetch()",
        "CALL myapp.through()",
        "EXPLAIN CALL myapp.fetch()",
    ] {
        let error = session.execute(statement).unwrap_err();
        assert_eq!(status(&error), "42501", "{statement}: {error}");
        assert_eq!(
            error.error_code().as_str(),
            "GRAFEO-Q008",
            "{statement}: {error}"
        );
    }
    assert_eq!(runs.load(Ordering::SeqCst), 0);
    // With external access it runs.
    db.session().execute("CALL myapp.fetch()").unwrap();
}

/// 13: a read-only session and a read-only transaction run it.
#[test]
fn a_read_only_session_and_transaction_run_it() {
    use grafeo_engine::auth::{Identity, Role};

    let db = people();
    let oracle = rows(db.execute("CALL grafeo.labels()")).unwrap();
    let reader = db.session_with_identity(Identity::new("reader", [Role::ReadOnly]));
    assert_eq!(rows(reader.execute("CALL myapp.labels()")).unwrap(), oracle);

    let session = db.session();
    session.execute("START TRANSACTION READ ONLY").unwrap();
    assert_eq!(
        rows(session.execute("CALL myapp.labels()")).unwrap(),
        oracle
    );
    session.execute("COMMIT").unwrap();
}

/// 14: arguments are checked as a built-in's with the same parameters: the error of each bad
/// call is the built-in's, its name aside.
#[cfg(feature = "algos")]
#[test]
fn arguments_fail_as_a_builtins_with_the_same_parameters() {
    let db = with([
        Registered::wrapping("myapp.bfs", &["grafeo", "bfs"]).arc(),
        Registered::wrapping("myapp.pagerank", &["grafeo", "pagerank"]).arc(),
    ]);
    db.execute("INSERT (:Person {name: 'Alix'})").unwrap();
    for (procedure, arguments) in [
        // A missing required argument, and one given null
        ("bfs", "()"),
        ("bfs", "(null)"),
        // A wrong type
        ("bfs", "('Alix')"),
        // Too many positional arguments
        ("bfs", "(0, 1, 2, 3, 4, 5, 6, 7)"),
        // Outside its domain
        ("pagerank", "({damping: 2.0})"),
        ("pagerank", "({tolerance: -1.0})"),
        // An unknown map key
        ("pagerank", "({dampingg: 0.5})"),
    ] {
        let builtin = db
            .execute(&format!("CALL grafeo.{procedure}{arguments}"))
            .unwrap_err();
        let registered = db
            .execute(&format!("CALL myapp.{procedure}{arguments}"))
            .unwrap_err();
        assert_eq!(
            status(&registered),
            status(&builtin),
            "{procedure}{arguments}: {registered} / {builtin}"
        );
        assert_eq!(
            registered.to_string().replace("myapp.", "grafeo."),
            builtin.to_string(),
            "{procedure}{arguments}"
        );
    }
}

/// 15: a YIELD of a column it does not have fails when the call is planned: it never runs.
#[test]
fn a_yield_of_an_unknown_column_fails_before_it_runs() {
    let procedure = Registered::new("myapp.labels");
    let runs = Arc::clone(&procedure.runs);
    let db = with([procedure.arc()]);
    let error = db
        .execute("CALL myapp.labels() YIELD name RETURN name")
        .unwrap_err();
    let builtin = db
        .execute("CALL grafeo.labels() YIELD name RETURN name")
        .unwrap_err();
    assert_eq!(status(&error), "42002", "{error}");
    assert_eq!(error.to_string(), builtin.to_string());
    assert_eq!(runs.load(Ordering::SeqCst), 0);
}

/// 16: a result of other columns, or with a row of another width, is a typed error, not a
/// panic.
#[test]
fn a_result_of_another_shape_is_an_error() {
    for (work, says) in [
        (Work::OtherColumns, "returned the columns (name)"),
        (Work::ShortRow, "a row of 0 values"),
    ] {
        let db = with([Registered::new("myapp.labels").with_work(work).arc()]);
        for query in [
            "CALL myapp.labels()",
            "CALL myapp.labels() YIELD label RETURN label",
        ] {
            let error = db.execute(query).unwrap_err();
            assert!(
                matches!(&error, Error::Query(query) if query.kind == QueryErrorKind::Execution),
                "{query}: {error:?}"
            );
            assert!(
                error.to_string().contains("'myapp.labels'") && error.to_string().contains(says),
                "{query}: {error}"
            );
        }
    }
}

/// 17: inside a transaction it sees the transaction's own writes.
#[test]
fn it_sees_the_writes_of_its_transaction() {
    let db = with([Registered::new("myapp.labels").arc()]);
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session.execute("INSERT (:Person {name: 'Alix'})").unwrap();
    let got = rows(session.execute("CALL myapp.labels()")).unwrap();
    assert_eq!(got, rows(session.execute("CALL grafeo.labels()")).unwrap());
    assert_eq!(got, vec![vec!["Person".to_string()]]);
    session.rollback().unwrap();
}

/// 18: a commit made after the call started is not seen.
#[test]
fn a_commit_after_the_call_started_is_not_seen() {
    let barrier = Arc::new(Barrier::new(2));
    let db = Arc::new(with([Registered::new("myapp.labels")
        .with_work(Work::Waits(Arc::clone(&barrier)))
        .arc()]));
    db.execute("INSERT (:Person {name: 'Alix'})").unwrap();
    let caller = {
        let db = Arc::clone(&db);
        std::thread::spawn(move || rows(db.execute("CALL myapp.labels()")))
    };
    // The call has started
    barrier.wait();
    db.execute("INSERT (:City {name: 'Amsterdam'})").unwrap();
    barrier.wait();
    let got = caller.join().unwrap().unwrap();
    assert_eq!(got, vec![vec!["Person".to_string()]]);
}

/// 19: it reads the graph a `USE` names, and the view of a historical read.
#[test]
fn it_reads_the_graph_and_the_view_of_the_query() {
    // History is kept, so a read at an earlier epoch is a view of its own.
    let db = GrafeoDB::with_config(
        Config::in_memory()
            .with_history_retention(grafeo_engine::HistoryRetention::Forever)
            .with_procedure(Registered::new("myapp.labels").arc()),
    )
    .unwrap();
    db.execute("INSERT (:Person {name: 'Alix'}), (:City {name: 'Amsterdam'})")
        .unwrap();
    let session = db.session();
    session.execute("CREATE GRAPH archive").unwrap();
    session.execute("USE GRAPH archive").unwrap();
    session.execute("INSERT (:Letter {from: 'Gus'})").unwrap();
    let got = rows(session.execute("CALL myapp.labels()")).unwrap();
    assert_eq!(got, rows(session.execute("CALL grafeo.labels()")).unwrap());
    assert_eq!(got, vec![vec!["Letter".to_string()]]);

    let before = db.current_epoch();
    db.execute("INSERT (:Museum {name: 'Rijksmuseum'})")
        .unwrap();
    let view = db.as_of(before).unwrap();
    let got = rows(view.execute("CALL myapp.labels()"));
    let oracle = rows(view.execute("CALL grafeo.labels()"));
    let (got, oracle) = (got.unwrap(), oracle.unwrap());
    assert_eq!(got, oracle);
    assert!(!got.contains(&vec!["Museum".to_string()]), "{got:?}");
    assert!(got.contains(&vec!["Person".to_string()]), "{got:?}");
}

/// 20, without a timeout: a procedure that polls the ticker answers in full when the query has
/// no deadline, as the procedure it delegates to.
#[test]
fn a_polling_procedure_without_a_timeout_answers_in_full() {
    let config = Config::in_memory().without_query_timeout().with_procedure(
        Registered::new("myapp.labels")
            .with_work(Work::Polls(100_000))
            .arc(),
    );
    let db = GrafeoDB::with_config(config).unwrap();
    db.execute("INSERT (:Person {name: 'Alix'}), (:City {name: 'Amsterdam'})")
        .unwrap();
    let got = rows(db.execute("CALL myapp.labels()")).unwrap();
    assert_eq!(got, rows(db.execute("CALL grafeo.labels()")).unwrap());
    assert_eq!(got.len(), 2, "{got:?}");
}

/// 20: a procedure that polls the ticker stops at the query timeout: no partial answer.
#[cfg(feature = "testing-deadline-probe")]
#[test]
fn a_polling_procedure_stops_at_the_deadline() {
    use grafeo_core::execution::deadline;

    let db = with([Registered::new("myapp.labels")
        .with_work(Work::Polls(10_000))
        .arc()]);
    db.execute("INSERT (:Person {name: 'Alix'})").unwrap();
    let _probe = deadline::expire_after_polls(1);
    let error = db.execute("CALL myapp.labels()").unwrap_err();
    assert!(
        matches!(&error, Error::Query(query) if query.kind == QueryErrorKind::Timeout),
        "{error:?}"
    );
}

/// 21: what it returns counts against the query memory limit.
#[test]
fn its_result_counts_against_the_query_memory_limit() {
    let config = Config::in_memory()
        .with_query_memory_limit(1024 * 1024)
        .with_procedure(
            Registered::new("myapp.labels")
                .with_work(Work::Rows(200_000))
                .arc(),
        );
    let db = GrafeoDB::with_config(config).unwrap();
    let error = db.execute("CALL myapp.labels()").unwrap_err();
    assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
}

/// 22: an error it returns reaches the caller with its kind and code.
#[test]
fn its_error_keeps_its_kind_and_code() {
    for kind in [
        QueryErrorKind::InvalidParameterValue,
        QueryErrorKind::InvalidValueType,
        QueryErrorKind::Execution,
    ] {
        let db = with([Registered::new("myapp.labels")
            .with_work(Work::Fails(kind))
            .arc()]);
        let error = db.execute("CALL myapp.labels()").unwrap_err();
        let expected = Error::from(QueryError::new(kind, "x"));
        assert!(
            matches!(&error, Error::Query(query) if query.kind == kind),
            "{kind:?}: {error:?}"
        );
        assert_eq!(status(&error), status(&expected), "{kind:?}");
        assert_eq!(error.error_code(), expected.error_code(), "{kind:?}");
    }
}

/// The deepest version chain once three updates of one node are collected: 1 when no reader
/// holds an older view.
fn chain_depth_after_updates(db: &GrafeoDB) -> usize {
    for value in 1..=3 {
        db.execute(&format!("MATCH (p:Person) SET p.visits = {value}"))
            .unwrap();
    }
    db.gc();
    db.memory_usage().mvcc.max_chain_depth
}

/// 23: a panic in it reaches the caller; afterwards a query runs and the read horizon
/// advances as it does after a call that did not panic.
#[test]
fn its_panic_reaches_the_caller_and_leaves_no_reader_behind() {
    let oracle = people();
    oracle.execute("CALL myapp.labels()").unwrap();
    let expected_depth = chain_depth_after_updates(&oracle);

    let db = with([Registered::new("myapp.labels")
        .with_work(Work::Panics)
        .arc()]);
    db.execute("INSERT (:Person {name: 'Alix'})").unwrap();
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        db.execute("CALL myapp.labels()")
    }));
    let payload = panicked.expect_err("the panic reaches the caller");
    let message = payload
        .downcast_ref::<&str>()
        .map(ToString::to_string)
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_default();
    assert!(message.contains("panicked"), "{message}");

    assert_eq!(
        rows(db.execute("CALL grafeo.labels()")).unwrap(),
        vec![vec!["Person".to_string()]]
    );
    assert_eq!(chain_depth_after_updates(&db), expected_depth);
}

/// 24: `grafeo.procedures()` lists it, with its description, parameters, columns, `writes`
/// false and its access, in name order; YIELD works.
#[test]
fn the_procedure_list_shows_it() {
    let mut fetch = Registered::new("myapp.fetch");
    fetch.external = ExternalAccess::Reads;
    let db = with([Registered::new("myapp.labels").arc(), fetch.arc()]);
    let listed = rows(db.execute(
        "CALL grafeo.procedures() YIELD name, description, parameters, output_columns, writes, \
         external_access RETURN name, description, parameters, output_columns, writes, \
         external_access",
    ))
    .unwrap();
    let names: Vec<&str> = listed.iter().map(|row| row[0].as_str()).collect();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    assert_eq!(names, sorted);
    let row = |name: &str| {
        listed
            .iter()
            .find(|row| row[0] == name)
            .unwrap_or_else(|| panic!("{name} is not listed: {names:?}"))
            .clone()
    };
    let labels = row("myapp.labels");
    assert_eq!(
        labels[1..],
        [
            "A procedure of the tests".to_string(),
            String::new(),
            "label".to_string(),
            "false".to_string(),
            "none".to_string()
        ]
    );
    assert_eq!(row("myapp.fetch")[5], "reads");
}

/// 25: dropping the database, and dropping it while a session is held then the session, gives
/// the procedure back: its `Arc` count is the test's own again.
#[test]
fn closing_gives_the_procedure_back() {
    let procedure = Registered::new("myapp.labels").arc();
    let db = with([Arc::clone(&procedure)]);
    db.execute("CALL myapp.labels()").unwrap();
    drop(db);
    assert_eq!(Arc::strong_count(&procedure), 1);

    let db = with([Arc::clone(&procedure)]);
    let session = db.session();
    session.execute("CALL myapp.labels()").unwrap();
    drop(db);
    drop(session);
    assert_eq!(Arc::strong_count(&procedure), 1);
}

/// 26: two databases opened from clones of one configuration both run it and list it; one
/// opened without the call does not.
#[test]
fn clones_of_a_configuration_share_it() {
    let config = Config::in_memory().with_procedure(Registered::new("myapp.labels").arc());
    let listed = "CALL grafeo.procedures() YIELD name FILTER name = 'myapp.labels' RETURN name";
    for db in [
        GrafeoDB::with_config(config.clone()).unwrap(),
        GrafeoDB::with_config(config.clone()).unwrap(),
    ] {
        db.execute("CALL myapp.labels()").unwrap();
        assert_eq!(rows(db.execute(listed)).unwrap().len(), 1);
    }
    let third = GrafeoDB::with_config(Config::in_memory()).unwrap();
    assert_eq!(
        status(&third.execute("CALL myapp.labels()").unwrap_err()),
        "42002"
    );
    assert_eq!(
        rows(third.execute(listed)).unwrap(),
        Vec::<Vec<String>>::new()
    );
}
