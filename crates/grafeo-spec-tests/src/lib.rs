//! Runtime support for .gtest spec tests.
//!
//! Provides helper functions called by the build.rs-generated test code:
//! dataset loading, query execution, and result comparison.
//!
//! A case fails the way a spec case fails, on one of the assertions or on an error of one of its
//! statements, with a [`SpecFailure`] (see [`spec_failure`]). Only that failure is a case's
//! expected failure under `xfail:` (see [`run_xfail`]); any other panic is a fault of the engine
//! or of the runner and goes on as it is.

use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind, panic_any, resume_unwind};
use std::path::PathBuf;

use grafeo_common::types::Value;
use grafeo_common::utils::error::Result;
use grafeo_engine::GrafeoDB;
use grafeo_engine::database::QueryResult;

/// The `.gtest` file model and its parser, which the build script shares to generate the
/// tests.
pub mod gtest {
    include!("gtest.rs");
}

pub mod tck;

/// The failure of a spec case: an assertion that does not hold, or an error of one of its
/// statements, with its text. The one panic payload [`run_xfail`] takes for a case's expected
/// failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecFailure(pub String);

/// Fails the running case with a [`SpecFailure`] carrying `message`, printed first, so a case
/// that fails shows what differed.
///
/// # Panics
///
/// Always, with the [`SpecFailure`] as the payload.
pub fn spec_failure(message: impl Into<String>) -> ! {
    let message = message.into();
    eprintln!("{message}");
    panic_any(SpecFailure(message))
}

/// Runs `case`, marked `xfail:` against `spec` until `issue` fixes it: `Ok` when it fails with a
/// [`SpecFailure`] (the expected failure), an `XPASS` error naming the spec and the issue when it
/// passes, so the mark comes off.
///
/// # Errors
///
/// The `XPASS` message, when `case` passes.
///
/// # Panics
///
/// With the payload of any other panic of `case`, unchanged: an engine or a runner fault is
/// never the expected failure.
pub fn run_xfail(spec: &str, issue: &str, case: impl FnOnce()) -> std::result::Result<(), String> {
    match catch_unwind(AssertUnwindSafe(case)) {
        Ok(()) => Err(format!(
            "XPASS: the case passes, but it is marked xfail against {spec} ({issue}); take the \
             mark off"
        )),
        Err(payload) => match payload.downcast::<SpecFailure>() {
            Ok(_) => Ok(()),
            Err(other) => resume_unwind(other),
        },
    }
}

/// `assert!` for a spec case: fails it with a [`SpecFailure`] carrying the message.
macro_rules! check {
    ($condition:expr, $($message:tt)+) => {
        let holds: bool = $condition;
        if !holds {
            $crate::spec_failure(format!($($message)+))
        }
    };
}

/// `assert_eq!` for a spec case: fails it with a [`SpecFailure`] carrying the message and both
/// sides.
macro_rules! check_eq {
    ($left:expr, $right:expr, $($message:tt)+) => {
        match (&$left, &$right) {
            (left, right) => {
                if left != right {
                    $crate::spec_failure(format!(
                        "{}\n  left: {left:?}\n right: {right:?}",
                        format_args!($($message)+)
                    ))
                }
            }
        }
    };
}

/// The result of a statement of a case, which must succeed.
///
/// # Panics
///
/// With a [`SpecFailure`] naming the statement and its error, when it failed.
pub fn statement_result(result: Result<QueryResult>, query: &str) -> QueryResult {
    result.unwrap_or_else(|e| spec_failure(format!("Query failed: {query}\nError: {e}")))
}

/// Runs a statement of a case with its parameters, which must succeed: `params` is the error a
/// binding gives for a parameter it cannot type, when it is one.
///
/// # Panics
///
/// With a [`SpecFailure`] naming the statement and its error, when it or its parameters failed.
pub fn run_statement_with_params(
    db: &GrafeoDB,
    language: &str,
    model: &str,
    query: &str,
    params: &Result<std::collections::HashMap<String, Value>>,
) -> QueryResult {
    match params {
        Ok(params) => statement_result(
            execute_query_result_with_params(db, language, model, query, params.clone()),
            query,
        ),
        Err(e) => spec_failure(format!("Query failed: {query}\nError: {e}")),
    }
}

/// Asserts that `result` has `expected` rows.
///
/// # Panics
///
/// With a [`SpecFailure`] when it has another number.
pub fn assert_row_count(result: &QueryResult, expected: usize) {
    check_eq!(
        result.row_count(),
        expected,
        "Row count mismatch: got {} rows, expected {expected}",
        result.row_count()
    );
}

/// Root directory of the grafeo repository.
fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

/// Load a dataset into the database, one statement per line: GQL from a `.setup` file,
/// SPARQL Update from a `.ru` file.
///
/// # Panics
///
/// Panics if the file at `relative_path` cannot be read or if any query in the file fails to execute.
pub fn load_dataset(db: &GrafeoDB, relative_path: &str) {
    let path = repo_root().join(relative_path);
    let content = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("Failed to read dataset {}: {e}", path.display()));
    let language = if path.extension().is_some_and(|e| e == "ru") {
        "sparql"
    } else {
        "gql"
    };

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        execute_query_result(db, language, "", trimmed)
            .unwrap_or_else(|e| panic!("Dataset query failed: {trimmed}\nError: {e}"));
    }
}

/// Execute a query in the specified language, panicking on failure.
pub fn execute_query(db: &GrafeoDB, language: &str, query: &str) {
    execute_query_with_model(db, language, "", query);
}

/// Execute a query with model-aware dispatch, panicking on failure.
///
/// # Panics
///
/// Panics if `execute_query_result` returns an error for the given query and language.
pub fn execute_query_with_model(db: &GrafeoDB, language: &str, model: &str, query: &str) {
    if let Err(e) = execute_query_result(db, language, model, query) {
        spec_failure(format!(
            "Query failed: {query}\nLanguage: {language}\nModel: {model}\nError: {e}"
        ));
    }
}

/// Execute a query using the (language, model) dispatch key, returning the Result.
///
/// # Errors
///
/// Returns `Err` if the underlying database executor fails (parse error, execution error, etc.).
///
/// # Panics
///
/// Panics if `language` is not a supported language identifier.
pub fn execute_query_result(
    db: &GrafeoDB,
    language: &str,
    model: &str,
    query: &str,
) -> Result<QueryResult> {
    // The (language, model) pair determines dispatch. For most languages,
    // model is informational. For GraphQL, model=rdf routes to the RDF
    // triple store executor via execute_language("graphql-rdf", ...).
    match (language, model) {
        ("gql" | "", _) => db.execute(query),
        #[cfg(feature = "cypher")]
        ("cypher", _) => db.execute_cypher(query),
        #[cfg(all(feature = "sparql", feature = "triple-store"))]
        ("sparql", _) => db.execute_sparql(query),
        #[cfg(feature = "gremlin")]
        ("gremlin", _) => db.execute_gremlin(query),
        #[cfg(feature = "graphql")]
        ("graphql", _) => db.execute_graphql(query),
        #[cfg(all(feature = "graphql", feature = "triple-store"))]
        ("graphql-rdf", _) => db.execute_language(query, "graphql-rdf", None),
        #[cfg(feature = "sql-pgq")]
        ("sql-pgq" | "sql_pgq", _) => db.execute_sql(query),
        (other, _) => panic!("Unsupported language: {other}"),
    }
}

/// Execute a query with parameters, returning the Result.
///
/// Delegates to `GrafeoDB::execute_language` which routes the query to the
/// correct language executor and substitutes parameters before planning.
///
/// # Errors
///
/// Returns `Err` if the query fails to parse, plan, or execute.
pub fn execute_query_result_with_params(
    db: &GrafeoDB,
    language: &str,
    _model: &str,
    query: &str,
    params: std::collections::HashMap<String, Value>,
) -> Result<QueryResult> {
    // Normalize the language key so execute_language can dispatch correctly.
    let lang_key = match language {
        "sql-pgq" | "sql_pgq" => "sql-pgq",
        other => other,
    };
    db.execute_language(query, lang_key, Some(params))
}

/// A parameter written as an integer past `i64`, typed as a binding types one
/// (see "Parameter values" in the spec README): an exact decimal up to 38
/// digits, and past that the error a binding gives, naming the parameter.
///
/// # Errors
///
/// An integer with more than 38 digits.
pub fn wide_integer_param(name: &str, text: &str) -> Result<Value> {
    Value::from_number_text(text).map_err(|error| {
        grafeo_common::utils::error::Error::InvalidValue(format!("parameter '{name}': {error}"))
    })
}

/// Convert a QueryResult into rows of string values for comparison.
pub fn result_to_strings(result: &QueryResult) -> Vec<Vec<String>> {
    result
        .rows()
        .iter()
        .map(|row| row.iter().map(value_to_string).collect())
        .collect()
}

/// Convert a Value to its canonical string representation for comparison.
///
/// # Panics
///
/// On an RDF term of a kind the runner does not know, so a new kind fails
/// the spec run instead of comparing as some other text.
pub fn value_to_string(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Int64(n) => n.to_string(),
        Value::Float64(f) => {
            if f.is_infinite() {
                if f.is_sign_positive() {
                    "Infinity".to_string()
                } else {
                    "-Infinity".to_string()
                }
            } else if f.is_nan() {
                "NaN".to_string()
            } else {
                format!("{f}")
            }
        }
        Value::String(s) => s.to_string(),
        Value::List(items) => {
            let inner: Vec<String> = items.iter().map(value_to_string).collect();
            format!("[{}]", inner.join(", "))
        }
        Value::Map(map) => {
            let mut entries: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{k}: {}", value_to_string(v)))
                .collect();
            entries.sort();
            format!("{{{}}}", entries.join(", "))
        }
        Value::Date(d) => d.to_string(),
        Value::Time(t) => t.to_string(),
        Value::Timestamp(ts) => ts.to_string(),
        Value::ZonedDatetime(zdt) => zdt.to_string(),
        Value::Duration(d) => d.to_string(),
        Value::Vector(v) => format!("{v:?}"),
        Value::Bytes(b) => format!("bytes[{}]", b.len()),
        Value::Path { nodes, edges } => {
            format!("path[{} nodes, {} edges]", nodes.len(), edges.len())
        }
        Value::GCounter(counts) => {
            let total: u128 = counts.values().copied().map(u128::from).sum();
            format!("{total}")
        }
        Value::OnCounter { pos, neg } => {
            // reason: individual CRDT counter values are small, sum fits i64
            #[allow(clippy::cast_possible_wrap)]
            let net = pos.values().sum::<u64>() as i64 - neg.values().sum::<u64>() as i64;
            format!("{net}")
        }
        // An RDF term as its lexical form: an IRI bare, a blank node as
        // `_:` and its label, a literal as its text (a `terms:`
        // expectation checks kind, language tag and datatype).
        Value::RdfTerm(term) => match term.as_ref() {
            grafeo_common::types::rdf::Term::Iri(iri) => iri.as_str().to_string(),
            grafeo_common::types::rdf::Term::BlankNode(node) => format!("_:{}", node.id()),
            grafeo_common::types::rdf::Term::Literal(literal) => literal.value().to_string(),
            other => panic!(
                "{}",
                grafeo_common::types::rdf::UnsupportedTermKind::of(other)
            ),
        },
        _ => value.to_string(),
    }
}

/// Assert rows match after sorting both sides.
///
/// # Panics
///
/// Panics if row counts differ, column counts differ within any row, or any cell value does not match.
pub fn assert_rows_sorted(result: &QueryResult, expected: &[Vec<String>]) {
    let mut actual = result_to_strings(result);
    let mut expected = expected.to_vec();

    // Sort both
    actual.sort();
    expected.sort();

    check_eq!(
        actual.len(),
        expected.len(),
        "Row count mismatch: got {} rows, expected {}\nActual: {actual:?}\nExpected: {expected:?}",
        actual.len(),
        expected.len()
    );

    for (i, (act, exp)) in actual.iter().zip(expected.iter()).enumerate() {
        check_eq!(
            act.len(),
            exp.len(),
            "Column count mismatch at row {i}: got {} cols, expected {}\nActual row: {act:?}\nExpected row: {exp:?}",
            act.len(),
            exp.len()
        );
        for (j, (a, e)) in act.iter().zip(exp.iter()).enumerate() {
            check_eq!(
                a,
                e,
                "Mismatch at sorted row {i}, col {j}: got '{a}', expected '{e}'\nFull actual row: {act:?}\nFull expected row: {exp:?}"
            );
        }
    }
}

/// Assert rows match in exact order.
///
/// # Panics
///
/// Panics if row counts differ, column counts differ within any row, or any cell value does not match.
pub fn assert_rows_ordered(result: &QueryResult, expected: &[Vec<String>]) {
    let actual = result_to_strings(result);

    check_eq!(
        actual.len(),
        expected.len(),
        "Row count mismatch: got {} rows, expected {}\nActual: {actual:?}\nExpected: {expected:?}",
        actual.len(),
        expected.len()
    );

    for (i, (act, exp)) in actual.iter().zip(expected.iter()).enumerate() {
        check_eq!(
            act.len(),
            exp.len(),
            "Column count mismatch at row {i}: got {} cols, expected {}\nActual row: {act:?}\nExpected row: {exp:?}",
            act.len(),
            exp.len()
        );
        for (j, (a, e)) in act.iter().zip(exp.iter()).enumerate() {
            check_eq!(
                a,
                e,
                "Mismatch at row {i}, col {j}: got '{a}', expected '{e}'\nFull actual row: {act:?}\nFull expected row: {exp:?}"
            );
        }
    }
}

/// Assert that result column names match expected names exactly.
///
/// # Panics
///
/// Panics if the result column names do not match the `expected` slice.
pub fn assert_columns(result: &QueryResult, expected: &[&str]) {
    let actual: Vec<&str> = result.columns.iter().map(|s| s.as_str()).collect();
    check_eq!(
        actual,
        expected,
        "Column mismatch: got {actual:?}, expected {expected:?}"
    );
}

/// Asserts the codes of the warnings `result` carries, in its order (by code).
///
/// # Panics
///
/// Panics if they differ from `expected`.
pub fn assert_warnings(result: &QueryResult, expected: &[&str]) {
    let actual: Vec<&str> = result.warnings().iter().map(|w| w.code.as_str()).collect();
    check_eq!(
        actual,
        expected,
        "Warning mismatch: got {actual:?}, expected {expected:?} ({:?})",
        result.warnings()
    );
}

/// Assert rows match with floating-point tolerance.
///
/// Cells that parse as `f64` on both sides are compared within `10^(-precision)`.
/// All other cells use exact string comparison.
///
/// # Panics
///
/// Panics if row counts differ, column counts differ, or any cell value falls outside the tolerance.
pub fn assert_rows_with_precision(result: &QueryResult, expected: &[Vec<String>], precision: u32) {
    let actual = result_to_strings(result);
    // reason: precision is typically 0..10, fits i32 negated
    #[allow(clippy::cast_possible_wrap)]
    let tolerance = 10f64.powi(-(precision as i32));

    check_eq!(
        actual.len(),
        expected.len(),
        "Row count mismatch: got {} rows, expected {}\nActual: {actual:?}\nExpected: {expected:?}",
        actual.len(),
        expected.len()
    );

    for (i, (act_row, exp_row)) in actual.iter().zip(expected.iter()).enumerate() {
        check_eq!(
            act_row.len(),
            exp_row.len(),
            "Column count mismatch at row {i}: got {} cols, expected {}",
            act_row.len(),
            exp_row.len()
        );
        for (j, (a, e)) in act_row.iter().zip(exp_row.iter()).enumerate() {
            if let (Ok(af), Ok(ef)) = (a.parse::<f64>(), e.parse::<f64>()) {
                check!(
                    (af - ef).abs() < tolerance,
                    "Float mismatch at row {i}, col {j}: got {af}, expected {ef} (tolerance {tolerance})"
                );
            } else {
                check_eq!(
                    a,
                    e,
                    "Mismatch at row {i}, col {j}: got '{a}', expected '{e}'"
                );
            }
        }
    }
}

/// Assert result hash matches (MD5 of sorted, pipe-delimited rows).
///
/// # Panics
///
/// Panics if the computed MD5 hash of the sorted, pipe-delimited rows does not match `expected_hash`.
pub fn assert_hash(result: &QueryResult, expected_hash: &str) {
    let mut rows = result_to_strings(result);
    rows.sort();

    let mut ctx = md5::Context::new();
    for row in &rows {
        ctx.consume(row.join("|").as_bytes());
        ctx.consume(b"\n");
    }
    let hash = format!("{:x}", ctx.finalize());

    check_eq!(
        hash,
        expected_hash,
        "Hash mismatch: got '{hash}', expected '{expected_hash}'\nRows: {rows:?}"
    );
}

/// Assert that the last statement failed as an error case expects: its
/// message contains `message` and its GQLSTATUS is `gql_status`, for each
/// that is given.
///
/// # Panics
///
/// Panics if the statement succeeded, if the message lacks `message`, or if
/// the error's GQLSTATUS is not `gql_status`.
pub fn assert_error(result: Result<QueryResult>, message: Option<&str>, gql_status: Option<&str>) {
    let expected = match (message, gql_status) {
        (Some(message), Some(status)) => {
            format!("error containing '{message}' with GQLSTATUS {status}")
        }
        (Some(message), None) => format!("error containing '{message}'"),
        (None, Some(status)) => format!("error with GQLSTATUS {status}"),
        (None, None) => "an error".to_string(),
    };
    let Err(error) = result else {
        spec_failure(format!("Expected {expected} but query succeeded"));
    };
    let text = error.to_string();
    if let Some(message) = message {
        check!(
            text.contains(message),
            "Error '{text}' does not contain '{message}'"
        );
    }
    if let Some(status) = gql_status {
        let actual = grafeo_common::utils::GqlStatus::from(&error).to_string();
        // Two characters name a class (`42`), five a status (`42001`)
        let holds = if status.len() == 2 {
            actual.starts_with(status)
        } else {
            actual == status
        };
        check!(
            holds,
            "Error '{text}' has GQLSTATUS {actual}, expected {status}"
        );
    }
}

/// The XSD namespace an expected `xsd:` datatype stands for.
const XSD: &str = "http://www.w3.org/2001/XMLSchema#";
/// The RDF namespace an expected `rdf:` datatype stands for.
const RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";

/// A literal's text as N-Triples writes it, between the quotes.
fn escape_lexical(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

/// A result cell as the N-Triples form of the RDF term it holds: `<iri>`,
/// `_:label`, `"text"` (an `xsd:string`), `"text"@tag` or `"text"^^<datatype>`;
/// `null` when unbound.
///
/// # Panics
///
/// On a value that is not an RDF term, and on a term of a kind the runner
/// does not know: a `terms:` expectation compares terms only.
#[must_use]
pub fn term_to_string(value: &Value) -> String {
    use grafeo_common::types::rdf::{Literal, Term};
    let term = match value {
        Value::Null => return "null".to_string(),
        Value::RdfTerm(term) => term,
        other => spec_failure(format!(
            "a `terms:` expectation got a value that is not an RDF term: {other:?}"
        )),
    };
    match term.as_ref() {
        Term::Iri(iri) => format!("<{}>", iri.as_str()),
        Term::BlankNode(node) => format!("_:{}", node.id()),
        Term::Literal(literal) => {
            let text = escape_lexical(literal.value());
            match literal.language() {
                Some(tag) => format!("\"{text}\"@{}", tag.to_lowercase()),
                None if literal.datatype() == Literal::XSD_STRING => format!("\"{text}\""),
                None => format!("\"{text}\"^^<{}>", literal.datatype()),
            }
        }
        other => panic!(
            "{}",
            grafeo_common::types::rdf::UnsupportedTermKind::of(other)
        ),
    }
}

/// An expected term written for a `terms:` expectation, in the form
/// [`term_to_string`] gives: an `xsd:` or `rdf:` datatype expanded, an
/// explicit `xsd:string` dropped (it is the simple literal) and a language
/// tag lowercased.
#[must_use]
pub fn normalize_expected_term(expected: &str) -> String {
    let Some(rest) = expected.strip_prefix('"') else {
        return expected.to_string();
    };
    // The closing quote is the last one: a datatype or tag has none.
    let Some(end) = rest.rfind('"') else {
        return expected.to_string();
    };
    let (text, suffix) = (&rest[..end], &rest[end + 1..]);
    if let Some(tag) = suffix.strip_prefix('@') {
        return format!("\"{text}\"@{}", tag.to_lowercase());
    }
    if let Some(datatype) = suffix.strip_prefix("^^") {
        let iri = if let Some(local) = datatype.strip_prefix("xsd:") {
            format!("{XSD}{local}")
        } else if let Some(local) = datatype.strip_prefix("rdf:") {
            format!("{RDF}{local}")
        } else {
            datatype
                .trim_start_matches('<')
                .trim_end_matches('>')
                .to_string()
        };
        if iri == format!("{XSD}string") {
            return format!("\"{text}\"");
        }
        return format!("\"{text}\"^^<{iri}>");
    }
    expected.to_string()
}

/// Assert that each cell holds the exact RDF term `expected` names (see
/// [`term_to_string`] and [`normalize_expected_term`]), in order when
/// `ordered`, as a multiset otherwise. A blank node matches a blank node; in
/// order, the labels must also correspond one to one, as `_:a` and `_:b` in
/// the expectation name two different nodes.
///
/// # Panics
///
/// When a row or a cell differs, or a cell holds no RDF term.
pub fn assert_terms(result: &QueryResult, expected: &[Vec<String>], ordered: bool) {
    let actual: Vec<Vec<String>> = result
        .rows()
        .iter()
        .map(|row| row.iter().map(term_to_string).collect())
        .collect();
    let expected: Vec<Vec<String>> = expected
        .iter()
        .map(|row| {
            row.iter()
                .map(|cell| normalize_expected_term(cell))
                .collect()
        })
        .collect();
    let blank = |cell: &String| {
        if cell.starts_with("_:") {
            "_:".to_string()
        } else {
            cell.clone()
        }
    };
    let without_labels = |rows: &[Vec<String>]| -> Vec<Vec<String>> {
        rows.iter()
            .map(|row| row.iter().map(blank).collect())
            .collect()
    };
    let (mut got, mut want) = (without_labels(&actual), without_labels(&expected));
    if !ordered {
        got.sort();
        want.sort();
    }
    check_eq!(
        got,
        want,
        "terms differ\nactual:   {actual:?}\nexpected: {expected:?}"
    );
    if ordered {
        let mut pairs: std::collections::HashMap<&str, &str> = std::collections::HashMap::new();
        let mut back: std::collections::HashMap<&str, &str> = std::collections::HashMap::new();
        for (row_a, row_e) in actual.iter().zip(&expected) {
            for (a, e) in row_a.iter().zip(row_e) {
                if a.starts_with("_:") {
                    check_eq!(
                        *pairs.entry(e.as_str()).or_insert(a.as_str()),
                        a.as_str(),
                        "{e} names two blank nodes\nactual: {actual:?}"
                    );
                    check_eq!(
                        *back.entry(a.as_str()).or_insert(e.as_str()),
                        e.as_str(),
                        "blank node {a} is named both {e} and another label\nactual: {actual:?}"
                    );
                }
            }
        }
    }
}

/// What the graph of `db` holds, as the openCypher TCK observes side effects: every node and
/// relationship, read with two GQL queries every build has.
///
/// # Panics
///
/// When either query fails: the observation is the runner's, not the case's.
#[must_use]
pub fn observe_graph(db: &GrafeoDB) -> tck::Observation {
    let mut observation = tck::Observation::default();
    for query in ["MATCH (n) RETURN n", "MATCH ()-[r]->() RETURN r"] {
        let result = execute_query_result(db, "gql", "lpg", query)
            .unwrap_or_else(|e| panic!("observing the graph with `{query}` failed: {e}"));
        let types = result.cell_types();
        for (index, row) in result.rows().iter().enumerate() {
            observation.add(&row[0], types.get(index, 0));
        }
    }
    observation
}

/// Asserts the side effects from `before` to `after` are `expected` (each TCK key and its
/// count; an unnamed key is 0).
///
/// # Panics
///
/// With a [`SpecFailure`] listing every count that differs.
pub fn assert_side_effects(
    before: &tck::Observation,
    after: &tck::Observation,
    expected: &[(&str, i64)],
) {
    let actual = before.side_effects(after);
    let differ: Vec<String> = actual
        .iter()
        .filter_map(|(key, count)| {
            let want = expected
                .iter()
                .find(|(k, _)| k == key)
                .map_or(0, |(_, n)| *n);
            (i64::try_from(*count).ok() != Some(want))
                .then(|| format!("{key}: {count}, expected {want}"))
        })
        .collect();
    check!(
        differ.is_empty(),
        "Side effects differ: {}",
        differ.join("; ")
    );
}

/// `value` with each temporal in it written as its Cypher `toString()`, the engine's own text:
/// how a `values_dialect: tck` file compares temporals, which the TCK writes as strings.
///
/// # Panics
///
/// When the engine cannot write a temporal it returned.
#[must_use]
pub fn temporals_as_text(db: &GrafeoDB, value: &Value) -> Value {
    match value {
        Value::Date(_)
        | Value::Time(_)
        | Value::Timestamp(_)
        | Value::ZonedDatetime(_)
        | Value::Duration(_) => {
            let params = std::collections::HashMap::from([("v".to_string(), value.clone())]);
            let query = "RETURN toString($v) AS s";
            let result = execute_query_result_with_params(db, "cypher", "lpg", query, params)
                .unwrap_or_else(|e| panic!("toString of {value:?} failed: {e}"));
            result.rows()[0][0].clone()
        }
        Value::List(items) => Value::List(items.iter().map(|v| temporals_as_text(db, v)).collect()),
        Value::Map(map) => Value::Map(std::sync::Arc::new(
            map.iter()
                .map(|(key, v)| (key.clone(), temporals_as_text(db, v)))
                .collect(),
        )),
        Value::Path { nodes, edges } => Value::Path {
            nodes: nodes.iter().map(|v| temporals_as_text(db, v)).collect(),
            edges: edges.iter().map(|v| temporals_as_text(db, v)).collect(),
        },
        other => other.clone(),
    }
}

/// Asserts `result` holds the rows of `table`, a `values:` table in the TCK's value notation
/// whose first row names the columns: in order when `ordered`, otherwise as a bag.
///
/// # Panics
///
/// With a [`SpecFailure`] when the columns or rows differ, or when a cell does not parse.
pub fn assert_values(
    db: &GrafeoDB,
    result: &QueryResult,
    table: &str,
    ordered: bool,
    unordered_lists: bool,
    tck_dialect: bool,
) {
    let mut rows = tck::table_rows(table).into_iter();
    let header = rows.next().unwrap_or_default();
    let header: Vec<String> = header.into_iter().filter(|c| !c.is_empty()).collect();
    check_eq!(
        result.columns,
        header,
        "Columns differ: {:?}, expected {header:?}",
        result.columns
    );
    let expected: Vec<Vec<tck::Cell>> = rows
        .map(|row| {
            row.iter()
                .map(|cell| tck::parse(cell).unwrap_or_else(|e| spec_failure(e)))
                .collect()
        })
        .collect();
    let flags = tck::Flags { unordered_lists };
    let rows: Vec<Vec<Value>> = if tck_dialect {
        result
            .rows()
            .iter()
            .map(|row| row.iter().map(|v| temporals_as_text(db, v)).collect())
            .collect()
    } else {
        result.rows().to_vec()
    };
    // Each value by its cell type: a map is a node or relationship only where that says so
    let types = result.cell_types();
    let rows: Vec<(usize, Vec<Value>)> = rows.into_iter().enumerate().collect();
    let row_matches = |cells: &Vec<tck::Cell>, (index, values): &(usize, Vec<Value>)| {
        cells.len() == values.len()
            && cells
                .iter()
                .zip(values.iter())
                .enumerate()
                .all(|(column, (cell, value))| {
                    tck::matches(cell, value, types.get(*index, column), flags)
                })
    };
    let holds = if ordered {
        expected.len() == rows.len()
            && expected
                .iter()
                .zip(rows.iter())
                .all(|(cells, values)| row_matches(cells, values))
    } else {
        tck::bag_matches(&expected, &rows, row_matches)
    };
    check!(
        holds,
        "Rows differ{}:\nactual:   {:?}\nexpected: {table}",
        if ordered { " (in order)" } else { "" },
        rows.iter().map(|(_, values)| values).collect::<Vec<_>>()
    );
}

// Include the generated test code
#[cfg(test)]
mod generated {
    use super::*;
    use grafeo_engine::GrafeoDB;

    include!(concat!(env!("OUT_DIR"), "/spec_tests.rs"));
}
