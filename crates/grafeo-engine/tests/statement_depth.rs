//! A statement nested deeper than the stack allows fails with an error that
//! names the limit, and nothing overflows the stack below the limit (#573).
//!
//! Each shape runs on a thread with a small stack, so a test proves the
//! limits rather than the size of the machine's stack: the largest statement
//! of each shape that the limits accept runs on it, the next size up fails
//! with the limit's error, and so does a statement of the shape 10,000 levels
//! deep. A stack overflow aborts the test process.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main statement_depth::
//! ```

use grafeo_adapters::query::limits::MAX_NESTING_DEPTH;
use grafeo_common::testing::child_process;
use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;
use grafeo_engine::query::limits::MAX_PLAN_DEPTH;
#[cfg(feature = "gremlin")]
use std::collections::HashMap;

/// The stack every statement runs on: well below the 1 MiB of the main thread
/// on Windows and of the WebAssembly builds, with room left for the frames of
/// the caller. A thread with less stack than this, as some hosts give by
/// default, needs a larger one for statements this deep.
const STACK: usize = 640 * 1024;

/// The largest size the shapes are tried at; far beyond every limit.
const HUGE: usize = 10_000;

/// The nesting limit, as a size.
const NESTING: usize = MAX_NESTING_DEPTH as usize;

#[derive(Clone, Copy, Debug)]
enum Language {
    Gql,
    #[cfg(feature = "cypher")]
    Cypher,
    #[cfg(feature = "sparql")]
    Sparql,
    #[cfg(feature = "gremlin")]
    Gremlin,
    #[cfg(feature = "graphql")]
    GraphQl,
    #[cfg(all(feature = "graphql", feature = "triple-store"))]
    GraphQlOverRdf,
    #[cfg(feature = "sql-pgq")]
    SqlPgq,
}

/// Runs `statement` on a fresh database on a thread with [`STACK`], and
/// returns its row count or its error.
fn run(language: Language, statement: String) -> Result<usize, String> {
    on_small_stack(move || {
        let db = GrafeoDB::new_in_memory();
        execute(&db, language, &statement)
            .map(|rows| rows.len())
            .map_err(|e| e.to_string())
    })
}

fn execute(
    db: &GrafeoDB,
    language: Language,
    statement: &str,
) -> grafeo_common::utils::error::Result<Vec<Vec<Value>>> {
    let result = match language {
        Language::Gql => db.execute(statement),
        #[cfg(feature = "cypher")]
        Language::Cypher => db.execute_cypher(statement),
        #[cfg(feature = "sparql")]
        Language::Sparql => db.execute_sparql(statement),
        #[cfg(feature = "gremlin")]
        Language::Gremlin => db.execute_gremlin(statement),
        #[cfg(feature = "graphql")]
        Language::GraphQl => db.execute_graphql(statement),
        #[cfg(all(feature = "graphql", feature = "triple-store"))]
        Language::GraphQlOverRdf => db.session().execute_graphql_rdf(statement),
        #[cfg(feature = "sql-pgq")]
        Language::SqlPgq => db.execute_sql(statement),
    };
    result.map(|r| r.rows().to_vec())
}

pub(crate) fn on_small_stack<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    on_stack(STACK, work)
}

fn on_stack<T: Send + 'static>(stack: usize, work: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .name("statement on a small stack".to_string())
        .stack_size(stack)
        .spawn(work)
        .expect("spawn the statement thread")
        .join()
        .expect("the statement thread does not panic")
}

/// Whether `error` is the error of the limit `limit`: it names the limit.
fn names_limit(error: &str, limit: usize) -> bool {
    error.contains(&format!(" {limit} ")) && (error.contains("depth") || error.contains("limit"))
}

/// The largest size from 1 to [`HUGE`] at which `shape` runs, found by
/// bisection; every size tried runs on the small stack. Sizes beyond it fail
/// with the error of `limit`, which the next size up and [`HUGE`] show.
fn largest_accepted(language: Language, shape: fn(usize) -> String, limit: usize) -> usize {
    let at = |size: usize| run(language, shape(size));
    let huge = at(HUGE).expect_err("a statement of size 10,000 is beyond the limits");
    assert!(
        names_limit(&huge, limit),
        "{language:?}, size {HUGE}: the error names the limit {limit}: {huge}"
    );
    if let Err(error) = at(1) {
        panic!(
            "{language:?}: the smallest statement of the shape runs: {}: {error}",
            shape(1)
        );
    }
    let (mut accepted, mut refused) = (1, HUGE);
    while refused - accepted > 1 {
        let size = accepted + (refused - accepted) / 2;
        match at(size) {
            Ok(_) => accepted = size,
            Err(error) => {
                // A nested shape may reach the plan depth limit first.
                assert!(
                    names_limit(&error, limit) || names_limit(&error, MAX_PLAN_DEPTH),
                    "{language:?}, size {size}: only a limit refuses: {error}"
                );
                refused = size;
            }
        }
    }
    accepted
}

/// A shape of statement: its name, the statement of each size, the limit
/// that bounds it and the size it runs up to at least.
type Shape = (&'static str, fn(usize) -> String, usize, usize);

/// Asserts each of `shapes` in `language` (see [`largest_accepted`]).
fn assert_bounded(language: Language, shapes: &[Shape]) {
    for &(name, shape, limit, floor) in shapes {
        let largest = largest_accepted(language, shape, limit);
        eprintln!("{language:?}, {name}: runs up to size {largest}");
        assert!(
            largest >= floor,
            "{language:?}, {name}: runs up to size {floor} at least, not only {largest}"
        );
    }
}

fn joined(size: usize, separator: &str, term: impl Fn(usize) -> String) -> String {
    (0..size).map(term).collect::<Vec<_>>().join(separator)
}

fn nested(size: usize, leaf: &str, wrap: impl Fn(String) -> String) -> String {
    (0..size).fold(leaf.to_string(), |inner, _| wrap(inner))
}

// ---------------------------------------------------------------------------
// GQL and Cypher
// ---------------------------------------------------------------------------

fn parentheses(size: usize) -> String {
    format!("RETURN {}1{} AS v", "(".repeat(size), ")".repeat(size))
}

fn parenthesized_sums(size: usize) -> String {
    let sum = nested(size, "1", |inner| format!("({inner} + 3)"));
    format!("RETURN {sum} AS v")
}

fn or_chain(size: usize) -> String {
    let terms = joined(size, " OR ", |i| format!("n.v = {i}"));
    format!("MATCH (n:Person) WHERE {terms} RETURN n.v")
}

fn and_chain(size: usize) -> String {
    let terms = joined(size, " AND ", |i| format!("n.v <> {i}"));
    format!("MATCH (n:Person) WHERE {terms} RETURN n.v")
}

/// A `+` chain over an aggregate and a subquery that is also a grouping key,
/// which the item looks for at each of its levels.
fn grouped_subquery_sums(size: usize) -> String {
    let count = "COUNT { MATCH (n)-->() }";
    let ones = " + 1".repeat(size);
    format!("MATCH (n) RETURN {count} AS a, count(*) + {count}{ones} AS b")
}

fn sum_chain(size: usize) -> String {
    format!(
        "RETURN {} AS v",
        joined(size, " + ", |i| (i % 88).to_string())
    )
}

/// A list join nested in a list item at every level: the planner reads each
/// side's items once, so the plan takes no time that doubles per level.
fn joins_inside_lists(size: usize) -> String {
    let list = nested(size, "[3]", |inner| format!("[1] + [{inner}]"));
    format!("RETURN {list} AS v")
}

fn key_chain(size: usize) -> String {
    let map = nested(size, "3", |inner| format!("{{a: {inner}}}"));
    format!("UNWIND [{map}] AS m RETURN m{} AS v", ".a".repeat(size))
}

fn nested_lists(size: usize) -> String {
    let list = nested(size, "3", |inner| format!("[{inner}]"));
    format!("RETURN {list} AS v")
}

fn nested_maps(size: usize) -> String {
    let map = nested(size, "3", |inner| format!("{{a: {inner}}}"));
    format!("RETURN {map} AS v")
}

fn nested_case(size: usize) -> String {
    let case = nested(size, "19", |inner| {
        format!("CASE WHEN 3 > 1 THEN {inner} ELSE 88 END")
    });
    format!("RETURN {case} AS v")
}

fn nested_calls(size: usize) -> String {
    let call = nested(size, "-3", |inner| format!("abs({inner})"));
    format!("RETURN {call} AS v")
}

fn nested_list_comprehensions(size: usize) -> String {
    let list = nested(size, "[3]", |inner| format!("[x IN {inner} | x]"));
    format!("RETURN {list} AS v")
}

fn not_chain(size: usize) -> String {
    format!("RETURN {}true AS v", "NOT ".repeat(size))
}

fn nested_null_tests(size: usize) -> String {
    let test = nested(size, "x", |inner| format!("({inner}) IS NULL"));
    format!("UNWIND [19] AS x RETURN {test} AS v")
}

fn nested_exists(size: usize) -> String {
    let exists = nested(size, "MATCH (z)", |inner| {
        format!("MATCH (x) WHERE EXISTS {{ {inner} }}")
    });
    format!("{exists} RETURN count(*) AS c")
}

fn nested_call_subqueries(size: usize) -> String {
    nested(size, "RETURN 1 AS x", |inner| {
        format!("CALL {{ {inner} }} RETURN x")
    })
}

fn with_chain(size: usize) -> String {
    format!(
        "MATCH (n:Person) {}RETURN count(n) AS c",
        "WITH n ".repeat(size)
    )
}

fn path_chain(size: usize) -> String {
    let hops = joined(size, "", |i| format!("-[:KNOWS]->(p{i})"));
    format!("MATCH (start){hops} RETURN start")
}

/// The names of the rows after a call without `YIELD` are found on a copy of the plan.
fn path_chain_after_a_call(size: usize) -> String {
    format!("CALL grafeo.procedures() {}", path_chain(size))
}

fn optional_path_chain_after_a_call(size: usize) -> String {
    format!("CALL grafeo.procedures() OPTIONAL {}", path_chain(size))
}

fn pattern_list_after_a_call(size: usize) -> String {
    let edges = joined(size, ", ", |i| format!("(p{i})-[:KNOWS]->(p{})", i + 1));
    format!("CALL grafeo.procedures() MATCH {edges} RETURN p0")
}

fn match_chain(size: usize) -> String {
    let clauses = joined(size, " ", |i| format!("MATCH (p{i}:Person)"));
    format!("{clauses} RETURN count(*) AS c")
}

fn unwind_chain(size: usize) -> String {
    let clauses = joined(size, " ", |i| format!("UNWIND [3] AS u{i}"));
    format!("{clauses} RETURN count(*) AS c")
}

/// Each clause reads what the one before it writes, so each reads its rows
/// whole first.
fn touching_set_chain(size: usize) -> String {
    let clauses = joined(size, " ", |i| match i % 2 {
        0 => "SET n.b = n.a + 1".to_string(),
        _ => "SET n.a = n.b + 1".to_string(),
    });
    format!("MATCH (n:Person) {clauses} RETURN n.a")
}

/// No clause reads what another writes, and each sets its property through the one variable, so it is
/// always the last to: they need no step between them. (Through two variables that may be the same node,
/// one property set twice needs the step.)
fn apart_set_chain(size: usize) -> String {
    let clauses = joined(size, " ", |i| match i % 2 {
        0 => format!("SET n.x = {i}"),
        _ => format!("SET n.y = {i}"),
    });
    format!("MATCH (n:Person) {clauses} RETURN n.x")
}

fn union_chain(size: usize) -> String {
    joined(size, " UNION ALL ", |i| format!("RETURN {i} AS v"))
}

fn except_chain(size: usize) -> String {
    joined(size, " EXCEPT ", |i| format!("RETURN {i} AS v"))
}

fn gql_insert(size: usize) -> String {
    let patterns = joined(size, ", ", |i| format!("(:Person {{v: {i}}})"));
    format!("INSERT {patterns}")
}

fn gql_insert_path(size: usize) -> String {
    let hops = joined(size, "", |i| format!("-[:KNOWS]->(:Person {{v: {i}}})"));
    format!("INSERT (:Person {{v: -1}}){hops}")
}

fn gql_join_chain(size: usize) -> String {
    format!(
        "RETURN {} AS v",
        joined(size, " || ", |i| format!("[{}]", i % 88))
    )
}

fn gql_nested_let(size: usize) -> String {
    let value = nested(size, "3", |inner| format!("LET x = {inner} IN x END"));
    format!("RETURN {value} AS v")
}

fn gql_parenthesized_patterns(size: usize) -> String {
    format!(
        "MATCH {}(a)-[:KNOWS]->(b){} RETURN a",
        "(".repeat(size),
        ")".repeat(size)
    )
}

#[cfg(feature = "cypher")]
fn cypher_create(size: usize) -> String {
    let patterns = joined(size, ", ", |i| format!("(:Person {{v: {i}}})"));
    format!("CREATE {patterns}")
}

#[cfg(feature = "cypher")]
fn cypher_nested_reduce(size: usize) -> String {
    let value = nested(size, "0", |inner| {
        format!("reduce(a = {inner}, x IN [1] | a + x)")
    });
    format!("RETURN {value} AS v")
}

#[cfg(feature = "cypher")]
fn cypher_nested_foreach(size: usize) -> String {
    let body = nested(size, "SET n.x = 3", |inner| {
        format!("FOREACH (i IN [1] | {inner})")
    });
    format!("MATCH (n:Person) {body}")
}

/// The expression shapes GQL and Cypher share, each bounded by the nesting
/// limit, with the size each one runs up to at least: parentheses, lists and
/// chains of `+` nest one level per size, calls, `CASE` and subqueries more.
/// (A chain of `AND`, `OR` or `XOR` is a balanced tree: see
/// [`chains_of_and_or_and_xor_of_any_length_run_on_a_small_stack`].)
fn shared_expression_shapes() -> Vec<Shape> {
    vec![
        ("parentheses", parentheses, NESTING, NESTING - 2),
        (
            "parenthesized sums",
            parenthesized_sums,
            NESTING,
            NESTING / 2 - 2,
        ),
        // `+` is not associative (strings, overflow), so its chain is built
        // from the left, one level per operator.
        ("sum chain", sum_chain, NESTING, NESTING - 2),
        (
            "sum chain over a grouping subquery",
            grouped_subquery_sums,
            NESTING,
            NESTING - 8,
        ),
        ("key access chain", key_chain, NESTING, NESTING / 2 - 2),
        ("nested lists", nested_lists, NESTING, NESTING - 2),
        (
            "joins inside lists",
            joins_inside_lists,
            NESTING,
            NESTING / 2 - 2,
        ),
        ("nested maps", nested_maps, NESTING, NESTING - 2),
        ("nested CASE", nested_case, NESTING, NESTING / 2 - 2),
        (
            "nested function calls",
            nested_calls,
            NESTING,
            NESTING / 2 - 2,
        ),
        (
            "nested list comprehensions",
            nested_list_comprehensions,
            NESTING,
            NESTING / 3 - 2,
        ),
        ("NOT chain", not_chain, NESTING, NESTING - 2),
        (
            "nested null tests",
            nested_null_tests,
            NESTING,
            NESTING / 2 - 2,
        ),
        ("nested EXISTS", nested_exists, NESTING, NESTING / 4 - 2),
        (
            "nested CALL subqueries",
            nested_call_subqueries,
            NESTING,
            NESTING / 4 - 2,
        ),
    ]
}

/// The clause shapes GQL and Cypher share, each bounded by the plan depth
/// limit: each clause is an operator over the one before it.
fn shared_clause_shapes() -> Vec<Shape> {
    vec![
        ("WITH chain", with_chain, MAX_PLAN_DEPTH, MAX_PLAN_DEPTH - 8),
        ("path chain", path_chain, MAX_PLAN_DEPTH, MAX_PLAN_DEPTH - 8),
        (
            "path chain after a call",
            path_chain_after_a_call,
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        (
            "optional path chain after a call",
            optional_path_chain_after_a_call,
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        (
            "pattern list after a call",
            pattern_list_after_a_call,
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 2 - 8,
        ),
        (
            "MATCH chain",
            match_chain,
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        (
            "UNWIND chain",
            unwind_chain,
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        // The step between two clauses that read each other counts as a level.
        (
            "SET chain",
            touching_set_chain,
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 2 - 8,
        ),
    ]
}

#[test]
fn gql_expressions_nest_up_to_the_nesting_limit_and_no_deeper() {
    let mut shapes = shared_expression_shapes();
    shapes.push(("nested LET", gql_nested_let, NESTING, NESTING / 2 - 2));
    // `||` is built from the left, one level per operator, as `+` is.
    shapes.push(("list join chain", gql_join_chain, NESTING, NESTING - 2));
    shapes.push((
        "parenthesized patterns",
        gql_parenthesized_patterns,
        NESTING,
        NESTING / 2 - 2,
    ));
    // EXCEPT is not associative: each one nests a level.
    shapes.push(("EXCEPT chain", except_chain, NESTING, NESTING - 2));
    assert_bounded(Language::Gql, &shapes);
    // A UNION of any number of queries is a balanced tree.
    assert_eq!(run(Language::Gql, union_chain(HUGE)), Ok(HUGE));
}

/// One `LET` of `size` definitions, each reading the one before it.
fn let_chain(size: usize) -> String {
    let definitions = joined(size, ", ", |i| format!("x{} = x{i} + 1", i + 1));
    format!("LET x0 = 1, {definitions}")
}

#[test]
fn gql_clauses_nest_up_to_the_plan_depth_limit_and_no_deeper() {
    let mut shapes = shared_clause_shapes();
    shapes.push((
        "chain of the definitions of one LET",
        |size| format!("{} RETURN x{size} AS x", let_chain(size)),
        MAX_PLAN_DEPTH,
        MAX_PLAN_DEPTH - 8,
    ));
    // An aggregating RETURN walks the plan before its depth is checked.
    shapes.push((
        "chain of the definitions of one LET, then an aggregate",
        |size| format!("{} RETURN count(*) AS c", let_chain(size)),
        MAX_PLAN_DEPTH,
        MAX_PLAN_DEPTH - 8,
    ));
    assert_bounded(Language::Gql, &shapes);
    // Refused before the definition that is an error drops so deep a plan.
    let wrong = format!("{}, y = no_such_function(1) RETURN y", let_chain(HUGE));
    let refused = run(Language::Gql, wrong).unwrap_err();
    assert!(names_limit(&refused, MAX_PLAN_DEPTH), "{refused}");
}

#[cfg(feature = "cypher")]
#[test]
fn cypher_expressions_nest_up_to_the_nesting_limit_and_no_deeper() {
    let mut shapes = shared_expression_shapes();
    shapes.push((
        "nested reduce",
        cypher_nested_reduce,
        NESTING,
        NESTING / 3 - 2,
    ));
    shapes.push((
        "nested FOREACH",
        cypher_nested_foreach,
        NESTING,
        NESTING / 4 - 2,
    ));
    assert_bounded(Language::Cypher, &shapes);
}

#[cfg(feature = "cypher")]
#[test]
fn cypher_clauses_nest_up_to_the_plan_depth_limit_and_no_deeper() {
    assert_bounded(Language::Cypher, &shared_clause_shapes());
    // A Cypher UNION is flat: its branches are inputs of one operator.
    assert_eq!(run(Language::Cypher, union_chain(HUGE)), Ok(HUGE));
}

/// `size` clauses `UNWIND`, then `clause`.
fn after_unwinds(size: usize, clause: &str) -> String {
    format!(
        "{} {clause}",
        joined(size, " ", |i| format!("UNWIND [3] AS u{i}"))
    )
}

/// A filter on the subquery `form` (`EXISTS`, `COUNT` or GQL's `VALUE`) whose body
/// is a `MATCH` and `size` clauses `clause`.
fn subquery_body(size: usize, form: &str, clause: &str) -> String {
    let clauses = joined(size, " ", |i| format!("{clause} (b{i}:A)"));
    // A VALUE that returns a count is translated as a COUNT.
    let (result, test) = match form {
        "VALUE" => ("RETURN max(a.v) AS n ", " >= 0"),
        "COUNT" => ("", " >= 0"),
        _ => ("", ""),
    };
    format!("MATCH (a) WHERE {form} {{ MATCH (a) {clauses} {result}}}{test} RETURN count(*) AS c")
}

/// `size` hops from `a`, each with `edge` and `node` in its brackets.
fn hops_from_a(size: usize, edge: &str, node: &str) -> String {
    let hops = joined(size, "", |i| format!("-[e{i}:E{edge}]->(b{i}{node})"));
    format!("(a){hops}")
}

/// `clause` of `size` repeated GQL patterns, each from the end of the one before, whose nodes and
/// edges read `c` of the rows before the clause, and a `RETURN` of the lists of their edges
/// (`read`) or of none.
fn repeated_from_a(size: usize, clause: &str, read: bool) -> String {
    let parts = joined(size, ", ", |i| {
        let from = i
            .checked_sub(1)
            .map_or("a".to_string(), |i| format!("b{i}"));
        format!("({from})((x{i} {{k: c.k}})-[e{i}:E {{k: c.k}}]->(y{i})){{1,2}}(b{i})")
    });
    let lists = joined(size, ", ", |i| format!("e{i}"));
    let returned = if read {
        lists
    } else {
        "count(*) AS c".to_string()
    };
    format!("MATCH (a), (c) {clause} {parts} RETURN {returned}")
}

/// An `OPTIONAL MATCH` whose `WHERE` is `before`, `size` hops and `after`: where it goes depends
/// on what its subquery reads.
fn optional_where(size: usize, before: &str, after: &str) -> String {
    let path = hops_from_a(size, "", "");
    format!(
        "MATCH (a) OPTIONAL MATCH (a)-[:F]->(b) WHERE {before} {{ MATCH {path} {after} \
         RETURN count(*) AS c"
    )
}

/// Clauses that read which variables the plan so far binds, which walks it: a
/// chain of each, also in the body of a subquery, one after a chain of
/// `UNWIND`, which does not, and one long `OPTIONAL MATCH`.
fn plan_walking_shapes() -> Vec<Shape> {
    let floor = MAX_PLAN_DEPTH / 4;
    vec![
        (
            "MATCH chain in EXISTS",
            |size| subquery_body(size, "EXISTS", "MATCH"),
            MAX_PLAN_DEPTH,
            floor,
        ),
        (
            "MATCH chain in COUNT",
            |size| subquery_body(size, "COUNT", "MATCH"),
            MAX_PLAN_DEPTH,
            floor,
        ),
        (
            "MERGE after UNWIND",
            |size| after_unwinds(size, "MERGE (a:A)"),
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        (
            "CALL after UNWIND",
            |size| after_unwinds(size, "CALL db.labels() YIELD label RETURN count(*) AS c"),
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        (
            "patterns of one OPTIONAL MATCH",
            |size| {
                let patterns = joined(size, ", ", |i| format!("(b{i}:A)"));
                format!("MATCH (a) OPTIONAL MATCH {patterns} RETURN count(*) AS c")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        (
            "patterns of one OPTIONAL MATCH in EXISTS",
            |size| {
                let patterns = joined(size, ", ", |i| format!("(b{i}:A)"));
                format!(
                    "MATCH (a) WHERE EXISTS {{ MATCH (a) OPTIONAL MATCH {patterns} }} \
                     RETURN count(*) AS c"
                )
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        (
            "hops of one OPTIONAL MATCH",
            |size| {
                let path = hops_from_a(size, "", "");
                format!("MATCH (a) OPTIONAL MATCH {path} RETURN count(*) AS c")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        // Filters that read `c` move to the condition of the join, so they
        // take no level each.
        (
            "hops of one OPTIONAL MATCH that read the row before",
            |size| {
                let path = hops_from_a(size, " {k: c.k}", " {k: c.k}");
                format!("MATCH (a), (c) OPTIONAL MATCH {path} RETURN count(*) AS c")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        (
            "hops of a second pattern that shares a name",
            |size| {
                let path = hops_from_a(size, " {k: 1}", " {k: 1}");
                format!("MATCH (a), {path} RETURN count(*) AS c")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 4,
        ),
        (
            "hops before a condition with a subquery",
            |size| {
                let path = hops_from_a(size, "", "");
                format!(
                    "MATCH {path}-[:E]->(z {{k: COUNT {{ MATCH (z)-[:E]->(a) }}}}) RETURN count(*) AS c"
                )
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 16,
        ),
        (
            "patterns whose conditions have a subquery",
            |size| {
                let patterns = joined(size, ", ", |i| {
                    format!("(b{i} {{k: COUNT {{ MATCH (b{i})-[:E]->(b0) }}}})")
                });
                format!("MATCH {patterns} RETURN count(*) AS c")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 4,
        ),
        (
            "hops of an EXISTS in the WHERE of an OPTIONAL MATCH",
            |size| optional_where(size, "EXISTS", "}"),
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 16,
        ),
        (
            "hops of an EXISTS in an EXISTS in the WHERE of an OPTIONAL MATCH",
            |size| {
                let path = hops_from_a(size, "", "");
                optional_where(1, "EXISTS", &format!("WHERE EXISTS {{ MATCH {path} }} }}"))
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 18,
        ),
        (
            "hops of a COUNT in the WHERE of an OPTIONAL MATCH",
            |size| optional_where(size, "COUNT", "} = 0"),
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 16,
        ),
        (
            "LOAD CSV after UNWIND",
            |size| {
                let file = concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../tests/spec/datasets/people.csv"
                );
                let file = file.replace('\\', "/");
                let load = format!("LOAD CSV WITH HEADERS FROM '{file}' AS row");
                after_unwinds(size, &format!("{load} RETURN count(*) AS c"))
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
    ]
}

/// The same, for the chains whose longest accepted one needs more stack than [`STACK`].
fn plan_walking_chains() -> Vec<Shape> {
    let floor = MAX_PLAN_DEPTH / 4;
    vec![
        (
            "MERGE chain",
            |size| joined(size, " ", |i| format!("MERGE (a{i}:A {{v: {i}}})")),
            MAX_PLAN_DEPTH,
            floor,
        ),
        (
            "OPTIONAL MATCH chain",
            |size| {
                let clauses = joined(size, " ", |i| format!("OPTIONAL MATCH (a{i}:A)"));
                format!("{clauses} RETURN count(*) AS c")
            },
            MAX_PLAN_DEPTH,
            floor,
        ),
        (
            "OPTIONAL MATCH chain in EXISTS",
            |size| subquery_body(size, "EXISTS", "OPTIONAL MATCH"),
            MAX_PLAN_DEPTH,
            floor,
        ),
        (
            "OPTIONAL MATCH chain in COUNT",
            |size| subquery_body(size, "COUNT", "OPTIONAL MATCH"),
            MAX_PLAN_DEPTH,
            floor,
        ),
    ]
}

/// Asserts that each of `shapes` runs at its floor and fails with the error of its limit at
/// [`HUGE`], without a search for the size between.
fn assert_refused_beyond_the_limit(language: Language, shapes: &[Shape]) {
    for &(name, shape, limit, floor) in shapes {
        let accepted = run(language, shape(floor));
        assert!(
            accepted.is_ok(),
            "{language:?}, {name}, size {floor}: {accepted:?}"
        );
        let refused = run(language, shape(HUGE)).unwrap_err();
        assert!(
            names_limit(&refused, limit),
            "{language:?}, {name}: {refused}"
        );
    }
}

/// A chain of loads multiplies its rows, so only its refusal runs; the file is not opened.
fn load_chain(size: usize) -> String {
    let clauses = joined(size, " ", |i| {
        format!("LOAD CSV FROM 'nobody-wrote-this.csv' AS r{i}")
    });
    format!("{clauses} RETURN count(*) AS c")
}

fn assert_plan_walking_clauses_bounded(language: Language, shapes: &[Shape]) {
    assert_refused_beyond_the_limit(language, &plan_walking_chains());
    assert_bounded(language, &plan_walking_shapes());
    assert_bounded(language, shapes);
    let refused = run(language, load_chain(HUGE)).unwrap_err();
    assert!(names_limit(&refused, MAX_PLAN_DEPTH), "{refused}");
}

#[test]
fn gql_clauses_that_read_the_variables_before_them_stop_at_the_plan_depth_limit() {
    let insert: Shape = (
        "INSERT after UNWIND",
        |size| after_unwinds(size, "INSERT (a:A)"),
        MAX_PLAN_DEPTH,
        MAX_PLAN_DEPTH - 8,
    );
    let union: Shape = (
        "hops of a union in an OPTIONAL MATCH",
        |size| {
            let path = hops_from_a(size, "", "");
            format!("MATCH (a) OPTIONAL MATCH ({path} | (a)-[:F]->(b0)) RETURN count(*) AS c")
        },
        MAX_PLAN_DEPTH,
        MAX_PLAN_DEPTH - 16,
    );
    let first_union: Shape = (
        "hops of a union",
        |size| {
            let path = hops_from_a(size, "", "");
            format!("MATCH ({path} | (a)-[:F]->(b0)) RETURN count(*) AS c")
        },
        MAX_PLAN_DEPTH,
        MAX_PLAN_DEPTH - 16,
    );
    let before_union: Shape = (
        "patterns before a union",
        |size| {
            let patterns = joined(size, ", ", |i| format!("(b{i}:A)"));
            format!("MATCH {patterns}, ((a)-[:E]->(b) | (a)-[:F]->(b)) RETURN count(*) AS c")
        },
        MAX_PLAN_DEPTH,
        MAX_PLAN_DEPTH - 16,
    );
    let value_count: Shape = (
        "hops of a VALUE that counts in the WHERE of an OPTIONAL MATCH",
        |size| optional_where(size, "VALUE", "RETURN count(*) AS n } = 0"),
        MAX_PLAN_DEPTH,
        MAX_PLAN_DEPTH - 16,
    );
    let value: Shape = (
        "hops of a VALUE in the WHERE of an OPTIONAL MATCH",
        |size| optional_where(size, "VALUE", "RETURN max(a.v) AS n } = 0"),
        MAX_PLAN_DEPTH,
        MAX_PLAN_DEPTH - 16,
    );
    let shapes = [
        insert,
        union,
        first_union,
        before_union,
        value_count,
        value,
        (
            "nodes repeated once of one OPTIONAL MATCH that read the row before",
            |size| {
                let nodes = joined(size, ", ", |i| {
                    format!("((x{i}:A) WHERE x{i}.k = c.k){{1}}")
                });
                format!("MATCH (c) OPTIONAL MATCH {nodes} RETURN size(x0) AS s")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 2 - 8,
        ),
        (
            "nodes repeated once of one MATCH that read the row before",
            |size| {
                let nodes = joined(size, ", ", |i| {
                    format!("((x{i}:A) WHERE x{i}.k = c.k){{1}}")
                });
                format!("MATCH (c) MATCH {nodes} RETURN size(x0) AS s")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 4,
        ),
        (
            "repeated patterns of one MATCH whose lists are read",
            |size| repeated_from_a(size, "MATCH", true),
            MAX_PLAN_DEPTH,
            16,
        ),
        (
            "repeated patterns of one MATCH whose lists nothing reads",
            |size| repeated_from_a(size, "MATCH", false),
            MAX_PLAN_DEPTH,
            16,
        ),
        (
            "repeated patterns of one OPTIONAL MATCH whose lists are read",
            |size| repeated_from_a(size, "OPTIONAL MATCH", true),
            MAX_PLAN_DEPTH,
            16,
        ),
        (
            "repeated patterns of one OPTIONAL MATCH whose lists nothing reads",
            |size| repeated_from_a(size, "OPTIONAL MATCH", false),
            MAX_PLAN_DEPTH,
            16,
        ),
    ];
    assert_plan_walking_clauses_bounded(Language::Gql, &shapes);
    let chains: [Shape; 2] = [
        (
            "OPTIONAL MATCH chain in VALUE",
            |size| subquery_body(size, "VALUE", "OPTIONAL MATCH"),
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 4,
        ),
        (
            "MATCH chain in VALUE",
            |size| subquery_body(size, "VALUE", "MATCH"),
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 4,
        ),
    ];
    assert_refused_beyond_the_limit(Language::Gql, &chains);
}

/// The body of an `EXISTS` of `size` patterns behind commas, each from the end of the one before
/// it and with a condition that reads `c` of the row around it: hops, or parts repeated once.
fn exists_that_reads_the_row(test: &str, size: usize, repeated: bool) -> String {
    let patterns = joined(size, ", ", |i| {
        let from = i
            .checked_sub(1)
            .map_or("a".to_string(), |i| format!("b{i}"));
        if repeated {
            format!("({from}) ((x{i})-[:E]->() WHERE x{i}.k = c.k){{1}} (b{i})")
        } else {
            format!("({from})-[:E]->(b{i} WHERE b{i}.k = c.k)")
        }
    });
    format!("{test} {{ MATCH {patterns} }}")
}

/// A condition that reads the row goes above the join of its pattern where the subquery runs
/// once over the values of all rows, one level more than the statement was checked for.
#[test]
fn an_exists_whose_patterns_read_the_row_runs_on_a_small_stack() {
    let alone: [Shape; 4] = [
        (
            "hops of an EXISTS that read the row",
            |size| {
                let test = exists_that_reads_the_row("EXISTS", size, false);
                format!("MATCH (a), (c) WHERE {test} RETURN count(*) AS c")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 16,
        ),
        (
            "hops of a NOT EXISTS that read the row",
            |size| {
                let test = exists_that_reads_the_row("NOT EXISTS", size, false);
                format!("MATCH (a), (c) WHERE {test} RETURN count(*) AS c")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 16,
        ),
        (
            "repeated parts of an EXISTS that read the row",
            |size| {
                let test = exists_that_reads_the_row("EXISTS", size, true);
                format!("MATCH (a), (c) WHERE {test} RETURN count(*) AS c")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 16,
        ),
        (
            "repeated parts of a VALUE that read the row",
            |size| {
                let body = exists_that_reads_the_row("VALUE", size, true)
                    .replace(" }", " RETURN count(*) AS n }");
                format!("MATCH (a), (c) RETURN {body} AS n")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 16,
        ),
    ];
    assert_bounded(Language::Gql, &alone);
}

/// The clauses around such an `EXISTS` are on the stack with it: as many of each kind as the
/// limit accepts, around a body on either side of where it goes from one run to one per row.
#[test]
fn clauses_around_an_exists_that_reads_the_row_run_on_a_small_stack() {
    type Around = fn(&str, usize) -> String;
    // A chain of OPTIONAL MATCH and nested EXISTS need more stack than this without any such
    // condition: they stop at the size here
    let kinds: [(&str, Around, usize); 8] = [
        (
            "hops before",
            |test, size| {
                let hops = "-[:E]->()".repeat(size);
                format!("MATCH (c), (a){hops} WHERE {test} RETURN a.k AS n")
            },
            MAX_PLAN_DEPTH,
        ),
        (
            "patterns before",
            |test, size| {
                let patterns = joined(size, "", |i| format!(", (p{i})"));
                format!("MATCH (c), (a){patterns} WHERE {test} RETURN a.k AS n")
            },
            MAX_PLAN_DEPTH,
        ),
        (
            "MATCH after",
            |test, size| {
                let clauses = joined(size, " ", |i| format!("MATCH (p{i})"));
                format!("MATCH (c), (a) WHERE {test} {clauses} RETURN a.k AS n")
            },
            MAX_PLAN_DEPTH,
        ),
        (
            "LET after",
            |test, size| {
                let clauses = joined(size, " ", |i| format!("LET v{i} = a.k + {i}"));
                format!("MATCH (c), (a) WHERE {test} {clauses} RETURN a.k AS n")
            },
            MAX_PLAN_DEPTH,
        ),
        (
            "NEXT after",
            |test, size| {
                let clauses = " NEXT RETURN n".repeat(size);
                format!("MATCH (c), (a) WHERE {test} RETURN a.k AS n{clauses}")
            },
            MAX_PLAN_DEPTH,
        ),
        (
            "CALL around",
            |test, size| {
                let body = format!("MATCH (c), (a) WHERE {test} RETURN a.k AS n");
                nested(size, &body, |inner| format!("CALL {{ {inner} }} RETURN n"))
            },
            MAX_PLAN_DEPTH,
        ),
        (
            "OPTIONAL MATCH after",
            |test, size| {
                let clauses = joined(size, " ", |i| format!("OPTIONAL MATCH (p{i})"));
                format!("MATCH (c), (a) WHERE {test} {clauses} RETURN a.k AS n")
            },
            MAX_PLAN_DEPTH / 4,
        ),
        (
            "EXISTS around",
            |test, size| {
                let inner = format!("EXISTS {{ MATCH (c), (a) WHERE {test} }}");
                let test = nested(size, &inner, |inner| {
                    format!("EXISTS {{ MATCH (a) WHERE {inner} }}")
                });
                format!("MATCH (a) WHERE {test} RETURN a.k AS n")
            },
            8,
        ),
    ];
    for (kind, around, most) in kinds {
        for test in ["EXISTS", "NOT EXISTS"] {
            for repeated in [false, true] {
                for size in [20, 40, 62, 63, 90] {
                    let body = exists_that_reads_the_row(test, size, repeated);
                    let (mut accepted, mut refused) = (0, most + 1);
                    if let Err(error) = run(Language::Gql, around(&body, 0)) {
                        panic!("{kind}, none, {test} of {size}: {error}");
                    }
                    while refused - accepted > 1 {
                        let clauses = accepted + (refused - accepted) / 2;
                        match run(Language::Gql, around(&body, clauses)) {
                            Ok(_) => accepted = clauses,
                            Err(error) => {
                                assert!(
                                    names_limit(&error, MAX_PLAN_DEPTH)
                                        || names_limit(&error, NESTING),
                                    "{kind}, {clauses}, {test} of {size}: {error}"
                                );
                                refused = clauses;
                            }
                        }
                    }
                    assert!(accepted > 0, "{kind}, {test} of {size}");
                }
            }
        }
    }
    // The deepest of the nested ones needs no more than in 0.6.4, which took 740 KiB
    let (_, around, _) = kinds[7];
    let deepest = around(&exists_that_reads_the_row("EXISTS", 90, false), 15);
    on_stack(740 * 1024, move || {
        GrafeoDB::new_in_memory()
            .execute(&deepest)
            .map(drop)
            .expect("the deepest EXISTS around such an EXISTS runs");
    });
}

#[cfg(feature = "cypher")]
#[test]
fn cypher_clauses_that_read_the_variables_before_them_stop_at_the_plan_depth_limit() {
    let floor = MAX_PLAN_DEPTH / 4;
    let shapes: Vec<Shape> = vec![
        (
            "CREATE after UNWIND",
            |size| after_unwinds(size, "CREATE (a:A)"),
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        (
            "WITH * chain",
            |size| {
                let clauses = joined(size, " ", |i| format!("WITH *, {i} AS x{i}"));
                format!("WITH 1 AS o {clauses} RETURN o")
            },
            MAX_PLAN_DEPTH,
            floor,
        ),
        (
            "FOREACH chain",
            |size| {
                joined(size, " ", |_| {
                    "FOREACH (y IN [1] | CREATE (:A))".to_string()
                })
            },
            MAX_PLAN_DEPTH,
            floor,
        ),
        (
            "CALL subquery chain",
            |size| joined(size, " ", |_| "CALL { CREATE (:A) }".to_string()),
            MAX_PLAN_DEPTH,
            floor,
        ),
        (
            "pattern comprehension",
            |size| format!("MATCH (a) RETURN [{} | 1] AS l", hops_from_a(size, "", "")),
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        (
            "pattern comprehension of the first clause",
            |size| format!("RETURN [{} | 1] AS l", hops_from_a(size, "", "")),
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        (
            "hops of a pattern in the WHERE of an OPTIONAL MATCH",
            |size| {
                let hops = "-[:E]->()".repeat(size);
                format!(
                    "MATCH (a) OPTIONAL MATCH (a)-[:F]->(b) WHERE (b){hops} RETURN count(*) AS c"
                )
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 18,
        ),
        (
            "pattern comprehension in the WHERE of an OPTIONAL MATCH",
            |size| {
                let path = hops_from_a(size, "", "");
                format!(
                    "MATCH (a) OPTIONAL MATCH (a)-[:F]->(b) WHERE size([{path} | 1]) = 0 \
                     RETURN count(*) AS c"
                )
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 16,
        ),
    ];
    let named_merge: Shape = (
        "hops of a named MERGE",
        |size| {
            let path = hops_from_a(size, "", "");
            format!("MATCH (a) MERGE w = {path} RETURN count(*) AS c")
        },
        MAX_PLAN_DEPTH,
        floor,
    );
    assert_refused_beyond_the_limit(Language::Cypher, &[named_merge]);
    assert_plan_walking_clauses_bounded(Language::Cypher, &shapes);
    // A CREATE that reads the graph does not join the one before it, also in a FOREACH. A few of
    // these fail for another reason (an EXISTS that reads no variable), so only the refusal runs.
    let creates = joined(HUGE, " ", |i| {
        let value = "CASE WHEN EXISTS { MATCH (:A)-[:Z]->() } THEN 1 ELSE 0 END";
        format!("CREATE (n{i}:B {{v: {value}}})-[:R]->(m{i})")
    });
    let statement = format!("FOREACH (x IN [1] | {creates})");
    let refused = run(Language::Cypher, statement).unwrap_err();
    assert!(names_limit(&refused, MAX_PLAN_DEPTH), "{refused}");
}

/// A pattern far beyond the limit is refused before the error in its last element is found, so no
/// plan of its size is built.
#[test]
fn a_very_long_pattern_is_refused_before_what_follows_it() {
    const SIZE: usize = 3 * HUGE;
    let last = "(z {k: no_function(1)})";
    let hops = hops_from_a(SIZE, "", "");
    let patterns = joined(SIZE, ", ", |i| format!("(b{i} {{k: 1}})"));
    let mut statements = vec![];
    for pattern in [
        format!("{hops}-[:E]->{last}"),
        format!("(a), {hops}-[:E]->{last}"),
        format!("{patterns}, {last}"),
    ] {
        for statement in [
            format!("MATCH {pattern} RETURN 1 AS c"),
            format!("MATCH (o) OPTIONAL MATCH {pattern} RETURN 1 AS c"),
            format!("MATCH (o) WHERE EXISTS {{ MATCH {pattern} }} RETURN 1 AS c"),
        ] {
            #[cfg(feature = "cypher")]
            statements.push((Language::Cypher, statement.clone()));
            statements.push((Language::Gql, statement));
        }
        #[cfg(feature = "sql-pgq")]
        statements.push((
            Language::SqlPgq,
            format!("SELECT * FROM GRAPH_TABLE (MATCH {pattern} COLUMNS (1 AS c))"),
        ));
    }
    for (language, statement) in statements {
        let start: String = statement.chars().take(60).collect();
        let refused = run(language, statement).unwrap_err();
        assert!(
            names_limit(&refused, MAX_PLAN_DEPTH),
            "{language:?}: {start}: {refused}"
        );
    }
}

/// The limit is on the operators of a plan, and a path search is one of them however long the path
/// it looks for.
#[test]
fn a_path_search_for_a_very_long_path_runs() {
    const SIZE: usize = 2 * MAX_PLAN_DEPTH;
    let ends = on_small_stack(|| {
        let db = GrafeoDB::new_in_memory();
        let hops = joined(SIZE, "", |i| format!("-[:E]->(:P {{k: {}}})", i + 1));
        db.execute(&format!("INSERT (:P {{k: 0}}){hops}")).unwrap();
        let path = hops_from_a(SIZE, "", "");
        ["ANY SHORTEST", "ANY", "ALL SHORTEST"].map(|search| {
            let statement = format!(
                "MATCH (a {{k: 0}}) MATCH {search} {path} RETURN a.k, b{}.k",
                SIZE - 1
            );
            execute(&db, Language::Gql, &statement).unwrap()
        })
    });
    let whole = vec![vec![
        Value::Int64(0),
        Value::Int64(i64::try_from(SIZE).unwrap()),
    ]];
    assert_eq!(ends, [whole.clone(), whole.clone(), whole]);
}

/// A `CREATE` right after one joins its operator, so a script of them may be any length.
#[cfg(feature = "cypher")]
#[test]
fn cypher_create_clauses_may_be_any_number() {
    let creates = joined(HUGE, " ", |i| format!("CREATE (:A {{v: {i}}})"));
    assert_eq!(run(Language::Cypher, creates), Ok(0));
}

/// The clauses of a Cypher statement add up to a bound of its plan's depth, which is measured
/// only when the bound passes the limit. A clause far too deep is refused wherever it comes:
/// right before the bound passes the limit, right after, and right after a measure.
#[cfg(feature = "cypher")]
#[test]
fn cypher_clauses_too_deep_are_refused_after_any_number_of_shallow_ones() {
    let shallow: [(&str, fn(usize) -> String); 4] = [
        ("UNWIND", |i| format!("UNWIND [3] AS u{i}")),
        ("MATCH", |i| format!("MATCH (p{i}:Person)")),
        ("hop", |i| format!("MATCH (p{i})-[:KNOWS]->(q{i})")),
        ("WITH WHERE", |i| format!("WITH {i} AS w WHERE w > {i}")),
    ];
    let size = 3_000;
    let path = hops_from_a(size, "", "");
    let nodes = joined(size, ", ", |i| format!("(b{i})"));
    let merges = joined(size, " ", |i| format!("MERGE (b{i}:A {{v: {i}}})"));
    let stars = joined(size, " ", |i| format!("WITH *, {i} AS x{i}"));
    let deep = [
        ("hops", format!("MATCH {path}")),
        ("patterns", format!("MATCH {nodes}")),
        ("projections", stars),
        (
            "subquery",
            format!("CALL {{ MATCH {path} RETURN 1 AS one }}"),
        ),
        ("updates", format!("FOREACH (x IN [1] | {merges})")),
        (
            "condition",
            format!("MATCH (a) WHERE EXISTS {{ MATCH {path} }}"),
        ),
    ];
    // Around each count of shallow clauses whose bound passes the limit for the first time.
    let counts = [
        0, 1, 19, 20, 21, 22, 23, 40, 41, 42, 43, 44, 125, 126, 127, 128,
    ];
    for (shallow_name, shallow) in shallow {
        for (deep_name, deep) in &deep {
            for count in counts {
                let before = joined(count, " ", shallow);
                let statement = format!("{before} {deep} WITH 1 AS y MATCH (z) RETURN z");
                let refused = run(Language::Cypher, statement).unwrap_err();
                assert!(
                    names_limit(&refused, MAX_PLAN_DEPTH),
                    "{count} {shallow_name}, then {deep_name}: {refused}"
                );
            }
        }
    }
}

/// Shallow clauses, short patterns, subqueries and updates in turn: refused at the limit only.
#[cfg(feature = "cypher")]
#[test]
fn cypher_mixed_clauses_run_up_to_the_plan_depth_limit() {
    let mixed: Shape = (
        "mixed clauses",
        |size| {
            let clauses = joined(size, " ", |i| match i % 7 {
                0 => format!("UNWIND [3] AS u{i}"),
                1 => format!("MATCH (p{i}:Person {{v: {i}}})-[:KNOWS]->(q{i}:Person)"),
                2 => format!("CALL {{ MATCH (c:Person) RETURN count(*) AS c{i} }}"),
                3 => format!("WITH *, {i} AS w{i} WHERE w{i} > 3"),
                4 => format!("FOREACH (x IN [1] | CREATE (:A {{v: {i}}}))"),
                5 => format!("OPTIONAL MATCH (o{i}:Person) WHERE o{i}.v = {i}"),
                _ => format!("MATCH (m{i}:Person), (n{i}) WHERE m{i}.v = n{i}.v + {i}"),
            });
            format!("{clauses} RETURN count(*) AS c")
        },
        MAX_PLAN_DEPTH,
        MAX_PLAN_DEPTH / 4,
    );
    assert_bounded(Language::Cypher, &[mixed]);
}

/// The longest chain of write clauses that each read the one before: each step between two of
/// them counts as a level, so one clause more than about half the plan depth limit is refused
/// with the depth error, and the longest accepted statement, its EXPLAIN and its PROFILE run on
/// the small stack with a row to write.
#[test]
fn a_chain_of_touching_write_clauses_runs_on_a_small_stack_up_to_the_depth_limit() {
    let mut languages = vec![Language::Gql];
    #[cfg(feature = "cypher")]
    languages.push(Language::Cypher);
    for language in languages {
        let longest = largest_accepted(language, touching_set_chain, MAX_PLAN_DEPTH);
        assert!(
            (MAX_PLAN_DEPTH / 2 - 8..=MAX_PLAN_DEPTH / 2).contains(&longest),
            "{language:?}: {longest} clauses"
        );
        let (values, refused) = on_small_stack(move || {
            let db = GrafeoDB::new_in_memory();
            db.execute("INSERT (:Person {a: 0, b: 0})").unwrap();
            let chain = touching_set_chain(longest);
            let plan = execute(&db, language, &format!("EXPLAIN {chain}")).unwrap();
            let steps = format!("{plan:?}").matches("Eager").count();
            assert!(steps >= longest - 1, "{language:?}: {steps} steps");
            execute(&db, language, &format!("PROFILE {chain}")).unwrap();
            let values = execute(&db, language, &chain).unwrap();
            let refused = execute(&db, language, &touching_set_chain(longest + 1))
                .unwrap_err()
                .to_string();
            (values, refused)
        });
        // PROFILE runs the statement too, so the chain ran twice.
        let (mut a, mut b) = (0_i64, 0_i64);
        for _ in 0..2 {
            for clause in 0..longest {
                if clause % 2 == 0 {
                    b = a + 1;
                } else {
                    a = b + 1;
                }
            }
        }
        assert_eq!(values, [[Value::Int64(a)]], "{language:?}");
        assert!(
            names_limit(&refused, MAX_PLAN_DEPTH),
            "{language:?}, {} clauses: {refused}",
            longest + 1
        );
    }
}

/// A chain of write clauses without steps between them adds no plan level: 10,000 of them run
/// on the small stack, write their row, and their plan has no step.
#[test]
fn a_chain_of_write_clauses_without_steps_has_no_depth_limit() {
    let mut languages = vec![Language::Gql];
    #[cfg(feature = "cypher")]
    languages.push(Language::Cypher);
    for language in languages {
        let (steps, values) = on_small_stack(move || {
            let db = GrafeoDB::new_in_memory();
            db.execute("INSERT (:Person {x: 0, y: 0})").unwrap();
            let chain = apart_set_chain(HUGE);
            let plan = execute(&db, language, &format!("EXPLAIN {chain}")).unwrap();
            let steps = format!("{plan:?}").matches("Eager").count();
            (steps, execute(&db, language, &chain).unwrap())
        });
        assert_eq!(steps, 0, "{language:?}");
        let last_even = i64::try_from((HUGE - 1) / 2 * 2).unwrap();
        assert_eq!(values, [[Value::Int64(last_even)]], "{language:?}");
    }
}

// ---------------------------------------------------------------------------
// SPARQL, Gremlin, GraphQL and SQL/PGQ
// ---------------------------------------------------------------------------

#[cfg(feature = "sparql")]
#[test]
fn sparql_queries_nest_up_to_their_limits_and_no_deeper() {
    fn filter(expression: &str) -> String {
        format!("SELECT ?x WHERE {{ ?x ?p ?o FILTER({expression}) }}")
    }
    // The group of the WHERE clause nests two levels, the FILTER one.
    let shapes: Vec<Shape> = vec![
        (
            "parentheses",
            |size| filter(&format!("{}?o > 3{}", "(".repeat(size), ")".repeat(size))),
            NESTING,
            NESTING - 6,
        ),
        (
            "sum chain",
            |size| filter(&format!("?o = {}", joined(size, " + ", |i| i.to_string()))),
            NESTING,
            NESTING - 6,
        ),
        (
            "nested groups",
            |size| {
                format!(
                    "SELECT ?x WHERE {}?x ?p ?o{}",
                    "{ ".repeat(size),
                    " }".repeat(size)
                )
            },
            NESTING,
            NESTING / 2 - 2,
        ),
        (
            "nested path groups",
            |size| {
                format!(
                    "SELECT ?x WHERE {{ ?x {}<p>{} ?y }}",
                    "(".repeat(size),
                    ")".repeat(size)
                )
            },
            NESTING,
            NESTING - 3,
        ),
        (
            "triple patterns",
            |size| {
                let triples = joined(size, " . ", |i| format!("?x <p{i}> ?o{i}"));
                format!("SELECT ?x WHERE {{ {triples} }}")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 2 - 8,
        ),
        (
            "OPTIONAL chain",
            |size| {
                let optionals = joined(size, " ", |i| format!("OPTIONAL {{ ?x <p{i}> ?o{i} }}"));
                format!("SELECT ?x WHERE {{ ?x ?p ?o {optionals} }}")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 2 - 8,
        ),
        (
            "MINUS chain",
            |size| {
                let minuses = joined(size, " ", |i| format!("MINUS {{ ?x <p{i}> ?o{i} }}"));
                format!("SELECT ?x WHERE {{ ?x ?p ?o {minuses} }}")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 2 - 8,
        ),
    ];
    assert_bounded(Language::Sparql, &shapes);
}

#[cfg(feature = "gremlin")]
fn gremlin_has_chain(size: usize) -> String {
    let steps = joined(size, "", |i| format!(".has('p{i}', {i})"));
    format!("g.V(){steps}")
}

#[cfg(feature = "gremlin")]
#[test]
fn gremlin_traversals_nest_up_to_their_limits_and_no_deeper() {
    // A nested traversal nests two levels.
    let shapes: Vec<Shape> = vec![
        (
            "nested not",
            |size| {
                format!(
                    "g.V().where({}out(){})",
                    "not(".repeat(size),
                    ")".repeat(size)
                )
            },
            NESTING,
            NESTING / 2 - 4,
        ),
        (
            "nested union",
            |size| {
                format!(
                    "g.V().union({}out(){})",
                    "union(".repeat(size),
                    ")".repeat(size)
                )
            },
            NESTING,
            NESTING / 2 - 4,
        ),
        (
            "step chain",
            |size| format!("g.V(){}", ".out()".repeat(size)),
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 2 - 8,
        ),
        (
            "has chain",
            gremlin_has_chain,
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 2 - 8,
        ),
        (
            "steps in a union",
            |size| format!("g.V().union(__{}, __.out('E'))", ".out('E')".repeat(size)),
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 16,
        ),
        (
            "steps in a coalesce",
            |size| {
                format!(
                    "g.V().coalesce(__{}, __.out('E'))",
                    ".out('E')".repeat(size)
                )
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 16,
        ),
        (
            "steps in an optional",
            |size| format!("g.V().optional(__{})", ".out('E')".repeat(size)),
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 16,
        ),
        (
            "steps in a branch of a choose",
            |size| {
                format!(
                    "g.V().choose(__.out('E'), __{}, __.in('E'))",
                    ".out('E')".repeat(size)
                )
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 16,
        ),
    ];
    assert_bounded(Language::Gremlin, &shapes);
}

/// `size` steps in a row in the traversal of a filter step: each nests in the condition
/// of the one before it.
#[cfg(feature = "gremlin")]
const LONG_CONDITIONS: [(&str, fn(usize) -> String); 6] = [
    ("where", |size| {
        format!("g.V().where(__{})", ".out('E')".repeat(size))
    }),
    ("not", |size| {
        format!("g.V().not(__{})", ".out('E')".repeat(size))
    }),
    ("and", |size| {
        format!("g.V().and(__{}, __.has('v'))", ".in('E')".repeat(size))
    }),
    ("or", |size| {
        format!("g.V().or(__.has('w'), __{})", ".both('E')".repeat(size))
    }),
    ("choose", |size| {
        format!(
            "g.V().choose(__{}, __.out('E'), __.in('E'))",
            ".out('E')".repeat(size)
        )
    }),
    // The steps are split over nested filter steps.
    ("where in where", |size| {
        let steps = ".out('E')".repeat(size.div_ceil(2));
        format!("g.V().where(__{steps}.where(__{steps}))")
    }),
];

#[cfg(feature = "gremlin")]
#[test]
fn a_long_gremlin_condition_nests_up_to_the_plan_depth_limit_and_no_deeper() {
    // The sizes far beyond the limit, in a child first: they ended the process.
    let wrong: Vec<String> = LONG_CONDITIONS
        .iter()
        .filter_map(|(name, _)| {
            let given = in_a_child(name);
            let refused = matches!(&given, Err(error) if names_limit(error, MAX_PLAN_DEPTH));
            (!refused).then(|| format!("{name}: {given:?}"))
        })
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    for (name, shape) in LONG_CONDITIONS {
        assert_eq!(run(Language::Gremlin, shape(30)), Ok(0), "{name}, 30 steps");
        let longest = run_with_room(shape(MAX_PLAN_DEPTH / 2 - 8));
        assert_eq!(longest, Ok(0), "{name}");
        let beyond = run_with_room(shape(MAX_PLAN_DEPTH / 2)).expect_err(name);
        assert!(names_limit(&beyond, MAX_PLAN_DEPTH), "{name}: {beyond}");
    }
}

/// Runs a Gremlin statement on 2 MiB instead of [`STACK`]: each step of a condition nests
/// a subquery, whose planning takes about 18 KiB, so the longest condition the limit
/// accepts needs more than 1 MiB until those frames shrink.
#[cfg(feature = "gremlin")]
fn run_with_room(statement: String) -> Result<usize, String> {
    on_stack(2 * 1024 * 1024, move || {
        execute(&GrafeoDB::new_in_memory(), Language::Gremlin, &statement)
            .map(|rows| rows.len())
            .map_err(|e| e.to_string())
    })
}

/// Conditions that a traversal of a filter step nests without a level of the plan for
/// each: `and()` and `or()` of one traversal are that traversal.
#[cfg(feature = "gremlin")]
#[test]
fn a_gremlin_condition_counts_only_the_levels_of_its_plan() {
    let groups = NESTING / 2 - 4;
    let steps = ".out('E')".repeat(MAX_PLAN_DEPTH / 2 - 8);
    for group in ["and(", "or("] {
        let statement = format!(
            "g.V().where({}__{steps}{})",
            group.repeat(groups),
            ")".repeat(groups)
        );
        assert_eq!(run_with_room(statement), Ok(0), "{group}");
    }
}

const CHILD_VAR: &str = "GRAFEO_STATEMENT_DEPTH_CHILD";
/// What the child prints before the number of rows and before an error.
const ACCEPTED: &str = "accepted: ";
const REFUSED: &str = "refused: ";

/// The child: runs one statement that ended the process, and prints its number of rows or
/// its error. A no-op when run directly.
#[test]
fn statement_depth_child() {
    let Ok(name) = std::env::var(CHILD_VAR) else {
        return;
    };
    let given = match name.as_str() {
        "conditions beside an EXISTS" => {
            selected(Some(PATH), Language::Gql, conditions_beside_an_exists(HUGE)).map(|values| {
                assert_eq!(values, [1]);
                values.len()
            })
        }
        #[cfg(feature = "gremlin")]
        name => {
            let shapes: HashMap<_, _> = LONG_CONDITIONS.into();
            run(Language::Gremlin, shapes[name](HUGE))
        }
        #[cfg(not(feature = "gremlin"))]
        name => panic!("no statement `{name}`"),
    };
    match given {
        Ok(rows) => println!("\n{ACCEPTED}{rows}"),
        Err(error) => println!("\n{REFUSED}{error}"),
    }
}

/// What the child gives for `name`; `Err` too when the process died.
fn in_a_child(name: &str) -> Result<usize, String> {
    let output = child_process::output(
        grafeo_common::child_test!("statement_depth_child").env(CHILD_VAR, name),
    )
    .map_err(|error| error.to_string())?;
    let printed = String::from_utf8_lossy(&output.stdout).into_owned();
    if let Some(rows) = printed.lines().find_map(|line| line.strip_prefix(ACCEPTED)) {
        return Ok(rows.parse().unwrap());
    }
    Err(printed.split_once(REFUSED).map_or_else(
        || format!("the process died: {}", output.status),
        |(_, error)| error.to_string(),
    ))
}

#[cfg(feature = "graphql")]
#[test]
fn graphql_queries_nest_up_to_their_limits_and_no_deeper() {
    let shapes: Vec<Shape> = vec![
        (
            "nested selections",
            |size| {
                format!(
                    "{{ {}name{} }}",
                    "person { ".repeat(size),
                    " }".repeat(size)
                )
            },
            NESTING,
            NESTING / 2 - 2,
        ),
        (
            "nested list argument",
            |size| {
                format!(
                    "{{ person(tags: {}3{}) {{ name }} }}",
                    "[".repeat(size),
                    "]".repeat(size)
                )
            },
            NESTING,
            NESTING - 3,
        ),
    ];
    assert_bounded(Language::GraphQl, &shapes);
}

/// `size` fragments, each with `selection` around the spread of the next one.
#[cfg(feature = "graphql")]
fn fragment_chain(size: usize, selection: impl Fn(String) -> String) -> String {
    let fragments = joined(size, " ", |i| {
        let next = selection(format!("...F{}", i + 1));
        format!("fragment F{i} on Person {{ {next} }}")
    });
    format!("{{ person {{ ...F0 }} }} {fragments} fragment F{size} on Person {{ name }}")
}

#[cfg(feature = "graphql")]
#[test]
fn graphql_fragments_nest_up_to_the_plan_depth_limit_and_no_deeper() {
    let shapes: Vec<Shape> = vec![
        (
            "fragment chain",
            |size| fragment_chain(size, |next| next),
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        (
            "relationship in each fragment",
            |size| fragment_chain(size, |next| format!("knows {{ {next} }}")),
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 2 - 8,
        ),
    ];
    assert_bounded(Language::GraphQl, &shapes);
    #[cfg(feature = "triple-store")]
    assert_bounded(Language::GraphQlOverRdf, &shapes);
}

#[cfg(feature = "sql-pgq")]
#[test]
fn sql_pgq_queries_nest_up_to_their_limits_and_no_deeper() {
    fn filter(expression: &str) -> String {
        format!("SELECT * FROM GRAPH_TABLE (MATCH (n) WHERE {expression} COLUMNS (n.v AS v))")
    }
    let shapes: Vec<Shape> = vec![
        (
            "parentheses",
            |size| filter(&format!("{}n.v > 3{}", "(".repeat(size), ")".repeat(size))),
            NESTING,
            NESTING - 3,
        ),
        (
            "nested CASE",
            |size| {
                let case = nested(size, "1", |inner| {
                    format!("CASE WHEN true THEN {inner} ELSE 0 END")
                });
                filter(&format!("{case} = 1"))
            },
            NESTING,
            NESTING / 3 - 2,
        ),
        (
            "nested function calls",
            |size| {
                let call = nested(size, "n.v", |inner| format!("abs({inner})"));
                filter(&format!("{call} > 3"))
            },
            NESTING,
            NESTING / 2 - 2,
        ),
        (
            "path chain",
            |size| {
                let hops = joined(size, "", |i| format!("-[:KNOWS]->(p{i})"));
                format!("SELECT * FROM GRAPH_TABLE (MATCH (a){hops} COLUMNS (a.v AS v))")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
        (
            "hops of one OPTIONAL MATCH",
            |size| {
                let path = hops_from_a(size, "", "");
                format!(
                    "SELECT * FROM GRAPH_TABLE (MATCH (a) OPTIONAL MATCH {path} COLUMNS (a.v AS v))"
                )
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH - 8,
        ),
    ];
    assert_bounded(Language::SqlPgq, &shapes);
    let chains: Vec<Shape> = vec![
        (
            "OPTIONAL MATCH chain",
            |size| {
                let clauses = joined(size, " ", |i| format!("OPTIONAL MATCH (a)-[:E]->(b{i})"));
                format!("SELECT * FROM GRAPH_TABLE (MATCH (a) {clauses} COLUMNS (a.v AS v))")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 4,
        ),
        (
            "LEFT OUTER JOIN MATCH chain",
            |size| {
                let clauses = joined(size, " ", |i| {
                    format!("LEFT OUTER JOIN MATCH (a)-[:E]->(b{i})")
                });
                format!("SELECT * FROM GRAPH_TABLE (MATCH (a) {clauses} COLUMNS (a.v AS v))")
            },
            MAX_PLAN_DEPTH,
            MAX_PLAN_DEPTH / 4,
        ),
    ];
    assert_refused_beyond_the_limit(Language::SqlPgq, &chains);
    // A query may hold any number of comments.
    let commented = format!(
        "{}SELECT * FROM GRAPH_TABLE (MATCH (n) COLUMNS (n.v AS v))",
        "-- Alix\n".repeat(100_000)
    );
    assert_eq!(run(Language::SqlPgq, commented), Ok(0));
}

// ---------------------------------------------------------------------------
// The statements of #573
// ---------------------------------------------------------------------------

#[test]
fn the_reported_statements_run() {
    // A 400-pattern INSERT and a 10,000-term OR chain.
    assert_eq!(
        persons_after(Language::Gql, None, gql_insert(400)),
        Ok(inserted(400))
    );
    assert_eq!(
        selected(Some(PERSONS), Language::Gql, or_chain(10_000)),
        Ok(vec![3, 19, 88])
    );
}

/// A chain of procedures, each with a body near the plan depth limit that calls
/// the next one, is planned on a small stack: the bodies are read one after
/// another. No row reaches the call, so none of them runs.
#[test]
fn a_chain_of_procedures_is_planned_on_a_small_stack() {
    const CLAUSES: usize = 110;
    let rows = on_small_stack(|| {
        let db = GrafeoDB::new_in_memory();
        db.execute("CREATE PROCEDURE p0() RETURNS (x INTEGER) AS { INSERT (h:Hub) RETURN 1 AS x }")
            .unwrap();
        for i in 1..15 {
            db.execute(&format!(
                "CREATE PROCEDURE p{i}() RETURNS (x INTEGER) AS {{ \
                 MATCH (h:Hub) CALL p{}() YIELD x {} RETURN x }}",
                i - 1,
                "WITH x + 1 AS x ".repeat(CLAUSES)
            ))
            .unwrap();
        }
        let query = "MATCH (h:Hub) CALL p14() YIELD x RETURN x LIMIT 1";
        let plan = db.execute(&format!("EXPLAIN {query}")).unwrap();
        let plan = format!("{:?}", plan.rows());
        assert!(plan.contains("[after the write]"), "{plan}");
        db.execute(query).unwrap().rows().len()
    });
    assert_eq!(rows, 0);
}

#[test]
fn a_statement_refused_at_the_plan_depth_limit_writes_nothing() {
    let deep = |size: usize| {
        format!(
            "INSERT (n:Person {{v: 3}}) {}RETURN n.v",
            "WITH n ".repeat(size)
        )
    };
    let mut languages = vec![Language::Gql];
    #[cfg(feature = "cypher")]
    languages.push(Language::Cypher);
    for language in languages {
        let statement = match language {
            Language::Gql => deep(MAX_PLAN_DEPTH),
            _ => deep(MAX_PLAN_DEPTH).replacen("INSERT", "CREATE", 1),
        };
        let shallow = statement.replacen(&"WITH n ".repeat(MAX_PLAN_DEPTH), "WITH n ", 1);
        let (error, count) = on_small_stack(move || {
            let db = GrafeoDB::new_in_memory();
            let error = execute(&db, language, &statement).expect_err("beyond the plan's limit");
            let count = db.execute("MATCH (n:Person) RETURN count(n) AS c").unwrap();
            (error.to_string(), count.rows()[0][0].clone())
        });
        assert!(names_limit(&error, MAX_PLAN_DEPTH), "{language:?}: {error}");
        assert_eq!(
            count,
            Value::Int64(0),
            "{language:?}: the refused statement writes nothing"
        );
        // The same statement within the limit creates its node.
        assert_eq!(
            persons_after(language, None, shallow),
            Ok((1, 3)),
            "{language:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Long chains, many patterns and long lists are not deep
// ---------------------------------------------------------------------------

/// The persons the long chains select from: `v` is 3, 19, 88 or 100,088.
const PERSONS: &str =
    "INSERT (:Person {v: 3}), (:Person {v: 19}), (:Person {v: 88}), (:Person {v: 100088})";

/// Runs `setup` (GQL, when given) and then `statement` on one database on the
/// small stack, and returns the integers of the first column of its rows in
/// ascending order, or its error.
fn selected(
    setup: Option<&str>,
    language: Language,
    statement: String,
) -> Result<Vec<i64>, String> {
    let setup = setup.map(str::to_string);
    on_small_stack(move || {
        let db = GrafeoDB::new_in_memory();
        if let Some(setup) = setup {
            db.execute(&setup).map_err(|e| e.to_string())?;
        }
        let rows = execute(&db, language, &statement).map_err(|e| e.to_string())?;
        let mut values: Vec<i64> = rows
            .iter()
            .map(|row| match row.first() {
                Some(Value::Int64(v)) => *v,
                other => panic!("{language:?}: an integer, not {other:?}"),
            })
            .collect();
        values.sort_unstable();
        Ok(values)
    })
}

fn xor_chain(size: usize) -> String {
    let terms = joined(size, " XOR ", |i| format!("n.v = {i}"));
    format!("MATCH (n:Person) WHERE {terms} RETURN n.v")
}

/// `n.v > 18 AND n.v > 17 AND ...`: true for a `v` above 18.
fn range_chain(size: usize) -> String {
    let terms = joined(size, " AND ", |i| {
        format!("n.v > {}", 18 - i64::try_from(i).unwrap())
    });
    format!("MATCH (n:Person) WHERE {terms} RETURN n.v")
}

/// An OR chain computed in a projection, then filtered on.
fn projected_or_chain(size: usize) -> String {
    let terms = joined(size, " OR ", |i| format!("n.v = {i}"));
    format!("MATCH (n:Person) WITH n, ({terms}) AS hit WHERE hit RETURN n.v")
}

#[test]
fn chains_of_and_or_and_xor_of_any_length_run_on_a_small_stack() {
    let mut languages = vec![Language::Gql];
    #[cfg(feature = "cypher")]
    languages.push(Language::Cypher);
    for language in languages {
        let run = |shape: fn(usize) -> String| selected(Some(PERSONS), language, shape(HUGE));
        assert_eq!(run(or_chain), Ok(vec![3, 19, 88]), "{language:?}: OR");
        assert_eq!(run(xor_chain), Ok(vec![3, 19, 88]), "{language:?}: XOR");
        assert_eq!(run(and_chain), Ok(vec![100088]), "{language:?}: AND");
        assert_eq!(
            run(range_chain),
            Ok(vec![19, 88, 100088]),
            "{language:?}: AND of ranges"
        );
        assert_eq!(
            run(projected_or_chain),
            Ok(vec![3, 19, 88]),
            "{language:?}: projected OR"
        );
    }
}

#[cfg(feature = "sql-pgq")]
#[test]
fn sql_pgq_chains_of_any_length_run_on_a_small_stack() {
    let query = |separator: &str, term: fn(usize) -> String| {
        let terms = joined(HUGE, separator, term);
        format!("SELECT * FROM GRAPH_TABLE (MATCH (n:Person) WHERE {terms} COLUMNS (n.v AS v))")
    };
    assert_eq!(
        selected(
            Some(PERSONS),
            Language::SqlPgq,
            query(" OR ", |i| format!("n.v = {i}"))
        ),
        Ok(vec![3, 19, 88])
    );
    assert_eq!(
        selected(
            Some(PERSONS),
            Language::SqlPgq,
            query(" AND ", |i| format!("n.v <> {i}"))
        ),
        Ok(vec![100088])
    );
}

#[cfg(feature = "sparql")]
#[test]
fn sparql_chains_of_any_length_run_on_a_small_stack() {
    let filter = |separator: &str, term: fn(usize) -> String| {
        let terms = joined(HUGE, separator, term);
        format!("SELECT ?v WHERE {{ ?x <http://ex/v> ?v FILTER({terms}) }}")
    };
    let data = "INSERT DATA { <http://ex/alix> <http://ex/v> 3 . <http://ex/gus> <http://ex/v> 19 . \
                <http://ex/vincent> <http://ex/v> 88 . <http://ex/mia> <http://ex/v> 100088 }";
    let run = move |statement: String| {
        on_small_stack(move || {
            let db = GrafeoDB::new_in_memory();
            db.execute_sparql(data).map_err(|e| e.to_string())?;
            let rows = execute(&db, Language::Sparql, &statement).map_err(|e| e.to_string())?;
            Ok::<_, String>(rows.len())
        })
    };
    assert_eq!(run(filter(" || ", |i| format!("?v = {i}"))), Ok(3));
    assert_eq!(run(filter(" && ", |i| format!("?v != {i}"))), Ok(1));
}

/// A test per row plans while the row above it runs, so its plan's frames stand on the frames of the
/// run: at each depth a nested test answers or is refused by the limit, and the stack holds. The body
/// of each level runs per row, by a filter in a group of its own.
#[cfg(feature = "sparql")]
#[test]
fn sparql_exists_per_row_nests_on_a_small_stack() {
    let nested = |depth: usize| {
        let group = "?s <http://ex/v> ?w { FILTER(BOUND(?s)) }";
        let mut body = group.to_string();
        for _ in 1..depth {
            body = format!("{group} FILTER EXISTS {{ {body} }}");
        }
        format!("SELECT ?s WHERE {{ ?s <http://ex/v> ?v FILTER EXISTS {{ {body} }} }}")
    };
    let data =
        "INSERT DATA { <http://ex/alix> <http://ex/v> 3 . <http://ex/gus> <http://ex/v> 19 }";
    let mut answered = 0;
    for depth in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
        let statement = nested(depth);
        let outcome = on_small_stack(move || {
            let db = GrafeoDB::new_in_memory();
            db.execute_sparql(data).map_err(|e| e.to_string())?;
            let rows = execute(&db, Language::Sparql, &statement).map_err(|e| e.to_string())?;
            Ok::<_, String>(rows.len())
        });
        match outcome {
            Ok(rows) => {
                assert_eq!(rows, 2, "depth {depth}");
                answered = depth;
            }
            Err(error) => assert!(
                error.contains("deep") || error.contains("depth") || error.contains("nest"),
                "depth {depth}: {error}"
            ),
        }
    }
    assert!(answered >= 8, "answers to a depth of {answered}");
}

/// The node count and the sum of `v` of the persons after `statement`.
fn persons_after(
    language: Language,
    setup: Option<&'static str>,
    statement: String,
) -> Result<(i64, i64), String> {
    on_small_stack(move || {
        let db = GrafeoDB::new_in_memory();
        if let Some(setup) = setup {
            db.execute(setup).map_err(|e| e.to_string())?;
        }
        execute(&db, language, &statement).map_err(|e| e.to_string())?;
        let rows = db
            .execute("MATCH (n:Person) RETURN count(n) AS c, sum(n.v) AS s")
            .map_err(|e| e.to_string())?;
        match rows.rows() {
            [row] => match (&row[0], &row[1]) {
                (Value::Int64(count), Value::Int64(sum)) => Ok((*count, *sum)),
                other => panic!("a count and a sum, not {other:?}"),
            },
            other => panic!("one row, not {other:?}"),
        }
    })
}

/// The count and the sum of `v` of the persons [`gql_insert`] of `size` creates.
fn inserted(size: usize) -> (i64, i64) {
    let size = i64::try_from(size).unwrap();
    (size, size * (size - 1) / 2)
}

#[test]
fn an_insert_of_any_number_of_patterns_runs_on_a_small_stack() {
    assert_eq!(
        persons_after(Language::Gql, None, gql_insert(HUGE)),
        Ok(inserted(HUGE))
    );
    // After a MATCH: each pattern also creates an edge from the anchor.
    let after_match = format!(
        "MATCH (a:Anchor) INSERT {}",
        joined(HUGE, ", ", |i| format!("(a)-[:HAS]->(:Person {{v: {i}}})"))
    );
    assert_eq!(
        persons_after(Language::Gql, Some("INSERT (:Anchor)"), after_match),
        Ok(inserted(HUGE))
    );
    // A path of any length: the nodes are created in order, then counted.
    let path = gql_insert_path(HUGE);
    assert_eq!(
        persons_after(Language::Gql, None, path),
        Ok((inserted(HUGE).0 + 1, inserted(HUGE).1 - 1))
    );
    #[cfg(feature = "cypher")]
    assert_eq!(
        persons_after(Language::Cypher, None, cypher_create(HUGE)),
        Ok(inserted(HUGE))
    );
    #[cfg(feature = "cypher")]
    assert_eq!(
        persons_after(
            Language::Cypher,
            None,
            gql_insert_path(HUGE).replacen("INSERT", "CREATE", 1)
        ),
        Ok((inserted(HUGE).0 + 1, inserted(HUGE).1 - 1))
    );
}

#[test]
fn long_property_maps_and_set_lists_run_on_a_small_stack() {
    // A property map of 10,000 entries is 10,000 conditions joined by AND.
    // (The same key each time: a filter reads a property of a node in time
    // that grows with the node's property count.)
    let entries = joined(HUGE, ", ", |_| "v: 3".to_string());
    let items = joined(HUGE, ", ", |i| format!("n.q{i} = {i}"));
    let mut languages = vec![Language::Gql];
    #[cfg(feature = "cypher")]
    languages.push(Language::Cypher);
    for language in languages {
        let matched = format!("MATCH (n:Person {{{entries}}}) RETURN n.v");
        assert_eq!(
            selected(Some(PERSONS), language, matched),
            Ok(vec![3]),
            "{language:?}: map"
        );
        // A SET of 10,000 constants on one node is one operator.
        let set = format!("MATCH (n:Person {{v: 19}}) SET {items} RETURN n.q88");
        assert_eq!(
            selected(Some(PERSONS), language, set),
            Ok(vec![88]),
            "{language:?}: SET"
        );
    }
    #[cfg(feature = "cypher")]
    {
        let person = format!(
            "INSERT (:Person {{{}}})",
            joined(HUGE, ", ", |i| format!("p{i}: {i}"))
        );
        let removed = joined(HUGE - 1, ", ", |i| format!("n.p{i}"));
        let remove = format!("MATCH (n:Person) REMOVE {removed} RETURN size(keys(n))");
        assert_eq!(
            selected(Some(&person), Language::Cypher, remove),
            Ok(vec![1])
        );
    }
    #[cfg(feature = "graphql")]
    {
        let query = format!("{{ person({entries}) {{ v }} }}");
        assert_eq!(
            selected(Some(PERSONS), Language::GraphQl, query),
            Ok(vec![3])
        );
    }
}

#[test]
fn a_long_in_list_runs_on_a_small_stack() {
    let list = joined(100_000, ", ", |i| i.to_string());
    let query = format!("MATCH (n:Person) WHERE n.v IN [{list}] RETURN n.v");
    assert_eq!(
        selected(Some(PERSONS), Language::Gql, query.clone()),
        Ok(vec![3, 19, 88])
    );
    #[cfg(feature = "cypher")]
    assert_eq!(
        selected(Some(PERSONS), Language::Cypher, query.clone()),
        Ok(vec![3, 19, 88])
    );
    // Through a property index: one lookup per item.
    let indexed = on_small_stack(move || {
        let db = GrafeoDB::new_in_memory();
        db.execute(PERSONS).unwrap();
        db.create_property_index("v").unwrap();
        let mut values: Vec<Value> = db
            .execute(&query)
            .unwrap()
            .rows()
            .iter()
            .map(|row| row[0].clone())
            .collect();
        values.sort_by_key(|value| value.as_int64());
        values
    });
    assert_eq!(
        indexed,
        [Value::Int64(3), Value::Int64(19), Value::Int64(88)]
    );
}

#[test]
fn a_flat_insert_or_set_keeps_the_order_of_its_effects() {
    let mut languages = vec![Language::Gql];
    #[cfg(feature = "cypher")]
    languages.push(Language::Cypher);
    for language in languages {
        // A pattern reads the nodes the patterns before it in the same clause
        // created, and an edge connects them.
        let insert = "INSERT (a:Person {v: 3}), (b:Person {v: a.v + 16}), \
                      (a)-[:KNOWS]->(b)-[:KNOWS]->(:Person {v: b.v + 69})";
        let insert = match language {
            Language::Gql => insert.to_string(),
            _ => insert.replacen("INSERT", "CREATE", 1),
        };
        let path = "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) \
                    RETURN a.v * 10000 + b.v * 100 + c.v";
        let rows = on_small_stack(move || {
            let db = GrafeoDB::new_in_memory();
            execute(&db, language, &insert).unwrap();
            db.execute(path).unwrap().rows().to_vec()
        });
        assert_eq!(
            rows,
            [vec![Value::Int64(31988)]],
            "{language:?}: 3 -> 19 -> 88"
        );
        // A SET item reads what the items before it wrote.
        let set = "MATCH (n:Person {v: 3}) SET n.a = 19, n.b = n.a + 69, n.c = 3 RETURN n.b";
        assert_eq!(
            selected(Some(PERSONS), language, set.to_string()),
            Ok(vec![88]),
            "{language:?}"
        );
    }
}

#[test]
fn a_long_flat_list_is_not_deep() {
    let flat = |size: usize| {
        format!(
            "RETURN size([{}]) AS v",
            joined(size, ", ", |i| i.to_string())
        )
    };
    assert_eq!(run(Language::Gql, flat(HUGE)), Ok(1));
    #[cfg(feature = "cypher")]
    assert_eq!(run(Language::Cypher, flat(HUGE)), Ok(1));
}

// ---------------------------------------------------------------------------
// The statements of #668
// ---------------------------------------------------------------------------

/// A path of three nodes: `v` 1 to 2 over an edge of weight 3, then 2 to 3
/// over an edge of weight 105.
const PATH: &str = "INSERT (:N {v: 1})-[:E {w: 3}]->(:N {v: 2})-[:E {w: 105}]->(:N {v: 3})";

/// `size` conditions on every edge of a variable-length path, which the
/// planner pushes into the expand: `e.w <> 100`, `e.w <> 101`, ... A path
/// over the edge of weight 105 fails the sixth, so only the path from 1 to 2
/// passes.
fn expand_conditions(size: usize) -> String {
    let terms = joined(size, " AND ", |i| {
        format!("all(e IN edges(p) WHERE e.w <> {})", 100 + i)
    });
    format!("MATCH p = (a:N)-[:E*1..3]->(b) WHERE {terms} RETURN count(b)")
}

#[test]
fn conditions_of_any_number_on_a_variable_length_edge_run_on_a_small_stack() {
    let mut languages = vec![Language::Gql];
    #[cfg(feature = "cypher")]
    languages.push(Language::Cypher);
    for language in languages {
        assert_eq!(
            selected(Some(PATH), language, expand_conditions(HUGE)),
            Ok(vec![1]),
            "{language:?}"
        );
    }
}

/// `size` conditions on a node and one `EXISTS` in one filter: the nodes 1 and 2 have an
/// edge, and only the one of node 1 leads to `v` 2.
fn conditions_beside_an_exists(size: usize) -> String {
    let terms = joined(size, " AND ", |i| format!("a.v <> {}", 100 + i));
    format!(
        "MATCH (a:N) WHERE {terms} AND EXISTS {{ MATCH (a)-[:E]->(b) WHERE b.v < 3 }} \
         RETURN a.v"
    )
}

/// The `EXISTS` becomes a join, and the conditions beside it one filter below it.
#[test]
fn any_number_of_conditions_beside_an_exists_run_on_a_small_stack() {
    assert_eq!(in_a_child("conditions beside an EXISTS"), Ok(1));
}

/// `coalesce()` of `size` branches that each follow an `E` edge.
#[cfg(feature = "gremlin")]
fn coalesce_branches(size: usize) -> String {
    format!(
        "g.V().coalesce({})",
        joined(size, ", ", |_| "out('E')".to_string())
    )
}

#[cfg(feature = "gremlin")]
#[test]
fn a_gremlin_coalesce_of_any_number_of_branches_runs_on_a_small_stack() {
    let statement = format!("{}.values('v')", coalesce_branches(HUGE));
    assert_eq!(
        selected(Some(PATH), Language::Gremlin, statement),
        Ok(vec![2, 3])
    );
}

#[cfg(feature = "gremlin")]
#[test]
fn a_long_gremlin_traversal_that_fails_to_translate_fails_with_an_error() {
    // The step after the long part is refused, so the plan built so far is
    // dropped on the error path.
    let failing = ".where(order())";
    let coalesce = run(
        Language::Gremlin,
        format!("{}{failing}", coalesce_branches(100_000)),
    )
    .expect_err("order() inside where() is refused");
    assert!(coalesce.contains("not supported"), "{coalesce}");
    let chain = run(
        Language::Gremlin,
        format!("g.V(){}{failing}", ".out()".repeat(HUGE)),
    )
    .expect_err("a chain of 10,000 steps is beyond the plan depth limit");
    assert!(names_limit(&chain, MAX_PLAN_DEPTH), "{chain}");
}

/// The length of the plan tree the Gremlin `statement` translates to.
#[cfg(feature = "gremlin")]
fn plan_length(statement: &str) -> usize {
    grafeo_engine::query::translate_gremlin(
        statement,
        &grafeo_adapters::query::limits::ParseLimits::default(),
    )
    .unwrap_or_else(|e| panic!("{statement}: {e}"))
    .root
    .explain_tree()
    .len()
}

/// The longest chain of Gremlin `has()` steps the plan depth limit accepts
/// runs on three quarters of [`STACK`], so the rest is left for what a loaded
/// machine takes of it (the allocator's and the system's slower paths). Every
/// step is a filter, a level of the optimizer's passes over the plan; at 4.9 KB
/// a level the chain once took 609 KB of the 640 KiB, and overflowed under load.
#[cfg(feature = "gremlin")]
#[test]
fn the_longest_gremlin_has_chain_leaves_a_quarter_of_the_stack() {
    let largest = largest_accepted(Language::Gremlin, gremlin_has_chain, MAX_PLAN_DEPTH);
    let statement = gremlin_has_chain(largest);
    let rows = on_stack(STACK / 4 * 3, move || {
        let db = GrafeoDB::new_in_memory();
        execute(&db, Language::Gremlin, &statement).map(|rows| rows.len())
    });
    assert_eq!(rows.map_err(|e| e.to_string()), Ok(0), "size {largest}");
}

#[cfg(feature = "gremlin")]
#[test]
fn gremlin_branching_steps_grow_the_plan_by_one_step_at_a_time() {
    let steps = [
        ".union(out('E'), out('E'))",
        ".coalesce(out('E'), out('E'))",
        ".optional(out('E'))",
        ".choose(has('v', 1), out('E'), out('E'))",
        ".outE('E').bothV()",
    ];
    for step in steps {
        let plan = |count: usize| plan_length(&format!("g.V(){}", step.repeat(count)));
        let (one, twelve) = (plan(1), plan(12));
        assert!(
            twelve < 24 * one,
            "{step}: twelve steps plan in {twelve} bytes, one in {one}"
        );
    }
}

#[cfg(feature = "gremlin")]
#[test]
fn twenty_gremlin_branching_steps_run() {
    // Every vertex moves along the path as long as it can, and stays at 3.
    let optional = format!("g.V(){}.values('v')", ".optional(out('E'))".repeat(20));
    assert_eq!(
        selected(Some(PATH), Language::Gremlin, optional),
        Ok(vec![3, 3, 3])
    );
    let coalesce = format!(
        "g.V(){}.values('v')",
        ".coalesce(out('E'), has('v', 3))".repeat(20)
    );
    assert_eq!(
        selected(Some(PATH), Language::Gremlin, coalesce),
        Ok(vec![3, 3, 3])
    );
}
