//! A value that a `CREATE`, `INSERT` or `SET` writes and that counts what the same clause writes
//! reads the graph as it is before the clause, for every row: the values of all rows are computed
//! first and the writes come after them (ISO/IEC 39075:2024 13.2 and 13.3). It read what the rows
//! before it had written, so three relationships got 0, 1 and 2.
//!
//! The oracle is the same subquery in a `WITH` or `LET` before the clause.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main written_values_read_before_the_clause::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;
use grafeo_engine::database::QueryResult;

#[derive(Debug, Clone, Copy)]
enum Language {
    Gql,
    Cypher,
}

use Language::{Cypher, Gql};

fn run(db: &GrafeoDB, language: Language, statement: &str) -> QueryResult {
    match language {
        Gql => db.execute(statement),
        Cypher => db.execute_cypher(statement),
    }
    .unwrap_or_else(|error| panic!("{statement}: {error}"))
}

fn column(db: &GrafeoDB, query: &str) -> Vec<Value> {
    let result = run(db, Cypher, query);
    result.rows().iter().map(|row| row[0].clone()).collect()
}

/// `n` of each relationship `R`, in order.
const EDGES: &str = "MATCH ()-[r:R]->() RETURN r.n ORDER BY r.n";
/// `c` of each node `B`, in order.
const NODES: &str = "MATCH (b:B) RETURN b.c ORDER BY b.c";
/// `c` of the nodes `A`, by their key.
const KEYS: &str = "MATCH (a:A) RETURN a.c ORDER BY a.k";

/// Two nodes `A`, no relationship.
const TWO: &str = "INSERT (:A {k: 1}), (:A {k: 2})";
/// Two nodes `A` that point at each other.
const LOOP: &str = "INSERT (x:A {k: 1}), (y:A {k: 2}), (x)-[:R]->(y), (y)-[:R]->(x)";

/// Runs `statement` on a graph made by `setup` and compares what `check` reads with `wanted`.
#[track_caller]
fn assert_written<V: Into<Value> + Clone>(
    (language, setup, statement): (Language, &str, &str),
    check: &str,
    wanted: &[V],
) {
    let db = GrafeoDB::new_in_memory();
    run(&db, Gql, setup);
    run(&db, language, statement);
    let wanted: Vec<Value> = wanted.iter().cloned().map(Into::into).collect();
    assert_eq!(column(&db, check), wanted, "{language:?}: {statement}");
}

/// The rows of the clause: the first node `A`, three times, with `i`.
fn rows(language: Language) -> &'static str {
    match language {
        Gql => "MATCH (a:A {k: 1}) FOR i IN [1, 2, 3] INSERT",
        Cypher => "MATCH (a:A {k: 1}) UNWIND [1, 2, 3] AS i CREATE",
    }
}

#[test]
fn a_count_of_what_the_clause_creates_is_the_same_for_every_row() {
    const C: &str = "COUNT { (a)-[:R]->() }";
    for language in [Gql, Cypher] {
        let rows = rows(language);
        let written = |pattern: &str, wanted: &[i64]| {
            let statement = format!("{rows} {pattern}");
            assert_written((language, TWO, &statement), EDGES, wanted);
        };
        written(&format!("(a)-[:R {{n: {C}}}]->(:B)"), &[0, 0, 0]);
        written(
            &format!("(a)-[:R {{n: 10 * i + {C}}}]->(:B)"),
            &[10, 20, 30],
        );
        written(
            &format!("(a)-[:R {{n: CASE WHEN {C} > 0 THEN 1 ELSE 0 END}}]->(:B)"),
            &[0, 0, 0],
        );
        // Two relationships of a row, with the same subquery.
        written(
            &format!("(a)-[:R {{n: {C}}}]->(:B), (a)-[:R {{n: {C}}}]->(:B)"),
            &[0; 6],
        );
        // One with a condition, which only a column runs.
        written(
            "(a)-[:R {n: COUNT { MATCH (a)-[:R]->(b:B) WHERE b.k IS NULL }}]->(:B)",
            &[0, 0, 0],
        );
        // The relationship comes first, the node's value counts it.
        let statement = format!("{rows} (b:B {{c: {C}}}), (a)-[:R]->(b)");
        assert_written((language, TWO, &statement), NODES, &[0_i64, 0, 0]);
        let statement = format!("{rows} (a)-[:R]->(:B {{c: {C}}})");
        assert_written((language, TWO, &statement), NODES, &[0_i64, 0, 0]);
    }
}

#[test]
fn an_exists_is_the_same_for_every_row() {
    for language in [Gql, Cypher] {
        for (value, wanted) in [("EXISTS", false), ("NOT EXISTS", true)] {
            let rows = rows(language);
            let statement = format!("{rows} (a)-[:R {{n: {value} {{ (a)-[:R]->() }}}}]->(:B)");
            assert_written((language, TWO, &statement), EDGES, &[wanted; 3]);
        }
    }
}

/// More rows than the engine reads at a time.
#[test]
fn a_count_is_the_same_past_a_chunk_of_rows() {
    for (language, list, clause) in [
        (Gql, "FOR i IN range(1, 5000)", "INSERT"),
        (Cypher, "UNWIND range(1, 5000) AS i", "CREATE"),
    ] {
        let statement = format!(
            "MATCH (a:A {{k: 1}}) {list} {clause} (a)-[:R {{n: COUNT {{ (a)-[:R]->() }}}}]->(:B)"
        );
        let check = "MATCH ()-[r:R]->() RETURN count(*) * 10 + max(r.n)";
        assert_written((language, TWO, &statement), check, &[50_000_i64]);
    }
}

/// A clause reads what the clause before it wrote for all rows, and nothing of its own.
#[test]
fn a_later_clause_counts_what_the_one_before_it_wrote() {
    let statement = "MATCH (a:A {k: 1}) UNWIND [1, 2] AS i \
                     CREATE (a)-[:R {n: COUNT { (a)-[:R]->() }}]->(:B) \
                     CREATE (a)-[:R {n: COUNT { (a)-[:R]->() }}]->(:B)";
    assert_written((Cypher, TWO, statement), EDGES, &[0_i64, 0, 2, 2]);
    let statement = "MATCH (a:A {k: 1}) RETURN a NEXT FOR i IN [1, 2, 3] \
                     INSERT (a)-[:R {n: COUNT { (a)-[:R]->() }}]->(:B)";
    assert_written((Gql, TWO, statement), EDGES, &[0_i64, 0, 0]);
    let statement = "MATCH (a:A {k: 1}) UNWIND [1, 2, 3] AS i CREATE (a)-[r:R]->(:B) \
                     SET r.n = COUNT { (a)-[:R]->() }";
    assert_written((Cypher, TWO, statement), EDGES, &[3_i64, 3, 3]);
}

/// In the body of a `CALL` the clause runs for the rows of one call; each call sees the ones
/// before it. A `FOREACH` runs its items one after the other.
#[test]
fn a_call_and_a_foreach_still_run_one_after_the_other() {
    let count = "COUNT { (a)-[:R]->() }";
    let inside = format!(
        "MATCH (a:A {{k: 1}}) \
         CALL (a) {{ UNWIND [1, 2, 3] AS i CREATE (a)-[:R {{n: {count}}}]->(:B) }}"
    );
    assert_written((Cypher, TWO, &inside), EDGES, &[0_i64, 0, 0]);
    for scope in ["(*) {", "{ WITH *"] {
        let inside = format!(
            "MATCH (a:A {{k: 1}}) \
             CALL {scope} UNWIND [1, 2, 3] AS i CREATE (a)-[:R {{n: {count}}}]->(:B) }}"
        );
        assert_written((Cypher, TWO, &inside), EDGES, &[0_i64, 0, 0]);
    }
    let per_row = format!(
        "MATCH (a:A {{k: 1}}) UNWIND [1, 2, 3] AS i \
         CALL {{ WITH a CREATE (a)-[:R {{n: {count}}}]->(:B) }}"
    );
    assert_written((Cypher, TWO, &per_row), EDGES, &[0_i64, 1, 2]);
    let foreach = format!(
        "MATCH (a:A {{k: 1}}) FOREACH (i IN [1, 2, 3] | CREATE (a)-[:R {{n: {count}}}]->(:B))"
    );
    assert_written((Cypher, TWO, &foreach), EDGES, &[0_i64, 1, 2]);
}

/// A subquery that names a node the clause creates cannot run before it; another one beside it
/// does.
#[test]
fn a_subquery_on_a_created_node_stays_in_the_clause() {
    let own = "MATCH (a:A {k: 1}) CREATE (b:B)-[:R {n: COUNT { (b)-[:R]->() }}]->(a)";
    assert_written((Cypher, TWO, own), EDGES, &[0_i64]);
    let bare = "MATCH (a:A {k: 1}) CREATE (b), (b)-[:R {n: COUNT { (b)-[:R]->() }}]->(a)";
    assert_written((Cypher, TWO, bare), EDGES, &[0_i64]);
    let beside = "MATCH (a:A {k: 1}) UNWIND [1, 2, 3] AS i \
                  CREATE (b:B {k: i}), (a)-[:R {n: 10 * b.k + COUNT { (a)-[:R]->() }}]->(b)";
    assert_written((Cypher, TWO, beside), EDGES, &[10_i64, 20, 30]);
}

/// A subquery in a comprehension or a `reduce` reads what those bind too, so the value is computed
/// whole before the clause; one that reads what the clause creates is not.
#[test]
fn a_count_in_a_comprehension_is_the_same_for_every_row() {
    const C: &str = "COUNT { (a)-[:R]->() }";
    let written = |value: String, wanted: &[i64]| {
        let statement = format!("{} (a)-[:R {{n: {value}}}]->(b:B {{k: 0}})", rows(Cypher));
        assert_written((Cypher, TWO, &statement), EDGES, wanted);
    };
    written(format!("[x IN [1] | {C}][0]"), &[0, 0, 0]);
    written(format!("reduce(s = 0, x IN [1] | s + {C})"), &[0, 0, 0]);
    written(format!("[x IN [0] | {C} + x][0] + i * 10"), &[10, 20, 30]);
    // Beside the same subquery outside of one.
    written(format!("{C} + [x IN [1] | {C} + x][0]"), &[1, 1, 1]);
    // Known limit: the value reads the created node, so its comprehension runs in the clause.
    written(format!("[x IN [1] | {C}][0] + b.k"), &[0, 1, 2]);
}

/// The same in a `SET`, whose values also read what the item before them wrote: `n.x` is 5.
#[test]
fn a_set_does_not_count_its_label_in_a_comprehension() {
    const C: &str = "COUNT { (n)-[:R]->(:M) }";
    for (items, wanted) in [
        (format!("n.c = [z IN [1] | {C}][0], n:M"), [0_i64, 0]),
        (format!("n:M, n.c = [z IN [1] | {C} + z][0]"), [1, 1]),
        (
            format!("n.c = reduce(s = 0, z IN [1] | s + {C}), n:M"),
            [0, 0],
        ),
        (
            format!("n.x = 5, n.c = [z IN [1] | n.x + {C}][0], n:M"),
            [5, 5],
        ),
        (
            format!("n:M, n.x = 5, n.c = [z IN [1] | n.x][0] + {C}"),
            [5, 5],
        ),
    ] {
        for language in [Gql, Cypher] {
            let statement = format!("MATCH (n:A) SET {items}");
            assert_written((language, LOOP, &statement), KEYS, &wanted);
        }
    }
}

/// A subquery that starts at the variable of the list has no value outside of it.
#[test]
fn a_set_does_not_count_its_label_from_the_elements_of_a_list() {
    const C: &str = "COUNT { (z)-[:R]->(:M) }";
    const E: &str = "EXISTS { (z)-[:R]->(:M) }";
    let nodes = "MATCH (n:A)-[:R]->(m) WITH n, collect(m) AS ms";
    let written = |rows: &str, value: String, wanted: Value| {
        for language in [Gql, Cypher] {
            for statement in [
                format!("{rows} SET n.x = 5, n.c = {value}, n:M"),
                format!("{rows} SET n:M, n.x = 5, n.c = {value}"),
                // After a clause whose writes still run.
                format!("{rows} SET n.y = 1 SET n.x = 5, n:M, n.c = {value}"),
            ] {
                let wanted = [wanted.clone(), wanted.clone()];
                assert_written((language, LOOP, &statement), KEYS, &wanted);
            }
        }
    };
    for rows in ["MATCH (n:A) WITH n, [n] AS ms", nodes] {
        written(rows, format!("[z IN ms | {C}][0]"), Value::Int64(0));
        written(rows, format!("[z IN ms | n.x + {C}][0]"), Value::Int64(5));
        written(
            rows,
            format!("reduce(s = 0, z IN ms | s + {C})"),
            Value::Int64(0),
        );
        written(rows, format!("size([z IN ms WHERE {E}])"), Value::Int64(0));
        written(rows, format!("any(z IN ms WHERE {E})"), Value::Bool(false));
    }
}

/// Beside such a value, `labels(n)` reads the labels from before the clause (ISO/IEC 39075:2024
/// 13.3), as it always does in GQL. The rows still come through to a `RETURN`.
#[test]
fn a_set_that_counts_its_label_reads_the_labels_from_before_it() {
    const LIST: &str = "[z IN [n] | COUNT { (z)-[:R]->(:M) }][0]";
    const PLAIN: &str = "COUNT { (n)-[:R]->(:M) }";
    for (language, count, labels) in [
        (Gql, LIST, 1_i64),
        (Cypher, LIST, 1),
        (Gql, PLAIN, 1),
        // The subquery runs in a column, so the items keep their order.
        (Cypher, PLAIN, 2),
        // The label counted is not the one added, so nothing waits.
        (Cypher, "[z IN [n] | COUNT { (z)-[:R]->(:Other) }][0]", 2),
    ] {
        let db = GrafeoDB::new_in_memory();
        run(&db, Gql, LOOP);
        let statement = format!(
            "MATCH (n:A) SET n:M, n.l = size(labels(n)), n.c = {count} \
             RETURN n.l, n.c, size(labels(n)) AS now ORDER BY n.k"
        );
        let result = run(&db, language, &statement);
        let row = [labels, 0, 2].map(Value::Int64);
        assert_eq!(
            result.rows(),
            [row.clone(), row],
            "{language:?}: {statement}"
        );
    }
}

/// Of two labels only the one a value counts goes last; two of one item go together.
#[test]
fn a_set_moves_only_the_label_it_counts() {
    let value = "[z IN [n] | COUNT { (z)-[:R]->(:Other) }][0]";
    for (language, items, labels) in [
        (Cypher, "n:M, n:Other", 2_i64),
        (Cypher, "n:Other, n:M", 2),
        (Cypher, "n:M:Other", 1),
        (Gql, "n:M, n:Other", 1),
    ] {
        let statement = format!("MATCH (n:A) SET {items}, n.l = size(labels(n)), n.c = {value}");
        assert_written((language, LOOP, &statement), KEYS, &[0_i64, 0]);
        let check = "MATCH (n:A:M:Other) RETURN n.l";
        assert_written((language, LOOP, &statement), check, &[labels; 2]);
    }
}

#[test]
fn a_set_adds_two_labels_to_two_variables_after_its_values() {
    let value = "[z IN [n] | COUNT { (z)-[:R]->(:M) } + COUNT { (z)-[:R]->(:N) }][0]";
    for language in [Gql, Cypher] {
        for items in [
            format!("n:M, m:N, n.c = {value}"),
            format!("n.c = {value}, m:N, n:M"),
        ] {
            let statement = format!("MATCH (n:A)-[:R]->(m) SET {items}");
            assert_written((language, LOOP, &statement), KEYS, &[0_i64, 0]);
            let both = "MATCH (n:M:N) RETURN count(*)";
            assert_written((language, LOOP, &statement), both, &[2_i64]);
        }
    }
}

/// In the body of a `CALL` the clause waits for the rows of one call; a `FOREACH` runs its items
/// one after the other, so the second one counts the label of the first.
#[test]
fn a_set_in_a_call_waits_and_one_in_a_foreach_does_not() {
    let set = "SET n:M, n.c = [z IN [n] | COUNT { (z)-[:R]->(:M) }][0]";
    let call = format!("MATCH (a:A {{k: 1}}) CALL (a) {{ MATCH (n:A) {set} }}");
    assert_written((Cypher, LOOP, &call), KEYS, &[0_i64, 0]);
    let foreach = format!(
        "MATCH (a:A) WITH a ORDER BY a.k WITH collect(a) AS nodes FOREACH (n IN nodes | {set})"
    );
    assert_written((Cypher, LOOP, &foreach), KEYS, &[0_i64, 1]);
}

/// A session on a closed graph of `LOOP` where only `M` declares `c`.
fn closed_graph(db: &GrafeoDB) -> grafeo_engine::session::Session {
    let session = db.session();
    for statement in [
        "CREATE NODE TYPE A (k INTEGER)",
        "CREATE NODE TYPE M (c INTEGER)",
        "CREATE NODE TYPE Other (k INTEGER)",
        "CREATE EDGE TYPE R CONNECTING (A) TO (A)",
        "CREATE GRAPH TYPE atlas (NODE TYPE A, NODE TYPE M, NODE TYPE Other, EDGE TYPE R)",
        "CREATE GRAPH g TYPED atlas",
        "USE GRAPH g",
        LOOP,
    ] {
        session
            .execute(statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
    }
    session
}

/// A closed graph type checks a property when it is written, so a label that no value counts stays
/// before the property that only its type declares.
#[test]
fn a_set_keeps_a_label_its_property_needs() {
    let db = GrafeoDB::new_in_memory();
    let session = closed_graph(&db);
    let statement = "MATCH (n:A) SET n:M, n.c = [z IN [n] | COUNT { (z)-[:R]->(:Other) }][0]";
    session
        .execute_cypher(statement)
        .unwrap_or_else(|error| panic!("{statement}: {error}"));
    let result = session
        .execute("MATCH (n:M) RETURN n.c ORDER BY n.k")
        .unwrap();
    assert_eq!(result.rows(), [[Value::Int64(0)], [Value::Int64(0)]]);
}

/// A property that only the label a value counts declares is refused, and nothing is stored.
#[test]
fn a_set_refuses_a_property_of_the_label_it_counts() {
    let statement = "MATCH (n:A) SET n:M, n.c = [z IN [n] | COUNT { (z)-[:R]->(:M) }][0]";
    for language in [Gql, Cypher] {
        let db = GrafeoDB::new_in_memory();
        let session = closed_graph(&db);
        let error = match language {
            Gql => session.execute(statement),
            Cypher => session.execute_cypher(statement),
        }
        .map(|_| ())
        .expect_err(statement)
        .to_string();
        assert!(
            error.contains("property 'c' is not declared by node type 'A'"),
            "{language:?}: {error}"
        );
        let left = "MATCH (n) WHERE n:M OR n.c IS NOT NULL RETURN count(*)";
        let left = session.execute(left).unwrap();
        assert_eq!(left.rows(), [[Value::Int64(0)]], "{language:?}");
    }
}

/// More rows than the engine reads at a time: the first ones are not labelled yet when the last
/// ones count.
#[test]
fn a_set_counts_no_label_past_a_chunk_of_rows() {
    let setup = "FOR i IN range(1, 5000) INSERT (a:A {k: i})-[:R]->(a)";
    let value = "[z IN [n] | COUNT { (z)<-[:R]-(:M) }][0]";
    let statement = format!("MATCH (n:A) SET n:M, n.c = {value}");
    let check = "MATCH (n:M) RETURN count(*) * 10 + sum(n.c)";
    assert_written((Cypher, setup, &statement), check, &[50_000_i64]);
}

/// A `SET` reads what an earlier item of it wrote (`SET a.x = 2, a.c = a.x` stores 2), which a
/// subquery before the clause would not see: one that checks anything but a label is refused, with
/// and without a label to add, and nothing is stored.
#[test]
fn a_set_refuses_a_subquery_that_reads_a_property() {
    for value in [
        "COUNT { MATCH (b:A) WHERE b.k = a.x }",
        "COUNT { MATCH (b:A) WHERE b.x = 2 }",
        "COUNT { (a)-[:R]->({k: a.x}) }",
        "EXISTS { MATCH (b:A) WHERE b.k = a.x }",
        "1 + COUNT { MATCH (b:A) WHERE b:A AND b.k = a.x }",
        "COUNT { MATCH (b:A) WHERE EXISTS { (b)-[:R]->({k: a.x}) } }",
    ] {
        for (language, label) in [(Gql, ", a:M"), (Cypher, ", a:M"), (Gql, ""), (Cypher, "")] {
            let db = GrafeoDB::new_in_memory();
            run(&db, Gql, LOOP);
            let statement = format!("MATCH (a:A) SET a.x = 2, a.c = {value}{label}");
            let result = match language {
                Gql => db.execute(&statement),
                Cypher => db.execute_cypher(&statement),
            };
            let error = result.map(|_| ()).expect_err(&statement).to_string();
            assert!(
                error.contains("GRAFEO-Q004"),
                "{language:?}: {statement}: {error}"
            );
            let left =
                "MATCH (a:A) WHERE a.x IS NOT NULL OR a.c IS NOT NULL OR a:M RETURN count(*)";
            assert_eq!(
                column(&db, left),
                [Value::Int64(0)],
                "{language:?}: {statement}"
            );
        }
    }
    let statement = "MATCH (a:A) SET a.x = 2, a.c = a.x, a:M";
    assert_written((Cypher, LOOP, statement), KEYS, &[2_i64, 2]);
}

/// Two values with the same text are computed apart: each `rand()` gives a number of its own.
#[test]
fn two_equal_values_with_rand_are_two_numbers() {
    const C: &str = "COUNT { (a)-[:R]->() }";
    let whole = format!("rand() + {C}");
    let in_list = format!("[rand() + {C}][0]");
    let comprehension = format!("[x IN [1] | rand() + {C}][0]");
    let subquery = "COUNT { MATCH (b) WHERE b.k > rand() } + rand()".to_string();
    for (language, value) in [
        (Gql, &whole),
        (Gql, &in_list),
        (Cypher, &whole),
        (Cypher, &comprehension),
        (Cypher, &subquery),
    ] {
        let clause = if matches!(language, Gql) {
            "INSERT"
        } else {
            "CREATE"
        };
        let relationships = format!(
            "MATCH (a:A {{k: 1}}) {clause} (a)-[:R {{n: {value}}}]->(:B), (a)-[:R {{n: {value}}}]->(:B)"
        );
        // A `SET` refuses a subquery with a condition.
        let label = value.replace("COUNT { MATCH (b) WHERE b.k > rand() }", C);
        let label = format!("MATCH (a:A {{k: 1}}) SET a.c = {label}, a.d = {label}, a:M");
        for (statement, check) in [
            (
                relationships,
                "MATCH ()-[r:R]->() RETURN count(DISTINCT r.n)",
            ),
            (
                label,
                "MATCH (a:M) UNWIND [a.c, a.d] AS v RETURN count(DISTINCT v)",
            ),
        ] {
            assert_written((language, TWO, &statement), check, &[2_i64]);
        }
    }
}

/// A label the clause adds is not counted, in any order of its items; what an earlier item wrote is
/// still read by the rest of the value.
#[test]
fn a_set_does_not_count_the_label_it_adds() {
    const C: &str = "COUNT { (n)-[:R]->(:M) }";
    for (language, items, wanted) in [
        (Gql, format!("n.c = {C}, n:M"), [0_i64, 0]),
        (Gql, format!("n:M, n.c = {C}"), [0, 0]),
        (Cypher, format!("n.c = {C}, n:M"), [0, 0]),
        (Cypher, format!("n:M, n.c = {C}"), [0, 0]),
        (Cypher, format!("n.c = 5, n.c = n.c + {C}, n:M"), [5, 5]),
        (Cypher, format!("n += {{c: {C}}}, n:M"), [0, 0]),
        (Gql, "n.c = COUNT { MATCH (d:M) }, n:M".to_string(), [0, 0]),
        (
            Cypher,
            "n.c = COUNT { MATCH (d:M) }, n:M".to_string(),
            [0, 0],
        ),
    ] {
        let statement = format!("MATCH (n:A) SET {items}");
        assert_written((language, LOOP, &statement), KEYS, &wanted);
    }
    // Two clauses: the label is there.
    let statement = format!("MATCH (n:A) SET n:M SET n.c = {C}");
    assert_written((Cypher, LOOP, &statement), KEYS, &[1_i64, 1]);
}

/// The column of the subquery is none of the rows'.
#[test]
fn a_star_after_the_clause_has_no_made_up_column() {
    let db = GrafeoDB::new_in_memory();
    run(&db, Gql, TWO);
    let statement = "MATCH (a:A {k: 1}) UNWIND [1, 2, 3] AS i \
                     CREATE (a)-[r:R {n: COUNT { (a)-[:R]->() }}]->(b:B) RETURN *";
    let result = run(&db, Cypher, statement);
    assert_eq!(result.columns, ["a", "i", "b", "r"]);
    assert_eq!(result.rows().len(), 3);
    let distinct = "MATCH (a:A {k: 1}) \
                    CREATE (a)-[r:R {n: COUNT { (a)-[:R]->() }}]->(b:B) WITH * RETURN *";
    assert_eq!(run(&db, Cypher, distinct).columns, ["a", "b", "r"]);
}

/// A `SET` that adds no label, and a clause without a subquery, plan as before.
#[test]
fn other_clauses_keep_their_plan() {
    let db = GrafeoDB::new_in_memory();
    for (statement, lifted) in [
        ("MATCH (n:A) SET n.c = COUNT { (n)-[:R]->(:M) }", false),
        ("MATCH (a:A) CREATE (:B {c: COUNT { (a)-[:R]->() }})", false),
        ("MATCH (a:A) CREATE (a)-[:R {n: a.k}]->(:B)", false),
        // A count along one edge of a type the clause does not make.
        (
            "MATCH (a:A) CREATE (a)-[:R {n: COUNT { (a)-[:S]->() }}]->(:B)",
            false,
        ),
        (
            "MATCH (a:A) CREATE (a)-[:R {n: 1 + COUNT { (a)<-[:S|T]-() }}]->(:B)",
            false,
        ),
        (
            "MATCH (a:A) SET a.c = COUNT { (a)-[:S]->() } + 1, a:M",
            false,
        ),
        ("MATCH (a:A) SET a:M, a.c = EXISTS { (a)-->() }", false),
        // The clause makes such an edge, in any letter case, or it may.
        (
            "MATCH (a:A) CREATE (a)-[:R {n: COUNT { (a)-[:r]->() }}]->(:B)",
            true,
        ),
        (
            "MATCH (a:A) CREATE (a)-[:R {n: COUNT { (a)-->() }}]->(:B)",
            true,
        ),
        (
            "MATCH (a:A) CREATE (a)-[:R {n: COUNT { (a)-[:S]->() }}]->(:B)-[:S]->(a)",
            true,
        ),
        (
            "MATCH (a:A) CREATE (a)-[:R {n: COUNT { (a)-[:S]->() }}]->(:B), (a)-[:S]->(:B)",
            true,
        ),
        // One of the two needs it.
        (
            "MATCH (a:A) \
             CREATE (a)-[:R {n: COUNT { (a)-[:S]->() } + COUNT { (a)-[:R]->() }}]->(:B)",
            true,
        ),
        // The clause cannot answer these without a column.
        (
            "MATCH (a:A) CREATE (a)-[:R {n: COUNT { (a)-[:S]->({k: 1}) }}]->(:B)",
            true,
        ),
        (
            "MATCH (a:A) CREATE (a)-[:R {n: COUNT { (a)-[:S]->()-[:S]->() }}]->(:B)",
            true,
        ),
        (
            "MATCH (a:A) CREATE (a)-[:R {n: COUNT { (a)-[:S*1..1]->() }}]->(:B)",
            true,
        ),
        (
            "MATCH (a:A) CREATE (a)-[:R {n: COUNT { (a)-[:S]->(a) }}]->(:B)",
            true,
        ),
        (
            "MATCH (a:A) CREATE (a)-[:R {n: COUNT { (b:B) }}]->(:B)",
            true,
        ),
        ("MATCH (a:A) SET a.c = COUNT { (a)-[:S]->(:M) }, a:M", true),
        (
            "MATCH (a:A) CREATE (a)-[:R {n: COUNT { (a)-[:R]->() }}]->(:B)",
            true,
        ),
    ] {
        let plan = run(&db, Cypher, &format!("EXPLAIN {statement}"));
        let text = format!("{:?}", plan.rows());
        assert_eq!(text.contains("_key_"), lifted, "{statement}: {text}");
    }
}

/// Three nodes `A` with relationships `S` and `T`, one of them a loop.
const WEB: &str = "INSERT (x:A {k: 1}), (y:A {k: 2}), (z:A {k: 3}), (:B {k: 4}), \
     (x)-[:S]->(y), (x)-[:S]->(z), (y)-[:S]->(y), (z)-[:T]->(x)";

/// What `statement` leaves in the graph, or the code of its error.
fn stored(language: Language, statement: &str) -> Result<Vec<Vec<Value>>, String> {
    let db = GrafeoDB::new_in_memory();
    run(&db, Gql, WEB);
    match language {
        Gql => db.execute(statement),
        Cypher => db.execute_cypher(statement),
    }
    .map_err(|error| error.to_string().chars().take(11).collect::<String>())?;
    let nodes =
        "MATCH (n) RETURN labels(n), n.k, n.c, COUNT { (n)-->() } AS d ORDER BY n.k, n.c, d";
    let edges = "MATCH (n)-[r]->(m) RETURN type(r) AS t, r.n AS v, n.k AS k, m.k AS l \
                 ORDER BY t, v, k, l";
    Ok([nodes, edges]
        .iter()
        .flat_map(|query| run(&db, Cypher, query).rows().to_vec())
        .collect())
}

/// A count that the clause cannot change runs in the clause itself. It gives what the same count
/// gives in a `WITH` or `LET` before the clause, after the clause that wrote before it, and the
/// same error where the start is no node.
#[test]
fn a_count_in_the_clause_is_the_one_before_it() {
    let rows = [
        (Gql, "MATCH (b:A) LET a = b"),
        (Gql, "MATCH (a:A), (b:A)"),
        (Gql, "MATCH (b:A) OPTIONAL MATCH (a:Missing)"),
        (Gql, "MATCH (b:A) FOR i IN [1, 2] MATCH (a:A {k: i})"),
        (Gql, "MATCH (b:A) FOR a IN [b, null]"),
        (Gql, "MATCH (b:A) FOR a IN [b, 7, null]"),
        (Cypher, "MATCH (a:A)-->(b:A)"),
        (Cypher, "MATCH (a:A)-[r]->(b:A)"),
        (Cypher, "MATCH (b:A) WITH b, b AS a ORDER BY b.k LIMIT 2"),
        (Cypher, "MATCH (b:A) OPTIONAL MATCH (b)-[:T]->(a)"),
        (Cypher, "MATCH (b:A) UNWIND [b, null] AS a"),
        (Cypher, "MATCH (b:A) UNWIND [b, 7, null] AS a"),
        (Cypher, "MATCH (b:A) UNWIND [b.k, 7] AS a"),
        // A clause before this one that writes what is counted.
        (Cypher, "MATCH (a:A), (b:A) CREATE (a)-[:S]->(b)"),
        (Cypher, "MATCH (a:A) SET a:M WITH a, a AS b"),
        (Cypher, "MATCH (a:A)-[r:S]->(b) DELETE r"),
    ];
    let patterns = [
        "(a)-[:S]->()",
        "(a)<-[:S]-()",
        "(a)-[:S]-()",
        "()-[:S]->(a)",
        "(a)-[:s]->()",
        "(a)-[:S|T]->()",
        "(a)-[:S|r]->()",
        "(a)-[e:S]->(z)",
        "(a)-[r:S]->()",
        "(a)-[:S]->(b)",
        "(a)-[:S]->(a)",
        "(a)-[:Missing]->()",
        "(a)-->()",
        "(a)-[:R]->()",
        "(a)-[:S]->(:A)",
        "(a)-[:S]->(:M)",
        "(a:A)-[:S]->()",
        "(a)-[:S]->({k: 2})",
        "(a)-[:S]->()-[:S]->()",
        "(a)-[:S]->{1,1}()",
        "(a)-[:S]->?()",
        "(a)",
        "(:B)",
        "MATCH (a)-[:S]->(z) WHERE COUNT { (z)-[:S]->() } > 0",
    ];
    // A `SET` refuses a condition on more than a label, and a longer pattern in a list.
    let refused = [
        "(a)-[:S]->(a)",
        "(a)-[:S]->({k: 2})",
        "(a)-[:S]->()-[:S]->()",
        "(a)-[:S]->{1,1}()",
        "(a)-[:S]->?()",
        "MATCH (a)-[:S]->(z) WHERE COUNT { (z)-[:S]->() } > 0",
    ];
    let mut same = 0;
    for (language, rows) in rows {
        let (create, before) = match language {
            Gql => ("INSERT", "LET v = V"),
            Cypher => ("CREATE", "WITH *, V AS v"),
        };
        for clause in [
            format!("{create} (b)-[:R {{n: V}}]->(:B)"),
            format!("{create} (b)-[:R {{n: V}}]->(:B)-[:S]->(b)"),
            format!("{create} (:B {{c: V}})-[:R]->(b)"),
            format!("{create} (b)-[:R {{n: V}}]->(:B), (b)-[:S {{n: V}}]->(b)"),
            "SET b.c = V, b:M".to_string(),
            "SET b:M, b.c = V".to_string(),
        ] {
            for pattern in patterns {
                for value in [
                    format!("COUNT {{ {pattern} }}"),
                    format!("CASE WHEN EXISTS {{ {pattern} }} THEN 1 ELSE 2 END"),
                    format!("[x IN [1, 2] | x + COUNT {{ {pattern} }}][1]"),
                ] {
                    let statement = format!("{rows} {}", clause.replace('V', &value));
                    let given = stored(language, &statement);
                    if clause.starts_with("SET")
                        && refused.contains(&pattern)
                        && given == Err("GRAFEO-Q004".to_string())
                    {
                        continue;
                    }
                    let first = before.replace('V', &value);
                    let oracle = format!("{rows} {first} {}", clause.replace('V', "v"));
                    let wanted = stored(language, &oracle);
                    assert_eq!(given, wanted, "{language:?}: {statement}");
                    same += usize::from(given.is_ok());
                }
            }
        }
    }
    // The rest are errors: a number is no node.
    assert!(same > 4000, "{same} statements left a graph to compare");
}

/// The same in the body of a `CALL`, before a clause that writes what is counted, and past a chunk
/// of rows.
#[test]
fn a_count_in_the_clause_reads_nothing_of_a_later_clause() {
    let both = |clause: &str| {
        format!("MATCH (a:A) WITH a ORDER BY a.k {clause}").replace('V', "COUNT { (a)-[:S]->() }")
    };
    let counts: &[i64] = &[0, 1, 2];
    for (statement, check) in [
        (
            both("CREATE (a)-[:R {n: V}]->(:B) CREATE (a)-[:S]->(:B)"),
            EDGES,
        ),
        (
            both("SET a.c = V, a:M CREATE (a)-[:S]->(:B)"),
            "MATCH (a:A) RETURN a.c ORDER BY a.c",
        ),
        (both("CALL (a) { CREATE (a)-[:R {n: V}]->(:B) }"), EDGES),
        (
            both("CALL (*) { CREATE (a)-[:R {n: V}]->(:B) CREATE (a)-[:S]->(:B) }"),
            EDGES,
        ),
    ] {
        assert_written((Cypher, WEB, &statement), check, counts);
    }
    let check = "MATCH ()-[r:R]->() RETURN count(*) * 100 + min(r.n) * 10 + max(r.n)";
    for later in [
        "CREATE (a)-[:S]->(:B)",
        "WITH a MATCH (a)-[s:S]->() DELETE s",
    ] {
        let statement = format!(
            "MATCH (a:A {{k: 1}}) UNWIND range(1, 5000) AS i \
             CREATE (a)-[:R {{n: COUNT {{ (a)-[:S]->() }}}}]->(:B) {later}"
        );
        assert_written((Cypher, WEB, &statement), check, &[500_022_i64]);
    }
}

/// A `text_score` weighs every text of the index, so in a value it reads the texts as they are
/// before the item that writes it, for every row, where the clause writes such a text (ISO/IEC
/// 39075:2024 13.2 and 13.3): each row was scored against the texts of the rows before it.
///
/// The oracle is a `WITH` or `LET` that scores before the clause, or the items as `SET` clauses.
#[cfg(feature = "text-index")]
mod text_scores {
    use super::*;

    /// The score of the text of `n`.
    const S: &str = "text_score(n.body, 'lisbon')";
    /// A row for each document: `n` and its other page `p`, which is not in the index.
    const ROWS: &str = "MATCH (n:Doc) MATCH (p:Page {k: n.k})";

    /// `count` documents with three texts, scored in an index, and a page beside each.
    fn documents(count: usize) -> GrafeoDB {
        let db = GrafeoDB::new_in_memory();
        let text =
            "CASE i % 3 WHEN 0 THEN 'lisbon' WHEN 1 THEN 'lisbon and porto' ELSE 'porto' END";
        let make = format!(
            "UNWIND range(1, {count}) AS i \
             CREATE (:Doc {{k: i, body: {text}, sum: 0.0}}), (:Page {{k: i, body: 'lisbon'}})"
        );
        run(&db, Cypher, &make);
        db.create_property_index("k").unwrap();
        db.create_text_index("Doc", "body").unwrap();
        db
    }

    /// What `statement` leaves of `count` documents and what it made.
    fn left(language: Language, count: usize, statement: &str) -> Vec<Vec<Value>> {
        let db = documents(count);
        run(&db, language, statement);
        let all = "MATCH (n) RETURN labels(n) AS l, n.k AS k, n.body AS b, n.score AS s, n.sum AS t \
                   ORDER BY l, k, b, s";
        run(&db, Cypher, all).rows().to_vec()
    }

    #[track_caller]
    fn assert_same(language: Language, counts: &[usize], statement: &str, oracle: &str) {
        for &count in counts {
            let wanted = left(language, count, oracle);
            assert_eq!(
                left(language, count, statement),
                wanted,
                "{language:?}, {count} documents: {statement}"
            );
        }
    }

    /// More documents than the engine reads at a time, too.
    const COUNTS: &[usize] = &[3, 3_000];

    /// `clause` with the score `S` in place of `V`, against a score before the clause.
    #[track_caller]
    fn assert_scored_before(rows: &str, clause: &str) {
        for language in [Gql, Cypher] {
            let (create, before) = match language {
                Gql => ("INSERT", "LET v = V"),
                Cypher => ("CREATE", "WITH *, V AS v"),
            };
            let rows = match language {
                Gql => rows.replace("UNWIND [1, 2, 3] AS i", "FOR i IN [1, 2, 3]"),
                Cypher => rows.to_string(),
            };
            let clause = clause.replace("CREATE", create);
            let statement = format!("{rows} {}", clause.replace('V', S));
            let first = before.replace('V', S);
            let oracle = format!("{rows} {first} {}", clause.replace('V', "v"));
            assert_same(language, COUNTS, &statement, &oracle);
        }
    }

    #[test]
    fn a_set_scores_every_row_before_it_writes_a_text() {
        for clause in [
            "SET n.score = V, n.body = 'porto'",
            "SET n.score = V, n.sum = 1.5, n.k = n.k, n.body = 'porto'",
            "SET n.body = CASE WHEN V > 0.1 THEN 'porto' ELSE 'lisbon' END",
            "SET n += {score: V, body: 'porto'}",
            "SET n = {k: n.k, score: V, body: 'porto'}",
            "SET n = {k: n.k, score: V}",
            "SET n.score = V, n += p",
            // The text of another node, and a node that joins the index.
            "SET p.score = V, n.body = p.body",
            "SET n.score = V, p:Doc",
            "SET n.score = 2 * V + V, n.body = 'porto'",
            "SET n.score = [x IN [1, 2] | x + V][1], n.body = 'porto'",
            "SET n.score = V, n.body = 'porto' SET n.sum = 2.5",
        ] {
            assert_scored_before(ROWS, clause);
        }
    }

    #[test]
    fn an_insert_scores_every_row_before_it_adds_a_text() {
        for clause in [
            "CREATE (:Doc {body: 'porto', score: V})",
            "CREATE (:Doc {body: CASE WHEN V > 0.1 THEN 'porto' ELSE 'lisbon' END})",
            "CREATE (:Log {score: V}), (:Doc {body: 'lisbon'})",
            "CREATE (p)-[:OF {score: V}]->(:Doc {body: 'lisbon', score: V})",
        ] {
            assert_scored_before(ROWS, clause);
        }
    }

    /// An item reads what the items before it wrote, for every row.
    #[test]
    fn a_score_after_the_text_reads_the_new_texts() {
        let new = "n.body = CASE n.k % 2 WHEN 0 THEN 'lisbon' ELSE 'lisbon in the rain' END";
        for language in [Gql, Cypher] {
            for items in [
                vec![new.to_string(), format!("n.score = {S}")],
                vec![
                    format!("n.score = {S}"),
                    new.to_string(),
                    format!("n.sum = {S}"),
                    "p:Doc".to_string(),
                ],
            ] {
                let one = format!("{ROWS} SET {}", items.join(", "));
                let each = format!("{ROWS} SET {}", items.join(" SET "));
                assert_same(language, COUNTS, &one, &each);
            }
        }
    }

    /// Only the score waits: the rest of its value still reads what the row before it wrote.
    #[test]
    fn a_sum_with_a_score_still_adds_up() {
        let rows = format!("{ROWS} UNWIND [1, 2, 3] AS i");
        assert_scored_before(&rows, "SET n.sum = n.sum + V, n.body = 'porto'");
        let db = documents(3);
        let once = column(&db, &format!("MATCH (n:Doc {{k: 1}}) RETURN 3 * {S}"));
        run(
            &db,
            Cypher,
            &format!("{rows} SET n.sum = n.sum + {S}, n.body = 'porto'"),
        );
        let (Value::Float64(once), Value::Float64(sum)) = (
            &once[0],
            &column(&db, "MATCH (n:Doc {k: 1}) RETURN n.sum")[0],
        ) else {
            panic!("no numbers");
        };
        assert!((once - sum).abs() < 1e-9 && *sum != 0.0, "{once}, {sum}");
    }

    /// The rows of one call of a `CALL` body are scored together.
    #[test]
    fn a_call_scores_the_rows_of_its_body_first() {
        let body = |set: &str| format!("MATCH (d:Page {{k: 1}}) CALL (d) {{ {ROWS} {set} }}");
        let one = body(&format!("SET n.score = {S}, n.body = 'porto'"));
        let two = body(&format!("SET n.score = {S} SET n.body = 'porto'"));
        assert_same(Cypher, COUNTS, &one, &two);
    }

    /// A comprehension around a score is computed before the clause as a whole.
    #[test]
    fn a_comprehension_scores_before_the_clause() {
        for language in [Gql, Cypher] {
            for value in [
                "[q IN ['lisbon', 'porto'] | text_score(n.body, q)][0]",
                "[m IN [n] | text_score(m.body, 'lisbon')][0]",
                "[p IN [n] | text_score(p.body, 'lisbon')][0]",
                "reduce(t = 0.0, q IN ['lisbon', 'porto'] | t + text_score(n.body, q))",
            ] {
                if matches!(language, Gql) && value.starts_with("reduce") {
                    continue;
                }
                let one = format!("{ROWS} SET n.score = {value}, n.body = 'porto'");
                let two = format!("{ROWS} SET n.score = {value} SET n.body = 'porto'");
                assert_same(language, COUNTS, &one, &two);
            }
        }
    }

    /// A score of a node the clause makes has no row to be read from before it.
    #[test]
    fn a_score_of_a_node_the_clause_makes_stays() {
        let made = "CREATE (m:Doc {body: 'lisbon'}), (:Log {score: text_score(m.body, 'lisbon')})";
        for (language, made) in [
            (Cypher, made.to_string()),
            (Gql, made.replace("CREATE", "INSERT")),
        ] {
            let db = documents(3);
            run(&db, language, &format!("{ROWS} {made}"));
            assert_eq!(
                column(&db, "MATCH (l:Log) RETURN count(l)"),
                [Value::Int64(3)]
            );
        }
    }

    /// The row of document 2 skips the score, whose words divide by zero there.
    #[test]
    fn a_score_that_a_row_skips_raises_no_error() {
        let words = "text_score(n.body, toString(10 / (n.k - 2)))";
        for value in [
            format!("CASE WHEN n.k <> 2 THEN {words} END"),
            format!("CASE WHEN n.k = 2 OR {words} >= 0 THEN 1.0 END"),
            format!("coalesce(CASE WHEN n.k = 2 THEN 0.0 END, {words})"),
        ] {
            for language in [Gql, Cypher] {
                let db = documents(3);
                let set = format!("MATCH (n:Doc) SET n.score = {value}, n.body = 'porto'");
                run(&db, language, &set);
                assert_eq!(
                    column(&db, "MATCH (n:Doc {body: 'porto'}) RETURN count(n)"),
                    [Value::Int64(3)]
                );
            }
        }
    }

    /// The names of the rows are not known after a call without a `YIELD`.
    #[test]
    fn a_score_after_a_call_without_a_yield_comes_first() {
        let left = |set: &str| {
            let db = documents(3_000);
            run(
                &db,
                Gql,
                "CREATE PROCEDURE one() RETURNS (one INT64) AS { RETURN 1 AS one }",
            );
            run(&db, Cypher, &format!("CALL one() {ROWS} {set}"));
            column(&db, "MATCH (n:Doc) RETURN n.score ORDER BY n.k")
        };
        let one = left(&format!("SET n.score = {S}, n.body = 'porto'"));
        let two = left(&format!("SET n.score = {S} SET n.body = 'porto'"));
        assert_eq!(one, two);
    }

    #[test]
    fn a_clause_that_changes_no_scored_text_keeps_its_plan() {
        let db = documents(3);
        for (clause, moved) in [
            ("SET n.score = V", false),
            ("SET n.score = V, n.k = 7", false),
            ("SET n += {score: V, k: 7}", false),
            ("SET n.score = 1, n.body = 'porto'", false),
            ("CREATE (:Log {score: V})", false),
            ("CREATE (n)-[:OF {score: V}]->(:Log {k: 7})", false),
            ("SET n.score = V, n.body = 'porto'", true),
            ("SET n.score = V SET n.body = 'porto'", false),
            ("CREATE (:Log {score: V, body: 'porto'})", true),
        ] {
            let statement = format!("EXPLAIN {ROWS} {}", clause.replace('V', S));
            let text = format!("{:?}", run(&db, Cypher, &statement).rows());
            assert_eq!(text.contains("_key_"), moved, "{clause}: {text}");
        }
    }

    #[test]
    fn a_star_after_the_clause_has_no_made_up_column() {
        let db = documents(3);
        let statement = format!("{ROWS} SET n.score = {S}, n.body = 'porto' RETURN *");
        assert_eq!(run(&db, Cypher, &statement).columns, ["n", "p"]);
    }
}

/// A value of a `SET` that reads another element than those the clause writes reads it as it was
/// before the clause, whatever the order of the rows. The oracle is a `WITH` or `LET` that reads
/// the value first.
mod values_of_other_elements {
    use super::*;
    use std::collections::HashMap;

    /// `count` nodes `P` in a chain of edges `R`, made first to last or last to first.
    fn chain(count: usize, reversed: bool) -> GrafeoDB {
        let db = GrafeoDB::new_in_memory();
        let order = if reversed {
            format!("range({count}, 1, -1)")
        } else {
            format!("range(1, {count})")
        };
        run(
            &db,
            Cypher,
            &format!("UNWIND {order} AS i CREATE (:P {{i: i, k: i * 10, v: i}})"),
        );
        db.create_property_index("i").unwrap();
        let edges = "MATCH (a:P) MATCH (b:P {i: a.i + 1}) CREATE (a)-[:R {w: a.i}]->(b)";
        run(&db, Cypher, edges);
        db
    }

    /// The nodes and edges of `db`.
    fn graph(db: &GrafeoDB) -> Vec<Vec<Value>> {
        let nodes = "MATCH (p:P) RETURN p.i AS i, p.k AS k, p.v AS v, p.z AS z, labels(p) AS l ORDER BY i, v, k";
        let edges = "MATCH (a:P)-[r:R]->(b:P) RETURN a.v AS a, b.v AS b, r.w AS w, r.k AS k ORDER BY a, b, w";
        [nodes, edges]
            .iter()
            .flat_map(|query| run(db, Cypher, query).rows().to_vec())
            .collect()
    }

    /// Both orders of the rows, in a batch and over many.
    #[track_caller]
    fn assert_same(language: Language, statement: &str, oracle: &str) {
        for (count, reversed) in [(5, false), (5, true), (3_000, false), (3_000, true)] {
            let left = |statement: &str| {
                let db = chain(count, reversed);
                run(&db, language, statement);
                graph(&db)
            };
            assert!(
                left(statement) == left(oracle),
                "{language:?}, {count} nodes, reversed {reversed}: {statement}"
            );
        }
    }

    /// `clause` with `value` in place of `?`, against the value read before the clause.
    #[track_caller]
    fn assert_read_before(rows: &str, clause: &str, value: &str) {
        for (language, before) in [(Gql, "LET x ="), (Cypher, "WITH *,")] {
            let statement = format!("{rows} {}", clause.replace('?', value));
            let named = if matches!(language, Cypher) {
                " AS x"
            } else {
                ""
            };
            let oracle = format!(
                "{rows} {before} {value}{named} {}",
                clause.replace('?', "x")
            );
            assert_same(language, &statement, &oracle);
        }
    }

    const ROWS: &str = "MATCH (a:P)-[r:R]->(b:P)";

    #[test]
    fn a_chain_reads_the_values_from_before_the_clause() {
        for value in [
            "b.k + 1",
            "b['k'] + 1",
            "endNode(r).k + 1",
            "size([x IN [1, b.k] WHERE x < b.k])",
            "CASE WHEN b.k > 20 THEN coalesce(b.k, 0) + 1 ELSE endNode(r).k END",
            "properties(b).k",
            "[b.k, b.v]",
        ] {
            assert_read_before(ROWS, "SET a.k = ?", value);
        }
        assert_read_before(ROWS, "SET b.k = ?", "a.k + 1");
        assert_read_before(ROWS, "SET a.k = ?, a:M", "b.k + 1");
        assert_read_before(ROWS, "SET a:M, a.z = ?", "size(labels(b))");
        assert_read_before(ROWS, "SET a.k = a.k + ?", "b.k");
        assert_read_before(ROWS, "SET a.k = ? REMOVE b.v", "b.k");
        // The next clause runs after every row of this one.
        let db = chain(4, false);
        run(&db, Cypher, &format!("{ROWS} SET a.k = b.k REMOVE b.k"));
        assert_eq!(
            column(&db, "MATCH (p:P) RETURN p.k ORDER BY p.i"),
            [Value::Int64(20), Value::Null, Value::Null, Value::Null]
        );
        // No running total over ordered rows.
        run(
            &db,
            Cypher,
            "MATCH (a:P)-[:R]->(b:P) WITH a, b ORDER BY a.i SET b.v = a.v + b.i",
        );
        assert_eq!(
            column(&db, "MATCH (p:P) RETURN p.v ORDER BY p.i"),
            [1, 3, 5, 7].map(Value::Int64)
        );
        assert_read_before(
            "MATCH p = (a:P)-[:R]->(b:P)",
            "SET a.k = ?",
            "nodes(p)[1].k + 1",
        );
        assert_read_before(
            "MATCH p = (a:P)-[:R]->(b:P)",
            "SET a.k = ?",
            "[x IN nodes(p) | x.k]",
        );
        assert_read_before(
            "MATCH (a:P)-[r:R]->()-[s:R]->(b:P)",
            "SET r.w = ?",
            "s.w + 1",
        );
        assert_read_before(
            "MATCH (a:P) OPTIONAL MATCH (a)-[:R]->(b:P)",
            "SET a.k = ?",
            "b.k + 1",
        );
    }

    #[test]
    fn a_copy_takes_the_properties_from_before_the_clause() {
        for clause in ["SET a = ?", "SET a += ?"] {
            for value in [
                "b",
                "properties(b)",
                "endNode(r)",
                "nodes(p)[1]",
                "{k: b.k, v: b.v + 1}",
            ] {
                let rows = "MATCH p = (a:P)-[r:R]->(b:P)";
                let statement = format!("{rows} {}", clause.replace('?', value));
                let first = if value.starts_with('{') {
                    value.to_string()
                } else {
                    format!("properties({value})")
                };
                for (language, before) in [
                    (Gql, format!("LET x = {first}")),
                    (Cypher, format!("WITH *, {first} AS x")),
                ] {
                    let oracle = format!("{rows} {before} {}", clause.replace('?', "x"));
                    assert_same(language, &statement, &oracle);
                }
            }
        }
        // Null leaves the element as it is, and a value that is no map is refused.
        let db = chain(3, false);
        run(
            &db,
            Cypher,
            "MATCH (a:P {i: 3}) OPTIONAL MATCH (a)-[:R]->(b:P) SET a += b",
        );
        assert_eq!(
            column(&db, "MATCH (p:P {i: 3}) RETURN p.k"),
            [Value::Int64(30)]
        );
        // An element the clause before deleted has no properties.
        for (deleted, value) in [("DELETE r", "r"), ("DETACH DELETE b", "b")] {
            for clause in ["SET a = ?", "SET a += ?"] {
                let db = chain(2, false);
                let clause = clause.replace('?', value);
                run(&db, Cypher, &format!("{ROWS} {deleted} {clause}"));
                let left = column(&db, "MATCH (p:P {i: 1}) RETURN p.k");
                assert_eq!(left, [Value::Int64(10)], "{deleted} {clause}");
            }
        }
        for statement in [
            "WITH 5 AS m MATCH (a:P) SET a += m",
            "MATCH (a:P) WITH a, a.k AS m SET a += m",
        ] {
            let error = db.execute_cypher(statement).unwrap_err();
            let status = grafeo_common::utils::gqlstatus::GqlStatus::from(&error);
            assert_eq!(status.as_str(), "22G12", "{statement}");
        }
    }

    /// Each row adds to what the row before it left, of values from before the clause.
    #[test]
    fn a_sum_over_the_rows_of_one_node_adds_up() {
        let db = GrafeoDB::new_in_memory();
        run(
            &db,
            Gql,
            "INSERT (a:A {sum: 1}), (a)-[:R]->(:A {sum: 2}), (a)-[:R]->(:A {sum: 3})",
        );
        run(
            &db,
            Gql,
            "MATCH (a:A)-[:R]->(b:A) SET a.sum = coalesce(a.sum, 0) + b.sum",
        );
        assert_eq!(
            column(&db, "MATCH (a:A) RETURN a.sum ORDER BY a.sum"),
            [2, 3, 6].map(Value::Int64)
        );
    }

    /// Rows that skip a part of a value raise no error for it. The row that starts at node 1 skips
    /// it, and node 2 holds a value the part can not take.
    #[test]
    fn a_part_that_a_row_skips_raises_no_error() {
        let path = "MATCH p = (a:P)-[:R]->(b:P)";
        let named = "MATCH (a:P)-[:R]->(b:P) WITH a, b.d AS d";
        let bound = "MATCH (a:P)-[:R]->(b:P) LET d = b.d";
        let mixed = "MATCH (a:P)-[:R]->(b:P) WITH a, b, CASE WHEN b.ok THEN b ELSE [1] END AS d";
        let safe = "all(x IN nodes(p) WHERE x.k <> 0)";
        let sum = "reduce(s = 0, x IN nodes(p) | s + 10 / x.k)";
        for (rows, value, languages) in [
            (
                path,
                "CASE WHEN b.k = 0 THEN null ELSE 10 / b.k END",
                &[Gql, Cypher][..],
            ),
            (
                path,
                "CASE WHEN b.k <> 0 AND 10 / b.k > 0 THEN 1 END",
                &[Gql, Cypher],
            ),
            (
                path,
                "CASE WHEN b.k = 0 OR 10 / b.k > 9 THEN null ELSE 1 END",
                &[Gql, Cypher],
            ),
            (named, "CASE WHEN d <> '' THEN date(d) END", &[Cypher]),
            (
                path,
                "CASE WHEN b.ok THEN date(toString(b.d)) END",
                &[Gql, Cypher],
            ),
            (bound, "CASE WHEN d <> '' THEN date(d) END", &[Gql]),
            (mixed, "CASE WHEN b.ok THEN d['k'] END", &[Cypher]),
            (
                path,
                "CASE WHEN b.d <> '' THEN date(b.d).year END",
                &[Gql, Cypher],
            ),
            (
                path,
                "CASE WHEN b.k <> 0 THEN nodes(p)[10 / b.k - 1].i END",
                &[Cypher],
            ),
            (
                path,
                "CASE WHEN b.k <> 0 THEN labels(nodes(p)[10 / b.k - 1]) END",
                &[Cypher],
            ),
            (
                path,
                "CASE WHEN b.ok THEN b {.i, y: date(b.d)}.i END",
                &[Cypher],
            ),
            (path, &format!("CASE WHEN {safe} THEN {sum} END"), &[Cypher]),
            (
                path,
                &format!("CASE WHEN {safe} AND {sum} > 0 THEN 1 END"),
                &[Cypher],
            ),
            (
                path,
                "coalesce(CASE WHEN b.k = 0 THEN 0 END, 10 / b.k)",
                &[Gql, Cypher],
            ),
        ] {
            for &language in languages {
                let db = chain(3, false);
                let data = "MATCH (p:P) SET p.ok = p.i <> 2, p.d = CASE p.i WHEN 2 THEN '' ELSE '2024-03-15' END";
                run(&db, Cypher, data);
                run(
                    &db,
                    Cypher,
                    "MATCH (p:P) SET p.k = CASE p.i WHEN 2 THEN 0 ELSE 10 END",
                );
                run(
                    &db,
                    language,
                    &format!("{rows} SET a.k = {value}, a.d = 'read'"),
                );
                let first = column(&db, "MATCH (p:P {i: 1}) RETURN coalesce(p.k, 0)");
                assert_eq!(first, [Value::Int64(0)], "{language:?}: {value}");
            }
        }
    }

    /// Each part here moves where no row skips it, so what it holds may raise an error in one.
    #[test]
    fn a_part_that_holds_what_a_row_skips_raises_no_error() {
        for part in [
            "nodes(p)[10 / b.k].i",
            "nodes(p)[date(b.d).year].i",
            "nodes(p)[b.n].i",
            "nodes(p)[size([x IN [b.k] | 10 / x])].i",
            "labels(nodes(p)[10 / b.k])[0]",
            "properties(nodes(p)[10 / b.k]).i",
            "properties({x: b.k, y: 10 / b.k}).x",
            "keys({x: 10 / b.k})[0]",
            "endNode(relationships(p)[10 / b.k]).i",
        ] {
            for value in [
                "CASE WHEN b.ok THEN ? END",
                "CASE WHEN b.ok AND ? IS NULL THEN 1 END",
                "CASE WHEN NOT b.ok OR ? IS NULL THEN null ELSE 1 END",
                "coalesce(CASE WHEN NOT b.ok THEN 0 END, ?)",
            ] {
                let db = chain(3, false);
                let data = "MATCH (p:P) SET p.ok = p.i <> 2, p.k = CASE p.i WHEN 2 THEN 0 ELSE 10 END, \
                            p.d = CASE p.i WHEN 2 THEN '' ELSE '2024-03-15' END, p.n = CASE p.i WHEN 2 THEN 'x' ELSE 1 END";
                run(&db, Cypher, data);
                let value = value.replace('?', part);
                let clause =
                    format!("SET a.v = {value}, a.k = a.k, a.d = a.d, a.n = a.n, a.i = a.i, a:M");
                run(
                    &db,
                    Cypher,
                    &format!("MATCH p = (a:P)-[:R]->(b:P) {clause}"),
                );
                let first = column(&db, "MATCH (p:P {i: 1}) RETURN coalesce(p.v, 0)");
                assert_eq!(first, [Value::Int64(0)], "{value}");
            }
        }
    }

    /// A property holds no element, so a part of it is read where the value is.
    #[test]
    fn a_part_of_a_property_reads_the_property_from_before_the_clause() {
        for (language, rows) in [(Gql, ROWS), (Cypher, ROWS)] {
            for value in [
                "b.list[0]",
                "b.list[0] + size(b.list)",
                "b.meta.route",
                "size(keys(b))",
            ] {
                let left = |statement: &str| {
                    let db = chain(5, true);
                    run(
                        &db,
                        Cypher,
                        "MATCH (p:P) SET p.list = [p.i, 7], p.meta = {route: p.i}",
                    );
                    run(&db, language, statement);
                    graph(&db)
                };
                let first = match language {
                    Gql => format!("LET x = {value}"),
                    Cypher => format!("WITH a, {value} AS x"),
                };
                assert_eq!(
                    left(&format!(
                        "{rows} SET a.k = {value}, a.list = [1], a.meta = null"
                    )),
                    left(&format!(
                        "{rows} {first} SET a.k = x, a.list = [1], a.meta = null"
                    )),
                    "{language:?}: {value}"
                );
            }
        }
    }

    /// A clause reads what the clause before it wrote, and an element the statement made.
    #[test]
    fn a_clause_reads_the_writes_of_the_clause_before() {
        for language in [Gql, Cypher] {
            let db = chain(5, true);
            run(&db, language, &format!("{ROWS} SET b.k = 5 SET a.k = b.k"));
            assert_eq!(
                column(&db, "MATCH (p:P) RETURN DISTINCT p.k"),
                [Value::Int64(5)]
            );
        }
        let db = chain(3, false);
        run(
            &db,
            Cypher,
            "MATCH (a:P) CREATE (b:Q {k: a.k + 1}) SET a.k = b.k",
        );
        assert_eq!(
            column(&db, "MATCH (p:P) RETURN p.k ORDER BY p.k"),
            [11, 21, 31].map(Value::Int64)
        );
    }

    #[test]
    fn a_call_body_with_the_whole_pattern_reads_before_its_clause() {
        let body = |set: &str| format!("CALL () {{ {ROWS} {set} }}");
        assert_same(
            Cypher,
            &body("SET a.k = b.k + 1"),
            &body("WITH a, b.k + 1 AS x SET a.k = x"),
        );
        let db = |set: &str| {
            let db = chain(3_000, true);
            run(
                &db,
                Gql,
                "CREATE PROCEDURE one() RETURNS (one INT64) AS { RETURN 1 AS one }",
            );
            run(&db, Cypher, &format!("CALL one() {ROWS} {set}"));
            graph(&db)
        };
        assert_eq!(
            db("SET a.k = b.k + 1"),
            db("WITH a, b.k + 1 AS x SET a.k = x")
        );
    }

    /// A read of a variable that the clause writes too sees what the rows before wrote.
    #[test]
    fn a_read_of_a_variable_the_clause_writes_stays() {
        for (language, each, make) in [
            (Gql, "FOR x IN [1, 2, 3]", "INSERT"),
            (Cypher, "UNWIND [1, 2, 3] AS x", "CREATE"),
        ] {
            let db = chain(4, false);
            run(
                &db,
                language,
                &format!("{each} MATCH (p:P) SET p.k = p.k + x"),
            );
            let sums = column(&db, "MATCH (p:P) RETURN p.k ORDER BY p.i");
            assert_eq!(sums, [16, 26, 36, 46].map(Value::Int64));
            run(&db, language, &format!("{make} (:C {{v: 0}})"));
            let number = "MATCH (c:C) MATCH (p:P) SET c.v = c.v + 1, p.z = c.v";
            run(&db, language, number);
            let numbers = column(&db, "MATCH (p:P) RETURN p.z ORDER BY p.z");
            assert_eq!(numbers, [1, 2, 3, 4].map(Value::Int64));
        }
    }

    /// Values of a list of rows are no elements: a bulk update keeps its plan.
    #[test]
    fn values_of_a_list_of_rows_keep_the_plan() {
        let db = chain(3, false);
        let row = [("i", 1), ("k", 5)].map(|(key, value)| (key.into(), Value::Int64(value)));
        let rows =
            Value::List(vec![Value::Map(std::sync::Arc::new(row.into_iter().collect()))].into());
        let parameters = HashMap::from([("rows".to_string(), rows)]);
        for (rows, moved) in [
            (
                "UNWIND $rows AS row MATCH (a:P {i: row.i}) SET a.k = row.k",
                false,
            ),
            (
                "UNWIND $rows AS row MATCH (a:P {i: row.i}) SET a += row",
                false,
            ),
            (
                "UNWIND $rows AS row MATCH (a:P {i: row.i}) SET a.k = coalesce(row.k, a.k)",
                false,
            ),
            (
                "UNWIND $rows AS row MATCH (a:P {i: row.i}) SET a.k = toString(row.k)",
                false,
            ),
            (
                "UNWIND $rows AS row MERGE (a:P {i: row.i}) SET a.k = row.k",
                false,
            ),
            (
                "UNWIND $rows AS row MATCH (a:P {i: row.i}) MATCH (b:P {i: row.k}) SET a.k = row.k",
                false,
            ),
            (
                "UNWIND $rows AS row UNWIND [row] AS one MATCH (a:P {i: one.i}) SET a.k = one.k",
                false,
            ),
            (
                "FOR row IN $rows MATCH (a:P {i: row.i}) SET a.k = row.k",
                false,
            ),
            (
                "FOR row IN $rows MATCH (a:P {i: row.i}) SET a.k = a.k + row.k, a.v = row.k",
                false,
            ),
            (
                "LOAD CSV WITH HEADERS FROM 'rows.csv' AS row MATCH (a:P {i: toInteger(row.i)}) SET a.k = row.k, a += row",
                false,
            ),
            ("MATCH (a:P) SET a.k = a.v + 1", false),
            ("MATCH (a:P)-[:R]->(b:P) SET a.k = b.v", false),
            ("MATCH (a:P)-[:R]->(b:P) SET a.k = b.k + 1, b.z = 1", false),
            ("MATCH (a:P)-[:R]->(b:P) SET a.k = b.k", true),
            ("MATCH (a:P)-[:R]->(b:P) SET a += b", true),
        ] {
            let language = if rows.starts_with("FOR") {
                "gql"
            } else {
                "cypher"
            };
            let explain = format!("EXPLAIN {rows}");
            let plan = db
                .execute_language(&explain, language, Some(parameters.clone()))
                .unwrap();
            let text = format!("{:?}", plan.rows());
            assert_eq!(text.contains("_key_"), moved, "{rows}: {text}");
        }
        let statement = format!("{ROWS} SET a.k = b.k RETURN *");
        assert_eq!(run(&db, Cypher, &statement).columns, ["a", "r", "b"]);
    }
}
