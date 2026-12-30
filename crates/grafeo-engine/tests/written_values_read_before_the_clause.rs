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
