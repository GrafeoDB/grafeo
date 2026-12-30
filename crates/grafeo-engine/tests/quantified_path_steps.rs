//! A parenthesized quantified path pattern (#678, item 2; ISO/IEC 39075:2024
//! 16.7): its `WHERE` holds for each repetition, reading that repetition's
//! nodes and edges, and a pattern of more than one edge repeats as a whole,
//! within its bounds.
//!
//! The expected rows come from a brute-force enumeration of the walks
//! (`oracle`), in each direction and path mode, with the same condition per
//! step.

#![cfg(feature = "gql")]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// A person: name, `x` and `limit`.
const PEOPLE: [(&str, i64, i64); 5] = [
    ("Alix", 1, 2),
    ("Gus", 2, 0),
    ("Vincent", 3, 4),
    ("Mia", 0, 8),
    ("Jules", 5, 1),
];

/// `:R` edges: source, target, `w`. A cycle Alix, Vincent, Mia, a branch to
/// Jules, and two ways from Alix to Vincent.
const EDGES: [(&str, &str, i64); 6] = [
    ("Alix", "Gus", 3),
    ("Gus", "Vincent", 1),
    ("Vincent", "Mia", 5),
    ("Alix", "Vincent", 7),
    ("Mia", "Alix", 9),
    ("Vincent", "Jules", 2),
];

fn graph() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for (name, x, limit) in PEOPLE {
        db.execute(&format!(
            "INSERT (:P {{name: '{name}', x: {x}, limit: {limit}}})"
        ))
        .unwrap();
    }
    for (from, to, w) in EDGES {
        db.execute(&format!(
            "MATCH (a:P {{name: '{from}'}}), (b:P {{name: '{to}'}}) INSERT (a)-[:R {{w: {w}}}]->(b)"
        ))
        .unwrap();
    }
    db
}

fn person(name: &str) -> (i64, i64) {
    let (_, x, limit) = PEOPLE.iter().find(|(n, _, _)| *n == name).unwrap();
    (*x, *limit)
}

#[derive(Clone, Copy)]
enum Direction {
    Out,
    In,
    Both,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Walk,
    Trail,
    Acyclic,
}

/// One step of a path: the step's first node `a`, its edge (index into
/// `EDGES`) and its last node `b`. On `<-` the step's `a` is the edge's
/// target.
#[derive(Clone, Copy)]
struct Step {
    a: &'static str,
    edge: usize,
    b: &'static str,
}

/// Every path from `start` of `min..=max` steps in `direction` and `mode`
/// whose every step satisfies `keep`: (the last node, the `w` of each edge,
/// the names of the nodes), sorted.
fn oracle(
    start: &'static str,
    direction: Direction,
    (min, max): (usize, usize),
    mode: Mode,
    keep: &dyn Fn(&Step) -> bool,
) -> Vec<(String, Vec<i64>, Vec<String>)> {
    fn steps_from(node: &'static str, direction: Direction) -> Vec<Step> {
        let mut steps = Vec::new();
        for (edge, (from, to, _)) in EDGES.iter().enumerate() {
            if matches!(direction, Direction::Out | Direction::Both) && *from == node {
                steps.push(Step {
                    a: node,
                    edge,
                    b: to,
                });
            }
            if matches!(direction, Direction::In | Direction::Both) && *to == node {
                steps.push(Step {
                    a: node,
                    edge,
                    b: from,
                });
            }
        }
        steps
    }
    let mut found = Vec::new();
    let mut open: Vec<Vec<Step>> = vec![Vec::new()];
    while let Some(path) = open.pop() {
        let end = path.last().map_or(start, |step| step.b);
        if path.len() >= min {
            found.push((
                end.to_string(),
                path.iter().map(|step| EDGES[step.edge].2).collect(),
                std::iter::once(start)
                    .chain(path.iter().map(|step| step.b))
                    .map(ToString::to_string)
                    .collect(),
            ));
        }
        if path.len() == max {
            continue;
        }
        for step in steps_from(end, direction) {
            if !keep(&step) {
                continue;
            }
            let repeats = match mode {
                Mode::Walk => false,
                Mode::Trail => path.iter().any(|earlier| earlier.edge == step.edge),
                Mode::Acyclic => step.b == start || path.iter().any(|earlier| earlier.b == step.b),
            };
            if !repeats {
                let mut longer = path.clone();
                longer.push(step);
                open.push(longer);
            }
        }
    }
    found.sort();
    found
}

/// A value as text: strings bare, numbers, lists in brackets.
fn text(value: &Value) -> String {
    match value {
        Value::String(text) => text.to_string(),
        Value::Int64(number) => number.to_string(),
        Value::List(items) => format!(
            "[{}]",
            items.iter().map(text).collect::<Vec<_>>().join(", ")
        ),
        other => format!("{other:?}"),
    }
}

/// The rows of the GQL `query` as text, sorted.
fn rows(db: &GrafeoDB, query: &str) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = db
        .execute(query)
        .unwrap_or_else(|e| panic!("{query}: {e}"))
        .rows()
        .iter()
        .map(|row| row.iter().map(text).collect())
        .collect();
    rows.sort();
    rows
}

/// The oracle's paths as the rows of `RETURN t.name, [x IN e | x.w]`.
fn as_rows(paths: &[(String, Vec<i64>, Vec<String>)]) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = paths
        .iter()
        .map(|(end, weights, _)| {
            vec![
                end.clone(),
                text(&Value::List(
                    weights
                        .iter()
                        .map(|w| Value::Int64(*w))
                        .collect::<Vec<_>>()
                        .into(),
                )),
            ]
        })
        .collect();
    rows.sort();
    rows
}

const ARROWS: [(&str, Direction); 3] = [
    ("(a)-[e:R]->(b)", Direction::Out),
    ("(a)<-[e:R]-(b)", Direction::In),
    ("(a)-[e:R]-(b)", Direction::Both),
];

/// The step conditions: as GQL, and as the oracle checks them.
fn conditions() -> Vec<(&'static str, Box<dyn Fn(&Step) -> bool>)> {
    vec![
        ("e.w > 2", Box::new(|step: &Step| EDGES[step.edge].2 > 2)),
        (
            "a.x < b.x",
            Box::new(|step: &Step| person(step.a).0 < person(step.b).0),
        ),
        (
            "e.w > 2 AND a.x <> b.x",
            Box::new(|step: &Step| EDGES[step.edge].2 > 2 && person(step.a).0 != person(step.b).0),
        ),
    ]
}

/// The control: without a condition the quantified pattern already matches
/// the enumeration, in every direction and mode, so the oracle reads
/// directions, undirected edges and modes as the engine does.
#[test]
fn without_a_condition_the_pattern_matches_the_enumeration() {
    let db = graph();
    for (arrow, direction) in ARROWS {
        for (keyword, mode) in [
            ("", Mode::Walk),
            ("TRAIL", Mode::Trail),
            ("ACYCLIC", Mode::Acyclic),
        ] {
            for (start, ..) in PEOPLE {
                let query = format!(
                    "MATCH {keyword} (s:P {{name: '{start}'}})({arrow}){{1,3}}(t) \
                     RETURN t.name, [x IN e | x.w]"
                );
                let expected = as_rows(&oracle(start, direction, (1, 3), mode, &|_: &Step| true));
                assert_eq!(rows(&db, &query), expected, "{query}");
            }
        }
    }
}

/// The WHERE of the quantified pattern holds for each step, in every
/// direction, from every start: an edge condition, a node condition (a is
/// the step's first node, b its last) and both.
#[test]
fn a_step_condition_holds_for_each_step_in_every_direction() {
    let db = graph();
    for (arrow, direction) in ARROWS {
        for (condition, keep) in conditions() {
            for (start, ..) in PEOPLE {
                let query = format!(
                    "MATCH (s:P {{name: '{start}'}})({arrow} WHERE {condition}){{1,3}}(t) \
                     RETURN t.name, [x IN e | x.w]"
                );
                let expected = as_rows(&oracle(start, direction, (1, 3), Mode::Walk, &*keep));
                assert_eq!(rows(&db, &query), expected, "{query}");
            }
        }
    }
}

/// The same with the path named: its nodes are the steps' nodes in order,
/// its length the number of steps.
#[test]
fn a_named_path_holds_the_steps_the_condition_kept() {
    let db = graph();
    for (arrow, direction) in ARROWS {
        let query = format!(
            "MATCH p = (s:P {{name: 'Alix'}})({arrow} WHERE e.w > 2){{1,3}}(t) \
             RETURN t.name, length(p), [n IN nodes(p) | n.name]"
        );
        let mut expected: Vec<Vec<String>> =
            oracle("Alix", direction, (1, 3), Mode::Walk, &|step: &Step| {
                EDGES[step.edge].2 > 2
            })
            .into_iter()
            .map(|(end, weights, nodes)| {
                vec![
                    end,
                    weights.len().to_string(),
                    format!("[{}]", nodes.join(", ")),
                ]
            })
            .collect();
        expected.sort();
        assert_eq!(rows(&db, &query), expected, "{query}");
    }
}

/// TRAIL and ACYCLIC, inside the quantified pattern and in front of the
/// whole one, keep only the paths of their mode whose every step holds. The
/// cycle Alix, Vincent, Mia tells them apart from WALK.
#[test]
fn trail_and_acyclic_steps_hold_the_condition_and_the_mode() {
    let db = graph();
    for (keyword, mode) in [("TRAIL", Mode::Trail), ("ACYCLIC", Mode::Acyclic)] {
        for (arrow, direction) in ARROWS {
            let expected = as_rows(&oracle("Alix", direction, (1, 4), mode, &|step: &Step| {
                EDGES[step.edge].2 > 2
            }));
            for query in [
                format!(
                    "MATCH (s:P {{name: 'Alix'}})({keyword} {arrow} WHERE e.w > 2){{1,4}}(t) \
                     RETURN t.name, [x IN e | x.w]"
                ),
                format!(
                    "MATCH {keyword} (s:P {{name: 'Alix'}})({arrow} WHERE e.w > 2){{1,4}}(t) \
                     RETURN t.name, [x IN e | x.w]"
                ),
            ] {
                assert_eq!(rows(&db, &query), expected, "{query}");
            }
        }
    }
    // WALK goes round the cycle; TRAIL and ACYCLIC do not, so they differ.
    let walk = oracle("Alix", Direction::Out, (1, 4), Mode::Walk, &|_: &Step| true);
    let trail = oracle("Alix", Direction::Out, (1, 4), Mode::Trail, &|_: &Step| {
        true
    });
    let acyclic = oracle(
        "Alix",
        Direction::Out,
        (1, 4),
        Mode::Acyclic,
        &|_: &Step| true,
    );
    assert!(walk.len() > trail.len() && trail.len() > acyclic.len());
}

/// A condition may read a variable bound outside the quantified pattern:
/// each start's own `limit`.
#[test]
fn a_step_condition_reads_an_outer_variable() {
    let db = graph();
    let query = "MATCH (s:P)((a)-[e:R]->(b) WHERE e.w > s.limit){1,3}(t) \
                 RETURN s.name, t.name, [x IN e | x.w]";
    let mut expected: Vec<Vec<String>> = Vec::new();
    for (start, _, limit) in PEOPLE {
        for row in as_rows(&oracle(
            start,
            Direction::Out,
            (1, 3),
            Mode::Walk,
            &|step: &Step| EDGES[step.edge].2 > limit,
        )) {
            expected.push(std::iter::once(start.to_string()).chain(row).collect());
        }
    }
    expected.sort();
    assert_eq!(rows(&db, query), expected, "{query}");
}

/// A condition that fails on the first step leaves no path of one or more
/// steps; `{0,2}` still has the path of no steps.
#[test]
fn a_condition_that_fails_on_the_first_step_leaves_only_the_empty_path() {
    let db = graph();
    // Gus's only edge has w 1.
    assert_eq!(
        rows(
            &db,
            "MATCH (s:P {name: 'Gus'})((a)-[e:R]->(b) WHERE e.w > 2){1,3}(t) RETURN t.name"
        ),
        Vec::<Vec<String>>::new()
    );
    assert_eq!(
        rows(
            &db,
            "MATCH (s:P {name: 'Gus'})((a)-[e:R]->(b) WHERE e.w > 2){0,2}(t) \
             RETURN t.name, [x IN e | x.w]"
        ),
        vec![vec!["Gus".to_string(), "[]".to_string()]]
    );
}

// ---------------------------------------------------------------------------
// What a node of the step asks holds for the node of each step
// ---------------------------------------------------------------------------

/// `graph()` with a label `Q` on who has an `x` of 2 or more, and an `O` on
/// who has an odd one.
fn labelled() -> GrafeoDB {
    let db = graph();
    db.execute("MATCH (n:P) WHERE n.x >= 2 SET n:Q").unwrap();
    db.execute("MATCH (n:P) WHERE n.x IN [1, 3, 5] SET n:O")
        .unwrap();
    db
}

/// What a node pattern may ask of its node, `@` for its name, and the same of
/// its `x`.
const ASKS: [(&str, fn(i64) -> bool); 9] = [
    ("@", |_| true),
    ("@:Q", |x| x >= 2),
    ("@:P:O", |x| x % 2 == 1),
    ("@ IS O & !Q", |x| x == 1),
    ("@ IS (O | Q) & %", |x| x > 0),
    ("@ {x: 3}", |x| x == 3),
    ("@:Q {x: 1 + 1}", |x| x == 2),
    ("@ WHERE @.x > 1", |x| x > 1),
    ("@:O WHERE @.x < 5", |x| x == 1 || x == 3),
];

/// Every pair of them, in each direction, for the bounds that differ: once,
/// more than once, and with the path of no steps, which asks for nothing.
/// Labels and properties held at the two ends of the path only.
#[test]
fn what_a_node_of_the_step_asks_holds_for_each_step() {
    let db = labelled();
    for (source, first) in ASKS {
        for (target, last) in ASKS {
            let keep = |step: &Step| first(person(step.a).0) && last(person(step.b).0);
            for (edge, direction) in [
                ("-[e:R]->", Direction::Out),
                ("<-[e:R]-", Direction::In),
                ("-[e:R]-", Direction::Both),
            ] {
                let pattern = format!(
                    "({}){edge}({})",
                    source.replace('@', "a"),
                    target.replace('@', "b")
                );
                for (min, max) in [(1, 1), (2, 2), (1, 3), (0, 2)] {
                    let mut expected = Vec::new();
                    for (start, ..) in PEOPLE {
                        for row in as_rows(&oracle(start, direction, (min, max), Mode::Walk, &keep))
                        {
                            expected.push(
                                std::iter::once(start.to_string())
                                    .chain(row)
                                    .collect::<Vec<_>>(),
                            );
                        }
                    }
                    expected.sort();
                    let query = format!(
                        "MATCH (s:P)({pattern}){{{min},{max}}}(t) \
                         RETURN s.name, t.name, [x IN e | x.w]"
                    );
                    assert_eq!(rows(&db, &query), expected, "{query}");
                }
            }
        }
    }
}

/// The same without a name for the edge or the nodes, without nodes beside the
/// pattern, and with a path name and a path mode.
#[test]
fn a_step_asks_the_same_whatever_has_a_name() {
    let db = labelled();
    let keep = |step: &Step| person(step.a).0 % 2 == 1 && person(step.b).0 >= 2;
    for (keyword, mode) in [
        ("WALK", Mode::Walk),
        ("TRAIL", Mode::Trail),
        ("ACYCLIC", Mode::Acyclic),
    ] {
        for (arrow, direction) in [
            ("-[:R]->", Direction::Out),
            ("<-[:R]-", Direction::In),
            ("-[:R]-", Direction::Both),
        ] {
            let mut expected = Vec::new();
            for (start, ..) in PEOPLE {
                for (_, _, nodes) in oracle(start, direction, (1, 3), mode, &keep) {
                    expected.push(vec![format!("[{}]", nodes.join(", "))]);
                }
            }
            expected.sort();
            for query in [
                format!("MATCH p = {keyword} ((:O){arrow}(:Q)){{1,3}}"),
                format!("MATCH p = ({keyword} (a:O){arrow}(b:Q)){{1,3}}"),
                format!("MATCH p = {keyword} ((a IS O){arrow}(IS Q)){{1,3}}"),
                format!("MATCH p = {keyword} (s)((:O){arrow}(:Q)){{1,3}}(t)"),
            ] {
                let query = format!("{query} RETURN [n IN nodes(p) | n.name]");
                assert_eq!(rows(&db, &query), expected, "{query}");
            }
        }
    }
}

/// What stands beside the pattern, a node without a name included, and an index on the
/// property change nothing in what a node of the step without a name asks.
#[test]
fn a_node_of_the_step_needs_no_name() {
    let indexed = labelled();
    indexed.create_property_index("x").unwrap();
    for db in [labelled(), indexed] {
        // Of the first node of a step, of the last one, and of both
        let asks = || ASKS.iter().filter(|(ask, _)| !ask.contains("@."));
        let pairs = asks()
            .flat_map(|ask| [(ask, &ASKS[0]), (&ASKS[0], ask)])
            .chain([(&ASKS[1], &ASKS[5])]);
        for ((source, first), (target, last)) in pairs {
            let keep = |step: &Step| first(person(step.a).0) && last(person(step.b).0);
            for (edge, direction) in [
                ("-[:R]->", Direction::Out),
                ("<-[:R]-", Direction::In),
                ("-[:R]-", Direction::Both),
            ] {
                let step = format!("({source}){edge}({target})").replace('@', "");
                for (min, max) in [(1, 1), (1, 2), (2, 2), (0, 2)] {
                    let count: usize = PEOPLE
                        .iter()
                        .map(|&(start, ..)| {
                            oracle(start, direction, (min, max), Mode::Walk, &keep).len()
                        })
                        .sum();
                    for pattern in [
                        format!("({step}){{{min},{max}}}"),
                        format!("()({step}){{{min},{max}}}()"),
                        format!("(s)({step}){{{min},{max}}}()"),
                        format!("()({step}){{{min},{max}}}(t)"),
                    ] {
                        let query = format!("MATCH {pattern} RETURN count(*)");
                        assert_eq!(rows(&db, &query), [[count.to_string()]], "{query}");
                    }
                }
            }
        }
    }
}

/// A condition of one element of the step may read the others, wherever it is
/// written: the oracle is the same condition in the WHERE of the pattern.
#[test]
fn what_an_element_of_the_step_asks_may_read_the_others() {
    let db = labelled();
    for (placed, condition) in [
        ("(a {x: e.w - 2})-[e:R]->(b)", "a.x = e.w - 2"),
        ("(a)-[e:R]->(b {x: a.x + 1})", "b.x = a.x + 1"),
        ("(a WHERE a.x < b.x)-[e:R]->(b)", "a.x < b.x"),
        ("(a)-[e:R WHERE e.w > a.x + b.x]->(b)", "e.w > a.x + b.x"),
        ("(a)-[e:R {w: b.x + 2}]->(b)", "e.w = b.x + 2"),
        ("(a)-[e:R]->(b WHERE e.w > 2)", "e.w > 2"),
        ("(a WHERE e.w > 2)-[e:R]->(b)", "e.w > 2"),
        (
            "(a:O)-[e:R {w: 7}]->(b WHERE b.x > a.x)",
            "a IS LABELED O AND e.w = 7 AND b.x > a.x",
        ),
        (
            "(a)-[e:R]-(b:Q {x: a.x + 1})",
            "b IS LABELED Q AND b.x = a.x + 1",
        ),
    ] {
        let bare = if placed.contains("]-(") {
            "(a)-[e:R]-(b)"
        } else {
            "(a)-[e:R]->(b)"
        };
        for bounds in ["{1,1}", "{2}", "{1,3}", "{0,2}"] {
            let read = |pattern: &str| {
                rows(
                    &db,
                    &format!(
                        "MATCH (s:P)({pattern}){bounds}(t) RETURN s.name, t.name, [x IN e | x.w]"
                    ),
                )
            };
            assert_eq!(
                read(placed),
                read(&format!("{bare} WHERE {condition}")),
                "{placed}{bounds}"
            );
        }
    }
}

/// A row that an earlier condition of the step drops does not meet one that
/// raises an error: 10 / 0 for Mia, whose `x` is 0, and for the edge of `w` 9,
/// which starts from Mia.
#[test]
fn a_condition_of_the_step_that_raises_waits_for_the_ones_before_it() {
    let db = labelled();
    let expected = |keep: &dyn Fn(&Step) -> bool| {
        let mut all = Vec::new();
        for (start, ..) in PEOPLE {
            all.extend(as_rows(&oracle(
                start,
                Direction::Out,
                (1, 3),
                Mode::Walk,
                keep,
            )));
        }
        all.sort();
        all
    };
    let kept = expected(&|step: &Step| person(step.a).0 != 0);
    for pattern in [
        "(a WHERE a.x <> 0)-[e:R]->(b) WHERE 10 / a.x > 0",
        "(a WHERE a.x <> 0)-[e:R WHERE 10 / a.x > 0]->(b)",
        "(a WHERE a.x <> 0)-[e:R WHERE 10 / (e.w - 9) < 100]->(b)",
        "(a:P&(O|Q))-[e:R WHERE 10 / (e.w - 9) < 100]->(b)",
    ] {
        let query = format!("MATCH (s:P)({pattern}){{1,3}}(t) RETURN t.name, [x IN e | x.w]");
        assert_eq!(rows(&db, &query), kept, "{query}");
    }
}

/// Both nodes of the step with one name: each step comes back to its node, not
/// the path as a whole.
#[test]
fn a_step_between_one_node_is_a_loop() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {k: 1})-[:R {w: 1}]->(b:P {k: 2}), (b)-[:R {w: 2}]->(a), \
         (a)-[:R {w: 3}]->(a), (b)-[:R {w: 4}]->(b)",
    )
    .unwrap();
    for ((left, right), bounds) in [("-", "->"), ("<-", "-"), ("-", "-")]
        .into_iter()
        .flat_map(|arrow| ["", "{1,1}", "{1,2}", "{2}"].map(|bounds| (arrow, bounds)))
    {
        for (before, after) in [("", ""), ("(s)", "(t)")] {
            let read = |step: &str| {
                rows(
                    &db,
                    &format!(
                        "MATCH p = {before}({step}){bounds}{after} RETURN [r IN edges(p) | r.w]"
                    ),
                )
            };
            let found = read(&format!("(x){left}[:R]{right}(x)"));
            assert_eq!(
                found,
                read(&format!("(x){left}[e:R]{right}(y) WHERE e.w > 2")),
                "{before}((x){left}[:R]{right}(x)){bounds}{after}"
            );
            assert_ne!(found, Vec::<Vec<String>>::new());
        }
    }
}

/// The nodes beside the pattern are its first and its last node: they ask for
/// what they say once, and the labels of both forms add up.
#[test]
fn a_node_beside_the_pattern_is_not_repeated() {
    let db = labelled();
    for (start, first) in ASKS {
        for (end, last) in ASKS {
            let query = format!(
                "MATCH ({})((a IS O | P)-[e:R]->(b WHERE b.x <> 5)){{1,3}}({}) \
                 RETURN t.name, [x IN e | x.w]",
                start.replace('@', "s"),
                end.replace('@', "t")
            );
            let mut expected = Vec::new();
            for (name, x, _) in PEOPLE {
                if first(x) {
                    let paths = oracle(name, Direction::Out, (1, 3), Mode::Walk, &|step: &Step| {
                        person(step.b).0 != 5
                    });
                    let ends = |path: &&(String, Vec<i64>, Vec<String>)| {
                        PEOPLE
                            .iter()
                            .any(|(name, x, _)| *name == path.0 && last(*x))
                    };
                    let paths: Vec<_> = paths.iter().filter(ends).cloned().collect();
                    expected.extend(as_rows(&paths));
                }
            }
            expected.sort();
            assert_eq!(rows(&db, &query), expected, "{query}");
        }
    }
    // One label form beside the other, at both ends: the labels of both hold.
    for bounds in ["{1,1}", "{1,2}", "{2}"] {
        for (beside, own) in [(":Q", " IS O"), (" IS Q", ":O")] {
            for (joined, apart) in [
                (
                    format!("(s{beside})((x{own})-[:R]->(y)){bounds}(t)"),
                    format!("(s)((x{own})-[:R]->(y)){bounds}(t) WHERE s:Q"),
                ),
                (
                    format!("(s)((x)-[:R]->(y{own})){bounds}(t{beside})"),
                    format!("(s)((x)-[:R]->(y{own})){bounds}(t) WHERE t:Q"),
                ),
            ] {
                let read =
                    |pattern: &str| rows(&db, &format!("MATCH {pattern} RETURN s.name, t.name"));
                assert_eq!(read(&joined), read(&apart), "{joined}");
            }
            assert_eq!(
                rows(
                    &db,
                    &format!(
                        "MATCH ({})((a{own})-[:R]->(b)){{1,1}} RETURN DISTINCT a[0].name",
                        beside.trim_start()
                    ),
                ),
                [["Vincent"]],
                "{beside} beside {own}"
            );
        }
    }
}

/// A write after such a pattern: the second step starts at a `Q`, so there is
/// no path, and the first node stays.
#[test]
fn a_delete_after_a_repeated_step_takes_its_paths_only() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:P {k: 1})-[:R]->(:Q {k: 2})-[:R]->(:P {k: 3})")
        .unwrap();
    for delete in [
        "MATCH (s)((x:P)-[:R]->(y)){2}(e) DETACH DELETE s",
        "MATCH (s)(()-[:R]->(:P)){2}() DETACH DELETE s",
        "MATCH (s) WHERE EXISTS { MATCH (s)(()-[:R]->(:P)){2}() } DETACH DELETE s",
    ] {
        db.execute(delete).unwrap();
        assert_eq!(rows(&db, "MATCH (n) RETURN n.k").len(), 3, "{delete}");
    }
    db.execute("MATCH (s) WHERE NOT EXISTS { MATCH (s)((x)-[:R]->(y:Q)){1,2}(e) } DETACH DELETE s")
        .unwrap();
    assert_eq!(rows(&db, "MATCH (n) RETURN n.k"), [["1"]]);
}

// ---------------------------------------------------------------------------
// A subquery in a condition of the step
// ---------------------------------------------------------------------------

/// Four nodes in a chain of `R` edges, the second and the third with an `S` edge
/// to the first, the first and the third a `P`.
fn chain() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:N:P {k: 1}), (b:N {k: 2}), (c:N:P {k: 3}), (d:N {k: 4}), \
         (a)-[:R {w: 1}]->(b), (b)-[:R {w: 2}]->(c), (c)-[:R {w: 3}]->(d), \
         (b)-[:S]->(a), (c)-[:S]->(a)",
    )
    .unwrap();
    db
}

/// The first and the last node of the paths of `(s)(<step>)<bounds>(t)` in `chain()`,
/// after `before`, which are not `expected`.
fn wrong_ends(before: &str, step: &str, bounds: &str, expected: &[(i64, i64)]) -> Option<String> {
    let query = format!("{before} MATCH (s)({step}){bounds}(t) RETURN s.k AS s, t.k AS t");
    let expected: Vec<Vec<String>> = expected
        .iter()
        .map(|(s, t)| vec![s.to_string(), t.to_string()])
        .collect();
    match chain().execute(&query) {
        Ok(result) => {
            let mut found: Vec<Vec<String>> = result
                .rows()
                .iter()
                .map(|row| row.iter().map(text).collect())
                .collect();
            found.sort();
            (found != expected).then(|| format!("`{query}` gives {found:?}"))
        }
        Err(error) => Some(format!("`{query}`: {error}")),
    }
}

const ONE_OR_TWO: [(i64, i64); 5] = [(1, 2), (1, 3), (2, 3), (2, 4), (3, 4)];
const NONE_TO_TWO: [(i64, i64); 9] = [
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 2),
    (2, 3),
    (2, 4),
    (3, 3),
    (3, 4),
    (4, 4),
];
const NONE: [(i64, i64); 4] = [(1, 1), (2, 2), (3, 3), (4, 4)];

/// `@` stands for the condition: on the first node, on the edge, on the last node and in
/// the WHERE of the pattern, with and without a name for the edge.
const PLACES: [&str; 7] = [
    "(a WHERE @)-[:R]->(b)",
    "(a WHERE @)-[e:R]->(b)",
    "(a)-[e:R WHERE @]->(b)",
    "(a)-[:R]->(b WHERE @)",
    "(a)-[e:R]->(b WHERE @)",
    "(a)-[:R]->(b) WHERE @",
    "(a)-[e:R]->(b) WHERE @",
];

/// A subquery that names a node of the step holds for the node of each step, whatever
/// has a name: with one for the edge, the WHERE of the pattern looked at other nodes.
#[test]
fn a_subquery_on_a_node_of_the_step_holds_for_each_step() {
    let mut wrong = Vec::new();
    for place in PLACES {
        for (condition, once_or_twice) in [
            (
                "EXISTS { MATCH (b)-[:S]->() }",
                &[(1, 2), (1, 3), (2, 3)][..],
            ),
            ("NOT EXISTS { MATCH (b)-[:S]->() }", &[(3, 4)]),
            (
                "COUNT { MATCH (b)-[:S]->() } = 1",
                &[(1, 2), (1, 3), (2, 3)],
            ),
            (
                "b.k > 1 AND EXISTS { MATCH (b)-[:S]->(:P) }",
                &[(1, 2), (1, 3), (2, 3)],
            ),
            ("NOT EXISTS { MATCH (a)-[:S]->() }", &[(1, 2)]),
        ] {
            let step = place.replace('@', condition);
            wrong.extend(wrong_ends("", &step, "{1,2}", once_or_twice));
            let mut with_none = [&NONE[..], once_or_twice].concat();
            with_none.sort_unstable();
            wrong.extend(wrong_ends("", &step, "{0,2}", &with_none));
        }
    }
    // Beside a condition on the edge, which the search checks
    for place in PLACES.iter().filter(|place| place.contains("[e:R")) {
        for condition in [
            "e.w < 3 AND EXISTS { MATCH (b)-[:S]->() }",
            "EXISTS { MATCH (b)-[:S]->() } AND e.w > 0",
        ] {
            let step = place.replace('@', condition);
            wrong.extend(wrong_ends("", &step, "{1,2}", &[(1, 2), (1, 3), (2, 3)]));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));

    let db = chain();
    db.execute(
        "MATCH (s)((a)-[e:R]->(b) WHERE EXISTS { MATCH (b)-[:S]->() }){1,2}(t) DETACH DELETE t",
    )
    .unwrap();
    assert_eq!(rows(&db, "MATCH (n) RETURN n.k"), [["1"], ["4"]]);
}

/// Such a subquery may name both nodes of the step, and reads the step's node wherever it
/// is written, as in the pattern without a quantifier.
#[test]
fn a_subquery_on_both_nodes_of_the_step_reads_that_step() {
    let mut wrong = Vec::new();
    for place in PLACES {
        for (condition, once, once_or_twice) in [
            (
                "EXISTS { MATCH (b)-[:S]->(a) }",
                &[(1, 2)][..],
                &[(1, 2)][..],
            ),
            (
                "NOT EXISTS { MATCH (b)-[:S]->(a) }",
                &[(2, 3), (3, 4)],
                &[(2, 3), (2, 4), (3, 4)],
            ),
            ("COUNT { MATCH (b)-[:S]->(a) } = 1", &[(1, 2)], &[(1, 2)]),
            (
                "EXISTS { MATCH (b)-[:R]->(c) }",
                &[(1, 2), (2, 3)],
                &[(1, 2), (1, 3), (2, 3)],
            ),
            ("NOT EXISTS { MATCH (b)-[:R]->(c) }", &[(3, 4)], &[(3, 4)]),
        ] {
            let step = place.replace('@', condition);
            for bounds in ["", "{1}", "{1,1}"] {
                wrong.extend(wrong_ends("", &step, bounds, once));
            }
            wrong.extend(wrong_ends("", &step, "{1,2}", once_or_twice));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));

    let db = chain();
    db.execute(
        "MATCH (s)((a WHERE EXISTS { MATCH (b)-[:S]->(a) })-[:R]->(b)){1,2}(t) DETACH DELETE t",
    )
    .unwrap();
    assert_eq!(rows(&db, "MATCH (n) RETURN n.k"), [["1"], ["3"], ["4"]]);
}

/// A subquery that names no element of the step is the same for every step, and a path
/// of no step does not have to meet it.
#[test]
fn a_subquery_apart_from_the_step_holds_for_the_path() {
    let mut wrong = Vec::new();
    for place in PLACES {
        for (before, condition, holds) in [
            ("", "EXISTS { MATCH (z:P {k: 3}) }", true),
            ("", "EXISTS { MATCH (z:P {k: 9}) }", false),
            ("", "NOT EXISTS { MATCH (z:P {k: 9}) }", true),
            ("", "NOT EXISTS { MATCH (z:P) WHERE z.k > 2 }", false),
            ("", "COUNT { MATCH (z:P) } = 2", true),
            (
                "MATCH (r {k: 1})",
                "EXISTS { MATCH (r)-[:R]->(z) WHERE z.k = 2 }",
                true,
            ),
            ("MATCH (r {k: 4})", "EXISTS { MATCH (r)-[:R]->() }", false),
        ] {
            let step = place.replace('@', condition);
            let (once_or_twice, with_none) = if holds {
                (&ONE_OR_TWO[..], &NONE_TO_TWO[..])
            } else {
                (&[][..], &NONE[..])
            };
            wrong.extend(wrong_ends(before, &step, "{1,2}", once_or_twice));
            wrong.extend(wrong_ends(before, &step, "{0,2}", with_none));
        }
        // It names the node beside the pattern, and stands next to one on the step
        let step = place.replace('@', "EXISTS { MATCH (s)-[:S]->() } AND b.k < 4");
        wrong.extend(wrong_ends("", &step, "{1,2}", &[(2, 3)]));
        let step = place.replace('@', "EXISTS { MATCH (s)-[:S]->() }");
        wrong.extend(wrong_ends("", &step, "{1,2}", &[(2, 3), (2, 4), (3, 4)]));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// As many levels as the parser takes: a condition translated twice per level would not finish.
#[test]
fn a_repeated_pattern_nests_in_conditions_beside_it_to_the_depth_limit() {
    let db = chain();
    let levels = 20;
    for (pattern, starts) in [
        ("(a WHERE EXISTS { BODY })((x)-[:R]->(y)){2}", &[1, 2][..]),
        ("(a {k: COUNT { BODY }})((x)-[:R]->(y)){2}", &[1]),
    ] {
        let query = (0..levels).fold("MATCH (a)-[:R]->()".to_string(), |body, _| {
            format!("MATCH {}", pattern.replace("BODY", &body))
        }) + " RETURN a.k";
        let want: Vec<_> = starts.iter().map(|k: &i64| vec![k.to_string()]).collect();
        assert_eq!(rows(&db, &query), want, "{levels} levels of {pattern}");
    }
}

/// A subquery on the step that is more than one edge from it is an error that says so,
/// not an internal one, and a `DELETE` with it removes nothing.
#[test]
fn a_subquery_on_the_step_of_more_than_one_edge_is_an_error() {
    let db = chain();
    for place in PLACES {
        for condition in [
            "EXISTS { MATCH (b:P) }",
            "EXISTS { MATCH (b)-[:S]->(x) WHERE x.k = 1 }",
            "NOT EXISTS { MATCH (b)-[:S]->()-[:R]->() }",
            "COUNT { MATCH (b)-[:S]->()-[:R]->() } = 1",
        ] {
            let query = format!(
                "MATCH (s)({}){{1,2}}(t) DETACH DELETE t",
                place.replace('@', condition)
            );
            let error = db.execute(&query).expect_err(&query).to_string();
            assert!(
                error.contains("GRAFEO-Q004") && error.contains("follows one edge"),
                "`{query}`: {error}"
            );
        }
    }
    assert_eq!(rows(&db, "MATCH (n) RETURN n.k").len(), 4);
}

/// What a node of the step asks reads the names around the pattern, and one that is
/// nowhere is an error, wherever the condition is checked.
#[test]
fn a_misspelled_name_in_a_node_of_the_step_is_an_error() {
    let db = chain();
    for bounds in ["{1,1}", "{1,2}", "{0,2}"] {
        for step in [
            "(a WHERE persn.k IS NULL)-[:R]->(b)",
            "(a WHERE persn.k = a.k)-[:R]->(b)",
            "(a)-[:R]->(b WHERE persn IS NULL AND b.k > a.k)",
            "(a {k: persn.k})-[:R]->(b)",
            "(a)-[:R]->(b {k: persn.k + 1})",
            "(a)-[:R]-(b {k: a.k + persn.k})",
            "(a WHERE persn.k IS NULL AND EXISTS { MATCH (a)-[:S]->() })-[:R]->(b)",
        ] {
            let query = format!("MATCH (s)({step}){bounds}(t) DETACH DELETE t");
            let error = db.execute(&query).expect_err(&query).to_string();
            assert!(
                error.contains("GRAFEO-Q002") && error.contains("'persn'"),
                "`{query}`: {error}"
            );
        }
    }
    assert_eq!(rows(&db, "MATCH (n) RETURN n.k").len(), 4);

    let two = "MATCH (p {k: 2})";
    let wrong: Vec<_> = [
        (
            two,
            "(a WHERE a.k >= p.k)-[:R]->(b)",
            &[(2, 3), (2, 4), (3, 4)][..],
        ),
        (two, "(a {k: p.k + 1})-[:R]->(b)", &[(3, 4)]),
        ("", "(a WHERE t.k > a.k)-[:R]->(b)", &ONE_OR_TWO),
        (
            "",
            "(a WHERE any(x IN [1, 2] WHERE x = a.k))-[:R]->(b)",
            &[(1, 2), (1, 3), (2, 3)],
        ),
    ]
    .into_iter()
    .filter_map(|(before, step, expected)| wrong_ends(before, step, "{1,2}", expected))
    .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    // A name of the rows around a subquery
    for (condition, expected) in [("a.k >= p.k", &[["1"], ["2"]][..]), ("a.k = p.k", &[["2"]])] {
        let query = format!(
            "MATCH (p:N) WHERE EXISTS {{ \
             MATCH (s {{k: 2}})((a WHERE {condition})-[:R]->(b)){{1,2}}(t) }} RETURN p.k"
        );
        assert_eq!(rows(&db, &query), expected, "`{query}`");
    }
}

// ---------------------------------------------------------------------------
// A quantified pattern of more than one edge repeats as a whole
// ---------------------------------------------------------------------------

/// The two-edge segments from `start`, repeated `min..=max` times: (the last
/// node, the `w` of the first edges, the `w` of the second edges), as rows.
fn segments(
    start: &'static str,
    (min, max): (usize, usize),
    keep: &dyn Fn(&Step, &Step) -> bool,
) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    // Every walk of 2 * repetitions edges, checked per repetition.
    fn walks(node: &'static str, left: usize, path: &mut Vec<Step>, out: &mut Vec<Vec<Step>>) {
        if left == 0 {
            out.push(path.clone());
            return;
        }
        for (edge, (from, to, _)) in EDGES.iter().enumerate() {
            if *from == node {
                path.push(Step {
                    a: from,
                    edge,
                    b: to,
                });
                walks(to, left - 1, path, out);
                path.pop();
            }
        }
    }
    for repetitions in min..=max {
        let mut all = Vec::new();
        walks(start, 2 * repetitions, &mut Vec::new(), &mut all);
        for walk in all {
            if walk.chunks(2).all(|pair| keep(&pair[0], &pair[1])) {
                let w = |steps: Vec<&Step>| {
                    text(&Value::List(
                        steps
                            .iter()
                            .map(|step| Value::Int64(EDGES[step.edge].2))
                            .collect::<Vec<_>>()
                            .into(),
                    ))
                };
                rows.push(vec![
                    walk.last().map_or(start, |step| step.b).to_string(),
                    w(walk.iter().step_by(2).collect()),
                    w(walk.iter().skip(1).step_by(2).collect()),
                ]);
            }
        }
    }
    rows.sort();
    rows
}

#[test]
fn a_two_edge_pattern_repeats_within_its_bounds() {
    let db = graph();
    for (bounds, (min, max)) in [("{1,3}", (1, 3)), ("{2,2}", (2, 2)), ("{0,1}", (0, 1))] {
        for (start, ..) in PEOPLE {
            let query = format!(
                "MATCH (s:P {{name: '{start}'}})((a)-[e1:R]->(m)-[e2:R]->(b)){bounds}(t) \
                 RETURN t.name, [x IN e1 | x.w], [x IN e2 | x.w]"
            );
            assert_eq!(
                rows(&db, &query),
                segments(start, (min, max), &|_, _| true),
                "{query}"
            );
        }
    }
}

/// The WHERE of a two-edge pattern holds for each repetition.
#[test]
fn a_two_edge_pattern_checks_its_condition_per_repetition() {
    let db = graph();
    for (start, ..) in PEOPLE {
        let query = format!(
            "MATCH (s:P {{name: '{start}'}})((a)-[e1:R]->(m)-[e2:R]->(b) WHERE e1.w < e2.w \
             AND a.x <> b.x){{1,3}}(t) RETURN t.name, [x IN e1 | x.w], [x IN e2 | x.w]"
        );
        let expected = segments(start, (1, 3), &|first, second| {
            EDGES[first.edge].2 < EDGES[second.edge].2 && person(first.a).0 != person(second.b).0
        });
        assert_eq!(rows(&db, &query), expected, "{query}");
    }
}

/// The rows of `query` as numbers, sorted.
fn numbers(db: &GrafeoDB, query: &str) -> Vec<Vec<i64>> {
    let result = db.execute(query).unwrap_or_else(|e| panic!("{query}: {e}"));
    let mut rows: Vec<Vec<i64>> = result
        .rows()
        .iter()
        .map(|row| row.iter().filter_map(Value::as_int64).collect())
        .collect();
    rows.sort_unstable();
    rows
}

/// A name that stands twice in a pattern of several edges is one node, or one edge, in each
/// repetition: as in the same steps written out, with a name for every place and the
/// comparison in the WHERE. It was compared nowhere, so a `DELETE` took too much.
#[test]
fn a_name_twice_in_a_repeated_pattern_is_one_element() {
    let looped = || {
        let db = GrafeoDB::new_in_memory();
        db.execute(
            "INSERT (a:N {k: 1})-[:F]->(a), (a)-[:F]->(b:N {k: 2}), (b)-[:F]->(a), \
             (b)-[:F]->(:N {k: 3})-[:F]->(:N {k: 4})",
        )
        .unwrap();
        db
    };
    let db = looped();
    let written_out = |names: &[&str], repetitions: usize| {
        let size = names.len() - 1;
        let places = 0..=size * repetitions;
        let path: Vec<String> = places.map(|place| format!("(n{place}:N)")).collect();
        let mut same = vec!["true".to_string()];
        for start in (0..repetitions).map(|repetition| repetition * size) {
            for (i, name) in names.iter().enumerate() {
                for j in (i + 1..names.len()).filter(|j| names[*j] == *name) {
                    same.push(format!("n{}.k = n{}.k", start + i, start + j));
                }
            }
        }
        format!(
            "MATCH {} WHERE {} RETURN n0.k AS s, n{}.k AS t",
            path.join("-[:F]->"),
            same.join(" AND "),
            size * repetitions
        )
    };
    for names in [
        &["x", "m", "x"][..],
        &["x", "m", "m"],
        &["x", "x", "y"],
        &["x", "x", "x"],
        &["x", "m", "x", "y"],
        &["x", "m", "m", "x"],
        &["x", "m", "y", "m"],
    ] {
        let step = names
            .iter()
            .map(|name| format!("({name})"))
            .collect::<Vec<_>>()
            .join("-[:F]->");
        for (min, max) in [(1, 1), (2, 2), (0, 1), (1, 2)] {
            let mut expected: Vec<Vec<i64>> = (min..=max)
                .flat_map(|repetitions| numbers(&db, &written_out(names, repetitions)))
                .collect();
            expected.sort_unstable();
            for (before, after) in [("(s)", "(t)"), ("(s)", ""), ("", ""), ("(s:N)", "(t:N)")] {
                let pattern = format!("{before}({step}){{{min},{max}}}{after}");
                let query =
                    format!("MATCH p = {pattern} RETURN nodes(p)[0].k AS s, nodes(p)[-1].k AS t");
                assert_eq!(numbers(&db, &query), expected, "{query}");
            }
            let after_delete = looped();
            let delete = format!("MATCH (s)({step}){{{min},{max}}}(t) DETACH DELETE t");
            after_delete.execute(&delete).unwrap();
            let left: Vec<Vec<i64>> = (1..=4)
                .filter(|k| expected.iter().all(|row| row[1] != *k))
                .map(|k| vec![k])
                .collect();
            assert_eq!(
                numbers(&after_delete, "MATCH (n) RETURN n.k AS k"),
                left,
                "{delete}"
            );
        }
    }
    // An edge, and an edge with a quantifier of its own, whose name is a list
    for (query, expected) in [
        (
            "MATCH (s)((x)-[e:F]->(m)-[e:F]->(y)){1,2}(t) RETURN s.k, t.k",
            &[[1, 1], [1, 1]][..],
        ),
        (
            "MATCH (s)((x)-[e:F]->{1,2}(m)-[e:F]->{1,2}(y)){1}(t) RETURN s.k, t.k",
            &[[1, 1], [1, 1], [1, 1], [2, 2]],
        ),
    ] {
        assert_eq!(numbers(&db, query), expected, "{query}");
    }
}

/// A two-edge pattern without an upper bound is refused with an error that
/// names the bounded form, not run once.
#[test]
fn an_unbounded_multi_edge_pattern_is_refused() {
    let db = graph();
    for quantifier in ["{1,}", "+", "*"] {
        let query = format!(
            "MATCH TRAIL (s:P {{name: 'Alix'}})((a)-[:R]->(m)-[:R]->(b)){quantifier}(t) RETURN t.name"
        );
        let error = db
            .execute(&query)
            .expect_err(&format!("{query}: an unbounded multi-edge pattern"));
        assert_eq!(
            error.error_code().as_str(),
            "GRAFEO-Q004",
            "{query}: {error}"
        );
        assert!(
            error.to_string().contains("bound"),
            "{query}: the message names the bounded form: {error}"
        );
    }
}

/// The repetitions a multi-edge pattern unrolls to are capped: past the cap
/// is refused with an error that names it, at the cap the pattern runs.
#[test]
fn a_multi_edge_pattern_past_the_repetition_cap_is_refused() {
    // A chain long enough that every repetition count has its own row.
    let db = GrafeoDB::new_in_memory();
    db.execute("FOR i IN range(0, 400) INSERT (:N {i: i})")
        .unwrap();
    db.execute("MATCH (a:N), (b:N) WHERE b.i = a.i + 1 INSERT (a)-[:NEXT]->(b)")
        .unwrap();
    let query = |max: u64| {
        format!("MATCH (s:N {{i: 0}})((a)-[:NEXT]->(m)-[:NEXT]->(b)){{1,{max}}}(t) RETURN count(*)")
    };
    let error = db
        .execute(&query(1_000_000))
        .expect_err("a million repetitions are past the cap");
    let message = error.to_string();
    // The message names the cap: "at most N repetitions".
    let cap: u64 = message
        .split("at most ")
        .nth(1)
        .and_then(|rest| rest.split(' ').next())
        .and_then(|number| number.parse().ok())
        .unwrap_or_else(|| panic!("the message names the cap: {message}"));
    assert!(cap >= 1, "{message}");
    let result = db
        .execute(&query(cap))
        .unwrap_or_else(|e| panic!("{} repetitions, the cap: {e}", cap));
    // Up to 200 repetitions fit in the chain of 400 edges.
    assert_eq!(
        result.rows()[0][0],
        Value::Int64(i64::try_from(cap.min(200)).unwrap()),
        "{cap} repetitions"
    );
    assert!(db.execute(&query(cap + 1)).is_err(), "one past the cap");
}
