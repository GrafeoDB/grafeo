//! The names inside a repeated GQL pattern are lists outside it, with one item
//! for each repetition (group variables, ISO/IEC 39075:2024 16.7 and 4.11).
//!
//! The expected lists come from an enumeration of the walks (`walks`) that
//! shares nothing with the engine. A use that needs one element is refused
//! before the statement runs, a name of a group joins with nothing, and a list
//! that nothing reads costs nothing.

#![cfg(feature = "gql")]

use std::fmt::Write;

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// A graph of `:N` nodes with `k` from 1, `v` and maybe the label `P`, and
/// `:F` edges with `k` from 11.
struct Graph {
    name: &'static str,
    nodes: &'static [(i64, bool)],
    edges: &'static [(usize, usize)],
}

const TWO_ROUTES: Graph = Graph {
    name: "two routes",
    nodes: &[(1, true), (2, false), (1, true), (2, true)],
    edges: &[(0, 1), (1, 2), (0, 3), (3, 2)],
};
const CYCLE: Graph = Graph {
    name: "cycle",
    nodes: &[(1, true), (2, false), (2, true)],
    edges: &[(0, 1), (1, 2), (2, 0)],
};
const LOOP: Graph = Graph {
    name: "loop",
    nodes: &[(1, true), (2, true)],
    edges: &[(0, 0), (0, 1)],
};
const GRAPHS: [Graph; 6] = [
    TWO_ROUTES,
    CYCLE,
    LOOP,
    Graph {
        name: "chain",
        nodes: &[(1, true), (2, true), (1, false), (2, true), (1, true)],
        edges: &[(0, 1), (1, 2), (2, 3), (3, 4)],
    },
    Graph {
        name: "parallel",
        nodes: &[(1, true), (2, true), (1, true)],
        edges: &[(0, 1), (0, 1), (1, 2), (1, 2)],
    },
    Graph {
        name: "empty",
        nodes: &[],
        edges: &[],
    },
];

impl Graph {
    fn open(&self) -> GrafeoDB {
        let db = GrafeoDB::new_in_memory();
        let nodes = self.nodes.iter().enumerate().map(|(index, (v, p))| {
            let label = if *p { ":N:P" } else { ":N" };
            format!("(n{index}{label} {{k: {}, v: {v}}})", index + 1)
        });
        let edges =
            self.edges.iter().enumerate().map(|(index, (from, to))| {
                format!("(n{from})-[:F {{k: {}}}]->(n{to})", index + 11)
            });
        let elements: Vec<String> = nodes.chain(edges).collect();
        if !elements.is_empty() {
            db.execute(&format!("INSERT {}", elements.join(", ")))
                .unwrap();
        }
        db
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Direction {
    Out,
    In,
    Both,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Unnamed,
    Walk,
    Trail,
    Acyclic,
    Simple,
}

impl Mode {
    fn keyword(self) -> &'static str {
        match self {
            Self::Unnamed => "",
            Self::Walk => "WALK ",
            Self::Trail => "TRAIL ",
            Self::Acyclic => "ACYCLIC ",
            Self::Simple => "SIMPLE ",
        }
    }

    /// Whether the walk `nodes`, `edges` is one of this mode.
    fn allows(self, nodes: &[usize], edges: &[usize]) -> bool {
        let distinct = |items: &[usize]| (1..items.len()).all(|i| !items[..i].contains(&items[i]));
        match self {
            Self::Unnamed | Self::Walk => true,
            Self::Trail => distinct(edges),
            Self::Acyclic => distinct(nodes),
            Self::Simple => distinct(&nodes[1..]) && distinct(&nodes[..nodes.len().max(2) - 1]),
        }
    }
}

/// The names of the nodes and edges of a repeated part, empty for none. A name
/// that stands twice is one element.
#[derive(Clone, Copy)]
struct Part {
    nodes: &'static [&'static str],
    edges: &'static [&'static str],
}

const ONE_EDGE: Part = Part {
    nodes: &["x", "y"],
    edges: &["e"],
};

/// A walk: indexes into the graph's nodes, and its edges between them.
#[derive(Clone)]
struct Walk {
    nodes: Vec<usize>,
    edges: Vec<usize>,
}

/// What a part asks of one repetition, of its nodes and its edges.
type Keep<'a> = &'a dyn Fn(&[usize], &[usize]) -> bool;

/// Every walk of `min..=max` repetitions of `part`, each of which `keep` holds
/// for.
fn walks(
    graph: &Graph,
    part: Part,
    direction: Direction,
    (min, max): (usize, usize),
    mode: Mode,
    keep: Keep<'_>,
) -> Vec<Walk> {
    let length = part.edges.len();
    let one_element = |names: &[&str], items: &[usize]| {
        (0..names.len()).all(|i| {
            (0..i).all(|j| names[i].is_empty() || names[i] != names[j] || items[i] == items[j])
        })
    };
    let mut found = Vec::new();
    let mut open: Vec<Walk> = (0..graph.nodes.len())
        .map(|node| Walk {
            nodes: vec![node],
            edges: Vec::new(),
        })
        .collect();
    while let Some(walk) = open.pop() {
        if walk.edges.len().is_multiple_of(length) {
            if let Some(start) = walk.edges.len().checked_sub(length) {
                let (nodes, edges) = (&walk.nodes[start..], &walk.edges[start..]);
                if !(one_element(part.nodes, nodes)
                    && one_element(part.edges, edges)
                    && keep(nodes, edges))
                {
                    continue;
                }
            }
            if walk.edges.len() / length >= min {
                found.push(walk.clone());
            }
            if walk.edges.len() / length == max {
                continue;
            }
        }
        let end = walk.nodes[walk.nodes.len() - 1];
        for (edge, (from, to)) in graph.edges.iter().enumerate() {
            let along = direction != Direction::In && *from == end;
            let against = direction != Direction::Out && *to == end;
            for next in along
                .then_some(*to)
                .into_iter()
                .chain(against.then_some(*from))
            {
                let mut longer = walk.clone();
                longer.nodes.push(next);
                longer.edges.push(edge);
                if mode.allows(&longer.nodes, &longer.edges) {
                    open.push(longer);
                }
            }
        }
    }
    found
}

/// The names of `part`, each once: its nodes, then its edges.
fn names(part: Part) -> Vec<&'static str> {
    let mut names = Vec::new();
    for name in part.nodes.iter().chain(part.edges) {
        if !name.is_empty() && !names.contains(name) {
            names.push(*name);
        }
    }
    names
}

/// `k` of what each name of `part` stands for in `walk`, per repetition.
fn lists(part: Part, walk: &Walk) -> Vec<String> {
    let length = part.edges.len();
    names(part)
        .into_iter()
        .map(|name| {
            let place = |names: &[&str]| names.iter().position(|other| *other == name);
            let items: Vec<String> = (0..walk.edges.len() / length)
                .map(|repetition| {
                    let k = match (place(part.nodes), place(part.edges)) {
                        (Some(node), _) => walk.nodes[repetition * length + node] + 1,
                        (_, Some(edge)) => walk.edges[repetition * length + edge] + 11,
                        _ => unreachable!("{name} is a name of the part"),
                    };
                    k.to_string()
                })
                .collect();
            format!("[{}]", items.join(", "))
        })
        .collect()
}

/// `part` as GQL, with `ask` behind its first node's name, `other` behind its
/// last one's and `condition` at its end.
fn written(part: Part, direction: Direction, ask: &str, other: &str, condition: &str) -> String {
    let (left, right) = match direction {
        Direction::Out => ("-", "->"),
        Direction::In => ("<-", "-"),
        Direction::Both => ("-", "-"),
    };
    let mut text = format!("(({}{ask})", part.nodes[0]);
    let last = part.edges.len();
    for (index, edge) in part.edges.iter().enumerate() {
        let node = part.nodes[index + 1];
        let other = if index + 1 == last { other } else { "" };
        write!(text, "{left}[{edge}:F]{right}({node}{other})").unwrap();
    }
    text + condition + ")"
}

/// The items of `RETURN` that read `k` of every name of `part`.
fn returned(part: Part) -> Vec<String> {
    names(part)
        .into_iter()
        .map(|name| format!("[i IN {name} | i.k] AS {name}k"))
        .collect()
}

/// A value as text: strings bare, numbers, lists in brackets.
fn text(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::String(text) => text.to_string(),
        Value::Int64(number) => number.to_string(),
        Value::Bool(value) => value.to_string(),
        Value::List(items) => {
            let items: Vec<String> = items.iter().map(text).collect();
            format!("[{}]", items.join(", "))
        }
        // A node, an edge or its properties, by its number
        Value::Map(map) if map.contains_key("k") => format!("#{}", text(&map["k"])),
        other => format!("{other:?}"),
    }
}

/// The rows of the GQL `query` as text, in their order.
fn in_order(db: &GrafeoDB, query: &str) -> Vec<Vec<String>> {
    db.execute(query)
        .unwrap_or_else(|e| panic!("{query}: {e}"))
        .rows()
        .iter()
        .map(|row| row.iter().map(text).collect())
        .collect()
}

/// The rows of the GQL `query` as text, sorted.
fn rows(db: &GrafeoDB, query: &str) -> Vec<Vec<String>> {
    let mut rows = in_order(db, query);
    rows.sort();
    rows
}

/// Runs `part` alone, behind a node and between two, and compares its lists
/// with those of `walks`.
fn check(
    graph: &Graph,
    db: &GrafeoDB,
    written: &str,
    part: Part,
    direction: Direction,
    (quantifier, bounds, mode): (&str, (usize, usize), Mode),
    keep: Keep<'_>,
) {
    let found = walks(graph, part, direction, bounds, mode, keep);
    for (before, after) in [("", ""), ("(s) ", ""), ("(s) ", " (t)")] {
        let mut items = returned(part);
        let mut expected: Vec<Vec<String>> = found.iter().map(|walk| lists(part, walk)).collect();
        for (end, name) in [(before, "s"), (after, "t")] {
            if end.is_empty() {
                continue;
            }
            items.push(format!("{name}.k AS {name}k"));
            for (row, walk) in expected.iter_mut().zip(&found) {
                let node = if name == "s" {
                    walk.nodes[0]
                } else {
                    walk.nodes[walk.nodes.len() - 1]
                };
                row.push((node + 1).to_string());
            }
        }
        if items.is_empty() {
            items.push("1 AS one".to_string());
            for row in &mut expected {
                row.push("1".to_string());
            }
        }
        expected.sort();
        let query = format!(
            "MATCH {}{before}{written}{quantifier}{after} RETURN {}",
            mode.keyword(),
            items.join(", ")
        );
        assert_eq!(rows(db, &query), expected, "{}: {query}", graph.name);
    }
}

const ALWAYS: Keep<'static> = &|_, _| true;

/// Each name is the list of its elements in path order, for parts of one to
/// three edges and every quantifier.
#[test]
fn a_name_of_a_repeated_part_is_the_list_of_its_elements() {
    let parts = [
        ONE_EDGE,
        Part {
            nodes: &["x", "m", "y"],
            edges: &["e", "f"],
        },
        Part {
            nodes: &["x", "m", "w", "y"],
            edges: &["e", "f", "g"],
        },
    ];
    for graph in &GRAPHS {
        let db = graph.open();
        for part in parts {
            let written = written(part, Direction::Out, "", "", "");
            for quantifier in [
                ("{0}", (0, 0)),
                ("{1}", (1, 1)),
                ("{1,1}", (1, 1)),
                ("{2}", (2, 2)),
                ("{0,1}", (0, 1)),
                ("{0,2}", (0, 2)),
                ("{1,3}", (1, 3)),
            ] {
                check(
                    graph,
                    &db,
                    &written,
                    part,
                    Direction::Out,
                    (quantifier.0, quantifier.1, Mode::Unnamed),
                    ALWAYS,
                );
            }
        }
    }
}

/// In each direction and path mode, and without an upper bound.
#[test]
fn the_lists_follow_the_direction_and_the_mode() {
    for graph in [&TWO_ROUTES, &CYCLE] {
        let db = graph.open();
        for direction in [Direction::Out, Direction::In, Direction::Both] {
            let written = written(ONE_EDGE, direction, "", "", "");
            for mode in [Mode::Walk, Mode::Trail, Mode::Acyclic] {
                check(
                    graph,
                    &db,
                    &written,
                    ONE_EDGE,
                    direction,
                    ("{1,3}", (1, 3), mode),
                    ALWAYS,
                );
            }
            check(
                graph,
                &db,
                &written,
                ONE_EDGE,
                direction,
                ("+", (1, usize::MAX), Mode::Trail),
                ALWAYS,
            );
        }
        let out = written(ONE_EDGE, Direction::Out, "", "", "");
        check(
            graph,
            &db,
            &out,
            ONE_EDGE,
            Direction::Out,
            ("+", (1, usize::MAX), Mode::Simple),
            ALWAYS,
        );
    }
}

/// Whichever of the names are written, and a name twice in the part, which is
/// one element of each repetition.
#[test]
fn any_of_the_names_may_be_missing_or_stand_twice() {
    let parts: [(&'static [&'static str], &'static [&'static str]); 12] = [
        (&["x", ""], &[""]),
        (&["", "y"], &[""]),
        (&["", ""], &["e"]),
        (&["", ""], &[""]),
        (&["x", "x"], &["e"]),
        (&["", "m", ""], &["", ""]),
        (&["x", "", ""], &["", "f"]),
        (&["x", "m", "x"], &["e", "f"]),
        (&["x", "m", "m"], &["e", "f"]),
        (&["x", "m", "y"], &["e", "e"]),
        (&["x", "m", "w", "x"], &["e", "f", "g"]),
        (&["x", "m", "w", "y"], &["e", "f", "e"]),
    ];
    for graph in &GRAPHS {
        let db = graph.open();
        for (nodes, edges) in parts {
            let part = Part { nodes, edges };
            let written = written(part, Direction::Out, "", "", "");
            for quantifier in [("{1}", (1, 1)), ("{2}", (2, 2)), ("{0,2}", (0, 2))] {
                check(
                    graph,
                    &db,
                    &written,
                    part,
                    Direction::Out,
                    (quantifier.0, quantifier.1, Mode::Unnamed),
                    ALWAYS,
                );
            }
        }
    }
}

/// Inside the part each name is still the one element of its repetition.
#[test]
fn a_condition_inside_the_part_reads_the_element_of_its_step() {
    for graph in &GRAPHS {
        let db = graph.open();
        let v = |node: usize| graph.nodes[node].0;
        let leads_to_p = |node: usize| {
            let mut edges = graph.edges.iter();
            edges.any(|(from, to)| *from == node && graph.nodes[*to].1)
        };
        let conditions: [(&str, &str, &str, Keep<'_>); 6] = [
            (" {v: 1}", "", "", &|n, _| v(n[0]) == 1),
            (" WHERE x.v = 1", "", "", &|n, _| v(n[0]) == 1),
            ("", ":P", "", &|n, _| graph.nodes[n[n.len() - 1]].1),
            ("", "", " WHERE x.v <= y.v", &|n, _| {
                v(n[0]) <= v(n[n.len() - 1])
            }),
            ("", "", " WHERE e.k < 13", &|_, e| e[0] + 11 < 13),
            ("", "", " WHERE EXISTS { MATCH (x)-[:F]->(:P) }", &|n, _| {
                leads_to_p(n[0])
            }),
        ];
        for (ask, other, condition, keep) in conditions {
            let subquery = condition.contains("EXISTS");
            for quantifier in [
                ("{1}", (1, 1)),
                ("{2}", (2, 2)),
                ("{0,2}", (0, 2)),
                ("{1,3}", (1, 3)),
            ] {
                for part in [
                    ONE_EDGE,
                    Part {
                        nodes: &["x", "m", "y"],
                        edges: &["e", "f"],
                    },
                ] {
                    // A subquery on the step of several edges is refused
                    if subquery && part.edges.len() > 1 {
                        continue;
                    }
                    let written = written(part, Direction::Out, ask, other, condition);
                    check(
                        graph,
                        &db,
                        &written,
                        part,
                        Direction::Out,
                        (quantifier.0, quantifier.1, Mode::Unnamed),
                        keep,
                    );
                }
            }
        }
    }
}

/// A part whose condition reads the row before it, in a MATCH and in an
/// OPTIONAL MATCH, whose row stays, with nulls, where no walk is left.
#[test]
fn a_condition_of_the_part_reads_the_row_before_it() {
    let db = TWO_ROUTES.open();
    let v = |node: usize| TWO_ROUTES.nodes[node].0;
    for (quantifier, bounds) in [("{1}", (1, 1)), ("{1,2}", (1, 2)), ("{2}", (2, 2))] {
        for (part, last) in [
            ("((x {k: u.k})-[e:F]->(y))", false),
            ("((x WHERE x.k = u.k)-[e:F]->(y))", false),
            ("((x)-[e:F]->(y) WHERE x.k = u.k)", false),
            ("((x)-[e:F]->(y WHERE y.v = u.v))", true),
            ("((x)-[e:F]->(y) WHERE y.v = u.v)", true),
        ] {
            for optional in [false, true] {
                let mut expected = Vec::new();
                for u in 0..TWO_ROUTES.nodes.len() {
                    let keep = |nodes: &[usize], _: &[usize]| {
                        if last {
                            v(nodes[1]) == v(u)
                        } else {
                            nodes[0] == u
                        }
                    };
                    let found = walks(
                        &TWO_ROUTES,
                        ONE_EDGE,
                        Direction::Out,
                        bounds,
                        Mode::Unnamed,
                        &keep,
                    );
                    let k = (u + 1).to_string();
                    if found.is_empty() && optional {
                        expected.push(vec!["null".to_string(), "null".into(), "null".into(), k]);
                        continue;
                    }
                    for walk in &found {
                        let mut row = lists(ONE_EDGE, walk);
                        row.push(k.clone());
                        expected.push(row);
                    }
                }
                expected.sort();
                let query = format!(
                    "MATCH (u:N) {}MATCH {part}{quantifier} RETURN {}, u.k AS uk",
                    if optional { "OPTIONAL " } else { "" },
                    returned(ONE_EDGE).join(", ")
                );
                assert_eq!(rows(&db, &query), expected, "{query}");
            }
        }
    }
}

/// The conditions of several nodes repeated once that read the row before an OPTIONAL MATCH: each
/// goes to its join from below the lists that take the names it reads, also those behind it.
#[test]
fn conditions_below_the_lists_of_an_optional_match_read_their_elements() {
    let db = TWO_ROUTES.open();
    let list = |k: i64| format!("[{k}]");
    for pattern in [
        "((x) WHERE x.k < u.k){1}, ((y) WHERE y.k > u.k){1}",
        "(p {k: u.k}), ((x) WHERE x.k < p.k){1}, ((y) WHERE y.k > u.k){1}",
        "(((x) WHERE x.k < u.k){1}){1}, ((y) WHERE y.k > u.k){1}",
    ] {
        let mut expected = Vec::new();
        for u in 1..=4 {
            let mut found: Vec<Vec<String>> = (1..u)
                .flat_map(|x| (u + 1..=4).map(move |y| vec![u.to_string(), list(x), list(y)]))
                .collect();
            if found.is_empty() {
                found.push(vec![u.to_string(), "null".into(), "null".into()]);
            }
            expected.extend(found);
        }
        expected.sort();
        let query = format!(
            "MATCH (u:N) OPTIONAL MATCH {pattern} \
             RETURN u.k AS u, [v IN x | v.k] AS x, [v IN y | v.k] AS y"
        );
        assert_eq!(rows(&db, &query), expected, "{query}");
    }
}

/// A quantifier inside the part gives one flat list, not a list of lists, and
/// an edge that is not there no item.
#[test]
fn a_quantifier_inside_the_part_gives_one_flat_list() {
    let db = TWO_ROUTES.open();
    for (query, expected) in [
        (
            "MATCH ((x)-[e:F]->{2}(y)){1} RETURN [i IN e | i.k] AS e, [i IN x | i.k] AS x, [i IN y | i.k] AS y",
            vec![
                vec!["[11, 12]", "[1]", "[3]"],
                vec!["[13, 14]", "[1]", "[3]"],
            ],
        ),
        (
            "MATCH ((x)-[e:F]->{1}(y)){2} RETURN [i IN e | i.k] AS e, [i IN x | i.k] AS x, [i IN y | i.k] AS y",
            vec![
                vec!["[11, 12]", "[1, 2]", "[2, 3]"],
                vec!["[13, 14]", "[1, 4]", "[4, 3]"],
            ],
        ),
        (
            "MATCH (s {k: 1}) ((x)-[e:F]->?(y)){2} (t) RETURN size(e) AS n, size(x) AS x, t.k AS t",
            vec![
                vec!["0", "2", "1"],
                vec!["1", "2", "2"],
                vec!["1", "2", "2"],
                vec!["1", "2", "4"],
                vec!["1", "2", "4"],
                vec!["2", "2", "3"],
                vec!["2", "2", "3"],
            ],
        ),
    ] {
        assert_eq!(rows(&db, query), expected, "{query}");
    }
}

/// A part without a quantifier, and an edge that may be missing (`->?`), leave
/// their names single. In a union a name is a list on every side that has it
/// when it is one on some side, and null on a side without it.
#[test]
fn a_name_that_does_not_repeat_stays_one_element() {
    let db = TWO_ROUTES.open();
    for (query, expected) in [
        (
            "MATCH ((x)-[e:F]->(y) WHERE x.k = 1) RETURN x.k AS x, e.k AS e, y.k AS y",
            vec![vec!["1", "11", "2"], vec!["1", "13", "4"]],
        ),
        (
            "MATCH (x {k: 2})-[e:F]->?(y) RETURN x.k AS x, e.k AS e, y.k AS y",
            vec![vec!["2", "12", "3"], vec!["2", "null", "2"]],
        ),
        (
            "MATCH ((x {k: 1})-[:F]->(y)) |+| ((x)-[:F]->(y)){2} \
             RETURN [i IN x | i.k] AS x, [i IN y | i.k] AS y",
            vec![
                vec!["[1, 2]", "[2, 3]"],
                vec!["[1, 4]", "[4, 3]"],
                vec!["[1]", "[2]"],
                vec!["[1]", "[4]"],
            ],
        ),
        (
            "MATCH ((x {k: 2})-[:F]->()) |+| (({k: 1})-[:F]->(y)){1} \
             RETURN x.k AS x, [i IN y | i.k] AS y",
            vec![vec!["2", "null"], vec!["null", "[2]"], vec!["null", "[4]"]],
        ),
    ] {
        assert_eq!(rows(&db, query), expected, "{query}");
    }
}

/// The two walks of two steps from 1 to 3 on [`TWO_ROUTES`]: `x` is `[1, 2]`
/// and `[1, 4]`, `e` is `[11, 12]` and `[13, 14]`, `y` is `[2, 3]` and `[4, 3]`.
const ROUTES: &str = "MATCH (s) ((x)-[e:F]->(y)){2} (t)";

/// Every way to read a list, among them each place where it is the only thing
/// that is read there.
#[test]
fn each_reader_of_a_list_gets_it() {
    let db = TWO_ROUTES.open();
    for (rest, expected) in [
        ("RETURN size(x) AS n", vec![vec!["2"], vec!["2"]]),
        (
            "RETURN t.k AS t, count(*) AS c GROUP BY t HAVING max(size(x)) > 1",
            vec![vec!["3", "2"]],
        ),
        (
            "RETURN x[0].k AS a, x[1].k AS b",
            vec![vec!["1", "2"], vec!["1", "4"]],
        ),
        (
            "RETURN y[-1].k AS k, y[0].k AS a",
            vec![vec!["3", "2"], vec!["3", "4"]],
        ),
        (
            "FOR v IN x RETURN v.k AS k",
            vec![vec!["1"], vec!["1"], vec!["2"], vec!["4"]],
        ),
        (
            "RETURN collect_list(e.k) AS ks",
            vec![vec!["[11, 12]"], vec!["[13, 14]"]],
        ),
        ("RETURN sum(e.k) AS n", vec![vec!["23"], vec!["27"]]),
        (
            "RETURN max(e.k) AS n, s.k AS s",
            vec![vec!["12", "1"], vec!["14", "1"]],
        ),
        ("WHERE x[1].k = 4 RETURN t.k AS k", vec![vec!["3"]]),
        (
            "WHERE size(e) = 2 AND y[0].k = 2 RETURN t.k AS k",
            vec![vec!["3"]],
        ),
        (
            "RETURN size(x) AS n, count(*) AS c GROUP BY x",
            vec![vec!["2", "1"], vec!["2", "1"]],
        ),
        (
            "RETURN t.k AS k, count(*) AS c GROUP BY t",
            vec![vec!["3", "2"]],
        ),
        ("WITH DISTINCT x, y RETURN count(*) AS c", vec![vec!["2"]]),
        ("WITH DISTINCT s, t RETURN count(*) AS c", vec![vec!["1"]]),
        (
            "WITH x AS q RETURN [i IN q | i.k] AS ks",
            vec![vec!["[1, 2]"], vec!["[1, 4]"]],
        ),
        (
            "RETURN x AS q NEXT RETURN q[1].k AS k",
            vec![vec!["2"], vec!["4"]],
        ),
        ("LET q = x RETURN q[1].k AS k", vec![vec!["2"], vec!["4"]]),
        (
            "RETURN * NEXT RETURN y[0].k AS k",
            vec![vec!["2"], vec!["4"]],
        ),
        (
            "RETURN COUNT { MATCH (z:N) WHERE z.k < x[1].k } AS n",
            vec![vec!["1"], vec!["3"]],
        ),
        (
            "WHERE EXISTS { MATCH (z:N) WHERE z.k = x[1].k AND z IS LABELED P } RETURN y[0].k AS k",
            vec![vec!["4"]],
        ),
        (
            "CALL (x) { RETURN size(x) AS n } RETURN n",
            vec![vec!["2"], vec!["2"]],
        ),
        ("RETURN count(e) AS c", vec![vec!["2"]]),
        ("RETURN count(DISTINCT e) AS c", vec![vec!["2"]]),
        ("RETURN size(collect_list(e)) AS c", vec![vec!["2"]]),
    ] {
        let query = format!("{ROUTES} {rest}");
        assert_eq!(rows(&db, &query), expected, "{query}");
    }
    let sorted = format!("{ROUTES} RETURN y[0].k AS k ORDER BY x[1].k DESC");
    assert_eq!(in_order(&db, &sorted), [["4"], ["2"]], "{sorted}");
    let sorted = format!("{ROUTES} RETURN s.k AS k, t.k AS t ORDER BY x[1].k DESC LIMIT 1");
    assert_eq!(in_order(&db, &sorted), [["1", "3"]], "{sorted}");
}

/// A write that takes its value, or its number of rows, from a list.
#[test]
fn a_write_reads_a_list() {
    for (write, after, expected) in [
        (
            "SET s.n = size(x)",
            "MATCH (n:N {k: 1}) RETURN n.n AS n",
            vec![vec!["2"]],
        ),
        (
            "INSERT (:Z {n: x[1].k})",
            "MATCH (z:Z) RETURN z.n AS n",
            vec![vec!["2"], vec!["4"]],
        ),
        (
            "MERGE (:Z {n: x[0].k})",
            "MATCH (z:Z) RETURN z.n AS n",
            vec![vec!["1"]],
        ),
        (
            "WITH DISTINCT x, y INSERT (:Z)",
            "MATCH (z:Z) RETURN count(*) AS n",
            vec![vec!["2"]],
        ),
        (
            "WITH DISTINCT * INSERT (:Z)",
            "MATCH (z:Z) RETURN count(*) AS n",
            vec![vec!["2"]],
        ),
        (
            "WITH DISTINCT s, t INSERT (:Z)",
            "MATCH (z:Z) RETURN count(*) AS n",
            vec![vec!["1"]],
        ),
        (
            "FOR v IN x SET v.v = 9",
            "MATCH (n:N) WHERE n.v = 9 RETURN n.k AS k",
            vec![vec!["1"], vec!["2"], vec!["4"]],
        ),
        (
            "FOR v IN x DETACH DELETE v",
            "MATCH (n:N) RETURN n.k AS k",
            vec![vec!["3"]],
        ),
    ] {
        let db = TWO_ROUTES.open();
        let query = format!("{ROUTES} {write}");
        db.execute(&query)
            .unwrap_or_else(|e| panic!("{query}: {e}"));
        assert_eq!(rows(&db, after), expected, "{query}");
    }
}

/// A list of nodes is a read of their properties: a clause after a write sees
/// all of it, and a write to a node of several lists adds up.
#[test]
fn a_list_read_after_a_write_has_all_of_it() {
    let db = TWO_ROUTES.open();
    let query = format!("{ROUTES} SET t.v = t.v + 1 RETURN [i IN y | i.v] AS v");
    assert_eq!(rows(&db, &query), [["[2, 3]"], ["[2, 3]"]], "{query}");
    // Node 1 is in both lists, node 2 and node 4 in one
    let db = TWO_ROUTES.open();
    let query = format!("{ROUTES} FOR i IN x SET i.v = i.v + 1");
    db.execute(&query).unwrap();
    let written = [["1", "3"], ["2", "3"], ["3", "1"], ["4", "3"]];
    let read = "MATCH (n:N) RETURN n.k AS k, n.v AS v";
    assert_eq!(rows(&db, read), written, "{query}");
    // The same with every row read before the first is written, by a sort
    let db = TWO_ROUTES.open();
    let query = format!(
        "{ROUTES} RETURN x ORDER BY x[1].k NEXT FOR i IN x SET i.v = i.v + 1 RETURN i.v AS v"
    );
    assert_eq!(rows(&db, &query), [["3"], ["3"], ["3"], ["3"]], "{query}");
    assert_eq!(rows(&db, read), written, "{query}");
    // And with the list read again after its nodes were written
    let db = TWO_ROUTES.open();
    let query = format!("{ROUTES} FOR i IN x SET i.v = i.v + 1 RETURN [j IN x | j.v] AS v");
    assert_eq!(rows(&db, &query), vec![["[3, 3]"]; 4], "{query}");
    assert_eq!(rows(&db, read), written, "{query}");
    // One row's `t` is in another row's list
    let db = CYCLE.open();
    let query = "MATCH (s) ((x)-[:F]->(y)){2} (t) SET t.v = 7 RETURN [i IN y | i.v] AS v";
    assert_eq!(rows(&db, query), [["[7, 7]"], ["[7, 7]"], ["[7, 7]"]]);
}

/// After a CALL without YIELD the names of the row are not all known: the
/// condition reads the node of the same MATCH when that is written first, and
/// is refused when it is not, but no row goes missing.
#[test]
fn a_part_after_a_call_without_yield_loses_no_row() {
    let db = TWO_ROUTES.open();
    let session = db.session();
    session
        .execute("CREATE PROCEDURE one() RETURNS (n INTEGER) AS { RETURN 1 AS n }")
        .unwrap();
    for quantifier in ["{1}", "{1,1}"] {
        let part = format!("((x WHERE x.k = u.k)-[:F]->(y)){quantifier}");
        let run = |pattern: &str| {
            let query = format!("CALL one() MATCH {pattern} RETURN u.k AS u, y[0].k AS y");
            session.execute(&query)
        };
        let result = run(&format!("(u), {part}")).unwrap();
        let mut found: Vec<String> = result
            .rows()
            .iter()
            .map(|row| format!("{} {}", text(&row[0]), text(&row[1])))
            .collect();
        found.sort();
        assert_eq!(found, ["1 2", "1 4", "2 3", "4 3"], "{quantifier}");
        let error = run(&format!("{part}, (u)")).unwrap_err().to_string();
        assert!(
            error.contains("Undefined variable 'u'"),
            "{quantifier}: {error}"
        );
    }
}

/// A list that a clause leaves out is gone: its name is free for a node, a value
/// or a list of a later clause.
#[test]
fn a_name_of_a_list_that_a_clause_dropped_is_free() {
    // Both rows of the pattern end in node 3, which 2 and 4 lead to
    let part = "MATCH (a) ((x)-[:F]->(y)){2} (b)";
    for (rest, expected) in [
        (
            "WITH b MATCH (x)-[:F]->(b) RETURN x.k AS k",
            &["2", "2", "4", "4"][..],
        ),
        (
            "WITH b OPTIONAL MATCH (x)-[:F]->(b) RETURN x.k AS k",
            &["2", "2", "4", "4"],
        ),
        (
            "RETURN b NEXT MATCH (x)-[:F]->(b) RETURN x.k AS k",
            &["2", "2", "4", "4"],
        ),
        (
            "WITH b ORDER BY b.k LIMIT 1 MATCH (x)-[:F]->(b) RETURN x.k AS k",
            &["2", "4"],
        ),
        (
            "WITH count(*) AS c MATCH (x:N) RETURN x.k AS k",
            &["1", "2", "3", "4"],
        ),
        (
            "WITH b WHERE EXISTS { MATCH (z)-[:F]->(b) WHERE z.k = 2 } RETURN b.k AS k",
            &["3", "3"],
        ),
        (
            "WITH b CALL { MATCH (x)-[:F]->(b) RETURN x.k AS n } RETURN n AS k",
            &["2", "2", "4", "4"],
        ),
        (
            "WITH b CALL (b) { MATCH (x)-[:F]->(b) RETURN x.k AS n } RETURN n AS k",
            &["2", "2", "4", "4"],
        ),
        ("WITH b FOR x IN [b] RETURN x.k AS k", &["3", "3"]),
        (
            "WITH b MATCH (b) ((x)<-[:F]-(y)){2} RETURN x[1].k AS k",
            &["2", "2", "4", "4"],
        ),
    ] {
        let query = format!("{part} {rest}");
        let expected: Vec<[&str; 1]> = expected.iter().map(|k| [*k]).collect();
        assert_eq!(rows(&TWO_ROUTES.open(), &query), expected, "{query}");
    }
    for write in ["INSERT (x:Z {k: c})", "MERGE (x:Z {k: c})"] {
        let db = TWO_ROUTES.open();
        let query = format!("{part} WITH count(*) AS c {write}");
        db.execute(&query)
            .unwrap_or_else(|error| panic!("{query}: {error}"));
        assert_eq!(rows(&db, "MATCH (z:Z) RETURN z.k AS k"), [["2"]], "{query}");
    }
    // The WHERE of the WITH and a sort key still read what the clause leaves out
    refused(
        &format!("{part} WITH b WHERE EXISTS {{ MATCH (x)-[:F]->(b) }} RETURN b.k AS k"),
        "'x' is a list here",
    );
    refused(
        &format!("{part} RETURN b ORDER BY x.k"),
        "'x' is a list here",
    );
    let query = format!("{part} RETURN b.k AS k ORDER BY x[1].k");
    assert_eq!(rows(&TWO_ROUTES.open(), &query), [["3"], ["3"]], "{query}");
}

/// A property index on an end node, and rows of more than one chunk.
#[test]
fn the_lists_are_the_same_with_an_index_and_over_many_rows() {
    let db = TWO_ROUTES.open();
    db.create_property_index("k").unwrap();
    let query = "MATCH (s:N:P {k: 1}) ((x)-[:F]->(y)){2} (t:P {k: 3}) RETURN [i IN x | i.k] AS x";
    assert_eq!(rows(&db, query), [["[1, 2]"], ["[1, 4]"]], "{query}");
    for query in [
        "FOR u IN range(1, 3000) MATCH ((x)-[:F]->(y)){2} RETURN x[1].k AS k, count(*) AS c",
        "FOR u IN range(1, 3000) MATCH ((x)-[:F]->(m)-[:F]->(y)){1} RETURN m[0].k AS k, count(*) AS c",
    ] {
        assert_eq!(rows(&db, query), [["2", "3000"], ["4", "3000"]], "{query}");
    }
}

/// Everything a statement could have changed.
fn store(db: &GrafeoDB) -> [Vec<Vec<String>>; 2] {
    [
        rows(db, "MATCH (n) RETURN n.k AS k, n.v AS v, labels(n) AS l"),
        rows(db, "MATCH (a)-[e]->(b) RETURN a.k AS a, e.k AS k, b.k AS b"),
    ]
}

/// Refuses `query` with a message that has `needle`, over a graph with a match
/// and over an empty one, and changes nothing.
fn refused(query: &str, needle: &str) {
    for graph in [&TWO_ROUTES, &GRAPHS[5]] {
        let db = graph.open();
        let before = store(&db);
        for form in ["", "EXPLAIN ", "PROFILE "] {
            let query = format!("{form}{query}");
            let error = db
                .execute(&query)
                .err()
                .unwrap_or_else(|| panic!("{}: {query} ran", graph.name));
            assert!(
                error.to_string().contains(needle),
                "{}: {query}: {error}",
                graph.name
            );
        }
        assert_eq!(store(&db), before, "{}: {query}", graph.name);
    }
}

/// What needs one element is an error that names the way out, also after the
/// list is renamed, and for an edge in the short form (`-[e:F]->{1,3}`) too.
#[test]
fn a_list_where_one_element_is_needed_is_refused() {
    for (rest, name) in [
        ("RETURN $x.k AS k", "$x"),
        ("RETURN $e.k AS k", "$e"),
        ("WHERE $x.k = 1 RETURN 1 AS k", "$x"),
        ("RETURN s.k AS k ORDER BY $x.k", "$x"),
        ("RETURN labels($x) AS k", "$x"),
        ("RETURN type($e) AS k", "$e"),
        ("RETURN element_id($x) AS k", "$x"),
        ("RETURN $x IS LABELED N AS k", "$x"),
        ("RETURN PROPERTY_EXISTS($x, k) AS k", "$x"),
        ("RETURN SAME($x, s) AS k", "$x"),
        ("RETURN ALL_DIFFERENT(s, $x) AS k", "$x"),
        ("RETURN s IS SOURCE OF $e AS k", "$e"),
        ("RETURN [i IN [1] | $x.k] AS k", "$x"),
        ("RETURN sum($x.k + 1) AS k", "$x"),
        ("SET $x.k = 9", "$x"),
        ("SET $e.k = 9", "$e"),
        ("SET $x:L", "$x"),
        ("REMOVE $x.k", "$x"),
        ("REMOVE $x:N", "$x"),
        ("DETACH DELETE $x", "$x"),
        ("DELETE $e", "$e"),
        ("INSERT ($x)-[:R]->(:Z)", "$x"),
        ("INSERT (:Z)-[:R]->($x)", "$x"),
        ("MERGE ($x)-[:R]->(s)", "$x"),
        ("MATCH ($x)-[:F]->(z) RETURN z.k AS k", "$x"),
        ("MATCH (z)-[:F]->($x) RETURN z.k AS k", "$x"),
        ("MATCH ($x) RETURN 1 AS k", "$x"),
        ("RETURN EXISTS { MATCH ($x)-[:F]->() } AS k", "$x"),
        ("RETURN COUNT { MATCH (z:N) WHERE z.k = $x.k } AS k", "$x"),
        ("RETURN VALUE { MATCH (z:N {k: 1}) RETURN $x.k } AS k", "$x"),
        ("CALL ($x) { RETURN $x.k AS n } RETURN n", "$x"),
        ("RETURN * NEXT RETURN $x.k AS k", "$x"),
    ] {
        for (before, x, e) in [("", "x", "e"), ("WITH s, t, x AS q, e AS f ", "q", "f")] {
            // A WHERE belongs to the MATCH
            if !before.is_empty() && rest.starts_with("WHERE") {
                continue;
            }
            let named = |text: &str| text.replace("$x", x).replace("$e", e);
            refused(
                &format!("{ROUTES} {before}{}", named(rest)),
                &format!("'{}' is a list here", named(name)),
            );
        }
    }
    refused(
        "MATCH (s)-[e:F]->{1,3}(t) RETURN e.k AS k",
        "'e' is a list here",
    );
    refused("MATCH (s)-[e:F]->{1,3}(t) DELETE e", "'e' is a list here");
    refused(
        "MATCH ((x)-[:F]->(y)){1,2} RETURN DISTINCT y.k AS k",
        "name the first or the last node beside the pattern",
    );
    refused(
        "MATCH ((x)-[:F]->(m)-[:F]->(y)){1} RETURN x.k AS a, y.k AS b",
        "'x' is a list here",
    );
    for pattern in [
        "((x)-[:F]->{2}(y)){2}",
        "TRAIL ((x)-[:F]->{1,1}(y))+",
        "((x)-[:F]->(y) WHERE a.k IS NULL){1,2} |+| (x)-[:G]->(a)",
    ] {
        refused(
            &format!("MATCH {pattern} RETURN x.k AS k"),
            "'x' is a list here",
        );
    }
    // A body that takes the name for a node does not get a new one, though
    // nothing reads the list
    for part in ["((x)-[:F]->(y)){2}", "((x)-[:F]->(m)-[:F]->(y)){1,2}"] {
        for body in [
            "MATCH (x) RETURN 1 AS k",
            "MATCH (z)-[:F]->(x) RETURN 1 AS k",
            "WITH * MATCH (x) RETURN 1 AS k",
            "CALL { MATCH (x) RETURN 1 AS k } RETURN k",
            "MATCH (z) WHERE EXISTS { MATCH (z)-[:F]->(x) } RETURN 1 AS k",
        ] {
            refused(
                &format!("MATCH (n) MATCH (n) {part} (t) CALL {{ {body} }} RETURN k"),
                "'x' is a list here",
            );
        }
    }
}

/// A list whose only reader is in a subquery, or is a `*` at some depth, is
/// built.
#[test]
fn a_list_that_only_a_body_reads_is_built() {
    let db = TWO_ROUTES.open();
    let lists = "[i IN m | i.k]";
    for (part, expected) in [
        ("((x)-[:F]->(m)){2}", [["[2, 3]"], ["[4, 3]"]]),
        ("((x)-[:F]->(m)-[:F]->(y)){1,2}", [["[2]"], ["[4]"]]),
    ] {
        let part = format!("MATCH (n) {part} (t)");
        for query in [
            format!("CALL (n) {{ {part} RETURN * }} RETURN {lists} AS s"),
            format!("CALL (n) {{ {part} RETURN * }} RETURN * NEXT RETURN {lists} AS s"),
            format!("CALL {{ {part} WITH * RETURN {lists} AS s }} RETURN s"),
            format!("{part} RETURN * NEXT RETURN {lists} AS s"),
            format!("{part} CALL {{ WITH * RETURN {lists} AS s }} RETURN s"),
            format!("{part} CALL {{ CALL {{ RETURN {lists} AS u }} RETURN u AS s }} RETURN s"),
        ] {
            let query = format!("MATCH (n {{k: 1}}) {query}");
            assert_eq!(rows(&db, &query), expected, "{query}");
        }
        let query = format!(
            "MATCH (n {{k: 1}}) {part} CALL {{ MATCH (z:N) WHERE EXISTS {{ \
             MATCH (w:N) WHERE w.k = z.k AND w.k = m[0].k }} RETURN z.k AS s }} RETURN s"
        );
        assert_eq!(rows(&db, &query), [["2"], ["4"]], "{query}");
    }
}

/// A list of nodes joins with nothing (16.4, Syntax Rule 3): its name cannot
/// be bound before the part, in another part or in a subquery's rows.
#[test]
fn a_name_of_a_group_that_is_bound_elsewhere_is_refused() {
    let beside = "write the one node beside the pattern";
    for query in [
        "MATCH (x) MATCH ((x)-[:F]->(y)){1,2} RETURN 1 AS k",
        "MATCH (x) MATCH ((x)-[:F]->(y)){1} RETURN 1 AS k",
        "MATCH (x) MATCH ((x)-[:F]->(m)-[:F]->(y)){1} RETURN 1 AS k",
        "MATCH (x), ((x)-[:F]->(y)){1,2} RETURN 1 AS k",
        "MATCH ((x)-[:F]->(y)){1,2}, (x) RETURN 1 AS k",
        "MATCH (x) ((x)-[:F]->(y)){1,2} (t) RETURN 1 AS k",
        "MATCH (s) ((x)-[:F]->(y)){1,2} (y) RETURN 1 AS k",
        "MATCH ((x)-[:F]->(y)){1}, ((x)-[:F]->(z)){1} RETURN 1 AS k",
        "MATCH ((x)-[:F]->(y)){1} MATCH ((x)-[:F]->(z)){1} RETURN 1 AS k",
        "MATCH ((x)-[:F]->(y)){1} OPTIONAL MATCH ((x)-[:F]->(z)){1} RETURN 1 AS k",
        "MATCH (x) OPTIONAL MATCH ((x)-[:F]->(y)){1,2} RETURN 1 AS k",
        "MATCH ((x)-[:F]->(y)){1,2} OPTIONAL MATCH (x)-[:F]->(z) RETURN z.k AS k",
        "MATCH ((x)-[:F]->(y)){1,2} WITH x AS q OPTIONAL MATCH (z)-[:F]->(q) RETURN z.k AS k",
        "MATCH (x) WHERE EXISTS { MATCH ((x)-[:F]->(y)){2} } DETACH DELETE x",
        "MATCH (x) WHERE NOT EXISTS { MATCH ((x)-[:F]->(m)-[:F]->(y)){1} } DETACH DELETE x",
        "MATCH (x) RETURN COUNT { MATCH ((x)-[:F]->(y)){1} } AS k",
        "MATCH (x) CALL (x) { MATCH ((x)-[:F]->(y)){1} RETURN count(*) AS n } RETURN n",
        "MATCH (x) ((x)-[:F]->(y)){1} (t) DETACH DELETE t",
    ] {
        for graph in [&TWO_ROUTES, &GRAPHS[5]] {
            let db = graph.open();
            let before = store(&db);
            let error = db
                .execute(query)
                .err()
                .unwrap_or_else(|| panic!("{}: {query} ran", graph.name))
                .to_string();
            assert!(
                error.contains(beside) || error.contains("is a list here"),
                "{}: {query}: {error}",
                graph.name
            );
            assert_eq!(store(&db), before, "{}: {query}", graph.name);
        }
    }
    // The way out the error names has the rows the names were meant to have:
    // the element bound before is the first, or the last, node of the part
    let db = TWO_ROUTES.open();
    for (query, expected) in [
        (
            "MATCH (x {k: 1}) MATCH (x) (()-[:F]->(y)){1,2} () RETURN y[-1].k AS k",
            vec![vec!["2"], vec!["3"], vec!["3"], vec!["4"]],
        ),
        (
            "MATCH (x) WHERE EXISTS { MATCH (x) (()-[:F]->(y)){2} () } RETURN x.k AS k",
            vec![vec!["1"]],
        ),
        (
            "MATCH (y {k: 3}) MATCH (s) ((x)-[:F]->()){1,2} (y) RETURN x[0].k AS k",
            vec![vec!["1"], vec!["1"], vec!["2"], vec!["4"]],
        ),
    ] {
        assert_eq!(rows(&db, query), expected, "{query}");
    }
}

/// Edges keep their aggregates, one value per row; over the nodes of a group
/// one that compares or collects them is refused and names `size`.
#[test]
fn an_aggregate_over_the_nodes_of_a_group_is_refused() {
    for call in [
        "count(DISTINCT x)",
        "count(DISTINCT x) + count(x)",
        "collect_list(x)",
        "size(collect_list(x))",
    ] {
        refused(&format!("{ROUTES} RETURN {call} AS k"), "size(x)");
        refused(
            &format!(
                "{ROUTES} WITH x AS q RETURN {} AS k",
                call.replace("(x)", "(q)")
                    .replace("DISTINCT x", "DISTINCT q")
            ),
            "size(q)",
        );
    }
}

/// `count` of the nodes of a group counts the rows that have the group, as over
/// its edges and as in 0.6.4, in every place an aggregate can stand.
#[test]
fn a_count_of_the_nodes_of_a_group_counts_the_rows() {
    let db = TWO_ROUTES.open();
    // From node 1: two walks of one edge, two of two
    let walks = "MATCH (s {k: 1}) ((x)-[e:F]->(y)){1,2} (t)";
    for (rest, expected) in [
        ("RETURN count(y) AS c", vec![vec!["4"]]),
        (
            "RETURN count(x) AS c, count(*) AS n, count(e) AS e",
            vec![vec!["4", "4", "4"]],
        ),
        ("RETURN count(y) + 0 AS c", vec![vec!["4"]]),
        ("WITH count(y) AS c RETURN c", vec![vec!["4"]]),
        ("WITH y AS f RETURN count(f) AS c", vec![vec!["4"]]),
        (
            "CALL (y) { RETURN count(y) AS c } RETURN sum(c) AS c",
            vec![vec!["4"]],
        ),
        (
            "RETURN size(y) AS n, count(y) AS c GROUP BY n ORDER BY count(y), n",
            vec![vec!["1", "2"], vec!["2", "2"]],
        ),
        (
            "RETURN t.k AS t, count(*) AS n HAVING count(y) > 1",
            vec![vec!["3", "2"]],
        ),
        ("FILTER s.k = 9 RETURN count(y) AS c", vec![vec!["0"]]),
    ] {
        assert_eq!(rows(&db, &format!("{walks} {rest}")), expected, "{rest}");
    }
    for (query, expected) in [
        (
            "MATCH (s) OPTIONAL MATCH (s) ((x)-[e:F]->(y)){2} (t) \
             RETURN count(y) AS c, count(e) AS e, count(*) AS n",
            vec![vec!["2", "2", "5"]],
        ),
        (
            "MATCH (s {k: 1}) ((x)-[e:F]->(y)){0,1} (t) \
             RETURN count(y) AS c, count(e) AS e, count(*) AS n",
            vec![vec!["3", "3", "3"]],
        ),
        (
            "MATCH ((x)-[:F]->(m)-[:F]->(y)){1} RETURN count(m) AS c",
            vec![vec!["2"]],
        ),
    ] {
        assert_eq!(rows(&db, query), expected, "{query}");
    }
}

/// An aggregate over a property of the nodes was over the last node of all
/// paths in 0.6.4 and would be one value per path as over the edges, so it is
/// refused in every place, whatever the names, the part and the function.
#[test]
fn an_aggregate_over_a_property_of_the_nodes_is_refused() {
    let calls = [
        "avg(@.k)",
        "sum(@.k)",
        "min(@.k)",
        "collect_list(@.k)",
        "count(@.k)",
        "count(DISTINCT @.k)",
        "percentile_cont(@.k, 0.5)",
    ];
    for (pattern, names) in [
        ("MATCH (s) ((x)-[e:F]->(y)){2} (t)", &["x", "y"][..]),
        ("MATCH ((x)-[:F]->(y)){1,3}", &["x", "y"]),
        ("MATCH ((x)-[:F]->(y)){1}", &["x", "y"]),
        ("MATCH ((x)-[:F]->(m)-[:F]->(y)){1}", &["x", "m", "y"]),
        ("MATCH ((x)-[:F]->(m)-[:F]->(y)){1,2}", &["x", "m", "y"]),
    ] {
        for name in names {
            for call in calls {
                refused(
                    &format!("{pattern} RETURN {} AS a", call.replace('@', name)),
                    &format!("avg({name}[-1].v)"),
                );
                refused(
                    &format!(
                        "{pattern} WITH {name} AS q RETURN {} AS a",
                        call.replace('@', "q")
                    ),
                    "avg(q[-1].v)",
                );
            }
        }
    }
    for rest in [
        "WITH avg(y.k) AS a RETURN a",
        "RETURN avg(y.k) AS a ORDER BY avg(y.k)",
        "RETURN s.k AS s, count(*) AS c GROUP BY s.k HAVING avg(y.k) > 1",
        "RETURN s.k AS s, 1 + avg(y.k) AS a",
        "CALL (y) { RETURN avg(y.k) AS a } RETURN a",
        "RETURN LET q = y IN avg(q.k) END AS a",
    ] {
        refused(&format!("{ROUTES} {rest}"), " is a list here");
    }
    refused(
        "MATCH (s) CALL (s) { MATCH (s) ((x)-[:F]->(y)){1,2} RETURN avg(y.k) AS a } RETURN a",
        "'y' is a list here",
    );
}

/// The ways to write what such an aggregate meant: over the last node of every
/// path, or over the nodes of one.
#[test]
fn the_ways_out_of_an_aggregate_over_the_nodes_give_its_values() {
    let db = TWO_ROUTES.open();
    for (query, expected) in [
        // The ends of the four walks from node 1: 2, 4, 3 and 3
        (
            "MATCH (s {k: 1}) ((x)-[:F]->(y)){1,2} (t) \
             RETURN avg(t.k) AS a, sum(t.k) AS s, count(DISTINCT t.k) AS d",
            vec![vec!["Float64(3)", "12", "3"]],
        ),
        (
            "MATCH (s) ((x)-[:F]->(y)){2} (t) RETURN avg(y[-1].k) AS a",
            vec![vec!["Float64(3)"]],
        ),
        (
            "MATCH (s) ((x)-[:F]->(y)){2} (t) FOR v IN y RETURN avg(v.k) AS a, sum(v.k) AS s",
            vec![vec!["Float64(3)", "12"]],
        ),
        (
            "MATCH (s) ((x)-[:F]->(y)){2} (t) \
             RETURN [v IN y | v.k] AS ks, reduce(total = 0, v IN y | total + v.k) AS s",
            vec![vec!["[2, 3]", "5"], vec!["[4, 3]", "7"]],
        ),
        (
            "MATCH (s {k: 1}) ((x)-[:F]->(y)){0,1} (t) \
             RETURN [v IN y | v.k] AS ks, reduce(total = 0, v IN y | total + v.k) AS s",
            vec![vec!["[2]", "2"], vec!["[4]", "4"], vec!["[]", "0"]],
        ),
        // Over the edges it stays one value per path, also of a longer part
        (
            "MATCH ((x)-[e:F]->(m)-[f:F]->(y)){1} RETURN sum(e.k) AS e, sum(f.k) AS f",
            vec![vec!["11", "12"], vec!["13", "14"]],
        ),
    ] {
        assert_eq!(rows(&db, query), expected, "{query}");
    }
}

/// The body of a stored procedure is checked like any statement, and gives
/// the lists to a caller in another language too.
#[test]
#[cfg(feature = "cypher")]
fn a_procedure_body_has_lists_and_refusals() {
    let db = TWO_ROUTES.open();
    let session = db.session();
    session
        .execute(
            "CREATE PROCEDURE middles() RETURNS (k INTEGER) AS { \
             MATCH (s) ((x)-[:F]->(y)){2} (t) RETURN x[1].k AS k }",
        )
        .unwrap();
    for result in [
        session.execute("CALL middles() YIELD k RETURN k ORDER BY k"),
        session.execute_cypher("CALL middles() YIELD k RETURN k ORDER BY k"),
    ] {
        assert_eq!(
            result.unwrap().rows(),
            [[Value::Int64(2)], [Value::Int64(4)]]
        );
    }
    let body = "MATCH (s) ((x)-[:F]->(y)){2} (t) RETURN x.k AS k";
    let created = session.execute(&format!(
        "CREATE PROCEDURE wrong() RETURNS (k INTEGER) AS {{ {body} }}"
    ));
    let refused = created.is_err();
    let error = created
        .and_then(|_| session.execute("CALL wrong() YIELD k RETURN k"))
        .expect_err("a body that reads x.k")
        .to_string();
    assert!(error.contains("'x' is a list here"), "{error}");
    // Without the procedure there is none to call from Cypher
    let error = session
        .execute_cypher("CALL wrong() YIELD k RETURN k")
        .expect_err("a body that reads x.k")
        .to_string();
    let needle = if refused {
        "wrong"
    } else {
        "'x' is a list here"
    };
    assert!(error.contains(needle), "{error}");
}

/// SQL/PGQ patterns have the same lists, refusals and way out, in `COLUMNS`.
#[test]
#[cfg(feature = "sql-pgq")]
fn sql_pgq_patterns_have_the_same_lists() {
    let db = TWO_ROUTES.open();
    let session = db.session();
    let sql = |pattern: &str, columns: &str| {
        format!("SELECT * FROM GRAPH_TABLE (MATCH {pattern} COLUMNS ({columns}))")
    };
    let read = |query: &str| {
        let result = session
            .execute_sql(query)
            .unwrap_or_else(|e| panic!("{query}: {e}"));
        let mut found: Vec<Vec<String>> = result
            .rows()
            .iter()
            .map(|row| row.iter().map(text).collect())
            .collect();
        found.sort();
        found
    };
    let part = "(s) ((x)-[e:F]->(y)){2} (t)";
    assert_eq!(
        read(&sql(part, "s.k AS s, size(x) + size(e) AS n, t.k AS t")),
        [["1", "4", "3"], ["1", "4", "3"]]
    );
    // Each way out that the error names, for each name
    for (name, lists) in [
        ("x", [["#1", "#2"], ["#1", "#4"]]),
        ("y", [["#2", "#3"], ["#4", "#3"]]),
        ("e", [["#11", "#12"], ["#13", "#14"]]),
    ] {
        assert_eq!(
            read(&sql(part, &format!("{name} AS list"))),
            lists.map(|list| [format!("[{}]", list.join(", "))]),
            "{name}"
        );
        let ends = format!("properties(head({name})) AS a, properties(last({name})) AS b");
        assert_eq!(read(&sql(part, &ends)), lists, "{name}");
    }
    assert_eq!(
        read(&sql("(s)-[e:F]->{2}(t)", "properties(last(e)) AS e")),
        [["#12"], ["#14"]]
    );
    // Outside GRAPH_TABLE a list is a column like any other
    assert_eq!(
        read(&sql(part, "x AS q, e AS e").replacen('*', "COUNT(q) AS n, COUNT(e) AS m", 1)),
        [["2", "2"]]
    );
    // Not repeated, the part asks nothing: every node but the third has only that path.
    assert_eq!(
        read(&sql(
            "(s) ((:P)-[:F]->()-[:F]->(:P)){0,1} (t WHERE t.k < 4)",
            "s.k AS s, t.k AS t",
        )),
        [["1", "1"], ["1", "3"], ["1", "3"], ["2", "2"], ["3", "3"]]
    );
    for (pattern, columns, needle) in [
        ("((x)-[e:F]->(y)){1,2}", "x.k AS k", "'x' is a list here"),
        ("((x)-[e:F]->(y)){1,2}", "e.k AS k", "'e' is a list here"),
        ("((x)-[:F]->(y)){2}", "y.k AS k", "properties(last(y))"),
        ("(s)-[e:F]->{2}(t)", "e.k AS k", "properties(last(e))"),
        (
            "(s) ((x)-[:F]->(y)){2} (t WHERE x.k = 1)",
            "t.k AS k",
            "properties(last(x))",
        ),
        (
            "((x)-[:F]->(m)-[:F]->(y)){1}",
            "m.k AS k",
            "'m' is a list here",
        ),
        (
            "(x) ((x)-[:F]->(y)){1,2} (t)",
            "t.k AS k",
            "write the one node beside the pattern",
        ),
    ] {
        let query = sql(pattern, columns);
        let error = session
            .execute_sql(&query)
            .err()
            .unwrap_or_else(|| panic!("{query} ran"))
            .to_string();
        assert!(error.contains(needle), "{query}: {error}");
        assert!(!error.contains("[0]"), "{query}: {error}");
    }
}

/// Parts of several edges that each ask something, of every place it can stand.
const ASKING_PARTS: [&str; 11] = [
    "((:P)-[:F]->()-[:F]->())",
    "(({v: 1})-[:F]->()-[:F]->())",
    "((x WHERE x.v = 1)-[:F]->()-[:F]->())",
    "(()-[:F]->(:P)-[:F]->())",
    "(()-[:F]->(m {v: 2})-[:F]->())",
    "(()-[:F]->()-[:F]->(:P))",
    "(()-[:F]->()-[:F]->({v: 1}))",
    "(()-[:F]->()-[:F]->(y WHERE y.v = 1))",
    "((x)-[:F]->()-[:F]->(y) WHERE x.v = y.v)",
    "(()-[:F {k: 11}]->()-[:F]->())",
    "((:P)-[:F]->()-[:F]->()-[:F]->({v: 1}))",
];

/// The path without a repetition is one node: it meets what the nodes beside
/// the part ask, and nothing that the part asks of its own.
#[test]
fn a_part_that_is_not_repeated_asks_nothing() {
    // The nodes beside the part, and the condition on the one node `s`.
    let beside = [
        ("(s) PART (t)", "true"),
        ("(s:P) PART (t)", "s IS LABELED P"),
        ("(s) PART (t:P)", "s IS LABELED P"),
        ("(s {v: 1}) PART (t:P)", "s.v = 1 AND s IS LABELED P"),
        ("(s) PART (t {v: 1})", "s.v = 1"),
        ("(s) PART (t {k: s.v})", "s.k = s.v"),
        (
            "(s WHERE s.v = 1) PART (t WHERE t.k > 1)",
            "s.v = 1 AND s.k > 1",
        ),
        ("(s) PART (t WHERE t.k > s.v)", "s.k > s.v"),
        (
            "(s) PART (t WHERE EXISTS { MATCH (t)-[:F]->(z:P) })",
            "EXISTS { MATCH (s)-[:F]->(z:P) }",
        ),
    ];
    for graph in &GRAPHS {
        let db = graph.open();
        for part in ASKING_PARTS {
            for (pattern, asked) in beside {
                let query = |before: &str, quantifier: &str| {
                    let part = format!("{part}{quantifier}");
                    let pattern = pattern.replace("PART", &part);
                    format!("{before}MATCH {pattern} RETURN s.k AS s, t.k AS t")
                };
                let one_node = rows(
                    &db,
                    &format!("MATCH (s) WHERE {asked} RETURN s.k AS s, s.k AS t"),
                );
                for before in ["", "MATCH (s) ", "MATCH (t) "] {
                    for quantifier in ["{0}", "{0,0}"] {
                        let query = query(before, quantifier);
                        assert_eq!(rows(&db, &query), one_node, "{}: {query}", graph.name);
                    }
                    let mut expected = one_node.clone();
                    expected.extend(rows(&db, &query(before, "{1,2}")));
                    expected.sort();
                    let query = query(before, "{0,2}");
                    assert_eq!(rows(&db, &query), expected, "{}: {query}", graph.name);
                }
            }
        }
    }
}

/// The same with a node on one side only, on none, and with one name on both.
#[test]
fn a_part_that_is_not_repeated_needs_no_node_beside_it() {
    for graph in &GRAPHS {
        let db = graph.open();
        for part in ASKING_PARTS {
            for (pattern, item) in [
                ("(s) PART", "s.k AS k"),
                ("() PART (s)", "s.k AS k"),
                ("(s) PART (s)", "s.k AS k"),
                ("p = (s) PART (t)", "length(p) + s.k - t.k AS k"),
                ("PART", "1 AS k"),
            ] {
                let query = |quantifier: &str| {
                    let part = format!("{part}{quantifier}");
                    format!("MATCH {} RETURN {item}", pattern.replace("PART", &part))
                };
                let one_node = rows(
                    &db,
                    &match pattern {
                        "PART" => "MATCH (s) RETURN 1 AS k".to_string(),
                        _ if pattern.starts_with("p =") => "MATCH (s) RETURN 0 AS k".to_string(),
                        _ => "MATCH (s) RETURN s.k AS k".to_string(),
                    },
                );
                assert_eq!(rows(&db, &query("{0}")), one_node, "{}", graph.name);
                let mut expected = one_node;
                expected.extend(rows(&db, &query("{1}")));
                expected.sort();
                let query = query("{0,1}");
                assert_eq!(rows(&db, &query), expected, "{}: {query}", graph.name);
            }
        }
    }
}

/// Every node has the path without a repetition, so none is without a match:
/// a delete of those takes nothing. Without an upper bound the part is refused.
#[test]
fn a_delete_behind_a_part_that_is_not_repeated_takes_nothing() {
    for graph in &GRAPHS {
        for part in ASKING_PARTS {
            let db = graph.open();
            let before = store(&db);
            for query in [
                format!(
                    "MATCH (n) OPTIONAL MATCH (n) {part}{{0,1}} (t) WITH n, t WHERE t IS NULL \
                     DETACH DELETE n"
                ),
                format!(
                    "MATCH (n) WHERE NOT EXISTS {{ MATCH (n) {part}{{0,1}} (t) }} DETACH DELETE n"
                ),
            ] {
                db.execute(&query)
                    .unwrap_or_else(|e| panic!("{query}: {e}"));
                assert_eq!(store(&db), before, "{}: {query}", graph.name);
            }
            let open = format!("MATCH TRAIL (s) {part}{{0,}} (t) RETURN s.k AS s");
            let error = db
                .execute(&open)
                .err()
                .unwrap_or_else(|| panic!("{open} ran"));
            assert!(
                error.to_string().contains("needs an upper bound"),
                "{open}: {error}"
            );
        }
    }
}

/// An edge name in two repeated edges compares the two lists, which is lost
/// when one of them is taken for unread: a DELETE behind it would take more.
#[test]
fn a_list_of_edges_named_twice_is_compared() {
    let queries = [
        (
            "MATCH (a)-[e:F]->{1,2}(b) MATCH (a)-[e:F]->{1,2}(c)",
            "MATCH (a)-[e:F*1..2]->(b) MATCH (a)-[e:F*1..2]->(c)",
            "6",
        ),
        (
            "MATCH (a)-[e:F]->{1,2}(b) WHERE EXISTS { MATCH (a)-[e:F]->{1,2}(c) WHERE c.k = 3 }",
            "MATCH (a)-[e:F*1..2]->(b) WHERE EXISTS { MATCH (a)-[e:F*1..2]->(c) WHERE c.k = 3 }",
            "4",
        ),
    ];
    for (gql, cypher, count) in queries {
        let db = TWO_ROUTES.open();
        let query = format!("{gql} RETURN count(*) AS c");
        assert_eq!(rows(&db, &query), [[count]], "{query}");
        #[cfg(feature = "cypher")]
        {
            let query = format!("{cypher} RETURN count(*) AS c");
            let result = db.execute_cypher(&query).unwrap();
            assert_eq!(text(&result.rows()[0][0]), count, "{query}");
        }
        #[cfg(not(feature = "cypher"))]
        let _ = cypher;
    }
    let db = TWO_ROUTES.open();
    db.execute(&format!("{} DETACH DELETE b", queries[1].0))
        .unwrap();
    assert_eq!(
        rows(&db, "MATCH (n:N) RETURN n.k AS k"),
        [["1"], ["2"], ["4"]]
    );
}

/// The edges of an OPTIONAL MATCH are compared with those before it whether or
/// not anything reads them, and a part of several edges is refused as in a
/// MATCH.
#[test]
fn a_list_of_edges_named_in_an_optional_match_is_compared() {
    let db = TWO_ROUTES.open();
    let one = "MATCH ((a)-[e:F]->(b)){1}";
    let two = "MATCH (a)-[e:F]->{2}(b)";
    // Two walks of two edges, `[11, 12]` and `[13, 14]`: `e` is the first edge
    let first = "MATCH ((a)-[e:F]->(m)-[:F]->(b)){1}";
    for (before, pattern, count, sizes, matched) in [
        (one, "((c)-[e:F]->(d)){1}", "4", "4", "4"),
        (one, "(c)-[e:F]->{1}(d)", "4", "4", "4"),
        (one, "((c)-[e:F]->(d)){1,2}", "4", "4", "4"),
        (first, "((c)-[e:F]->(d)){1}", "2", "2", "2"),
        // An OPTIONAL MATCH without a match keeps the row once
        (two, "((c)-[e:F]->(d)){1}", "2", "4", "0"),
        (two, "((c)-[e:F]->(d)){1,2}", "2", "4", "2"),
    ] {
        let query = format!("{before} OPTIONAL MATCH {pattern} RETURN count(*) AS c");
        assert_eq!(rows(&db, &query), [[count]], "{query}");
        let query = format!("{query}, sum(size(e)) AS s");
        assert_eq!(rows(&db, &query), [[count, sizes]], "{query}");
        let query = format!("{before} MATCH {pattern} RETURN count(*) AS c");
        assert_eq!(rows(&db, &query), [[matched]], "{query}");
    }
    for before in [one, two, first] {
        for quantifier in ["{1}", "{1,2}"] {
            for clause in ["MATCH", "OPTIONAL MATCH"] {
                for read in ["count(*)", "size(e)"] {
                    refused(
                        &format!(
                            "{before} {clause} ((c)-[e:F]->(n)-[g:F]->(d)){quantifier} \
                             RETURN {read} AS r"
                        ),
                        "'e' is in a repeated pattern",
                    );
                }
            }
        }
    }
}

/// A name that one side of a union lacks, or whose optional edge is not there,
/// is an empty list in the rows of that side.
#[test]
fn a_side_of_a_union_without_an_element_gives_an_empty_list() {
    let db = TWO_ROUTES.open();
    let query = "MATCH ((x {k: 1})-[:F]->(b) | (x {k: 2})-[:F]->(c)){1} \
                 RETURN size(b) AS b, size(c) AS c";
    assert_eq!(rows(&db, query), [["0", "1"], ["1", "0"], ["1", "0"]]);
    let query = "MATCH ((x {k: 1})-[e:F]->(y) | (x {k: 2})-[e:G]->?(y)){1} \
                 RETURN size(e) AS e, size(y) AS y";
    assert_eq!(rows(&db, query), [["0", "1"], ["1", "1"], ["1", "1"]]);
}

/// One edge bound outside a repeated pattern equals no list of its edges, so
/// its name inside one is refused wherever the two meet.
#[test]
fn one_edge_named_in_a_repeated_pattern_is_refused() {
    let names_the_way_out = "with WHERE e IN es";
    for part in [
        "(c)-[e:F]->{1}(d)",
        "(c)-[e:F]->{1,1}(d)",
        "(c)-[e:F]->{1,2}(d)",
        "((c)-[e:F]->(d)){1}",
        "((c)-[e:F]->(d)){1,2}",
        "((c)-[e:F]->(m)-[:F]->(d)){1}",
    ] {
        for query in [
            format!("MATCH (a)-[e:F]->(b) MATCH {part} RETURN 1 AS k"),
            format!("MATCH (a)-[e:F]->(b) OPTIONAL MATCH {part} RETURN 1 AS k"),
            format!("MATCH (a)-[e:F]->(b) OPTIONAL MATCH {part} SET e.z = 1"),
            format!("MATCH (a)-[e:F]->(b), {part} RETURN 1 AS k"),
            format!("MATCH {part}, (a)-[e:F]->(b) RETURN 1 AS k"),
            format!("MATCH (a)-[e:F]->(b) WHERE EXISTS {{ MATCH {part} }} RETURN 1 AS k"),
            format!("MATCH (a)-[e:F]->(b) WHERE NOT EXISTS {{ MATCH {part} }} DELETE e"),
            format!("MATCH (a)-[e:F]->(b) RETURN COUNT {{ MATCH {part} }} AS k"),
            format!(
                "MATCH (a)-[e:F]->(b) RETURN VALUE {{ MATCH {part} RETURN count(*) AS n }} AS k"
            ),
            format!(
                "MATCH (a)-[e:F]->(b) CALL (e) {{ MATCH {part} RETURN count(*) AS n }} RETURN n"
            ),
            format!("MATCH (a)-[e:F]->(b) WITH e MATCH {part} RETURN 1 AS k"),
            format!("MATCH (a)-[q:F]->(b) WITH q AS e MATCH {part} RETURN 1 AS k"),
            format!("MATCH (a)-[e:F]->(b) RETURN e NEXT MATCH {part} RETURN 1 AS k"),
            format!(
                "MATCH (a {{k: 1}}), (b {{k: 3}}) INSERT (a)-[e:F]->(b) WITH e MATCH {part} RETURN 1 AS k"
            ),
        ] {
            refused(&query, names_the_way_out);
        }
        #[cfg(feature = "sql-pgq")]
        {
            let query = format!(
                "SELECT * FROM GRAPH_TABLE (MATCH (a)-[e:F]->(b), {part} COLUMNS (1 AS k)) AS t"
            );
            let error = TWO_ROUTES.open().execute_sql(&query).unwrap_err();
            assert!(
                error.to_string().contains(names_the_way_out),
                "{query}: {error}"
            );
        }
    }
    // A name that a clause drops, or a CALL does not import, is free
    let db = TWO_ROUTES.open();
    for (query, count) in [
        (
            "MATCH (a)-[e:F]->(b) WITH a MATCH (c)-[e:F]->{1}(d) RETURN count(*) AS c",
            "16",
        ),
        (
            "MATCH (a)-[e:F]->(b) CALL (a) { MATCH (c)-[e:F]->{1}(d) RETURN c } \
             RETURN count(*) AS c",
            "16",
        ),
    ] {
        assert_eq!(rows(&db, query), [[count]], "{query}");
    }
}

/// Inside one repeated part it is the same, and there too a name is a node or an edge.
#[test]
fn one_name_in_a_repeated_part_is_not_an_edge_and_a_list_or_a_node() {
    let mut parts = Vec::new();
    for inner in ["{0}", "{1}", "{1,1}", "{1,2}", "{2}", "{0,1}", "{0,2}"] {
        for path in [
            format!("(a)-[e:F]->(m)-[e:F]->{inner}(b)"),
            format!("(a)-[e:F]->{inner}(m)-[e:F]->(b)"),
            format!("(a)-[e:F]->(m)-[:F]->(n)-[e:F]->{inner}(b)"),
            format!("()-[e:F]->()-[e:F]->{inner}()"),
        ] {
            parts.push((path, "with WHERE e IN es"));
        }
        parts.push((format!("(e)-[e:F]->{inner}(b)"), "cannot also be an edge"));
        parts.push((format!("(a)-[e:F]->{inner}(e)"), "cannot also be a node"));
    }
    for (path, needle) in [
        ("(e)-[e:F]->(b)", "cannot also be an edge"),
        ("(a)-[e:F]->(e)", "cannot also be a node"),
        ("(e)-[:F]->(m)-[e:F]->(b)", "cannot also be an edge"),
        ("(a)-[e:F]->(m)-[:F]->(e)", "cannot also be a node"),
    ] {
        parts.push((path.to_string(), needle));
    }
    for query in [
        "MATCH (e) ((a)-[e:F]->(b)){1,2} (t) DETACH DELETE t",
        "MATCH (s) ((a)-[e:F]->(b)){1} (e) DETACH DELETE s",
        "MATCH (s) WHERE NOT EXISTS { MATCH (s) ((a)-[e:F]->{1,2}(b)){1,2} (e) } DETACH DELETE s",
    ] {
        refused(query, "is bound outside it too");
    }
    for (path, needle) in &parts {
        for outer in ["{1}", "{1,1}", "{1,2}", "{0,2}"] {
            let part = format!("({path}){outer}");
            for query in [
                format!("MATCH (s) {part} (t) RETURN count(*) AS c"),
                format!("MATCH (s) {part} (t) DETACH DELETE s"),
                format!("MATCH (s) OPTIONAL MATCH (s) {part} (t) RETURN count(t) AS c"),
                format!("MATCH (s) RETURN COUNT {{ MATCH (s) {part} (t) }} AS c"),
                format!(
                    "MATCH (s) RETURN VALUE {{ MATCH (s) {part} (t) RETURN count(*) AS n }} AS c"
                ),
                format!("MATCH (s) WHERE EXISTS {{ MATCH (s) {part} (t) }} RETURN count(*) AS c"),
                format!("MATCH (s) WHERE NOT EXISTS {{ MATCH (s) {part} (t) }} DETACH DELETE s"),
            ] {
                refused(&query, needle);
            }
            #[cfg(feature = "sql-pgq")]
            {
                let query =
                    format!("SELECT * FROM GRAPH_TABLE (MATCH {part} COLUMNS (1 AS k)) AS t");
                let error = TWO_ROUTES.open().execute_sql(&query).unwrap_err();
                assert!(error.to_string().contains(needle), "{query}: {error}");
            }
        }
    }
}

/// The way out of that error: a name of its own for the edges of the pattern.
#[test]
fn one_edge_is_looked_up_in_the_list_of_a_repeated_pattern() {
    let db = TWO_ROUTES.open();
    for part in ["(c)-[es:F]->{1,2}(d)", "((c)-[es:F]->(d)){1,2}"] {
        // Each edge is a walk of its own and part of one walk of two
        for query in [
            format!("MATCH (a)-[e:F]->(b) MATCH {part} WHERE e IN es RETURN count(*) AS c"),
            format!("MATCH (a)-[e:F]->(b), {part} WHERE e IN es RETURN count(*) AS c"),
            format!(
                "MATCH (a)-[e:F]->(b) OPTIONAL MATCH {part} WHERE e IN es RETURN count(*) AS c"
            ),
            format!(
                "MATCH (a)-[e:F]->(b) RETURN e NEXT MATCH {part} WHERE e IN es RETURN count(*) AS c"
            ),
        ] {
            assert_eq!(rows(&db, &query), [["8"]], "{query}");
        }
        let each = [["11", "2"], ["12", "2"], ["13", "2"], ["14", "2"]];
        for query in [
            format!(
                "MATCH (a)-[e:F]->(b) RETURN e.k AS k, COUNT {{ MATCH {part} WHERE e IN es }} AS n"
            ),
            format!(
                "MATCH (a)-[e:F]->(b) CALL (e) {{ MATCH {part} WHERE e IN es RETURN count(*) AS n }} \
                 RETURN e.k AS k, n"
            ),
        ] {
            assert_eq!(rows(&db, &query), each, "{query}");
        }
    }
}

/// Two lists of edges of one name are compared in every place, whether either
/// pattern has parentheses, and also where both are there once.
#[test]
fn a_list_of_edges_is_compared_with_another_in_every_place() {
    let db = TWO_ROUTES.open();
    let parts = |start: &str, end: &str| {
        ["{1}", "{1,2}"].map(|quantifier| {
            [
                format!("({start})-[e:F]->{quantifier}({end})"),
                format!("(({start})-[e:F]->({end})){quantifier}"),
            ]
        })
    };
    for (left_most, lefts) in parts("a", "b").into_iter().enumerate() {
        for (right_most, rights) in parts("c", "d").into_iter().enumerate() {
            // Four walks of one edge, and two of two where both have those
            let same = if left_most + right_most == 2 { 6 } else { 4 };
            let kept = if left_most == 1 { 6 } else { 4 };
            for (left, right) in lefts
                .iter()
                .flat_map(|left| rights.iter().map(move |right| (left, right)))
            {
                for (query, count) in [
                    (format!("MATCH {left}, {right} RETURN count(*) AS c"), same),
                    (
                        format!("MATCH {left} MATCH {right} RETURN count(*) AS c"),
                        same,
                    ),
                    (
                        format!("MATCH {left} OPTIONAL MATCH {right} RETURN count(*) AS c"),
                        kept,
                    ),
                    (
                        format!(
                            "MATCH {left} WHERE EXISTS {{ MATCH {right} }} RETURN count(*) AS c"
                        ),
                        same,
                    ),
                    (
                        format!(
                            "MATCH {left} CALL (e) {{ MATCH {right} RETURN c }} RETURN count(*) AS c"
                        ),
                        same,
                    ),
                ] {
                    assert_eq!(rows(&db, &query), [[count.to_string()]], "{query}");
                }
                #[cfg(feature = "sql-pgq")]
                {
                    let query = format!(
                        "SELECT * FROM GRAPH_TABLE (MATCH {left}, {right} COLUMNS (1 AS k)) AS t"
                    );
                    let result = db.execute_sql(&query).unwrap();
                    assert_eq!(result.rows().len(), same, "{query}");
                }
            }
        }
    }
}

/// A list that is not of a pattern, or has another name now, is compared too,
/// in every kind of subquery; a value that is no list of edges is an error.
#[test]
fn a_list_of_edges_without_its_pattern_is_compared_with_a_repeated_edge() {
    let db = TWO_ROUTES.open();
    for part in [
        "((c)-[e:F]->(d)){1}",
        "((c)-[e:F]->(d)){1,1}",
        "((c)-[e:F]->(d)){1,2}",
        "(c)-[e:F]->{1}(d)",
        "(c)-[e:F]->{1,2}(d)",
    ] {
        // Each start gives its rows, and how many of them hold one edge
        for (start, all, single) in [
            ("MATCH ()-[r:F]->() WITH [r] AS e", 4, 4),
            ("MATCH ()-[r:F]->() LET e = [r]", 4, 4),
            ("MATCH ()-[r:F]->() FOR e IN [[r]]", 4, 4),
            ("MATCH ()-[r:F]->() CALL (r) { RETURN [r] AS e }", 4, 4),
            ("MATCH ({k: 2})-[r:F]->() WITH collect_list(r) AS e", 1, 1),
            ("MATCH ()-[r:F]->() RETURN [r] AS e NEXT", 4, 4),
            ("MATCH ()-[q:F]->{1}() RETURN q AS e NEXT", 4, 4),
            ("MATCH ()-[q:F]->{1}() WITH q AS e", 4, 4),
            ("MATCH ((x)-[q:F]->(y)){1} WITH q AS e", 4, 4),
            ("MATCH ()-[q:F]->{1,2}() WITH q AS e", 6, 4),
        ] {
            let same = if part.contains("{1,2}") && start.contains("{1,2}") {
                all
            } else {
                single
            };
            for (rest, count) in [
                (
                    format!("FILTER EXISTS {{ MATCH {part} }} RETURN count(*) AS c"),
                    same,
                ),
                (
                    format!("FILTER NOT EXISTS {{ MATCH {part} }} RETURN count(*) AS c"),
                    all - same,
                ),
                (format!("RETURN sum(COUNT {{ MATCH {part} }}) AS c"), same),
                (
                    format!("RETURN sum(VALUE {{ MATCH {part} RETURN count(*) }}) AS c"),
                    same,
                ),
                (
                    format!(
                        "FILTER EXISTS {{ MATCH (z {{k: 1}}) WHERE EXISTS {{ MATCH {part} }} }} \
                         RETURN count(*) AS c"
                    ),
                    same,
                ),
                (
                    format!("FILTER EXISTS {{ MATCH (z {{k: 1}}), {part} }} RETURN count(*) AS c"),
                    same,
                ),
            ] {
                let query = format!("{start} {rest}");
                assert_eq!(rows(&db, &query), [[count.to_string()]], "{query}");
            }
        }
        let query =
            format!("MATCH (a) LET e = a.k FILTER NOT EXISTS {{ MATCH {part} }} DETACH DELETE a");
        let error = db.execute(&query).expect_err(&query).to_string();
        assert!(
            error.contains("a list of edges is needed"),
            "{query}: {error}"
        );
        // One edge under a new name is one edge still
        for rest in [
            format!("FILTER EXISTS {{ MATCH {part} }} RETURN 1 AS c"),
            format!("RETURN COUNT {{ MATCH {part} }} AS c"),
            format!("RETURN VALUE {{ MATCH {part} RETURN count(*) }} AS c"),
        ] {
            refused(
                &format!("MATCH ()-[q:F]->() WITH q AS e {rest}"),
                "with WHERE e IN es",
            );
        }
    }
    for part in [
        "(c)-[e:F]->{1,2}(d)",
        "(c)-[e:F]->{1}(d)",
        "((c)-[e:F]->(d)){1}",
    ] {
        let query = format!("MATCH ()-[r:F]->() WITH [r] AS e MATCH {part} RETURN count(*) AS c");
        assert_eq!(rows(&db, &query), [["4"]], "{query}");
    }
    // The condition of the part holds beside the comparison, and before a write
    let part = "((c)-[e:F]->(d) WHERE e.k > 11){1}";
    for query in [
        format!(
            "MATCH ()-[r:F]->() WITH [r] AS e FILTER EXISTS {{ MATCH {part} }} RETURN count(*) AS c"
        ),
        format!("MATCH ()-[e:F]->{{1}}() RETURN sum(COUNT {{ MATCH {part} }}) AS c"),
    ] {
        assert_eq!(rows(&db, &query), [["3"]], "{query}");
    }
    db.execute(&format!(
        "MATCH (a)-[r:F]->() WITH a, [r] AS e WHERE NOT EXISTS {{ MATCH {part} }} DETACH DELETE a"
    ))
    .unwrap();
    assert_eq!(
        rows(&db, "MATCH (n) RETURN n.k AS k ORDER BY k"),
        [["2"], ["3"], ["4"]]
    );
}

/// The node beside a repeated pattern is the one of the row around a subquery,
/// whatever the nodes of the pattern are named, how often it is there and
/// where the subquery stands: a write after it takes the right nodes only.
#[test]
fn the_node_beside_a_repeated_pattern_is_that_of_the_row_around_a_subquery() {
    // For each node, the walks that end there and those that start there
    for (quantifier, ends, starts) in [
        ("", [0, 1, 2, 1], [2, 1, 0, 1]),
        ("{1}", [0, 1, 2, 1], [2, 1, 0, 1]),
        ("{1,1}", [0, 1, 2, 1], [2, 1, 0, 1]),
        ("{0,1}", [1, 2, 3, 2], [3, 2, 1, 2]),
        ("{1,2}", [0, 1, 4, 1], [4, 1, 0, 1]),
    ] {
        for (first, last) in [("", ""), ("s", ""), ("", "g"), ("s", "g")] {
            for other in ["", "m"] {
                for (part, walks) in [
                    (
                        format!("({other})(({first})-[:F]->({last})){quantifier}(n)"),
                        ends,
                    ),
                    (
                        format!("(n)(({first})-[:F]->({last})){quantifier}({other})"),
                        starts,
                    ),
                ] {
                    let db = TWO_ROUTES.open();
                    let counts = walks.map(|count| vec![count.to_string()]);
                    let any = walks.map(|count| vec![(count > 0).to_string()]);
                    for (query, expected) in [
                        (format!("RETURN COUNT {{ MATCH {part} }} AS c"), &counts),
                        (
                            format!("RETURN VALUE {{ MATCH {part} RETURN count(*) }} AS c"),
                            &counts,
                        ),
                        (
                            format!("CALL (n) {{ MATCH {part} RETURN count(*) AS c }} RETURN c"),
                            &counts,
                        ),
                        (
                            format!("RETURN COUNT {{ MATCH (z {{k: 1}}), {part} }} AS c"),
                            &counts,
                        ),
                        (format!("RETURN EXISTS {{ MATCH {part} }} AS c"), &any),
                        (
                            format!(
                                "RETURN EXISTS {{ MATCH {part} WHERE EXISTS {{ MATCH () }} }} AS c"
                            ),
                            &any,
                        ),
                    ] {
                        let query = format!("MATCH (n) {query}, n.k AS k ORDER BY k");
                        let found: Vec<_> = in_order(&db, &query)
                            .into_iter()
                            .map(|row| vec![row[0].clone()])
                            .collect();
                        assert_eq!(found, *expected, "{query}");
                    }
                    let query = format!("MATCH (n) OPTIONAL MATCH {part} RETURN count(*) AS c");
                    let all: i32 = walks.iter().map(|count| (*count).max(1)).sum();
                    assert_eq!(rows(&db, &query), [[all.to_string()]], "{query}");

                    for (condition, kept) in [
                        (format!("COUNT {{ MATCH {part} }} > 0"), false),
                        (format!("EXISTS {{ MATCH {part} }}"), false),
                        (format!("EXISTS {{ MATCH {part} }} OR n.k = 9"), false),
                        (format!("NOT EXISTS {{ MATCH {part} }}"), true),
                    ] {
                        let db = TWO_ROUTES.open();
                        let query = format!("MATCH (n) WHERE {condition} DETACH DELETE n");
                        db.execute(&query)
                            .unwrap_or_else(|e| panic!("{query}: {e}"));
                        let left: Vec<_> = (1..=4)
                            .zip(walks)
                            .filter(|(_, count)| (*count > 0) == kept)
                            .map(|(k, _)| vec![k.to_string()])
                            .collect();
                        assert_eq!(
                            rows(&db, "MATCH (n) RETURN n.k AS k ORDER BY k"),
                            left,
                            "{query}"
                        );
                    }
                }
            }
        }
    }
}

/// Of a pattern of two edges, also without a repetition, where the nodes on
/// both sides are one node, which may be the one of the row around a subquery.
#[test]
fn the_nodes_beside_a_longer_pattern_are_those_of_the_row_around_a_subquery() {
    let db = TWO_ROUTES.open();
    // The walks of two edges go from 1 to 3, through 2 and through 4
    for (quantifier, none, once) in [("", 0, 2), ("{1}", 0, 2), ("{0,1}", 1, 2), ("{0,0}", 1, 0)] {
        for last in ["", "g"] {
            let part = format!("(m) (()-[:F]->()-[:F]->({last})){quantifier} (n)");
            for (outer, expected) in [
                ("n", [none, none, none + once, none]),
                ("m", [none + once, none, none, none]),
            ] {
                let query = format!(
                    "MATCH ({outer}) RETURN COUNT {{ MATCH {part} }} AS c, \
                     EXISTS {{ MATCH {part} }} AS e, {outer}.k AS k ORDER BY k"
                );
                let expected: Vec<Vec<String>> = (1..=4)
                    .zip(expected)
                    .map(|(k, count)| {
                        vec![count.to_string(), (count > 0).to_string(), k.to_string()]
                    })
                    .collect();
                assert_eq!(in_order(&db, &query), expected, "{query}");
            }
            let query = format!(
                "MATCH (m), (n) WHERE COUNT {{ MATCH {part} }} > 0 RETURN m.k AS m, n.k AS n"
            );
            let same = (1..=4).map(|k| [k, k]).filter(|_| none > 0);
            let mut expected: Vec<Vec<String>> = same
                .chain((once > 0).then_some([1, 3]))
                .map(|pair| pair.map(|k| k.to_string()).to_vec())
                .collect();
            expected.sort();
            assert_eq!(rows(&db, &query), expected, "{query}");
        }
    }
}

/// Without a quantifier the last node has two names, and either or both may be
/// of the row around a subquery.
#[test]
fn both_names_of_a_node_beside_a_plain_part_may_be_of_the_row_around_a_subquery() {
    let db = TWO_ROUTES.open();
    let part = "() ((s)-[:F]->(g)) (n)";
    for (outer, total) in [
        ("(n)", "4"),
        ("(g)", "4"),
        ("(g), (n)", "4"),
        ("(s), (n)", "4"),
    ] {
        let query = format!("MATCH {outer} RETURN sum(COUNT {{ MATCH {part} }}) AS c");
        assert_eq!(rows(&db, &query), [[total]], "{query}");
        let query = format!("MATCH {outer} MATCH {part} RETURN count(*) AS c");
        assert_eq!(rows(&db, &query), [[total]], "{query}");
    }
    // The names of the rows before it, one for each of two labels, are not known
    let query = format!("CALL grafeo.labels() MATCH {part} RETURN g.k = n.k AS same");
    assert_eq!(rows(&db, &query), vec![vec!["true"]; 8], "{query}");
}

/// The node beside a repeated pattern is the one bound before it, whichever
/// clause gave it and also where some rows have null for it.
#[test]
fn the_node_beside_a_repeated_pattern_is_the_one_bound_before() {
    // Nodes 1 and 3: one walk ends at 3 through each of 2 and 4, none at 1
    for (source, found, kept) in [
        ("MATCH (f) WHERE f.k IN [1, 3]", 2, 1),
        ("CALL { MATCH (f) WHERE f.k IN [1, 3] RETURN f }", 2, 1),
        (
            "CALL { MATCH (f {k: 1}) RETURN f UNION ALL MATCH (f {k: 3}) RETURN f }",
            2,
            1,
        ),
        (
            "CALL { RETURN null AS f UNION ALL MATCH (f {k: 3}) RETURN f }",
            2,
            1,
        ),
        (
            "CALL { MATCH (f {k: 3}) RETURN f UNION ALL RETURN null AS f }",
            2,
            1,
        ),
        (
            "CALL { RETURN null AS f UNION ALL MATCH (f {k: 1}) RETURN f }",
            0,
            2,
        ),
        ("OPTIONAL MATCH (f {k: 9})", 0, 1),
        ("MATCH (n {k: 3}) LET f = n", 2, 0),
        ("MATCH (n {k: 3}) WITH coalesce(null, n) AS f", 2, 0),
        ("MATCH (n {k: 3}) FOR f IN [n, null]", 2, 1),
        ("MATCH (n {k: 3}) RETURN n AS f NEXT", 2, 0),
    ] {
        for (first, last) in [("", ""), ("s", ""), ("", "g"), ("s", "g")] {
            for quantifier in ["", "{1}", "{1,1}"] {
                for part in [
                    format!("(a) (({first})-[:F]->({last})){quantifier} (f)"),
                    format!("(f) (({first})<-[:F]-({last})){quantifier} (a)"),
                ] {
                    let db = TWO_ROUTES.open();
                    for (clause, count) in [
                        (format!("MATCH {part}"), found),
                        (format!("MATCH (z {{k: 1}}), {part}"), found),
                        (format!("OPTIONAL MATCH {part}"), found + kept),
                    ] {
                        let query = format!("{source} {clause} RETURN count(*) AS c");
                        assert_eq!(rows(&db, &query), [[count.to_string()]], "{query}");
                    }
                    let query = format!("{source} OPTIONAL MATCH {part} DETACH DELETE a");
                    db.execute(&query)
                        .unwrap_or_else(|e| panic!("{query}: {e}"));
                    let left: &[[&str; 1]] = if found > 0 {
                        &[["1"], ["3"]]
                    } else {
                        &[["1"], ["2"], ["3"], ["4"]]
                    };
                    assert_eq!(rows(&db, "MATCH (n) RETURN n.k AS k"), left, "{query}");
                }
            }
        }
    }
}

/// A list of edges bound before is the walk of a Cypher `[rs*n]`, also where
/// the walk has one edge.
#[cfg(feature = "cypher")]
#[test]
fn a_list_bound_before_is_the_walk_of_a_cypher_pattern() {
    let db = TWO_ROUTES.open();
    let cypher = |query: &str| {
        let result = db
            .execute_cypher(query)
            .unwrap_or_else(|e| panic!("{query}: {e}"));
        let mut rows: Vec<Vec<String>> = result
            .rows()
            .iter()
            .map(|row| row.iter().map(text).collect())
            .collect();
        rows.sort();
        rows
    };
    let one = "MATCH (a)-[r:F]->() WITH a, [r] AS rs";
    let two = "MATCH (a)-[r:F]->()-[s:F]->() WITH a, [r, s] AS rs";
    let each_edge = [["1", "2"], ["1", "4"], ["2", "3"], ["4", "3"]];
    for clause in ["MATCH", "OPTIONAL MATCH"] {
        for stars in ["*1", "*1..1", "*0..1", "*1..2", "*"] {
            let query = format!("{one} {clause} (a)-[rs{stars}]->(b) RETURN a.k, b.k");
            assert_eq!(cypher(&query), each_edge, "{query}");
        }
        let query = format!("{two} {clause} (a)-[rs*2]->(b) RETURN a.k, b.k");
        assert_eq!(cypher(&query), [["1", "3"], ["1", "3"]], "{query}");
    }
    // A list that is longer than the walk, or holds no edge, matches nothing
    let other = "MATCH (a)-[r:F]->() WITH a, [1] AS rs";
    for before in [two, other] {
        let query = format!("{before} MATCH (a)-[rs*1]->(b) RETURN a.k, b.k");
        assert!(cypher(&query).is_empty(), "{query}");
    }
    let query = format!("{two} OPTIONAL MATCH (a)-[rs*1]->(b) RETURN b.k");
    assert_eq!(cypher(&query), vec![["null"]; 2], "{query}");
    for query in [
        format!("{one} MATCH (a)-[rs]->(b) RETURN b.k"),
        format!("{other} OPTIONAL MATCH (a)-[rs*1]->(b) RETURN b.k"),
    ] {
        let error = db.execute_cypher(&query).unwrap_err().to_string();
        assert!(
            error.contains("so it cannot be an edge"),
            "{query}: {error}"
        );
    }
}

/// Edges that have to differ still do when nothing reads their names.
#[test]
fn unread_names_of_edges_keep_them_different() {
    let db = TWO_ROUTES.open();
    let pairs = |mode: &str, e: &str, f: &str| {
        let query =
            format!("MATCH {mode}(a)-[{e}:F]->{{1,2}}(b), (c)-[{f}:F]->(d) RETURN count(*) AS c");
        rows(&db, &query)
    };
    for (e, f) in [("e", "f"), ("", "f"), ("e", ""), ("", "")] {
        assert_eq!(pairs("", e, f), [["24"]], "{e} {f}");
        assert_eq!(pairs("DIFFERENT EDGES ", e, f), [["16"]], "{e} {f}");
    }
    // Two edges, there and back: a walk of three takes one of them twice
    let db = Graph {
        name: "there and back",
        nodes: &[(1, true), (2, true)],
        edges: &[(0, 1), (1, 0)],
    }
    .open();
    let walks = "MATCH (a)-[e:F]->{1,2}(b)-[f:F]->(c) RETURN count(*) AS c";
    assert_eq!(rows(&db, walks), [["4"]], "{walks}");
    #[cfg(feature = "cypher")]
    for (e, f) in [("e", "f"), ("", "f"), ("e", ""), ("", "")] {
        let query = format!("MATCH (a)-[{e}:F*1..2]->(b)-[{f}:F]->(c) RETURN count(*) AS c");
        let result = db.execute_cypher(&query).unwrap();
        assert_eq!(text(&result.rows()[0][0]), "2", "{query}");
    }
}

/// The plan of `query`, with every name that starts with `_` as one.
fn plan(db: &GrafeoDB, query: &str) -> String {
    let lines = in_order(db, &format!("EXPLAIN {query}"));
    let mut plan = String::new();
    let mut made_up = false;
    let mut before = ' ';
    for c in lines[0][0].chars() {
        let in_name = c.is_alphanumeric() || c == '_';
        if c == '_' && !(before.is_alphanumeric() || before == '_') {
            made_up = true;
            plan.push('_');
        } else if !(made_up && in_name) {
            made_up = false;
            plan.push(c);
        }
        before = c;
    }
    plan
}

/// Names that nothing reads leave the plan of the same pattern without them:
/// no list is built, and the search of the end nodes runs where it did.
#[test]
fn a_list_that_nothing_reads_is_not_built() {
    let db = TWO_ROUTES.open();
    for part in [
        ("((_x)-[_e:F]->(_y))", "(()-[:F]->())"),
        ("((_x)-[_e:F]->(_m)-[_f:F]->(_y))", "(()-[:F]->()-[:F]->())"),
    ] {
        for shape in [
            "MATCH (s) PART{1,3} (t) RETURN DISTINCT t.k AS k",
            "MATCH (s) PART{1,3} (t) RETURN count(*) AS c",
            "MATCH (s) PART{1,3} (t) RETURN t.k AS k",
            "MATCH (n:N) WHERE EXISTS { MATCH (n) PART{1,3} (t:P) } RETURN n.k AS k",
            "MATCH (n:N) WHERE NOT EXISTS { MATCH (n) PART{1,3} (t:P) } RETURN n.k AS k",
            "MATCH (n:N) RETURN COUNT { MATCH (n) PART{1,3} (t) } AS c",
            "MATCH (n:N) CALL (n) { MATCH (n) PART{1,3} (t) RETURN t.k AS k } RETURN k",
            "MATCH (n:N) OPTIONAL MATCH (n) PART{1,3} (t) RETURN n.k AS k, t.k AS t",
            // Beside a condition on the edges of the path, which the search may check
            "MATCH p = (s) PART{1,3} (t) WHERE all(h IN edges(p) WHERE h.k > 11) RETURN t.k AS k",
            "MATCH (n:N) WHERE EXISTS { MATCH p = (n) PART{1,3} (t) \
             WHERE all(h IN edges(p) WHERE h.k > 11) } RETURN n.k AS k",
            "MATCH (n:N) RETURN COUNT { MATCH p = (n) PART{1,3} (t) \
             WHERE all(h IN edges(p) WHERE h.k > 11) } AS c",
        ] {
            let named = shape.replace("PART", part.0);
            let unnamed = shape.replace("PART", part.1);
            assert_eq!(rows(&db, &named), rows(&db, &unnamed), "{named}");
            assert_eq!(plan(&db, &named), plan(&db, &unnamed), "{named}");
        }
        // A write without a RETURN gives back no column, so it reads none of them either
        for write in [
            "DETACH DELETE t",
            "SET t.v = 9",
            "INSERT (:N {k: t.k + 10})",
        ] {
            let query = |part: &str| format!("MATCH (s {{k: 1}}) {part}{{1,3}} (t) {write}");
            let (named, unnamed) = (query(part.0), query(part.1));
            assert_eq!(plan(&db, &named), plan(&db, &unnamed), "{named}");
            let [left, expected] = [&named, &unnamed].map(|query| {
                let db = TWO_ROUTES.open();
                db.execute(query).unwrap_or_else(|e| panic!("{query}: {e}"));
                store(&db)
            });
            assert_eq!(left, expected, "{named}");
            assert_ne!(left, store(&db), "{named}");
        }
    }
    let search = "MATCH (s {k: 1}) ((_x)-[_e:F]->(_y)){1,3} (t) RETURN DISTINCT t.k AS k";
    assert!(plan(&db, search).contains("[reachability"), "{search}");
    let short = "MATCH (s {k: 1})-[_e:F]->{1,3}(t) RETURN DISTINCT t.k AS k";
    assert!(plan(&db, short).contains("[reachability"), "{short}");
    // One that is read is built
    let read =
        "MATCH (s {k: 1}) ((_x)-[_e:F]->(_y)){1,3} (t) RETURN DISTINCT t.k AS k, size(_x) AS n";
    assert!(!plan(&db, read).contains("[reachability"), "{read}");
}

/// The condition of a part binds the part's names itself, so it reads none of their lists.
#[test]
fn a_list_that_only_the_condition_of_its_part_names_is_not_built() {
    let db = TWO_ROUTES.open();
    let two = [
        "((_a)-[_e:F]->(m)-[_f:F]->(_b) WHERE m.k > 2)",
        "(()-[:F]->(m)-[:F]->() WHERE m.k > 2)",
    ];
    let one = [
        "((_a)-[_e:F]->(m) WHERE m.k > 2)",
        "(()-[:F]->(m) WHERE m.k > 2)",
    ];
    // Rows, the lengths of `m` together, and the rows whose `m` has the last node, k = 4
    for ([named, unnamed], times, count, sizes, with_last) in [
        (two, "{1}", "1", "1", "1"),
        (two, "{1,2}", "1", "1", "1"),
        (one, "{1}", "3", "3", "1"),
        (one, "{1,2}", "4", "5", "2"),
    ] {
        let query = format!("MATCH {named}{times} RETURN count(*) AS c");
        assert_eq!(rows(&db, &query), [[count]], "{query}");
        let of_named = plan(&db, &query);
        assert!(!of_named.contains(" AS m"), "{query}: {of_named}");
        let query = format!("MATCH {unnamed}{times} RETURN count(*) AS c");
        assert_eq!(rows(&db, &query), [[count]], "{query}");
        // The constant in place of the lists has the first one's name
        let of_unnamed = plan(&db, &query).replace("true AS m", "true AS _");
        assert_eq!(of_named, of_unnamed, "{query}");

        // One that is read is built, also where the reader binds the same name
        let query = format!("MATCH {named}{times} RETURN sum(size(m)) AS n");
        assert_eq!(rows(&db, &query), [[sizes]], "{query}");
        for any in ["any(x IN m WHERE x.k = 4)", "any(m IN m WHERE m.k = 4)"] {
            let query = format!("MATCH {named}{times} WHERE {any} RETURN count(*) AS c");
            assert_eq!(rows(&db, &query), [[with_last]], "{query}");
            assert!(plan(&db, &query).contains(" AS m"), "{query}");
        }
    }
    // A condition that reads only the row, and one that reads nothing
    for (condition, count) in [
        ("s.k = 1", "2"),
        ("s.k = 2", "0"),
        ("true", "2"),
        ("false", "0"),
    ] {
        for times in ["{1}", "{1,2}"] {
            let query = format!(
                "MATCH (s {{k: 1}}) RETURN COUNT {{ MATCH ((a)-[:F]->(m)-[:F]->(b) WHERE {condition}){times} }} AS c"
            );
            assert_eq!(rows(&db, &query), [[count]], "{query}");
        }
    }
}

/// The condition of a part that may raise sees only what matches the whole part: not the last
/// node of the chain (k = 4), which has no edge to go on. No list is built for it either. A
/// null, or a list with one, is not true, wherever the condition stands.
#[test]
fn a_condition_that_may_raise_sees_no_row_its_part_drops() {
    let db = chain();
    for (condition, count) in [
        ("10 / (4 - m.k) > 4", "2"),
        ("10 / (4 - a.k) > 0", "2"),
        ("10 / (m.k - 1) > 0", "2"),
        ("10 / (b.k - 1) > 2", "2"),
        ("m.k > 1 AND 10 / (4 - m.k) > 4", "2"),
        ("NOT (10 / (4 - m.k) > 5)", "1"),
        ("size(m.missing) > 0", "0"),
        ("m.k IN null", "0"),
        ("m.k IN [2, null]", "1"),
        ("NOT (m.k IN [2, null])", "0"),
        ("m.k > null", "0"),
    ] {
        for times in ["{1}", "{1,2}"] {
            let part = format!("((a)-[:R]->(m)-[:R]->(b) WHERE {condition}){times}");
            for query in [
                format!("MATCH {part} RETURN count(*) AS c"),
                format!("MATCH (x) {part} (y) RETURN count(*) AS c"),
                format!("MATCH (x:P {{k: 3}}) RETURN COUNT {{ MATCH {part} }} AS c"),
            ] {
                assert_eq!(rows(&db, &query), [[count]], "{query}");
            }
            let query = format!("MATCH {part} RETURN count(*) AS c");
            let plan = plan(&db, &query);
            assert!(!plan.contains(" AS m"), "{query}: {plan}");
        }
    }
    // The own condition of an edge: the last edge (w = 3) goes to the last node
    for (edge, once, twice) in [
        // Without the first edge, each of the three is the second one
        ("-[e:R WHERE 10 / (3 - e.w) > 0]->?", "5", "9"),
        ("-[e:R WHERE 10 / (3 - e.w) > 0]->{1,1}", "2", "2"),
        ("-[e:R WHERE 10 / (3 - e.w) > 0]->", "2", "2"),
    ] {
        for (times, count) in [("{1}", once), ("{1,2}", twice)] {
            let query = format!("MATCH ((a){edge}(m)-[:R]->(b)){times} RETURN count(*) AS c");
            assert_eq!(rows(&db, &query), [[count]], "{query}");
        }
    }
    // SQL/PGQ does not compare a number with a text, here of a node without an edge
    #[cfg(feature = "sql-pgq")]
    {
        let db = GrafeoDB::new_in_memory();
        db.execute(
            "INSERT (a:P {k: 1})-[:R]->(:P {k: 2})-[:R]->(:P {k: 3}), (a)-[:R]->(:P {k: 'x'})",
        )
        .unwrap();
        let query = "SELECT * FROM GRAPH_TABLE (MATCH ((a)-[:R]->(m)-[:R]->(b) WHERE m.k > 1){1} COLUMNS (1 AS n))";
        let result = db.session().execute_sql(query).unwrap();
        assert_eq!(result.rows().len(), 1);
    }
}

/// So does the condition of a pattern in parentheses without a quantifier, also beside one that
/// cannot raise, which still goes to the node it reads, and beside a subquery.
#[test]
fn a_condition_that_may_raise_sees_no_row_its_parentheses_drop() {
    let db = chain();
    // The same chain, but the node with k = 4 has the second edge
    let raises = GrafeoDB::new_in_memory();
    raises
        .execute("INSERT (:P {k: 1})-[:R {w: 1}]->(:P {k: 4})-[:R {w: 2}]->(:P {k: 3})")
        .unwrap();
    let division = "10 / (4 - m.k) > 4";
    let part = |condition: &str| format!("((a)-[:R]->(m)-[:R]->(b) WHERE {condition})");
    let of_m = part(division);
    for (query, count) in [
        (format!("MATCH {of_m} RETURN count(*)"), "2"),
        (format!("MATCH p = {of_m} RETURN count(*)"), "2"),
        (format!("MATCH (s) {of_m} (t) RETURN count(*)"), "2"),
        (
            format!("MATCH (x:P) RETURN sum(COUNT {{ MATCH {of_m} WHERE a.k = x.k }})"),
            "2",
        ),
        (
            format!("MATCH (a:P) WHERE EXISTS {{ MATCH {of_m} }} RETURN count(*)"),
            "2",
        ),
        (
            format!("MATCH (a:P) OPTIONAL MATCH {of_m} RETURN count(b)"),
            "2",
        ),
        (
            format!(
                "MATCH {} RETURN count(*)",
                part(&format!("a.k = 1 AND {division}"))
            ),
            "1",
        ),
        (
            format!(
                "MATCH {} RETURN count(*)",
                part(&format!("{division} AND a.k = 1"))
            ),
            "1",
        ),
        (
            format!(
                "MATCH {} RETURN count(*)",
                part(&format!("{division} OR a.k = 9"))
            ),
            "2",
        ),
        (
            format!(
                "MATCH {} RETURN count(*)",
                part(&format!("{division} AND EXISTS {{ MATCH (m)-[:R]->(b) }}"))
            ),
            "2",
        ),
        (
            format!(
                "MATCH {} RETURN count(*)",
                part(&format!("EXISTS {{ MATCH (m)-[:R]->(b) }} AND {division}"))
            ),
            "2",
        ),
    ] {
        assert_eq!(rows(&db, &query), [[count]], "{query}");
        let error = raises.execute(&query).unwrap_err().to_string();
        assert!(error.contains("division by zero"), "{query}: {error}");
    }
    // One edge, with a quantifier of its own or not: the last node has none
    for (edge, condition, count) in [
        ("-[:R]->", "10 / (4 - a.k) > 2", "3"),
        ("-[r:R]->", "10 / (4 - a.k) > r.w", "3"),
        ("-[:R]->{1}", "10 / (4 - a.k) > 2", "3"),
        ("-[r:R]->{1}", "10 / (4 - a.k) > 2", "3"),
        ("-[r:R]->{1}", "r.w > 0 AND 10 / (4 - a.k) > 2", "3"),
        ("-[r:R]->{1}", "10 / (4 - a.k) > 2 AND r.w > 0", "3"),
        (
            "-[r:R]->{1}",
            "EXISTS { MATCH (a)-[r]->() } AND 10 / (4 - a.k) > 2",
            "3",
        ),
        (
            "-[r:R]->{1}",
            "10 / (4 - a.k) > r.w AND EXISTS { MATCH (a)-[r]->() }",
            "3",
        ),
        ("-[r:R]->{1,2}", "10 / (4 - a.k) > 2", "5"),
        ("-[r:R]->{1,2}", "10 / (4 - a.k) > 2 AND size(r) = 1", "3"),
    ] {
        let query = format!("MATCH ((a){edge}(b) WHERE {condition}) RETURN count(*)");
        assert_eq!(rows(&db, &query), [[count]], "{query}");
    }
    // Nor does it when nothing it reads is bound in the parentheses, or an end has no name
    for (query, count) in [
        (
            "MATCH (a:P), (b:P) MATCH ((a)-[:R]->(m)-[:R]->(b) WHERE 10 / (a.k - b.k) < 0) RETURN count(*)",
            "2",
        ),
        (
            "MATCH (a:P), (b:P) MATCH ((a)-[:R]->(b) WHERE 10 / (a.k - b.k) < 0) RETURN count(*)",
            "3",
        ),
        (
            "MATCH (b:P) MATCH ((a)-[:R]->(m)-[:R]->(b) WHERE 10 / (4 - m.k) > 4) RETURN count(*)",
            "2",
        ),
        (
            "MATCH ((a)-[:R]->(m)-[:R]->() WHERE 10 / (4 - m.k) > 4) RETURN count(*)",
            "2",
        ),
        (
            "MATCH ((a)-[r:R]->{1}(b {k: 3}) WHERE 10 / (r.w - 1) > 0) RETURN count(*)",
            "1",
        ),
        (
            "MATCH (b:P {k: 3}) MATCH ((a)-[r:R]->{1}(b) WHERE 10 / (r.w - 1) > 0) RETURN count(*)",
            "1",
        ),
        (
            "MATCH ((a)-[r:R]->{1}(b:Q) WHERE 10 / (r.w - 1) > 0) RETURN count(*)",
            "0",
        ),
        (
            "MATCH (s) ((a)-[r:R]->{1}(b) WHERE 10 / (r.w - 1) > 0) (t {k: 3}) RETURN count(*)",
            "1",
        ),
        (
            "MATCH (s) ((a)-[r:R]->(b) WHERE 10 / (r.w - 1) > 0) (t WHERE t.k > 2) RETURN count(*)",
            "2",
        ),
        (
            "MATCH (s) ((a)-[:R]->(b) WHERE s.k > 1 AND t.k > 3) (t) RETURN count(*)",
            "1",
        ),
        (
            "MATCH ((a)-[r:R]->(b:Q) WHERE 10 / (r.w - 1) > 0) RETURN count(*)",
            "0",
        ),
        (
            "MATCH ((a)-[r:R]->{1}(b {k: 3}) WHERE r.w > 0 AND 10 / (r.w - 1) > a.k) RETURN count(*)",
            "1",
        ),
        (
            "MATCH ((a)-[:R]->(m)-[:R]->(b) WHERE a <> b AND 10 / (4 - m.k) > 4) MATCH (b)-[:R]->(c) RETURN count(*)",
            "1",
        ),
    ] {
        assert_eq!(rows(&db, query), [[count]], "{query}");
    }
    // One that is kept raises, and what is no truth value keeps nothing
    let kept = "MATCH ((a)-[r:R]->{1}(b) WHERE 10 / (r.w - 1) > 0) RETURN count(*)";
    let error = db.execute(kept).unwrap_err().to_string();
    assert!(error.contains("division by zero"), "{error}");
    for condition in ["a.k + 1", "a.none / 2 > 1"] {
        let query = format!("MATCH {} RETURN count(*)", part(condition));
        assert_eq!(rows(&db, &query), [["0"]], "{query}");
    }
    // Behind an OPTIONAL MATCH a node keeps its row, with nulls, where the pattern drops it
    for (pattern, read, found) in [
        (
            "((x)-[:R]->(m)-[:R]->(b) WHERE 10 / (4 - m.k) > x.k + 4)",
            "b",
            ["4", "1"],
        ),
        (
            "((x)-[:R]->(m)-[:R]->(b) WHERE 10 / (4 - m.k) > x.k)",
            "b",
            ["4", "2"],
        ),
        (
            "(x) ((a)-[:R]->(m)-[:R]->(b) WHERE 10 / (4 - m.k) > x.k){1,2}",
            "size(b)",
            ["4", "2"],
        ),
        (
            "((x)-[r:R]->{1,2}(b) WHERE 10 / (4 - x.k) > size(r))",
            "b",
            ["6", "5"],
        ),
    ] {
        let query = format!("MATCH (x:P) OPTIONAL MATCH {pattern} RETURN count(*), count({read})");
        assert_eq!(rows(&db, &query), [found], "{query}");
    }
    // What cannot raise is asked of its node, before the edges
    let query = format!(
        "MATCH {} RETURN count(*)",
        part(&format!("a.k = 1 AND {division}"))
    );
    let plan = plan(&db, &query);
    let (first, second) = (
        plan.rfind("Expand").unwrap(),
        plan.rfind("(a.k Eq 1)").unwrap(),
    );
    assert!(first < second, "{query}: {plan}");
    #[cfg(feature = "sql-pgq")]
    {
        let query = format!("SELECT * FROM GRAPH_TABLE (MATCH {of_m} COLUMNS (a.k AS k))");
        assert_eq!(db.session().execute_sql(&query).unwrap().rows().len(), 2);
        assert!(raises.session().execute_sql(&query).is_err());
    }
}

/// The own `WHERE` of an element inside parentheses that have a `WHERE` too sees no row that the
/// rest of the pattern drops, and keeps its names and its place in the plan.
#[test]
fn the_own_where_of_an_element_sees_no_row_its_parentheses_drop() {
    let db = chain();
    let raises = GrafeoDB::new_in_memory();
    raises
        .execute("INSERT (:P {k: 1})-[:R {w: 3}]->(:P {k: 4})-[:R {w: 2}]->(:P {k: 3})")
        .unwrap();
    let part = |m: &str, e: &str, condition: &str| {
        format!("((a)-[e:R {e}]->(m {m})-[:R]->(b) WHERE {condition})")
    };
    for (pattern, count) in [
        (part("WHERE 10 / (4 - m.k) > 4", "", "a.k > 0"), "2"),
        (part("", "WHERE 10 / (3 - e.w) > 0", "a.k > 0"), "2"),
        (
            part("WHERE 10 / (4 - m.k) > 4", "WHERE e.w > 1", "true"),
            "1",
        ),
        (
            part("WHERE 10 / (4 - m.k) > 4", "", "a.k > 1 OR a.k < 0"),
            "1",
        ),
        (part("WHERE b.k = 3", "", "a.k > 0"), "1"),
        // The outer condition drops the row that the own one would fail on
        (part("WHERE 10 / (m.k - 2) > 0", "", "a.k > 1"), "1"),
        (part("", "WHERE 10 / (e.w - 1) > 0", "a.k > 1"), "1"),
        (part("WHERE 10 / (b.k - 4) < 0", "", "b.k = 3"), "1"),
        (part("WHERE 10 / (m.k - 2) > 0", "", "a.k IN [2, 3]"), "1"),
        (part("WHERE 10 / (m.k - 2) > 0", "", "a.k + 0 > 1"), "1"),
        (
            part("", "", "a.k > 1").replace("(a)", "(a WHERE 10 / (a.k - 1) > 0)"),
            "1",
        ),
        // Over one edge it is asked first, but not where the outer one reads only the edge
        (
            "((a WHERE a.k > 1)-[e:R]->(b) WHERE 10 / (a.k - 1) > 5)".to_string(),
            "1",
        ),
        (
            "((a)-[e:R]->(b WHERE 10 / (b.k - 2) > 0) WHERE e.w > 1)".to_string(),
            "2",
        ),
        (
            "((a)-[e:R]->{1}(b WHERE 10 / (b.k - 2) > 0) WHERE e.w > 1)".to_string(),
            "2",
        ),
        (
            "((a)-[e:R WHERE e.w < 3]->(b WHERE 10 / (b.k - 2) > 0) WHERE e.w > 1)".to_string(),
            "1",
        ),
        (
            "((a)-[e:R]->(b WHERE 10 / (b.k - 2) > 0) WHERE e.none + 0 > 1)".to_string(),
            "0",
        ),
        (
            "((a)-[e:R]->{1}(b WHERE 10 / (b.k - 2) > 0) WHERE e.none + 0 > 1)".to_string(),
            "0",
        ),
        (
            "((b WHERE b.k > 1)<-[e:R]-(a WHERE 10 / (a.k - 3) < 0) WHERE e.w < 2)".to_string(),
            "1",
        ),
    ] {
        let query = format!("MATCH {pattern} RETURN count(*)");
        assert_eq!(rows(&db, &query), [[count]], "{query}");
        #[cfg(feature = "sql-pgq")]
        {
            let query = format!("SELECT * FROM GRAPH_TABLE (MATCH {pattern} COLUMNS (a.k AS k))");
            let found = db.session().execute_sql(&query).unwrap().rows().len();
            assert_eq!(found.to_string(), count, "{query}");
        }
    }
    for own in [
        ("WHERE 10 / (4 - m.k) > 4", ""),
        ("", "WHERE 10 / (3 - e.w) > 0"),
    ] {
        let query = format!("MATCH {} RETURN count(*)", part(own.0, own.1, "a.k > 0"));
        let error = raises.execute(&query).unwrap_err().to_string();
        assert!(error.contains("division by zero"), "{query}: {error}");
    }
    // A name that nothing binds is an error, and what cannot raise has the plan it has outside
    let unknown = format!(
        "MATCH {} RETURN count(*)",
        part("WHERE zed.k = 1", "", "a.k > 0")
    );
    let error = db.execute(&unknown).unwrap_err().to_string();
    assert!(error.contains("zed"), "{error}");
    db.create_property_index("k").unwrap();
    let own = format!(
        "MATCH {} RETURN count(*)",
        part("WHERE m.k = 2", "", "a.k > 0")
    );
    let outside = format!(
        "MATCH {} RETURN count(*)",
        part("", "", "m.k = 2 AND a.k > 0")
    );
    assert_eq!(plan(&db, &own), plan(&db, &outside));
    assert_eq!(rows(&db, &own), [["1"]]);
}

/// In SQL/PGQ a comparison of two kinds is an error, and a condition written before it, or on an
/// element, still keeps it from the rows it would fail on.
#[cfg(feature = "sql-pgq")]
#[test]
fn a_comparison_in_parentheses_waits_for_the_conditions_that_guard_it() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:P {k: 'x', t: '', n: 1})-[:R]->(:P {k: 2, t: 'ab', n: 2})-[:R]->(:P {k: 3, t: 'ab', n: 3})",
    )
    .unwrap();
    let ask = |part: &str| {
        db.session().execute_sql(&format!(
            "SELECT * FROM GRAPH_TABLE (MATCH {part} COLUMNS (a.n AS n))"
        ))
    };
    for part in [
        "((a)-[:R]->(b) WHERE size(a.t) > 0 AND a.k > 1)",
        "((a)-[:R]->(b) WHERE a.n + 0 > 1 AND a.k > 1)",
        "((a WHERE a.n + 0 > 1)-[:R]->(b) WHERE a.k > 1)",
        "((a)-[:R]->(b WHERE b.n + 0 > 2) WHERE a.k > 1)",
    ] {
        assert_eq!(ask(part).unwrap().rows().len(), 1, "{part}");
    }
    for part in [
        "((a)-[:R]->(b) WHERE a.k > 1)",
        "((a)-[:R]->(b) WHERE a.k > 1 AND a.n + 0 > 1)",
    ] {
        let error = ask(part).unwrap_err().to_string();
        assert!(error.contains("not comparable"), "{part}: {error}");
    }
    db.execute("INSERT (:Q {k: 1, n: 1})-[:S]->(:Q {k: 'x'}), (:Q {k: 2, n: 2})-[:S]->(:Q {k: 7})")
        .unwrap();
    for part in [
        "((a)-[:S]->(m) WHERE a.k > 1 AND m.k > 5)",
        "((a)-[:S]->(m) WHERE 10 / a.k > 0 AND a.k > 1 AND m.k > 5)",
    ] {
        assert_eq!(ask(part).unwrap().rows().len(), 1, "{part}");
    }
}

/// A chain of four nodes, `k` 1 to 4, whose edges have `w` 1 to 3.
fn chain() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {k: 1})-[:R {w: 1}]->(b:P {k: 2})-[:R {w: 2}]->(c:P {k: 3})-[:R {w: 3}]->(d:P {k: 4})",
    )
    .unwrap();
    db
}

/// How many walks of `outer` repetitions, each of which goes from one node to one of `steps`,
/// start at each node of [`chain`].
fn walks_from(steps: &[(i64, i64)], outer: (usize, usize)) -> [usize; 4] {
    [1, 2, 3, 4].map(|start| {
        let mut ends = vec![start];
        let mut total = 0;
        for repetition in 0..=outer.1 {
            if repetition >= outer.0 {
                total += ends.len();
            }
            ends = ends
                .iter()
                .flat_map(|end| steps.iter().filter(move |(from, _)| from == end))
                .map(|(_, to)| *to)
                .collect();
        }
        total
    })
}

/// The `WHERE` of an edge with a quantifier of its own, in a part that repeats or not, holds for
/// each edge it has in a repetition, and for none where it has none.
#[test]
fn the_condition_of_an_edge_with_a_quantifier_inside_a_part_holds_for_each_of_its_edges() {
    type Condition = (&'static str, fn(i64, i64, i64) -> bool);
    let conditions: [Condition; 5] = [
        ("r.w > 1", |w, _, _| w > 1),
        ("r.w <= a.k", |w, a, _| w <= a),
        ("r.w + 1 < b.k", |w, _, b| w + 1 < b),
        ("a.k > 1", |_, a, _| a > 1),
        ("r.w > 1 OR r.missing = 1", |w, _, _| w > 1),
    ];
    for (inner, hops) in [
        ("->{1}", (1, 1)),
        ("->{1,2}", (1, 2)),
        ("->{2}", (2, 2)),
        ("->{0,2}", (0, 2)),
        ("->?", (0, 1)),
    ] {
        for (outer, repetitions) in [
            ("", (1, 1)),
            ("{1}", (1, 1)),
            ("{1,2}", (1, 2)),
            ("{2}", (2, 2)),
            ("{0,1}", (0, 1)),
        ] {
            for (condition, holds) in conditions {
                // A plain edge before it, or one after it
                for (before, after) in [(0, 0), (0, 1), (1, 0)] {
                    let mut steps = Vec::new();
                    for a in 1..=4 {
                        let from = a + before;
                        for to in (from + hops.0)..=(from + hops.1) {
                            let b = to + after;
                            if b <= 4 && (from..to).all(|w| holds(w, a, b)) {
                                steps.push((a, b));
                            }
                        }
                    }
                    let walks = walks_from(&steps, repetitions);
                    let first = if before > 0 { "(a)-[:R]->()" } else { "(a)" };
                    let last = if after > 0 { "()-[:R]->(b)" } else { "(b)" };
                    // Without its name where the condition does not read it
                    let edge = if condition.contains("r.") { "r" } else { "" };
                    let part =
                        format!("({first}-[{edge}:R WHERE {condition}]{inner}{last}){outer}");

                    let db = chain();
                    let query = format!("MATCH {part} RETURN count(*) AS c");
                    let total: usize = walks.iter().sum();
                    assert_eq!(rows(&db, &query), [[total.to_string()]], "{query}");
                    let query = format!(
                        "MATCH (n) RETURN n.k AS k, COUNT {{ MATCH (n) {part} () }} AS c, \
                         EXISTS {{ MATCH (n) {part} () }} AS e ORDER BY k"
                    );
                    let expected: Vec<Vec<String>> = (1..=4)
                        .zip(walks)
                        .map(|(k, count)| {
                            vec![k.to_string(), count.to_string(), (count > 0).to_string()]
                        })
                        .collect();
                    assert_eq!(in_order(&db, &query), expected, "{query}");
                    let query = format!(
                        "MATCH (n) WHERE NOT EXISTS {{ MATCH (n) {part} () }} DETACH DELETE n"
                    );
                    db.execute(&query)
                        .unwrap_or_else(|e| panic!("{query}: {e}"));
                    let left: Vec<Vec<String>> = (1..=4)
                        .zip(walks)
                        .filter(|(_, count)| *count > 0)
                        .map(|(k, _)| vec![k.to_string()])
                        .collect();
                    assert_eq!(
                        rows(&db, "MATCH (n) RETURN n.k AS k ORDER BY k"),
                        left,
                        "{query}"
                    );
                }
            }
        }
    }
}

/// Also of an edge that may go either way.
#[test]
fn the_condition_of_an_undirected_edge_with_a_quantifier_inside_a_part_holds_for_each_of_its_edges()
{
    let db = chain();
    // Edges 2 and 3 either way, and no edge
    let one = [(2, 3), (3, 2), (3, 4), (4, 3)];
    let none = (1..=4).map(|k| (k, k));
    let up_to_one: Vec<_> = one.into_iter().chain(none).collect();
    for (inner, steps) in [("{1}", &one[..]), ("{0,1}", &up_to_one), ("?", &up_to_one)] {
        for (outer, repetitions) in [("{1}", (1, 1)), ("{1,2}", (1, 2)), ("{0,1}", (0, 1))] {
            let query =
                format!("MATCH (()-[g:R WHERE g.w > 1]-{inner}()){outer} RETURN count(*) AS c");
            let walks: usize = walks_from(steps, repetitions).iter().sum();
            assert_eq!(rows(&db, &query), [[walks.to_string()]], "{query}");
        }
    }
}

/// It may read what stands before the part and beside it, and hold a subquery.
#[test]
fn the_condition_of_an_edge_with_a_quantifier_inside_a_part_reads_the_rows_around_it() {
    let db = chain();
    db.execute("MATCH (d {k: 4}) REMOVE d:P SET d:C").unwrap();
    for more in ["{1}", "{1,2}"] {
        for (query, expected) in [
            (
                format!(
                    "MATCH (o {{k: 1}}) MATCH ((a)-[r:R WHERE r.w > o.k]->{{1,2}}(b)){more} RETURN count(*) AS c"
                ),
                if more == "{1}" { 3 } else { 4 },
            ),
            (
                format!(
                    "MATCH (s)((a)-[r:R WHERE r.w > s.k]->{{1,2}}(b)){more}(t) RETURN count(*) AS c"
                ),
                0,
            ),
            (
                format!(
                    "MATCH (s)((a)-[r:R WHERE r.w < t.k]->{{1,2}}(b)){more}(t) RETURN count(*) AS c"
                ),
                if more == "{1}" { 5 } else { 9 },
            ),
            (
                format!(
                    "MATCH ((a)-[r:R WHERE EXISTS {{ MATCH (a)-[:R]->(:P) }}]->{{1,2}}(b)){more} RETURN count(*) AS c"
                ),
                if more == "{1}" { 4 } else { 6 },
            ),
        ] {
            assert_eq!(rows(&db, &query), [[expected.to_string()]], "{query}");
        }
    }
}

/// Outside its own condition such an edge is a list, also to the `WHERE` of its part.
#[test]
fn the_condition_of_a_part_does_not_read_an_edge_with_a_quantifier_as_one_edge() {
    let db = chain();
    for outer in ["", "{1}", "{1,2}", "{0,1}"] {
        for part in [
            "(a)-[r:R]->{1,2}(b) WHERE r.w > 1",
            "(a)-[r:R]->{1,2}(b) WHERE type(r) = 'R'",
            "(a)-[r:R]->{1,2}()-[:R]->(b) WHERE r.w > 1",
            "(a)-[r:R]->{1}()-[:R]->(b) WHERE r.w > 1",
            "(a)-[r:R]->{1,2}(b WHERE r.w > 1)",
            "(a)-[r:R]->{1,2}()-[s:R WHERE s.w > r.w]->(b)",
            "(a)-[r:R]->{1,2}(b) WHERE EXISTS { MATCH (b) WHERE r.w > 1 }",
        ] {
            let query = format!("MATCH ({part}){outer} RETURN count(*) AS c");
            let error = db.execute(&query).expect_err(&query).to_string();
            assert!(
                error.contains("Variable 'r' is a list here"),
                "{query}: {error}"
            );
        }
        let query = format!(
            "MATCH ((a)-[r:R]->{{1,2}}(b) WHERE size(r) = 2 AND r[0].w > 1){outer} RETURN count(*) AS c"
        );
        let expected = if outer == "{0,1}" { "5" } else { "1" };
        assert_eq!(rows(&db, &query), [[expected]], "{query}");
    }
}

/// What the nodes of a part ask, a label or a property, is asked of the nodes of each repetition,
/// also of those between the first and the last.
#[test]
fn each_repetition_asks_its_nodes_for_their_label_and_property() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:P {k: 1, v: 1})-[:R]->(:P {k: 2, v: 1})-[:R]->(:C {k: 3, v: 2})-[:R]->(:P {k: 4, v: 1})-[:R]->(:P {k: 5, v: 1})",
    )
    .unwrap();
    let asks = [
        ("", false),
        (":P", true),
        (" {v: 1}", true),
        (":P {v: 1}", true),
    ];
    let forwards: Vec<(i64, i64)> = (1..=4).map(|k| (k, k + 1)).collect();
    let backwards: Vec<_> = forwards.iter().map(|(from, to)| (*to, *from)).collect();
    let both = [forwards.clone(), backwards.clone()].concat();
    for (edges, left, right) in [
        (&forwards, "-", "->"),
        (&backwards, "<-", "-"),
        (&both, "-", "-"),
    ] {
        for (quantifier, min, max) in [
            ("{1}", 1, 1),
            ("{2}", 2, 2),
            ("{1,3}", 1, 3),
            ("{0,2}", 0, 2),
        ] {
            for (first, first_asks) in asks {
                for (last, last_asks) in asks {
                    let steps: Vec<_> = edges
                        .iter()
                        .filter(|(a, b)| !(first_asks && *a == 3 || last_asks && *b == 3))
                        .collect();
                    let mut ends: Vec<i64> = (1..=5).collect();
                    let mut walks = 0;
                    for repetition in 0..=max {
                        if repetition >= min {
                            walks += ends.len();
                        }
                        ends = ends
                            .iter()
                            .flat_map(|end| steps.iter().filter(move |(from, _)| from == end))
                            .map(|(_, to)| *to)
                            .collect();
                    }
                    for (a, e, b) in [("a", "e", "b"), ("", "", ""), ("a", "", "")] {
                        let part =
                            format!("(({a}{first}){left}[{e}:R]{right}({b}{last})){quantifier}");
                        for query in [
                            format!("MATCH {part} RETURN count(*) AS c"),
                            format!("MATCH (n) RETURN sum(COUNT {{ MATCH (n) {part} () }}) AS c"),
                        ] {
                            assert_eq!(rows(&db, &query), [[walks.to_string()]], "{query}");
                        }
                    }
                }
            }
        }
    }
}

/// In a part that is there once those are the nodes at its ends, which may be nodes beside it with
/// a label of their own, and bound before it or around a subquery.
#[test]
fn a_part_that_is_there_once_asks_the_nodes_at_its_ends_for_both_labels() {
    let open = || {
        let db = GrafeoDB::new_in_memory();
        db.execute(
            "INSERT (:P:X {k: 1})-[:R]->(:P {k: 2})-[:R]->(:C:X {k: 3})-[:R]->(:P:X {k: 4})-[:R]->(:P {k: 5})",
        )
        .unwrap();
        db
    };
    let has = |label: &str, k: i64| match label {
        "" => true,
        ":P" => k != 3,
        ":C" => k == 3,
        ":X" => [1, 3, 4].contains(&k),
        _ => unreachable!("{label}"),
    };
    let db = open();
    for (left, right) in [("-", "->"), ("<-", "-"), ("-", "-")] {
        let mut edges: Vec<(i64, i64)> = Vec::new();
        for k in 1..=4 {
            if right != "-" || left == "-" {
                edges.push((k, k + 1));
            }
            if right == "-" {
                edges.push((k + 1, k));
            }
        }
        for (first, last) in [("", ":P"), (":P", ""), (":P", ":P"), (":P", ":C")] {
            for (before, after) in [("", ""), (":X", ""), ("", ":X"), (":X", ":X")] {
                let found: Vec<_> = edges
                    .iter()
                    .filter(|(s, t)| {
                        has(first, *s) && has(before, *s) && has(last, *t) && has(after, *t)
                    })
                    .collect();
                let count = found.len().to_string();
                for quantifier in ["{1}", "{1,1}"] {
                    let part = format!(
                        "(s{before})((a{first}){left}[e:R]{right}(b{last})){quantifier}(t{after})"
                    );
                    for query in [
                        format!("MATCH {part} RETURN count(*) AS c"),
                        format!("MATCH (s) MATCH {part} RETURN count(*) AS c"),
                        format!("MATCH (t) MATCH {part} RETURN count(*) AS c"),
                        format!("MATCH (s), (t) MATCH {part} RETURN count(*) AS c"),
                        format!("MATCH (s) OPTIONAL MATCH {part} RETURN count(t) AS c"),
                        format!("MATCH (t) OPTIONAL MATCH {part} RETURN count(s) AS c"),
                        format!("MATCH (s) RETURN sum(COUNT {{ MATCH {part} }}) AS c"),
                        format!("MATCH (t) RETURN sum(COUNT {{ MATCH {part} }}) AS c"),
                        format!("MATCH (s), (t) RETURN sum(COUNT {{ MATCH {part} }}) AS c"),
                        format!(
                            "MATCH (s), (t) WHERE EXISTS {{ MATCH {part} }} RETURN count(*) AS c"
                        ),
                        format!(
                            "MATCH (s) RETURN sum(VALUE {{ MATCH {part} RETURN count(*) AS q }}) AS c"
                        ),
                    ] {
                        assert_eq!(rows(&db, &query), [[count.as_str()]], "{query}");
                    }
                    for (name, end) in [("s", 0), ("t", 1)] {
                        let db = open();
                        let query = format!(
                            "MATCH ({name}) WHERE NOT EXISTS {{ MATCH {part} }} DETACH DELETE {name}"
                        );
                        db.execute(&query)
                            .unwrap_or_else(|e| panic!("{query}: {e}"));
                        let left: Vec<Vec<String>> = (1..=5)
                            .filter(|k| found.iter().any(|(s, t)| [s, t][end] == k))
                            .map(|k| vec![k.to_string()])
                            .collect();
                        assert_eq!(
                            rows(&db, "MATCH (n) RETURN n.k AS k ORDER BY k"),
                            left,
                            "{query}"
                        );
                    }
                }
            }
        }
    }
}

/// An edge with `{1}` of its own is a list of one edge where only a list can stand in the
/// `WHERE` of its part, and that edge in every other place, with and without a quantifier on the
/// part.
#[test]
fn an_edge_repeated_once_is_a_list_only_where_the_condition_of_its_part_needs_one() {
    let all: &[i64] = &[1, 2, 3];
    let heavy: &[i64] = &[2, 3];
    let alone = [
        ("r.w > 1", heavy),
        ("size(r) = 1", all),
        ("size(r) = 0", &[]),
        ("cardinality(r) = 1", all),
        ("r[0].w > 1", heavy),
        ("r[-1].w > 1", heavy),
        ("r[size(r) - 1].w > 1", heavy),
        ("r[0..1][0].w > 1", heavy),
        ("r['w'] > 1", heavy),
        ("[r][0].w > 1", heavy),
        ("head(r).w > 1", heavy),
        ("last(r).w > 1", heavy),
        ("size(tail(r)) = 0", all),
        ("reverse(r)[0].w > 1", heavy),
        ("ALL(x IN r WHERE x.w > 1)", heavy),
        ("ANY(r IN r WHERE r.w > 1)", heavy),
        ("size([x IN r WHERE x.w > 1 | x.w]) = 1", heavy),
        ("[r IN r | r.w][0] > 1", heavy),
        ("reduce(s = 0, x IN r | s + x.w) > 1", heavy),
        ("r IN r", all),
        ("size(r || r) = 2", all),
        ("r.w > 1 AND size(r) = 1", heavy),
        ("size(r) = 1 AND r.w > 1 AND a.k > 2", &[3]),
        ("size(r) = 1 AND b.k < 4", &[1, 2]),
        ("size(r) = 2 OR r[0].w = a.k", all),
        ("coalesce(r, null).w > 1", heavy),
        ("type(r) = 'R'", all),
        ("id(r) >= 0", all),
        ("startNode(r) = a", all),
        ("r IS NOT NULL", all),
        ("r = r", all),
        ("SAME(r, r)", all),
        ("SAME(r[0], r)", all),
        ("NOT SAME(r, r)", &[]),
        ("ALL_DIFFERENT(r, a, b)", all),
        ("ALL_DIFFERENT(r, r)", &[]),
        ("property_values(r)[0] > 1", heavy),
        ("a.k > 1", heavy),
    ];
    let subqueries = [
        ("EXISTS { MATCH (a)-[r]->() }", all),
        ("COUNT { MATCH (a)-[r]->() } = 1 AND r.w > 1", heavy),
        ("EXISTS { MATCH (a)-[r]->() } AND size(r) = 1", all),
    ];
    let conditions =
        (alone.iter().map(|case| (case, true))).chain(subqueries.iter().map(|case| (case, false)));
    let db = chain();
    for ((condition, kept), in_a_body) in conditions {
        for inner in ["{1}", "{1,1}"] {
            for (outer, most) in [("", 1), ("{1}", 1), ("{1,1}", 1), ("{1,3}", 3)] {
                let part = format!("((a)-[r:R]->{inner}(b) WHERE {condition}){outer}");
                // The walks of up to `most` steps along edges that are kept
                let from = |start: i64| {
                    (0..most)
                        .take_while(|step| kept.contains(&(start + step)))
                        .count()
                };
                let walks: usize = (1..=3).map(from).sum();
                assert_eq!(
                    rows(&db, &format!("MATCH {part} RETURN count(*) AS c")),
                    [[walks.to_string()]],
                    "{part}"
                );
                if !in_a_body {
                    continue;
                }
                let starts: Vec<i64> = (1..=4).filter(|start| from(*start) > 0).collect();
                for (query, expected) in [
                    (
                        format!("MATCH (s) MATCH (s) {part} (t) RETURN count(t) AS c"),
                        walks,
                    ),
                    (
                        format!("MATCH (s) OPTIONAL MATCH (s) {part} (t) RETURN count(t) AS c"),
                        walks,
                    ),
                    (
                        format!("MATCH (s) RETURN sum(COUNT {{ MATCH (s) {part} (t) }}) AS c"),
                        walks,
                    ),
                    (
                        format!(
                            "MATCH (s) WHERE EXISTS {{ MATCH (s) {part} (t) }} RETURN count(*) AS c"
                        ),
                        starts.len(),
                    ),
                ] {
                    assert_eq!(rows(&db, &query), [[expected.to_string()]], "{query}");
                }
                let db = chain();
                let query = format!(
                    "MATCH (s) WHERE NOT EXISTS {{ MATCH (s) {part} (t) }} DETACH DELETE s"
                );
                db.execute(&query).unwrap();
                let left: Vec<Vec<String>> = starts.iter().map(|k| vec![k.to_string()]).collect();
                assert_eq!(
                    rows(&db, "MATCH (n) RETURN n.k AS k ORDER BY k"),
                    left,
                    "{query}"
                );
            }
        }
    }
}

/// `r[index]` is a property of the edge for a text and an item of its list for a number: the value
/// says which when the index is no literal.
#[test]
fn the_index_on_an_edge_repeated_once_is_a_property_or_a_position_by_its_value() {
    let open = || {
        let db = chain();
        db.execute("MATCH (n) SET n.key = 'w', n.at = 0").unwrap();
        db
    };
    let parameters = std::collections::HashMap::from([
        ("key".to_string(), Value::from("w")),
        ("at".to_string(), Value::Int64(0)),
        ("none".to_string(), Value::Null),
    ]);
    for (condition, kept) in [
        ("r[$key] > 1", 2),
        ("r[$at].w > 1", 2),
        ("r[$none] IS NULL", 3),
        ("r[$none] > 0", 0),
        ("r[a.key] > 1", 2),
        ("r[a.at].w > 1", 2),
        ("r[a.missing] IS NULL", 3),
        ("r['' || 'w'] > 1", 2),
        ("r[size(r) - 1].w > 1", 2),
        ("r[CASE WHEN size(r) = 1 THEN 'w' ELSE 0 END] > 1", 2),
        ("r[$key] > 1 AND size(r) = 1", 2),
        // One that changes is evaluated once: a text and a number both give something
        (
            "r[CASE WHEN rand() < 0.5 THEN 'w' ELSE 0 END] IS NOT NULL",
            3,
        ),
    ] {
        for outer in ["", "{1}", "{1,1}"] {
            let part = format!("((a)-[r:R]->{{1}}(b) WHERE {condition}){outer}");
            let query = format!("MATCH {part} RETURN count(*) AS c");
            let result = open()
                .execute_with_params(&query, parameters.clone())
                .unwrap_or_else(|e| panic!("{query}: {e}"));
            assert_eq!(result.rows()[0][0], Value::Int64(kept), "{query}");
            let query =
                format!("MATCH (s) WHERE NOT EXISTS {{ MATCH (s) {part} (t) }} DETACH DELETE s");
            let db = open();
            db.execute_with_params(&query, parameters.clone())
                .unwrap_or_else(|e| panic!("{query}: {e}"));
            assert_eq!(
                rows(&db, "MATCH (n) RETURN count(*) AS c"),
                [[kept.to_string()]],
                "{query}"
            );
        }
    }
}

/// An index inside an index is there once, so that the work does not double with each.
#[test]
fn an_index_inside_the_index_on_an_edge_repeated_once_stands_there_once() {
    let db = chain();
    // No edge has that property or that many items, so each index is null and so is the next
    for (first, more) in [("a.k", ""), ("a.k", " + 0"), ("'x'", " || ''")] {
        for depth in [1, 2, 3, 40] {
            let (open, close) = ("r[".repeat(depth), format!("{more}]").repeat(depth));
            let query = format!(
                "MATCH ((a)-[r:R]->{{1}}(b) WHERE {open}{first}{close} IS NULL) \
                 RETURN count(*) AS c"
            );
            match db.execute(&query) {
                Ok(result) => assert_eq!(result.rows()[0][0], Value::Int64(3), "{query}"),
                Err(error) => {
                    assert_eq!(depth, 40, "{query}: {error}");
                    assert!(error.to_string().contains("depth"), "{query}: {error}");
                }
            }
        }
    }
}

/// Every function that takes an element takes the one of an edge repeated once, which its
/// condition reads from the list, as it takes an edge by its name.
#[test]
fn a_function_takes_an_edge_repeated_once_as_it_takes_an_edge() {
    use grafeo_core::execution::operators::{BuiltinFunction, FunctionGroup};
    let db = chain();
    let functions = BuiltinFunction::ALL.iter().filter(|function| {
        matches!(
            function.group(),
            FunctionGroup::GraphElement | FunctionGroup::Collection
        )
    });
    for function in functions {
        let condition = match function {
            BuiltinFunction::Id => "id(r) >= 0",
            BuiltinFunction::ElementId => "element_id(r) = element_id(r)",
            BuiltinFunction::Labels => "labels(r) IS NULL",
            BuiltinFunction::Type => "type(r) = 'R'",
            BuiltinFunction::StartNode => "startNode(r) = a AND SAME(startNode(r), a)",
            BuiltinFunction::EndNode => "endNode(r) = b AND SAME(endNode(r), b)",
            BuiltinFunction::PropertyExists => "PROPERTY_EXISTS(r, 'w')",
            BuiltinFunction::HasLabel => "hasLabel(r, 'R')",
            BuiltinFunction::IsSource => "isSource(a, r)",
            BuiltinFunction::IsDestination => "isDestination(b, r)",
            BuiltinFunction::IsDirected => "isDirected(r)",
            BuiltinFunction::Coalesce => "coalesce(null, r) = r",
            BuiltinFunction::Exists => "exists(r)",
            BuiltinFunction::Keys => "keys(r) = ['w']",
            BuiltinFunction::Properties => "properties(r).w = r.w",
            BuiltinFunction::PropertyValues => "property_values(r) = [r.w]",
            BuiltinFunction::AllDifferent => "ALL_DIFFERENT(r, a)",
            BuiltinFunction::Same => "SAME(r, r)",
            // They take a list, which an edge by its name is not
            BuiltinFunction::Size
            | BuiltinFunction::Head
            | BuiltinFunction::Tail
            | BuiltinFunction::Last
            | BuiltinFunction::Reverse
            | BuiltinFunction::Vector
            | BuiltinFunction::Range
            | BuiltinFunction::StringJoin => continue,
            other => panic!("{other:?}: does it take an element?"),
        };
        // Of the edge alone, which the search checks, and with a node, which a filter does
        let with_a_node = format!("({condition}) OR a.k < 0");
        for (quantifier, condition) in [
            ("", condition),
            ("{1}", condition),
            ("", with_a_node.as_str()),
            ("{1}", with_a_node.as_str()),
        ] {
            let part = format!("((a)-[r:R]->{quantifier}(b) WHERE {condition})");
            let query = format!("MATCH {part} RETURN count(*) AS c");
            assert_eq!(rows(&db, &query), [["3"]], "{query}");
            let db = chain();
            let query =
                format!("MATCH (s) WHERE NOT EXISTS {{ MATCH (s) {part} (t) }} DETACH DELETE s");
            db.execute(&query).unwrap();
            assert_eq!(
                rows(&db, "MATCH (n) RETURN n.k AS k"),
                [["1"], ["2"], ["3"]],
                "{query}"
            );
        }
    }
    // The element of any expression, not of a name only
    for (query, expected) in [
        (
            "MATCH (a)-[r:R]->{1,2}(b) RETURN SAME(head(r), last(r)) AS s, count(*) AS c",
            vec![vec!["false", "2"], vec!["true", "3"]],
        ),
        (
            "MATCH (a)-[r:R]->(b) \
             RETURN SAME(startNode(r), b) AS s, ALL_DIFFERENT(startNode(r), b) AS d, count(*) AS c",
            vec![vec!["false", "true", "3"]],
        ),
        (
            "MATCH (a)-[r:R]->{2}(b) RETURN property_values(r[1]) AS v, SAME(r[0], r[7]) AS s",
            vec![vec!["[2]", "null"], vec!["[3]", "null"]],
        ),
        (
            "MATCH (a {k: 1}) \
             RETURN SAME(a, a.k) AS s, ALL_DIFFERENT(1, a) AS d, property_values({k: 1}) AS v",
            vec![vec!["null", "null", "null"]],
        ),
    ] {
        assert_eq!(rows(&db, query), expected, "{query}");
    }
}

/// A subquery in the condition that needs the list of such an edge is an error, as one that needs
/// anything but one edge from a variable: never a condition that holds nowhere.
#[test]
fn a_subquery_does_not_read_the_list_of_an_edge_repeated_once() {
    let db = chain();
    for condition in [
        "EXISTS { MATCH (a)-[q:R]->() WHERE size(r) = 1 }",
        "NOT EXISTS { MATCH (a)-[q:R]->() WHERE size(r) = 1 }",
        "EXISTS { MATCH (a)-[q:R]->() WHERE q IN r }",
        "EXISTS { MATCH (a)-[q:R WHERE size(r) = 1]->() }",
        "EXISTS { MATCH (a)-[:R {w: size(r)}]->() }",
        "EXISTS { MATCH (a)-[:R]->({k: size(r)}) }",
        "COUNT { MATCH (a)-[q:R]->() WHERE ALL(x IN r WHERE x.w > 0) } = 1",
        "VALUE { MATCH (a)-[q:R]->() RETURN size(r) AS s } = 1",
        "VALUE { MATCH (a)-[q:R]->() WHERE size(r) = 1 RETURN count(*) AS s } = 1",
    ] {
        for outer in ["", "{1}", "{1,2}"] {
            let part = format!("((a)-[r:R]->{{1}}(b) WHERE {condition}){outer}");
            for query in [
                format!("MATCH {part} RETURN count(*) AS c"),
                format!("MATCH (s) WHERE NOT EXISTS {{ MATCH (s) {part} (t) }} DETACH DELETE s"),
            ] {
                let error = db.execute(&query).err();
                let error = error.unwrap_or_else(|| panic!("{query} ran"));
                assert!(
                    error.to_string().contains("subquery is"),
                    "{query}: {error}"
                );
            }
        }
    }
    assert_eq!(rows(&db, "MATCH (n) RETURN count(*) AS c"), [["4"]]);
}

/// The condition reads the edge from a column of its own, which is made once, and what is beside it
/// is still asked of its node, before the edges.
#[test]
fn a_condition_on_an_edge_repeated_once_leaves_the_others_where_they_were() {
    let db = chain();
    db.create_property_index("k").unwrap();
    for condition in [
        "r.w > 0",
        "size(r) = 1",
        "type(r) = 'R'",
        "r.w > 0 AND EXISTS { MATCH (b)-[:R]->() }",
        "EXISTS { MATCH ()-[r]->(b) }",
    ] {
        for condition in [
            format!("{condition} AND a.k = 1"),
            format!("a.k = 1 AND {condition}"),
        ] {
            let query = format!("MATCH ((a)-[r:R]->{{1}}(b) WHERE {condition}) RETURN b.k AS b");
            let plan = plan(&db, &query);
            assert_eq!(plan.matches("Project").count(), 1, "{query}: {plan}");
            // Right above the scan of its node, where it uses the index
            let below = plan.split("(a.k Eq 1)").nth(1).unwrap_or_default();
            let next = below.lines().nth(1).unwrap_or_default();
            assert!(next.contains("NodeScan"), "{query}: {plan}");
            assert_eq!(rows(&db, &query), [["2"]], "{query}");
        }
    }
}

/// An `EXISTS` over a repeated part starts from the rows' own nodes, also where its condition reads
/// a column the part adds.
#[test]
fn exists_over_a_repeated_part_stays_a_semi_join() {
    let db = chain();
    for (body, with, without) in [
        ("((a)-[r:R]->{1}(b) WHERE r.w > 1)", "2 3", "1 4"),
        (
            "((a)-[r:R]->{1}(b) WHERE size(r) = 1 AND r.w > 1)",
            "2 3",
            "1 4",
        ),
        (
            "(a) ((x)-[r:R]->(y)){1,2} (b) WHERE size(x) = 2",
            "1 2",
            "3 4",
        ),
        (
            "(a) ((x)-[r:R]->(y)){1,2} (b) WHERE y[0].k = 3",
            "2",
            "1 3 4",
        ),
    ] {
        for (exists, join, expected) in [("EXISTS", "Semi", with), ("NOT EXISTS", "Anti", without)]
        {
            let query =
                format!("MATCH (a:P) WHERE {exists} {{ MATCH {body} }} RETURN a.k AS k ORDER BY k");
            let plan = plan(&db, &query);
            assert!(plan.contains(&format!("Join ({join})")), "{query}: {plan}");
            assert!(plan.contains("DelimScan (a)"), "{query}: {plan}");
            let found: Vec<_> = rows(&db, &query).into_iter().flatten().collect();
            assert_eq!(found.join(" "), expected, "{query}");
        }
    }
}

/// A condition that reads only an edge repeated once is the edge's own, so a body that runs once per
/// row makes no column for it.
#[test]
fn a_condition_on_only_an_edge_repeated_once_is_the_edges_own() {
    let db = chain();
    let count = |body: &str| format!("MATCH (a:P) RETURN COUNT {{ MATCH {body} }} AS n");
    for (condition, column) in [
        ("r.w > 1", false),
        ("type(r) = 'R' AND r.w > 1", false),
        ("10 / r.w < 10", false),
        ("r.w > 1 AND b.k > 1", true),
    ] {
        let query = count(&format!("((a)-[r:R]->{{1}}(b) WHERE {condition})"));
        let plan = plan(&db, &query);
        assert_eq!(plan.contains("Project"), column, "{query}: {plan}");
        assert_eq!(rows(&db, &query), [["0"], ["0"], ["1"], ["1"]], "{query}");
    }
}

/// A condition that may raise waits for the subquery written before it, over an edge repeated once
/// as over a plain one, in a read and in a delete.
#[test]
fn a_condition_that_may_raise_waits_for_an_exists_over_an_edge_repeated_once() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:N {k: 1})-[:R {w: 1}]->(:N {k: 2})-[:R {w: 2}]->(x:N {k: 3}),
                (x)-[:R {w: 3}]->(:N {k: 4}), (x)-[:R {w: 2}]->(:N {k: 5})",
    )
    .unwrap();
    for body in [
        "EXISTS { MATCH (b)-[:R]->() }",
        "r.w > 0 AND EXISTS { MATCH (b)-[:R]->() }",
    ] {
        for (times, raising) in [
            ("", "6 / (r.w - 3) < 0"),
            ("{1}", "6 / (r.w - 3) < 0"),
            ("{1}", "6 / (b.k - 4) < 0"),
        ] {
            let part = format!("((a)-[r:R]->{times}(b) WHERE {body} AND {raising})");
            let query = format!("MATCH {part} RETURN a.k AS a, b.k AS b");
            assert_eq!(rows(&db, &query), [["1", "2"], ["2", "3"]], "{query}");
        }
    }
    db.execute(
        "MATCH ((a)-[r:R]->{1}(b) WHERE EXISTS { MATCH (b)-[:R]->() } AND 6 / (r.w - 3) < 0) \
         DETACH DELETE a",
    )
    .unwrap();
    assert_eq!(
        rows(&db, "MATCH (n:N) RETURN n.k AS k"),
        [["3"], ["4"], ["5"]]
    );
}

/// In SQL/PGQ a function of the edge's path reads that path beside a subquery too.
#[cfg(feature = "sql-pgq")]
#[test]
fn a_function_of_the_path_of_an_edge_repeated_once_stands_beside_a_subquery() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:N {k: 1})-[:R {w: 1}]->(:N {k: 2})-[:R {w: 2}]->(:N {k: 3})-[:R {w: 3}]->(:N {k: 4})",
    )
    .unwrap();
    for (condition, ends) in [
        (
            "size(nodes(r)) = 2 AND EXISTS { MATCH (b)-[:R]->() }",
            vec![2, 3],
        ),
        (
            "EXISTS { MATCH (b)-[:R]->() } AND edges(r)[0].w > 1",
            vec![3],
        ),
        (
            "EXISTS { MATCH (b)-[:R]->() } OR edges(r)[0].w > 2",
            vec![2, 3, 4],
        ),
        (
            "NOT (length(r) = 1 AND EXISTS { MATCH (b)-[:R]->() })",
            vec![4],
        ),
    ] {
        let query = format!(
            "SELECT * FROM GRAPH_TABLE (MATCH ((a)-[r:R]->{{1}}(b) WHERE {condition}) COLUMNS (b.k AS b))"
        );
        let result = db.execute_sql(&query).unwrap();
        let mut found: Vec<_> = result.rows().iter().map(|row| row[0].clone()).collect();
        found.sort_by_key(Value::as_int64);
        assert_eq!(
            found,
            Vec::from_iter(ends.into_iter().map(Value::Int64)),
            "{query}"
        );
    }
}

/// Around one edge without a quantifier the edge is one edge in SQL/PGQ too, and a named path has
/// its length beside it.
#[cfg(feature = "sql-pgq")]
#[test]
fn a_named_path_gives_the_length_beside_the_one_edge_of_its_parentheses() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:N {k: 1})-[:R {w: 7}]->(:N {k: 2})")
        .unwrap();
    for pattern in [
        "p = ((a)-[r:R]->(b) WHERE length(p) = 1)",
        "(p = (a)-[r:R]->(b) WHERE a.k > 0)",
    ] {
        let query = format!(
            "SELECT * FROM GRAPH_TABLE (MATCH {pattern} COLUMNS (length(p) AS l, r.w AS w, length(r) AS n))"
        );
        let found = db.execute_sql(&query).unwrap();
        assert_eq!(
            found.rows(),
            [[Value::Int64(1), Value::Int64(7), Value::Null]],
            "{query}"
        );
    }
}

/// A misspelled name stays an error, beside a condition on the edge too.
#[test]
fn a_misspelled_name_beside_an_edge_repeated_once_is_an_error() {
    let db = chain();
    for condition in [
        "zed.k = 1",
        "r.w > 0 AND zed.k = 1",
        "zed.k = 1 AND r.w > 0",
        "r.w > zed.k",
        "size(r) = zed.k",
        "r.w > zed.k AND EXISTS { MATCH (a)-[r]->() }",
    ] {
        let part = format!("((a)-[r:R]->{{1}}(b) WHERE {condition})");
        let gql = db.execute(&format!("MATCH {part} RETURN count(*) AS c"));
        let sql = db.execute_sql(&format!(
            "SELECT count(*) AS c FROM GRAPH_TABLE (MATCH {part} COLUMNS (1 AS one))"
        ));
        for answer in [gql, sql] {
            let error = answer.err().unwrap_or_else(|| panic!("{part} ran"));
            assert!(error.to_string().contains("zed"), "{part}: {error}");
        }
    }
}

/// It holds as for an edge without `{1}`, and in a repeated part the search checks it as it does
/// there.
#[test]
fn a_condition_on_an_edge_repeated_once_holds_as_on_an_edge() {
    let db = chain();
    let query = |edge: &str, condition: &str, outer: &str| {
        format!("MATCH ((a)-{edge}(b) WHERE {condition}){outer} RETURN count(*) AS c")
    };
    let by_key = "(CASE WHEN a.k STARTS WITH '' THEN r ELSE [r] END)[a.k] IS NULL";
    let by_text = "(CASE WHEN 'w' || '' STARTS WITH '' THEN r ELSE [r] END)['w' || ''] > 1";
    for (condition, on_one_edge) in [
        ("r.w > 1", "r.w > 1"),
        ("size(r) = 1", "size([r]) = 1"),
        ("r[0].w > 1", "[r][0].w > 1"),
        ("ALL(x IN r WHERE x.w > 1)", "ALL(x IN [r] WHERE x.w > 1)"),
        ("r['w' || ''] > 1", by_text),
        ("r[a.k] IS NULL", by_key),
    ] {
        for outer in ["{1,1}", "{1,3}"] {
            let once = query("[r:R]->{1}", condition, outer);
            let plain = query("[r:R]->", on_one_edge, outer);
            assert_eq!(plan(&db, &once), plan(&db, &plain), "{once}");
            assert_eq!(rows(&db, &once), rows(&db, &plain), "{once}");
        }
        // Without a quantifier on its part, as the `WHERE` of the edge itself
        let once = query("[r:R]->{1}", condition, "");
        let own = format!("MATCH ((a)-[r:R WHERE {on_one_edge}]->{{1}}(b)) RETURN count(*) AS c");
        assert_eq!(rows(&db, &once), rows(&db, &own), "{once}");
    }
}

/// There it still comes after what is written before it: an edge that is ruled out by then raises
/// nothing.
#[test]
fn a_condition_on_an_edge_repeated_once_overtakes_no_other() {
    let db = chain();
    let error = db
        .execute("MATCH ((a)-[r:R]->{1}(b) WHERE 6 / (r.w - 3) < 0) RETURN count(*) AS c")
        .unwrap_err();
    assert!(error.to_string().contains("zero"), "{error}");
    let has_an_edge = "EXISTS { MATCH (a)-[:R]->() }";
    for (outer, expected) in [("", "2"), ("{1}", "2"), ("{1,1}", "2"), ("{1,3}", "3")] {
        for condition in ["6 / (r.w - 3) < 0", "size(r) = 1 AND 6 / (r[0].w - 3) < 0"] {
            for part in [
                format!("(a WHERE a.k < 3)-[r:R]->{{1}}(b) WHERE {condition}"),
                format!("(a WHERE a.k < 3 AND {has_an_edge})-[r:R]->{{1}}(b) WHERE {condition}"),
                format!("(a)-[r:R]->{{1}}(b WHERE b.k < 4) WHERE {condition}"),
                format!("(a)-[r:R]->{{1}}(b) WHERE b.k < 4 AND {condition}"),
                format!("(a)-[r:R]->{{1}}(b) WHERE a.k < 3 AND {condition}"),
                format!("(a)-[r:R]->{{1}}(b) WHERE r.w < 3 AND {condition}"),
            ] {
                let query = format!("MATCH ({part}){outer} RETURN count(*) AS c");
                assert_eq!(rows(&db, &query), [[expected]], "{query}");
            }
        }
    }
}

/// It reads the rows before its part, and a name that nothing binds is an error.
#[test]
fn a_condition_on_an_edge_repeated_once_reads_the_rows_before_its_part() {
    let db = chain();
    for (outer, expected) in [
        ("", ["3", "6"]),
        ("{1}", ["3", "6"]),
        ("{1,3}", ["4", "12"]),
    ] {
        for (condition, expected) in [
            ("r.w > o.k", expected[0]),
            ("size(r) = 1 AND r[0].w > o.k", expected[0]),
            ("r['w' || ''] <= o.k AND o.k > 2", expected[1]),
        ] {
            let part = format!("((a)-[r:R]->{{1}}(b) WHERE {condition}){outer}");
            let query = format!("MATCH (o) MATCH {part} RETURN count(*) AS c");
            assert_eq!(rows(&db, &query), [[expected]], "{query}");
        }
    }
    // After a `CALL` without `YIELD` it is not known which names those rows have
    let session = db.session();
    session
        .execute("CREATE PROCEDURE one() RETURNS (n INTEGER) AS { RETURN 1 AS n }")
        .unwrap();
    for (condition, expected) in [("r.w > 1", 2), ("size(r) = 1 AND r.w > a.k - 1", 3)] {
        let query = format!(
            "CALL one() MATCH ((a)-[r:R]->{{1}}(b) WHERE {condition}) RETURN count(*) AS c"
        );
        let result = session.execute(&query).unwrap();
        assert_eq!(result.rows()[0][0], Value::Int64(expected), "{query}");
    }
    for condition in ["r.w > p.k", "size(r) = p.k", "r[p.k] = 1"] {
        refused(
            &format!("MATCH ((a)-[r:R]->{{1}}(b) WHERE {condition}) RETURN 1 AS c"),
            "'p'",
        );
    }
}

/// One that is null keeps no row, a name in it may be bound again, and the part may name its path.
#[test]
fn a_condition_on_an_edge_repeated_once_is_the_condition_of_that_edge() {
    let db = chain();
    for (condition, expected) in [
        ("r.nope > 1", "0"),
        ("NOT (r.nope > 1)", "0"),
        ("r.nope > 1 AND a.k > 0", "0"),
        ("r.nope > 1 OR r.w > 1", "2"),
        ("ANY(r IN [1] WHERE r = 1)", "3"),
        ("ANY(r IN [1] WHERE r = 1) AND r.w > 1", "2"),
        ("length(p) = 1 AND r.w > 1", "2"),
        ("r[COUNT { MATCH (a)-[:R]->() } - 1].w > 1", "2"),
        ("r[COUNT { MATCH (a)-[:R]->() }] IS NULL", "3"),
    ] {
        for outer in ["", "{1}", "{1,1}"] {
            let path = if condition.contains("(p)") {
                "p = "
            } else {
                ""
            };
            let part = format!("({path}(a)-[r:R]->{{1}}(b) WHERE {condition}){outer}");
            let query = format!("MATCH {part} RETURN count(*) AS c");
            assert_eq!(rows(&db, &query), [[expected]], "{query}");
            let db = chain();
            let query =
                format!("MATCH (s) WHERE NOT EXISTS {{ MATCH (s) {part} (t) }} DETACH DELETE s");
            db.execute(&query).unwrap();
            assert_eq!(
                rows(&db, "MATCH (n) RETURN count(*) AS c"),
                [[expected]],
                "{query}"
            );
        }
    }
}

/// Outside its part that edge is a list, as with every quantifier, and nothing else is added to
/// the rows.
#[test]
fn an_edge_repeated_once_stays_a_list_outside_its_part() {
    let db = chain();
    for (query, expected) in [
        (
            "MATCH ((a)-[r:R]->{1}(b) WHERE r.w > 1) RETURN r[0].w AS w, size(r) AS s ORDER BY w",
            vec![vec!["2", "1"], vec!["3", "1"]],
        ),
        (
            "MATCH (p = (a)-[r:R]->{1}(b) WHERE r.w > 1) RETURN length(p) AS l, a.k AS k ORDER BY k",
            vec![vec!["1", "2"], vec!["1", "3"]],
        ),
        (
            "MATCH ((a)<-[r:R]-{1}(b) WHERE r.w > 1) RETURN a.k AS k ORDER BY k",
            vec![vec!["3"], vec!["4"]],
        ),
        (
            "MATCH ((a)-[r:R]-{1}(b) WHERE type(r) = 'R') RETURN count(*) AS c",
            vec![vec!["6"]],
        ),
        (
            "MATCH (x)-[r:R]->{1}(y) MATCH ((a)-[r:R]->{1}(b) WHERE r.w > 1) RETURN count(*) AS c",
            vec![vec!["2"]],
        ),
        (
            "MATCH (a)-[r:R]->{1}(b) WHERE EXISTS { MATCH ((a)-[r:R]->{1}(b) WHERE r.w > 1) } \
             RETURN count(*) AS c",
            vec![vec!["2"]],
        ),
        (
            "MATCH (a)-[r:R]->{1}(b) \
             RETURN sum(COUNT { MATCH ((a)-[r:R]->{1}(b) WHERE r.w > 1) }) AS c",
            vec![vec!["2"]],
        ),
        (
            "MATCH (a)-[r:R]->{1}(b) \
             RETURN sum(COUNT { MATCH ((c)-[:R]->{1}(d) WHERE size(r) = 1 AND r[0].w > 1) }) AS c",
            vec![vec!["6"]],
        ),
    ] {
        assert_eq!(rows(&db, query), expected, "{query}");
    }
    let result = db
        .execute("MATCH ((a)-[r:R]->{1}(b) WHERE r.w > 1) RETURN *")
        .unwrap();
    assert_eq!(result.columns, ["a", "r", "b"]);
    #[cfg(feature = "sql-pgq")]
    for condition in ["r.w > 1", "r.w > 1 AND a.k > 1"] {
        for outer in ["", "{1}"] {
            let query = format!(
                "SELECT count(*) AS c FROM GRAPH_TABLE (MATCH ((a)-[r:R]->{{1}}(b) \
                 WHERE {condition}){outer} COLUMNS (1 AS k)) AS t"
            );
            let result = db.execute_sql(&query).unwrap();
            assert_eq!(result.rows()[0][0].to_string(), "2", "{query}");
        }
    }
    // Without parentheses the condition reads the list, and so does that of a longer part
    for query in [
        "MATCH (a)-[r:R]->{1}(b) WHERE r.w > 1 RETURN count(*) AS c",
        "MATCH ((a)-[r:R]->{1}(b)-[s:R]->(c) WHERE r.w > 1) RETURN count(*) AS c",
        "MATCH ((a)-[r:R]->{1}(b)-[s:R]->(c) WHERE r.w > 1){1} RETURN count(*) AS c",
        "MATCH ((a)-[r:R]->{1,2}(b) WHERE r.w > 1) RETURN count(*) AS c",
    ] {
        refused(query, "Variable 'r' is a list here");
    }
}

/// The edge of `->?` joins with no list either, in the same pattern and in another clause.
#[test]
fn a_questioned_edge_and_a_repeated_edge_do_not_share_a_name() {
    for inner in ["{1}", "{1,2}", "{0,2}"] {
        for (path, other) in [
            (
                format!("(a)-[e:F]->?(m)-[e:F]->{inner}(b)"),
                format!("(a)-[e:F]->{inner}(m)-[e:F]->?(b)"),
            ),
            (
                format!("((a)-[e:F]->?(m)-[e:F]->{inner}(b))"),
                format!("((a)-[e:F]->{inner}(m)-[e:F]->?(b))"),
            ),
            (
                format!("(a)-[e:F]->?(m), (m)-[e:F]->{inner}(b)"),
                format!("(a)-[e:F]->{inner}(m), (m)-[e:F]->?(b)"),
            ),
            (
                format!("(a)-[e:F]->?(m) MATCH (m)-[e:F]->{inner}(b)"),
                format!("(a)-[e:F]->{inner}(m) MATCH (m)-[e:F]->?(b)"),
            ),
            (
                format!("(a)-[e:F]->?(m) OPTIONAL MATCH (m)-[e:F]->{inner}(b)"),
                format!("(a)-[e:F]->{inner}(m) OPTIONAL MATCH (m)-[e:F]->?(b)"),
            ),
        ] {
            for pattern in [path, other] {
                refused(
                    &format!("MATCH {pattern} RETURN count(*) AS c"),
                    "Variable 'e' is",
                );
                refused(
                    &format!("MATCH {pattern} DETACH DELETE a"),
                    "Variable 'e' is",
                );
                if !pattern.contains("MATCH") {
                    refused(
                        &format!(
                            "MATCH (a) WHERE NOT EXISTS {{ MATCH {pattern} }} DETACH DELETE a"
                        ),
                        "Variable 'e' is",
                    );
                }
            }
        }
    }
}
