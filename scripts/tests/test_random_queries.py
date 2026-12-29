"""Tests for the random search of scripts/difftest (no grafeo build needed).

A stand-in database gives the right answers, and each test plants one fault in it. The right
answers themselves are checked against rows worked out by hand from openCypher and ISO GQL.

Run: uv run --with pytest python -m pytest scripts/tests
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "difftest"))

import random_queries
from query_answers import Edge, Graph, Node, answer
from query_model import (
    CYPHER,
    GQL,
    Aggregate,
    Body,
    Compare,
    Count,
    EdgePattern,
    Exists,
    Function,
    GroupPattern,
    InvalidQueryError,
    Item,
    Literal,
    Match,
    Name,
    NodePattern,
    Not,
    Order,
    PathPattern,
    Projection,
    Property,
    Query,
    Write,
    render,
)
from random_queries import Gap, Runner, gaps_that_run, make, search

DIFFTEST = Path(random_queries.__file__).parent

# k0 (v 1) -K-> k1 (v 2), k1 -K-> k1, and k2 without an edge or a v
GRAPH = Graph(
    [Node(["P"], 1), Node(["P"], 2), Node(["C"], None)],
    [Edge(0, 1, "K", 1), Edge(1, 1, "K", None)],
)


def hop(start: str | None, edge: str | None, end: str | None) -> Body:
    nodes = (NodePattern(start), NodePattern(end))
    return Body((PathPattern(nodes, (EdgePattern(">", edge),)),))


def node(name: str) -> Match:
    return Match(Body((PathPattern((NodePattern(name),)),)))


def returns(*values, **more) -> Projection:
    return Projection(
        tuple(Item(f"r{i}", value) for i, value in enumerate(values)), **more
    )


class RightDatabase:
    """Gives the right answer to the query the search asked for last."""

    query: Query
    graph: Graph

    def execute(self, text: str, values: dict | None = None) -> list[dict]:
        if "INSERT" in text:
            return []
        right = answer(self.query, self.graph)
        rows = [row for group in right.groups for row in group][: right.limit]
        return [
            dict(zip(right.kinds, ast.literal_eval(row), strict=True)) for row in rows
        ]

    execute_cypher = execute

    def create_property_index(self, key: str) -> None: ...


@pytest.fixture
def stand_in(monkeypatch):
    """Runs the search on a stand-in of the given class, over the queries that only read."""

    def remember(query, graph):
        RightDatabase.query, RightDatabase.graph = query, graph
        return answer(query, graph)

    monkeypatch.setattr(random_queries, "answer", remember)
    monkeypatch.setattr(random_queries, "KNOWN_GAPS", ())

    def run(database: type[RightDatabase], count: int = 200):
        reads = [i for i in range(count) if not isinstance(make(1, i).end, Write)]
        return search(database, 1, reads)

    return run


# --- Planted faults ------------------------------------------------------------------------


def test_right_answers_do_not_fail(stand_in):
    tally, failures = stand_in(RightDatabase)
    assert not failures
    assert set(tally) <= {"ok", "open"} and tally["ok"] > 100


def test_a_wrong_answer_is_found_and_cut_down(stand_in):
    class LosesARow(RightDatabase):
        def execute(self, text, values=None):
            rows = super().execute(text, values)
            return rows[1:] if "OPTIONAL" in text else rows

    _, failures = stand_in(LosesARow, 120)
    assert failures
    for failure in failures:
        assert failure.outcome.kind == "wrong"
        assert "OPTIONAL" in render(failure.query) and len(failure.query.clauses) <= 2
        shown = str(failure)
        assert (
            failure.graph.insert() in shown
            and f"--seeds 1 --only {failure.number}" in shown
        )


def test_a_refusal_that_is_not_listed_fails(stand_in):
    class Refuses(RightDatabase):
        def execute(self, text, values=None):
            if "OPTIONAL" in text:
                raise RuntimeError("no such clause")
            return super().execute(text, values)

    _, failures = stand_in(Refuses, 60)
    assert failures and {failure.outcome.kind for failure in failures} == {"refused"}


def outcome_of(query: Query, message: str) -> str:
    """What the search makes of a database that refuses the query with this message."""

    class Refuses(RightDatabase):
        def execute(self, text, values=None):
            if not text.startswith("INSERT"):
                raise RuntimeError(message)

        execute_cypher = execute

    return Runner(Refuses, GRAPH).run(query).kind


def test_a_gap_is_known_by_its_shape_and_its_text_together(monkeypatch):
    def has_exists(query):
        return any(isinstance(part, Exists) for part in random_queries.walk(query))

    gap = Gap("cannot do it", has_exists, "fix in 9.9.9", CYPHER, "never run")
    monkeypatch.setattr(random_queries, "KNOWN_GAPS", (gap,))

    def outcome(value, message, language=CYPHER):
        return outcome_of(Query(language, (node("a"),), returns(value)), message)

    shape, other = Exists(hop("a", None, None)), Property("a", "v")
    assert outcome(shape, "X001: cannot do it") == "gap"
    assert outcome(other, "X001: cannot do it") == "refused"
    assert outcome(shape, "X001: something else") == "refused"
    assert outcome(shape, "X001: cannot do it", GQL) == "refused"


@pytest.mark.parametrize("language", [GQL, CYPHER])
@pytest.mark.parametrize(("name", "kind"), [("b", "gap"), ("a", "refused")])
def test_a_where_after_an_order_is_a_gap_only_with_a_name_the_with_drops(
    name, kind, language
):
    by_k = Order(Property("a", "k"))
    for where in (
        Exists(node(name).body),
        Compare("=", Property(name, "v"), Literal(1)),
    ):
        keeps_a = Projection((Item("a", Name("a")),), order=by_k, where=where)
        query = Query(
            language, (node("a"), node("b"), keeps_a), returns(Property("a", "k"))
        )
        assert outcome_of(query, "Undefined variable 'x'") == kind


@pytest.mark.parametrize(
    ("star", "name", "kind"),
    [(True, "a", "gap"), (True, "b", "refused"), (False, "a", "refused")],
)
def test_a_group_in_a_sort_key_is_a_gap_only_with_a_name_an_earlier_with_dropped(
    star, name, kind
):
    group = GroupPattern(hop(name, None, None).paths[0], (2, 2))
    key = Exists(Body((PathPattern((NodePattern(), NodePattern()), (group,)),)))
    items = () if star else (Item("k", Name("k")),)
    query = Query(
        GQL,
        (
            node("a"),
            Projection((Item("k", Property("a", "k")),)),
            Projection(items, star=star, order=Order(key)),
        ),
        returns(Name("k")),
    )
    assert outcome_of(query, "'x' is bound outside it too") == kind


def test_a_gap_that_runs_again_is_reported(monkeypatch):
    class Refuses(RightDatabase):
        def execute_cypher(self, text, values=None):
            if text == "refused":
                raise RuntimeError("cannot do it")
            return []

    gaps = [
        Gap("cannot do it", bool, "fix in 9.9.9", CYPHER, text)
        for text in ("refused", "runs")
    ]
    monkeypatch.setattr(random_queries, "KNOWN_GAPS", gaps)
    assert gaps_that_run(Refuses) == gaps[1:]


@pytest.mark.parametrize("indexed", [True, False])
def test_a_write_runs_with_the_indexes_of_its_graph(indexed):
    class FailsWithAnIndex(RightDatabase):
        def create_property_index(self, key):
            self.indexed = True

        def execute(self, text, values=None):
            if getattr(self, "indexed", False):
                raise RuntimeError("no write with an index")
            return []

        execute_cypher = execute

    query = Query(CYPHER, (node("a"),), Write("delete", ("a",)))
    runner = Runner(FailsWithAnIndex, GRAPH, indexed=indexed)
    assert (runner.run(query).kind == "refused") == indexed


def test_no_aggregate_reads_the_row_number():
    for number in range(3_000):
        for part in random_queries.walk(make(2, number, "many")):
            if isinstance(part, Aggregate):
                assert Name(random_queries.NUMBER) not in random_queries.walk(part)


def test_a_crash_of_the_process_names_its_query(tmp_path):
    (tmp_path / "grafeo.py").write_text(
        "import os\n"
        "__version__ = 'stand-in'\n"
        "class GrafeoDB:\n"
        "    def execute(self, text, values=None):\n"
        "        if not text.startswith('INSERT'):\n"
        "            os.abort()\n"
        "    execute_cypher = execute\n"
        "    def create_property_index(self, key): pass\n",
        encoding="utf-8",
    )
    run = subprocess.run(
        [
            sys.executable,
            str(DIFFTEST / "random_queries.py"),
            "--seeds",
            "5",
            "6",
            "--count",
            "9",
        ],
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 1
    assert run.stdout.count("crashed, exit code") == 3, (
        "both seeds and the known gaps run"
    )
    first = make(5, 0)
    assert render(first) in run.stdout and "graph  INSERT" in run.stdout
    assert "--seeds 5 --only 0" in run.stdout and "--seeds 6 --only 0" in run.stdout


# --- The queries ------------------------------------------------------------------------------


def test_a_seed_makes_the_same_queries_each_time():
    texts = [render(make(3, number)) for number in range(300)]
    assert texts == [render(make(3, number)) for number in range(300)]
    assert len(set(texts)) > 280


def test_every_number_becomes_a_parameter():
    query = Query(
        CYPHER,
        (node("a"),),
        returns(Literal(3), Compare("=", Property("a", "v"), Literal(1))),
    )
    values: dict[str, int] = {}
    assert render(query, values) == "MATCH (a) RETURN $p0 AS r0, a.v = $p1 AS r1"
    assert values == {"p0": 3, "p1": 1}


# --- The right answers, by hand --------------------------------------------------------------

BOTH = (CYPHER, GQL)
V = Property("a", "v")
TWO_HOPS = Match(
    Body(
        (
            PathPattern(
                (NodePattern("a"), NodePattern(), NodePattern("b")),
                (EdgePattern(), EdgePattern()),
            ),
        )
    )
)


@pytest.mark.parametrize(
    ("languages", "clauses", "end", "rows"),
    [
        # A null node: its property is null, and a pattern from it matches nothing
        (
            BOTH,
            (node("a"), Match(hop("a", None, "b"), optional=True)),
            returns(Property("a", "k"), Property("b", "k")),
            [[0, 1], [1, 1], [2, None]],
        ),
        (
            BOTH,
            (node("a"), Match(hop("a", None, "b"), optional=True)),
            returns(Property("a", "k"), Count(hop("b", None, None))),
            [[0, 1], [1, 1], [2, 0]],
        ),
        # NOT and a comparison of a null are null, which a WHERE drops
        (
            BOTH,
            (Match(Body(node("a").body.paths, Not(Compare("=", V, Literal(1))))),),
            returns(Property("a", "k")),
            [[1]],
        ),
        # One MATCH uses an edge once in Cypher; GQL may repeat it
        ((CYPHER,), (TWO_HOPS,), returns(Property("a", "k")), [[0]]),
        ((GQL,), (TWO_HOPS,), returns(Property("a", "k")), [[0], [1]]),
        # An aggregate leaves nulls out; the sum of nothing is 0 in Cypher and null in GQL
        (
            BOTH,
            (node("a"),),
            returns(Aggregate("count"), Aggregate("count", V), Aggregate("sum", V)),
            [[3, 2, 3]],
        ),
        (
            (CYPHER,),
            (Match(Body(node("a").body.paths, Compare(">", V, Literal(9)))),),
            returns(Aggregate("sum", V), Aggregate("max", V)),
            [[0, None]],
        ),
        (
            (GQL,),
            (Match(Body(node("a").body.paths, Compare(">", V, Literal(9)))),),
            returns(Aggregate("sum", V), Aggregate("max", V)),
            [[None, None]],
        ),
        # A null sorts as the largest value
        (
            (CYPHER,),
            (node("a"),),
            returns(Property("a", "k"), order=Order(V, descending=True), limit=1),
            [[2]],
        ),
        # The name a WITH gives hides the one that came in
        (
            BOTH,
            (
                Match(hop("a", None, "b")),
                Projection((Item("a", Name("b")),), distinct=True),
            ),
            returns(Property("a", "k")),
            [[1]],
        ),
        # A WITH's WHERE reads a name the WITH drops, as in Cypher, since 0.6.5 (#859).
        # The row kept is the one whose dropped a has v > 1.
        (
            BOTH,
            (
                Match(hop("a", None, "b")),
                Projection(
                    (Item("c", Name("b")),),
                    where=Compare(">", Property("a", "v"), Literal(1)),
                ),
            ),
            returns(Property("c", "k")),
            [[1]],
        ),
        # ...the same read inside an EXISTS in that WHERE. k2 has no edge, so it
        # drops; the old GQL model saw no a there and kept all three nodes.
        (
            BOTH,
            (
                node("a"),
                Projection((Item("c", Name("a")),), where=Exists(hop("a", None, None))),
            ),
            returns(Property("c", "k")),
            [[0], [1]],
        ),
        # ...and through a DISTINCT (the WHERE runs before it)
        (
            BOTH,
            (
                Match(hop("a", None, "b")),
                Projection(
                    (Item("c", Name("b")),),
                    distinct=True,
                    where=Compare(">", Property("a", "v"), Literal(1)),
                ),
            ),
            returns(Property("c", "k")),
            [[1]],
        ),
        # The name the WITH gives wins over the dropped one it hides: a here is b
        (
            BOTH,
            (
                Match(hop("a", None, "b")),
                Projection(
                    (Item("a", Name("b")),),
                    where=Compare("=", Property("a", "k"), Literal(1)),
                ),
            ),
            returns(Property("a", "k")),
            [[1], [1]],
        ),
    ],
)
def test_the_right_answer(languages, clauses, end, rows):
    for language in languages:
        right = answer(Query(language, clauses, end), GRAPH)
        found = [dict(zip(right.kinds, row, strict=True)) for row in rows]
        assert right.fits(found), f"{language}: {right.show()}"
        assert not right.fits(found[1:]) and not right.fits([*found, found[0]])


GROUP_MATCH = Match(
    Body(
        (
            PathPattern(
                (NodePattern(None), NodePattern("z")),
                (
                    GroupPattern(
                        PathPattern(
                            (NodePattern("x"), NodePattern("y")),
                            (EdgePattern(">", None),),
                        ),
                        (1, 2),
                    ),
                ),
            ),
        )
    )
)
EDGE_MATCH = Match(
    Body(
        (PathPattern((NodePattern(None), NodePattern("z")), (EdgePattern(">", "e"),)),)
    )
)


@pytest.mark.parametrize(
    ("match", "where"),
    [
        # the quantified-group node list x used as a single node, in an EXISTS
        (
            GROUP_MATCH,
            Exists(
                Body(
                    (
                        PathPattern(
                            (NodePattern("x"), NodePattern(None)),
                            (EdgePattern(">", None),),
                        ),
                    )
                )
            ),
        ),
        # ...and inside a COUNT
        (
            GROUP_MATCH,
            Compare("=", Count(Body((PathPattern((NodePattern("x"),)),))), Literal(1)),
        ),
        # a single edge e used again as a repeated (list) edge (case 234)
        (
            EDGE_MATCH,
            Exists(
                Body(
                    (
                        PathPattern(
                            (NodePattern(None), NodePattern(None)),
                            (EdgePattern(">", "e", length=(2, 2)),),
                        ),
                    )
                )
            ),
        ),
    ],
)
def test_a_dropped_list_used_as_one_variable_is_an_error(match, where):
    """A GQL quantified pattern makes its variables lists (ISO/IEC 39075, 16.7), and a
    repeated edge is one flat list. Once a WITH's WHERE sees the names it drops, using
    such a list where a single node or edge is meant is GRAFEO-Q002 (#859), as Cypher
    refuses the same shape (since 0.6.5)."""
    query = Query(
        GQL,
        (match, Projection((Item("c", Name("z")),), where=where)),
        returns(Property("c", "k")),
    )
    with pytest.raises(InvalidQueryError):
        answer(query, GRAPH)


def test_an_aggregating_with_where_cannot_read_a_dropped_name():
    """An aggregating WITH's WHERE reads only its grouped and aggregated names, in both
    languages: WITH count(*) AS n drops a, so a.k in the WHERE is undefined."""
    for language in BOTH:
        query = Query(
            language,
            (
                node("a"),
                Projection(
                    (Item("n", Aggregate("count")),),
                    where=Compare("=", Property("a", "k"), Literal(1)),
                ),
            ),
            returns(Name("n")),
        )
        with pytest.raises(InvalidQueryError):
            answer(query, GRAPH)


@pytest.mark.parametrize(
    ("names", "end_label", "rows"),
    [
        # 0-3 by two ways, 0-1-3 and 0-2-3: apart by the list of the node in between
        (("x", None), None, 2),
        ((None, "y"), None, 2),
        # No name for it, so nothing tells them apart
        ((None, None), None, 1),
        # The condition holds in each turn: the second one starts at a C
        (("x", "y"), "P", 0),
    ],
)
def test_a_star_over_a_repeated_group(names, end_label, rows):
    graph = Graph(
        [Node(["P"], None), Node(["C"], None), Node(["C"], None), Node(["P"], None)],
        [
            Edge(0, 1, "K", 1),
            Edge(0, 2, "K", 1),
            Edge(1, 3, "K", 1),
            Edge(2, 3, "K", 1),
        ],
    )
    inner = PathPattern(
        (NodePattern(names[0]), NodePattern(names[1], end_label)), (EdgePattern(),)
    )
    path = PathPattern(
        (NodePattern("a"), NodePattern("b")), (GroupPattern(inner, (2, 2)),)
    )
    clauses = (Match(Body((path,))), Projection((), star=True, distinct=True))
    query = Query(GQL, clauses, returns(Aggregate("count")))
    assert answer(query, graph).groups == [[f"[{rows}]"]]
    label = f":{end_label}" if end_label else ""
    group = f"(({names[0] or ''})-[]->({names[1] or ''}{label})){{2,2}}"
    assert render(query) == (
        f"MATCH (a) {group} (b) WITH DISTINCT * RETURN count(*) AS r0"
    )


@pytest.mark.parametrize(
    ("length", "text", "rows"),
    [
        # It does not repeat: its node is that node, not a list
        (None, " ", [(0, 1, 1), (1, 1, 1)]),
        ((1, 1), "{1,1} ", [(0, 1, [1]), (1, 1, [1])]),
        # No turn: the nodes beside it are one, and the list is empty
        ((0, 0), "{0,0} ", [(0, 0, []), (1, 1, []), (2, 2, [])]),
        (
            (0, 1),
            "{0,1} ",
            [(0, 0, []), (1, 1, []), (2, 2, []), (0, 1, [1]), (1, 1, [1])],
        ),
    ],
)
def test_the_names_of_a_group(length, text, rows):
    inner = PathPattern((NodePattern("g0"), NodePattern("g1")), (EdgePattern(),))
    path = PathPattern(
        (NodePattern("a"), NodePattern("b")), (GroupPattern(inner, length),)
    )
    end = Function("items", "g1") if length else Property("g1", "k")
    query = Query(
        GQL,
        (Match(Body((path,))),),
        returns(Property("a", "k"), Property("b", "k"), end),
    )
    right = answer(query, GRAPH)
    found = [dict(zip(right.kinds, row, strict=True)) for row in rows]
    assert right.fits(found) and not right.fits(found[1:]), right.show()
    assert render(query).startswith(f"MATCH (a) ((g0)-[]->(g1)){text}(b) RETURN a.k")


@pytest.mark.parametrize(
    ("inner", "outer", "size", "count"),
    [
        # k0 -> k1 -> k1 -> k1 over the edges v 1, null, null; the condition asks each edge
        ((1, 2), (1, 1), None, 1),
        ((0, 1), (1, 1), None, 4),
        ((0, 1), (1, 2), None, 4 + 5),
        ((0, 1), None, 0, 3),
        ((0, 1), None, 1, 1),
    ],
)
def test_a_repeated_edge_with_a_condition_in_a_group(inner, outer, size, count):
    condition = Compare("<", Property("e", "v"), Literal(2))
    edge = EdgePattern(name="e", length=inner, condition=condition)
    asked = (
        Compare("=", Function("size", "e"), Literal(size)) if size is not None else None
    )
    group = GroupPattern(
        PathPattern((NodePattern(), NodePattern()), (edge,)), outer, asked
    )
    path = PathPattern((NodePattern(), NodePattern()), (group,))
    query = Query(GQL, (Match(Body((path,))),), returns(Aggregate("count")))
    assert answer(query, GRAPH).groups == [[f"[{count}]"]], render(query)


def test_a_write_reads_its_rows_before_it_writes():
    # Every node with an edge to another row's node goes, with its edges
    delete = Query(CYPHER, (Match(hop("a", None, "b")),), Write("delete", ("a",)))
    left = answer(delete, GRAPH)
    assert [record[1] for record in left.nodes] == [2] and not left.edges
    raised = Query(
        CYPHER, (node("a"),), Write("set", ("a",), "w", Count(hop("a", None, None)))
    )
    assert [record[-1] for record in answer(raised, GRAPH).nodes] == [0, 1, 1]


def test_an_answer_kept_from_before_a_change_is_found(stand_in):
    class KeepsAnswers(RightDatabase):
        """Never sees the INSERT that comes after a query."""

        def __init__(self):
            self.kept = None
            self.last = []

        def execute(self, text, values=None):
            if "MATCH" in text and "INSERT" in text:
                self.kept = self.last
            if "INSERT" in text:
                return []
            self.last = super().execute(text, values)
            return self.last if self.kept is None else self.kept

    _, failures = stand_in(KeepsAnswers, 800)
    assert failures
    assert {failure.note for failure in failures} == {", again after an INSERT"}
