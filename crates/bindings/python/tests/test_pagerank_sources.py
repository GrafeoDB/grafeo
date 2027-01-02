"""PageRank from chosen nodes: the `sources` argument (#889).

Every expected score is worked out by hand from the graph, in the comment beside it.
"""

import warnings

import grafeo
import pytest

pytestmark = pytest.mark.skipif(
    not hasattr(grafeo.GrafeoDB(), "algorithms"),
    reason="grafeo built without algos feature",
)

PAGERANK = "CALL grafeo.pagerank({}) YIELD node_id, score RETURN node_id, score"
INVALID_VALUE_TYPE = "22G03"
NOT_CONVERGED = "01Y01"
SETTLED = {"tolerance": 1e-12, "max_iterations": 1000}

# From one source a, every jump and the score of a node with no way out go back to a.
# On a -> b -> c that is a = 0.15 + 0.85 c, b = 0.85 a, c = 0.85 b.
A = 0.15 / (1 - 0.85**3)


def notes():
    """a -> b -> c, d -> b, and e alone, made after a node is deleted, so no id is a position."""
    db = grafeo.GrafeoDB()
    db.delete_node(db.create_node(["Gone"], {}).id)
    ids = {n: db.create_node(["Note"], {"id": n}).id for n in "abcde"}
    for source, target in [("a", "b"), ("b", "c"), ("d", "b")]:
        db.create_edge(ids[source], ids[target], "NEXT", {})
    return db, ids


def called(result):
    return {row["node_id"]: row["score"] for row in result}


def test_one_source_ranks_what_it_reaches():
    db, ids = notes()
    scores = db.algorithms.pagerank(sources=[ids["a"]], **SETTLED)
    expected = {"a": A, "b": 0.85 * A, "c": 0.85**2 * A}
    for n, score in expected.items():
        assert abs(scores[ids[n]] - score) < 1e-9, n
    assert scores[ids["d"]] == 0.0
    assert scores[ids["e"]] == 0.0


def test_a_source_is_found_by_its_id_not_its_position():
    db, ids = notes()
    assert [ids[n] for n in "abcde"] != list(range(5))
    # e, the last node, alone with no way out: the whole walk stays on it.
    scores = db.algorithms.pagerank(sources=[ids["e"]])
    assert abs(scores[ids["e"]] - 1.0) < 1e-12
    assert all(scores[ids[n]] == 0.0 for n in "abcd")


def test_the_walk_starts_on_the_sources():
    db, ids = notes()
    # No step taken: the start, in equal parts on a and d.
    start = db.algorithms.pagerank(sources=[ids["a"], ids["d"]], max_iterations=0)
    assert start == {ids[n]: 0.5 if n in "ad" else 0.0 for n in "abcde"}
    # One step from a: the jump puts 0.15 back on a and the walk 0.85 on b; nothing dangles
    # yet, since c and e hold nothing.
    one = db.algorithms.pagerank(sources=[ids["a"]], max_iterations=1)
    for n, score in {"a": 0.15, "b": 0.85, "c": 0.0, "d": 0.0, "e": 0.0}.items():
        assert abs(one[ids[n]] - score) < 1e-12, n


def test_every_node_as_a_source_is_plain_pagerank():
    db, ids = notes()
    everyone = list(ids.values())
    assert db.algorithms.pagerank(sources=everyone) == db.algorithms.pagerank()
    undirected = db.algorithms.pagerank(directed=False)
    assert db.algorithms.pagerank(sources=everyone, directed=False) == undirected


def test_the_order_and_repeats_of_sources_change_nothing():
    db, ids = notes()
    a, d = ids["a"], ids["d"]
    scores = db.algorithms.pagerank(sources=[a, d])
    assert scores == db.algorithms.pagerank(sources=[d, a, d])
    assert scores[d] > 0.0
    assert scores[ids["e"]] == 0.0


def test_two_sources_on_a_cycle_score_as_worked_by_hand():
    # p -> q, q -> p, q -> r, t -> p; r has no way out. From p and r, with d = 0.85, each step
    # puts (1 - d) / 2 + d r / 2 on each source and the edges carry the rest:
    # p = (1 - d) / 2 + d r / 2 + d q / 2 + d t, r = (1 - d) / 2 + d r / 2 + d q / 2,
    # q = d p, t = 0 (nothing reaches it). So p = r and p (2 - d - d^2) = 1 - d, where
    # 2 - d - d^2 = (1 - d)(2 + d): p = r = 1 / (2 + d), q = d / (2 + d).
    db = grafeo.GrafeoDB()
    ids = {n: db.create_node(["Step"], {"id": n}).id for n in "tpqr"}
    for source, target in [("p", "q"), ("q", "p"), ("q", "r"), ("t", "p")]:
        db.create_edge(ids[source], ids[target], "NEXT", {})
    scores = db.algorithms.pagerank(sources=[ids["p"], ids["r"]], **SETTLED)
    for n, score in {"p": 1 / 2.85, "q": 0.85 / 2.85, "r": 1 / 2.85}.items():
        assert abs(scores[ids[n]] - score) < 1e-9, n
    assert scores[ids["t"]] == 0.0


def test_undirected_sources_walk_both_ways():
    # Undirected, b has the three neighbours a, c and d, and each of them only b. From c:
    # a = d = 0.85 b / 3, c = 0.15 + 0.85 b / 3, b = 0.85 (a + c + d) = 0.85 (0.15 + 0.85 b),
    # so b = 0.85 * 0.15 / (1 - 0.85**2) = 0.85 / 1.85. Nothing reaches e.
    db, ids = notes()
    scores = db.algorithms.pagerank(sources=[ids["c"]], directed=False, **SETTLED)
    b = 0.85 / 1.85
    expected = {"a": 0.85 * b / 3, "b": b, "c": 0.15 + 0.85 * b / 3, "d": 0.85 * b / 3}
    for n, score in expected.items():
        assert abs(scores[ids[n]] - score) < 1e-9, n
    assert scores[ids["e"]] == 0.0


def test_an_empty_list_of_sources_is_an_error():
    db, _ = notes()
    with pytest.raises(grafeo.GrafeoError, match="'sources' is an empty list") as raised:
        db.algorithms.pagerank(sources=[])
    assert raised.value.error_code == "GRAFEO-Q006"


def test_a_source_that_is_not_a_node_is_named():
    db, ids = notes()
    with pytest.raises(grafeo.GrafeoError, match="source 999 is not a node") as raised:
        db.algorithms.pagerank(sources=[ids["a"], 999])
    assert raised.value.error_code == "GRAFEO-Q006"


def test_a_deleted_node_is_not_a_source():
    db, ids = notes()
    db.detach_delete_node(ids["d"])
    with pytest.raises(grafeo.GrafeoError, match=f"source {ids['d']} is not a node"):
        db.algorithms.pagerank(sources=[ids["d"]])
    assert set(db.algorithms.pagerank(sources=[ids["a"]])) == {ids[n] for n in "abce"}


def test_sources_stay_inside_a_projection():
    db, ids = notes()
    other = db.create_node(["Other"], {"id": "x"}).id
    db.create_edge(ids["c"], other, "NEXT", {})
    db.create_projection("notes", node_labels=["Note"])
    scores = db.algorithms.pagerank(sources=[ids["a"]], projection="notes", **SETTLED)
    assert set(scores) == set(ids.values())
    assert abs(scores[ids["a"]] - A) < 1e-9
    with pytest.raises(grafeo.GrafeoError, match=f"source {other} is not a node"):
        db.algorithms.pagerank(sources=[other], projection="notes")
    assert db.algorithms.pagerank(sources=[ids["a"]])[other] > 0.0


def test_with_key_the_sources_are_keys():
    db, ids = notes()
    scores = db.algorithms.pagerank(sources=["a"], key="id", **SETTLED)
    assert list(scores) == list("abcde")
    for n, score in {"a": A, "b": 0.85 * A, "c": 0.85**2 * A}.items():
        assert abs(scores[n] - score) < 1e-9, n
    assert scores["d"] == 0.0
    assert scores["e"] == 0.0
    # These keys sort like the node ids, so the scores are those by node id, to the last bit.
    by_id = db.algorithms.pagerank(sources=[ids["a"]], **SETTLED)
    assert scores == {n: by_id[ids[n]] for n in "abcde"}


@pytest.mark.parametrize("directed", [True, False])
def test_with_key_the_scores_are_the_same_for_any_insertion_order(directed):
    # Two triangles joined by a bridge, with a tail, made forwards and backwards.
    edges = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3), (5, 6)]
    made = []
    for reverse in (False, True):
        db = grafeo.GrafeoDB()
        order = range(6, -1, -1) if reverse else range(7)
        ids = {i: db.create_node(["Graph"], {"id": f"n{i}"}).id for i in order}
        for source, target in reversed(edges) if reverse else edges:
            db.create_edge(ids[source], ids[target], "REL", {})
        made.append(db)
    forward, backward = made
    scores = forward.algorithms.pagerank(sources=["n5", "n0"], directed=directed, key="id")
    again = backward.algorithms.pagerank(sources=["n0", "n5", "n0"], directed=directed, key="id")
    assert scores == again
    assert list(scores) == [f"n{i}" for i in range(7)]
    assert scores["n5"] > scores["n6"] > 0.0


def test_with_key_a_source_that_no_node_holds_is_named():
    db, ids = notes()
    with pytest.raises(grafeo.GrafeoError, match="source \"z\" is not the 'id' of any") as raised:
        db.algorithms.pagerank(sources=["a", "z"], key="id")
    assert raised.value.error_code == "GRAFEO-Q006"
    # A node id is no key: here the ids are numbers and the keys letters.
    with pytest.raises(grafeo.GrafeoError, match=f"source {ids['a']} is not the 'id' of any"):
        db.algorithms.pagerank(sources=[ids["a"]], key="id")
    with pytest.raises(grafeo.GrafeoError, match="'sources' is an empty list"):
        db.algorithms.pagerank(sources=[], key="id")


def test_with_key_sources_stay_inside_a_projection():
    db, ids = notes()
    other = db.create_node(["Other"], {"id": "x"}).id
    db.create_edge(ids["c"], other, "NEXT", {})
    db.create_projection("notes", node_labels=["Note"])
    scores = db.algorithms.pagerank(sources=["a"], projection="notes", key="id", **SETTLED)
    assert list(scores) == list("abcde")
    assert abs(scores["a"] - A) < 1e-9
    with pytest.raises(grafeo.GrafeoError, match="source \"x\" is not the 'id' of any"):
        db.algorithms.pagerank(sources=["x"], projection="notes", key="id")
    # x has no way out: on the whole graph the walk from it stays on it.
    assert abs(db.algorithms.pagerank(sources=["x"], key="id")["x"] - 1.0) < 1e-12


def test_with_key_a_source_is_found_as_keys_compare():
    # Two nodes cannot hold 1 and 1.0 as keys, since they compare equal; so 2.0 finds the
    # node whose key is 2. True is no number.
    db = grafeo.GrafeoDB()
    ids = {n: db.create_node(["Step"], {"id": n}).id for n in (1, 2, 3)}
    db.create_edge(ids[1], ids[2], "NEXT", {})
    # 2 has no way out: the whole walk stays on it.
    scores = db.algorithms.pagerank(sources=[2], key="id")
    assert abs(scores[2] - 1.0) < 1e-12
    assert scores[1] == 0.0
    assert scores[3] == 0.0
    assert db.algorithms.pagerank(sources=[2.0], key="id") == scores
    with pytest.raises(grafeo.GrafeoError, match="source true is not the 'id' of any"):
        db.algorithms.pagerank(sources=[True], key="id")


def test_with_key_one_bytes_value_is_not_a_list_of_sources():
    # A bytes value can be a key, so one without brackets is refused, as one str is, and
    # not read as a list of its bytes.
    db = grafeo.GrafeoDB()
    x, y = (db.create_node(["Blob"], {"id": value}).id for value in (b"x", b"y"))
    db.create_edge(x, y, "NEXT", {})
    # y has no way out: the whole walk stays on it.
    assert abs(db.algorithms.pagerank(sources=[b"y"], key="id")[b"y"] - 1.0) < 1e-12
    for one in (b"y", bytearray(b"y"), "y"):
        with pytest.raises(TypeError):
            db.algorithms.pagerank(sources=one, key="id")


def test_a_graph_handle_ranks_from_its_own_nodes():
    db, outside = notes()
    db.create_graph("g")
    handle = db.graph("g")
    ids = {n: handle.create_node(["Note"], {"id": n}).id for n in "abc"}
    for source, target in [("a", "b"), ("b", "c")]:
        handle.create_edge(ids[source], ids[target], "NEXT", {})
    scores = handle.algorithms.pagerank(sources=[ids["a"]], **SETTLED)
    assert set(scores) == set(ids.values())
    for n, score in {"a": A, "b": 0.85 * A, "c": 0.85**2 * A}.items():
        assert abs(scores[ids[n]] - score) < 1e-9, n
    # A node of the default graph is no node of g.
    e = outside["e"]
    assert e not in ids.values()
    with pytest.raises(grafeo.GrafeoError, match=f"source {e} is not a node"):
        handle.algorithms.pagerank(sources=[e])


@pytest.mark.requires("gql")
def test_a_source_made_in_an_open_transaction_is_a_node_only_there():
    db, _ = notes()
    tx = db.begin_transaction()
    tx.execute("INSERT (:Note {id: 'f'})")
    f = next(iter(tx.execute("MATCH (n:Note {id: 'f'}) RETURN id(n) AS i")))["i"]
    query = PAGERANK.format("{sources: $s}")
    # f alone, with no way out: the whole walk stays on it.
    inside = called(tx.execute(query, {"s": [f]}))
    assert abs(inside[f] - 1.0) < 1e-12
    with pytest.raises(grafeo.GrafeoError, match=f"source {f} is not a node"):
        db.execute(query, {"s": [f]})
    tx.rollback()


@pytest.mark.requires("gql")
def test_sources_can_come_in_a_whole_map_parameter():
    # With d = 0.5 from a: a = 0.5 + 0.5 c, b = 0.5 a, c = 0.5 b, so a = 0.5 / (1 - 0.5**3)
    # = 4 / 7, b = 2 / 7 and c = 1 / 7.
    db, ids = notes()
    config = {"sources": [ids["a"]], "damping": 0.5, **SETTLED}
    scores = called(db.execute(PAGERANK.format("$config"), {"config": config}))
    for n, score in {"a": 4 / 7, "b": 2 / 7, "c": 1 / 7}.items():
        assert abs(scores[ids[n]] - score) < 1e-9, n
    assert scores[ids["d"]] == 0.0


@pytest.mark.requires("gql")
def test_call_refuses_a_source_outside_the_projection():
    db, ids = notes()
    other = db.create_node(["Other"], {"id": "x"}).id
    db.create_projection("notes", node_labels=["Note"])
    query = PAGERANK.format("{projection: 'notes', sources: $s}")
    with pytest.raises(grafeo.GrafeoError, match=f"source {other} is not a node") as raised:
        db.execute(query, {"s": [other]})
    assert raised.value.error_code == "GRAFEO-Q006"
    assert set(called(db.execute(query, {"s": [ids["a"]]}))) == set(ids.values())


@pytest.mark.requires("gql")
def test_call_warns_when_the_walk_from_the_sources_has_not_settled():
    db, ids = notes()
    # With damping 1 there is no jump: from a the walk goes to b, to c and, c having no way
    # out, back to a, so it never settles, and after 100 steps (33 * 3 + 1) it is all on b.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = db.execute(PAGERANK.format("{sources: $s, damping: 1.0}"), {"s": [ids["a"]]})
    assert [w.code for w in result.warnings] == [NOT_CONVERGED]
    assert called(result) == {ids[n]: 1.0 if n == "b" else 0.0 for n in "abcde"}
    # At the default damping it settles, with no warning.
    assert db.execute(PAGERANK.format("{sources: $s}"), {"s": [ids["a"]]}).warnings == []


@pytest.mark.requires("gql")
def test_call_with_sources_matches_the_python_api():
    db, ids = notes()
    a, c = ids["a"], ids["c"]
    expected = db.algorithms.pagerank(sources=[a])
    assert called(db.execute(PAGERANK.format(f"{{sources: [{a}]}}"))) == expected
    assert called(db.execute(PAGERANK.format("{sources: $s}"), {"s": [a]})) == expected
    query = PAGERANK.format("{sources: $s, directed: false, damping: 0.5}")
    expected = db.algorithms.pagerank(sources=[c], directed=False, damping=0.5)
    assert called(db.execute(query, {"s": [c]})) == expected


@pytest.mark.requires("gql")
def test_call_with_a_projection_and_sources_matches_the_python_api():
    db, ids = notes()
    db.create_projection("notes", node_labels=["Note"])
    query = PAGERANK.format("{projection: 'notes', sources: $s}")
    expected = db.algorithms.pagerank(sources=[ids["a"]], projection="notes")
    assert called(db.execute(query, {"s": [ids["a"]]})) == expected


@pytest.mark.requires("gql")
def test_call_without_sources_runs_as_before():
    db, _ = notes()
    plain = db.algorithms.pagerank()
    assert called(db.execute(PAGERANK.format(""))) == plain
    assert called(db.execute(PAGERANK.format("0.85, 100, 0.000001, true"))) == plain


@pytest.mark.requires("gql")
@pytest.mark.parametrize(
    ("sources", "message", "code"),
    [
        ("[]", "'sources' is an empty list", "GRAFEO-Q006"),
        ("[999]", "source 999 is not a node", "GRAFEO-Q006"),
        ("[-1]", "sources must be non-negative, got -1", "GRAFEO-V001"),
        ("3", "Argument 'sources' of grafeo.pagerank must be a list", "GRAFEO-Q006"),
    ],
)
def test_call_refuses_bad_sources(sources, message, code):
    db, _ = notes()
    with pytest.raises(grafeo.GrafeoError, match=message) as raised:
        db.execute(PAGERANK.format(f"{{sources: {sources}}}"))
    assert raised.value.error_code == code


@pytest.mark.requires("gql")
@pytest.mark.parametrize(
    ("item", "kind"), [("0.5", "DECIMAL"), ("true", "BOOL"), ("'a'", "STRING")]
)
def test_an_item_that_is_no_node_id_is_an_argument_of_the_wrong_type(item, kind):
    db, _ = notes()
    with pytest.raises(grafeo.GrafeoError) as raised:
        db.execute(PAGERANK.format(f"{{sources: [{item}]}}"))
    assert raised.value.gql_status == INVALID_VALUE_TYPE, str(raised.value)
    expected = f"argument 'sources' of pagerank must be a list of node ids, got a {kind} value"
    assert expected in str(raised.value)
