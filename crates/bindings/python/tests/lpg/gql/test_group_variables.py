"""A name inside a repeated pattern arrives as a list of its nodes or edges."""

import grafeo
import pytest


@pytest.fixture
def db():
    db = grafeo.GrafeoDB()
    db.execute(
        "INSERT (:Person {name: 'Alix'})-[:KNOWS {w: 1}]->(:Person {name: 'Gus'})"
        "-[:KNOWS {w: 2}]->(:Person {name: 'Mia'})"
    )
    return db


@pytest.mark.parametrize("quantifier", ["{2}", "{2,3}"])
def test_nodes_and_edges_of_a_repeated_pattern_are_lists(db, quantifier):
    rows = list(db.execute(f"MATCH ((x)-[e:KNOWS]->(y)){quantifier} RETURN x, e, y"))
    assert len(rows) == 1
    assert [node["name"] for node in rows[0]["x"]] == ["Alix", "Gus"]
    assert [node["_labels"] for node in rows[0]["x"]] == [["Person"], ["Person"]]
    assert [edge["w"] for edge in rows[0]["e"]] == [1, 2]
    assert [node["name"] for node in rows[0]["y"]] == ["Gus", "Mia"]


def test_a_pattern_repeated_once_gives_lists_of_one(db):
    rows = list(db.execute("MATCH ((x)-[:KNOWS]->(m)-[:KNOWS]->(y)){1} RETURN x, m, y"))
    names = [{key: [node["name"] for node in row[key]] for key in "xmy"} for row in rows]
    assert names == [{"x": ["Alix"], "m": ["Gus"], "y": ["Mia"]}]


def test_a_property_of_such_a_list_is_an_error(db):
    with pytest.raises(grafeo.GrafeoError, match="'y' is a list here"):
        db.execute("MATCH ((x)-[:KNOWS]->(y)){1,2} RETURN y.name")
