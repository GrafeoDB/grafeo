"""`SET x = null` and `SET x += null` change nothing, so they claim nothing.

Two open transactions that run such a SET on one node or relationship both commit; the second
failed with a write conflict (GRAFEO-T001). A SET that changes a property still conflicts, which
shows the test can see one.
"""

import pytest
from grafeo import GrafeoDB, GrafeoError


def graph():
    db = GrafeoDB()
    db.execute("INSERT (:P {name: 'Alix', age: 30})-[:KNOWS {since: 2020}]->(:P {name: 'Gus'})")
    return db


def both_run(db, first, second, params=None):
    """Two transactions open at once, each runs its statement, then both commit in order."""
    one = db.begin_transaction()
    two = db.begin_transaction()
    one.execute(first, params or {})
    two.execute(second, params or {})
    one.commit()
    two.commit()


@pytest.mark.parametrize(
    ("statement", "params"),
    [
        ("MATCH (n:P {name: 'Alix'}) SET n = null", None),
        ("MATCH (n:P {name: 'Alix'}) SET n += null", None),
        ("MATCH (n:P {name: 'Alix'}) SET n += $m", {"m": None}),
        ("MATCH ()-[r:KNOWS]->() SET r = null", None),
        ("MATCH ()-[r:KNOWS]->() SET r += $m", {"m": None}),
    ],
)
def test_two_transactions_setting_null_both_commit(statement, params):
    db = graph()
    both_run(db, statement, statement, params)
    rows = list(
        db.execute("MATCH (a:P {name: 'Alix'})-[r:KNOWS]->() RETURN a.age AS age, r.since AS since")
    )
    assert rows == [{"age": 30, "since": 2020}]


def test_two_transactions_setting_a_value_conflict():
    db = graph()
    statement = "MATCH (n:P {name: 'Alix'}) SET n.age = 31"
    with pytest.raises(GrafeoError) as raised:
        both_run(db, statement, statement)
    assert raised.value.error_code == "GRAFEO-T001"
