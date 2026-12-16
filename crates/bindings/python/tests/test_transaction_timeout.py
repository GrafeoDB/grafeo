"""A query in a transaction takes a timeout of its own, as one on the database does."""

import math

import grafeo
import pytest

COUNT = "MATCH (p:Person) RETURN count(p) AS people"
# Runs past a microsecond on any machine: a one-row count on a cached plan may not.
SLOW = "UNWIND range(1, 1000000) AS i RETURN count(i) AS n"


def people(query_timeout):
    db = grafeo.GrafeoDB(query_timeout=query_timeout)
    db.create_node(["Person"], {"name": "Alix"})
    return db


def count(result):
    return [list(row.values()) for row in result]


def test_a_query_of_a_transaction_stops_at_its_timeout():
    db = people(None)
    with pytest.raises(grafeo.GrafeoError) as on_database:
        db.execute(SLOW, timeout=1e-6)
    tx = db.begin_transaction()
    with pytest.raises(grafeo.GrafeoError) as in_transaction:
        tx.execute(SLOW, timeout=1e-6)
    tx.rollback()
    assert type(in_transaction.value) is type(on_database.value)
    assert in_transaction.value.gql_status == on_database.value.gql_status
    assert "GRAFEO-Q003" in str(in_transaction.value)


def test_a_timeout_is_for_one_query_and_the_next_has_the_databases():
    db = people(1e-6)
    tx = db.begin_transaction()
    assert count(tx.execute(COUNT, timeout=math.inf)) == [[1]]
    assert count(tx.execute(COUNT, None, timeout=60)) == [[1]]
    with pytest.raises(grafeo.GrafeoError, match="GRAFEO-Q003"):
        tx.execute(SLOW)
    tx.rollback()


def test_a_timeout_of_none_keeps_the_databases():
    db = people(1e-6)
    tx = db.begin_transaction()
    with pytest.raises(grafeo.GrafeoError, match="GRAFEO-Q003"):
        tx.execute(SLOW, timeout=None)
    tx.rollback()


@pytest.mark.parametrize("seconds", [0, -1, -math.inf, math.nan])
def test_a_timeout_that_is_not_positive_is_refused_and_runs_nothing(seconds):
    db = people(None)
    with db.begin_transaction() as tx:
        with pytest.raises(ValueError, match="timeout must be a positive number of seconds"):
            tx.execute("INSERT (:Person {name: 'Gus'})", timeout=seconds)
        assert count(tx.execute(COUNT)) == [[1]]


def test_the_timeout_is_by_name_only():
    db = people(None)
    with db.begin_transaction() as tx, pytest.raises(TypeError):
        tx.execute(COUNT, None, 60)


def test_a_transaction_that_ended_refuses_a_timed_query():
    db = people(None)
    tx = db.begin_transaction()
    tx.commit()
    with pytest.raises(RuntimeError, match="completed transaction"):
        tx.execute(COUNT, timeout=60)
