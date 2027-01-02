"""key= distinguishes nodes by numerical value across int, float and decimal.

An algorithm's key= re-keys the result by a node property and requires the keys
to be distinct. A float and a larger decimal are different numbers (float 2^60
is 1152921504606846976, the decimal is 1152921504606847000), so keying by them
must give two entries. Published 0.6.5 reads the float by its shortest text
beside a decimal, so it treats the two as one key and raises a duplicate-key
error. Part of #907 (reported by Threadwise).
"""

import grafeo
import pytest

pytestmark = pytest.mark.skipif(
    not hasattr(grafeo.GrafeoDB(), "algorithms"),
    reason="grafeo built without algos feature",
)

# float 2^60, integer 2^60+1, decimal 1152921504606847000: a < b < c by value.
A = "1.152921504606846976e18"
B = "1152921504606846977"
C = "1152921504606847000M"


def _build(values):
    """One node per value (property v), chained by an edge so PageRank runs."""
    db = grafeo.GrafeoDB()
    db.execute("INSERT " + ", ".join(f"(:N {{id: '{i}', v: {v}}})" for i, v in enumerate(values)))
    for i in range(len(values) - 1):
        db.execute(f"MATCH (x:N {{id: '{i}'}}), (y:N {{id: '{i + 1}'}}) INSERT (x)-[:R]->(y)")
    return db


def test_key_keeps_a_float_and_a_colliding_decimal_apart():
    # The float and the decimal collide under 0.6.5's comparison, so key= raises
    # a duplicate-key error; they are distinct numbers and should give two keys.
    db = _build([A, C])
    result = db.algorithms.pagerank(key="v")
    assert len(result) == 2


def test_key_keeps_all_three_numbers_apart():
    # Control: with the integer between them the three keys are distinct today.
    db = _build([A, B, C])
    result = db.algorithms.pagerank(key="v")
    assert len(result) == 3


def test_key_by_a_string_property_is_unaffected():
    # Control: keying by a distinct string property always gives one per node.
    db = _build([A, B, C])
    result = db.algorithms.pagerank(key="id")
    assert sorted(result.keys()) == ["0", "1", "2"]
