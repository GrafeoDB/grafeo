"""A query error's caret markers stay on the line they mark.

An error shows the query line it points at and a line of carets under it, with at least one
caret. The carets stop at that line's end, also when the error's span runs on into later lines,
so an error near the end of a short line in a long query does not draw a line of carets as long
as the rest of the query; a point at the line's end draws one caret just past it.
"""

import re

import pytest
from grafeo import GrafeoDB, GrafeoError

SHOWN = re.compile(r"^ (\d+) \| (.*)$")
CARETS = re.compile(r"^   \| (.*)$")

# A short line with the error, then a long one, so carets that ran on would be longer than it.
LONG = "x" * 200
QUERIES = [
    ("execute", f"MATCH (n)\nWHERE n.name = 'Alix\nRETURN n.name AS {LONG}"),
    ("execute", f"MATCH (n:Person {{name: 'Gus') RETURN n\n// {LONG}"),
    (
        "execute_sparql",
        f"SELECT * WHERE {{\n  ?s ?p <http://ex.org/a\n  ?s <http://ex.org/{LONG}> ?o }}",
    ),
    ("execute_sparql", f"SELECT ?s WHERE {{ ?s ?p ?o \n FILTER( {LONG}"),
]


def caret_lines(message: str) -> list[tuple[str, str]]:
    """Each shown query line with the caret line under it."""
    lines = message.splitlines()
    pairs = []
    for at, line in enumerate(lines[:-1]):
        shown = SHOWN.match(line)
        carets = CARETS.match(lines[at + 1])
        if shown and carets:
            pairs.append((shown.group(2), carets.group(1)))
    return pairs


@pytest.mark.parametrize(("method", "query"), QUERIES)
def test_the_carets_stop_at_the_end_of_their_line(method, query):
    db = GrafeoDB()
    if not hasattr(db, method):
        pytest.skip(f"this build has no {method}")
    with pytest.raises(GrafeoError) as raised:
        getattr(db, method)(query)
    pairs = caret_lines(str(raised.value))
    assert any("^" in carets for _, carets in pairs), f"no line with carets:\n{raised.value}"
    for shown, carets in pairs:
        drawn = carets.rstrip()
        # One caret just past the line's end marks a point there, where a missing token goes.
        at_the_end = len(drawn) == len(shown) + 1 and drawn.strip() == "^"
        assert len(drawn) <= len(shown) or at_the_end, f"carets past the line:\n{shown}\n{carets}"
        assert set(carets.strip()) <= {"^"}
