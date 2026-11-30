"""A query error's caret markers stay on the line they mark.

An error shows the query line it points at and a line of carets under it. The carets stop at
that line's end, also when the error's span runs on into later lines, so an error near the end
of a short line in a long query does not draw a line of carets as long as the rest of the query.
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
    for shown, carets in caret_lines(str(raised.value)):
        assert len(carets.rstrip()) <= len(shown), f"carets past the line:\n{shown}\n{carets}"
        assert set(carets.strip()) <= {"^"}


def test_some_error_shows_its_line_with_carets():
    # The check above holds for any message; at least one of these errors draws carets.
    db = GrafeoDB()
    shown = []
    for method, query in QUERIES:
        if hasattr(db, method):
            try:
                getattr(db, method)(query)
            except GrafeoError as error:
                shown += [carets for _, carets in caret_lines(str(error)) if "^" in carets]
    assert shown, "no error showed a caret line"
