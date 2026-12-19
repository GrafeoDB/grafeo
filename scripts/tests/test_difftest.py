"""Tests for scripts/difftest (the comparison and the corpus; no grafeo build needed).

Run: uv run --with pytest python -m pytest scripts/tests
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "difftest"))

import corpus
import difftest


def rows(*values, ordered=False, columns=("x",)):
    return {
        "query": "q",
        "ordered": ordered,
        "columns": list(columns),
        "rows": [list(v) for v in values],
    }


def error(text):
    return {"query": "q", "ordered": False, "error": text}


def write_results(path: Path, results: dict, version="0.0.0") -> Path:
    payload = {"meta": {"version": version, "commit": None}, "results": results}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# --- normalize ---------------------------------------------------------------


def test_normalize_makes_floats_comparable():
    assert difftest.normalize(0.1 + 0.2) == 0.3
    assert difftest.normalize(float("nan")) == {"float": "NaN"}
    assert difftest.normalize(float("-inf")) == {"float": "-Infinity"}
    assert difftest.normalize(True) is True


def test_normalize_sorts_map_keys_and_keeps_list_order():
    value = {"b": [3, 1], "a": (2.5, None)}
    assert difftest.normalize(value) == {"a": [2.5, None], "b": [3, 1]}
    assert list(difftest.normalize(value)) == ["a", "b"]


def test_normalize_uses_an_entities_dict_form():
    class Node:
        def to_dict(self):
            return {"name": "Alix", "id": 0}

    assert difftest.normalize(Node()) == {"type": "Node", "id": 0, "name": "Alix"}


# --- canonical and differing --------------------------------------------------


class IRI(str):
    """A stand-in for `grafeo.IRI` (a str subclass)."""


class Literal(str):
    """A stand-in for `grafeo.Literal`, with its datatype and language."""

    def __new__(cls, text, datatype, language=None):
        literal = super().__new__(cls, text)
        literal.datatype = datatype
        literal.language = language
        return literal


IRI.__module__ = Literal.__module__ = "grafeo.terms"


def test_normalize_keeps_an_rdf_terms_kind_type_and_language():
    xsd = "http://www.w3.org/2001/XMLSchema#"
    assert difftest.normalize(IRI("http://ex.org/a")) == {
        "term": "iri",
        "value": "http://ex.org/a",
    }
    assert difftest.normalize(Literal("1", xsd + "integer")) == {
        "term": "literal",
        "value": "1",
        "datatype": xsd + "integer",
    }
    tagged = difftest.normalize(Literal("x", "rdf:langString", "en"))
    assert tagged["language"] == "en"
    # A term and a plain string with the same text differ, and so do two datatypes.
    assert difftest.normalize(IRI("1")) != difftest.normalize("1")
    assert difftest.normalize(Literal("1", xsd + "integer")) != difftest.normalize(
        Literal("1", xsd + "string")
    )


def test_unordered_rows_compare_as_a_multiset():
    assert difftest.canonical(rows([1], [2])) == difftest.canonical(rows([2], [1]))
    assert difftest.canonical(rows([1], [1])) != difftest.canonical(rows([1]))


def test_ordered_rows_compare_in_order():
    first = rows([1], [2], ordered=True)
    second = rows([2], [1], ordered=True)
    assert difftest.canonical(first) != difftest.canonical(second)


def blank(label):
    return {"term": "blank", "value": label}


def test_blank_labels_count_only_by_which_terms_share_one():
    """A store makes blank labels up per run: two runs that differ only in the labels
    are equal, ordered or not, but a result where two terms share a label differs from
    one where they do not."""
    for ordered in (True, False):
        first = rows(
            [blank("g1a_b1"), 1], [blank("g1a_b2"), blank("g1a_b1")], ordered=ordered
        )
        second = rows(
            [blank("g9f_b1"), 1], [blank("g9f_b2"), blank("g9f_b1")], ordered=ordered
        )
        shared = rows(
            [blank("g9f_b1"), 1], [blank("g9f_b1"), blank("g9f_b1")], ordered=ordered
        )
        assert difftest.fingerprint(first) == difftest.fingerprint(second)
        assert difftest.fingerprint(first) != difftest.fingerprint(shared)
    # Unordered rows are sorted with the labels left out, so the store's row order does
    # not decide the names.
    assert difftest.canonical(
        rows([blank("x"), 2], [blank("y"), 1])
    ) == difftest.canonical(rows([blank("p"), 1], [blank("q"), 2]))
    # A blank node and an IRI with the same text still differ.
    iri = {"term": "iri", "value": "b1"}
    assert difftest.canonical(rows([blank("b1")])) != difftest.canonical(rows([iri]))


def test_an_ask_result_is_its_boolean():
    """An ASK that gives a boolean (no rows) compares and prints by it, and differs
    from the row an older build gave."""
    yes, no = {"boolean": True}, {"boolean": False}
    assert difftest.canonical(yes) == ["boolean", True]
    assert difftest.differing({"A1|sparql": yes}, {"A1|sparql": no}) == ["A1|sparql"]
    assert difftest.differing({"A1|sparql": rows([])}, {"A1|sparql": yes}) == [
        "A1|sparql"
    ]
    assert difftest.summary(yes) == "boolean true"


def test_a_value_that_changes_type_differs():
    old = {"A1|gql": rows([1]), "A2|gql": rows([1]), "A3|gql": rows([True])}
    new = {"A1|gql": rows([1.0]), "A2|gql": rows([True]), "A3|gql": rows([True])}
    assert difftest.differing(old, new) == ["A1|gql", "A2|gql"]


def test_differing_lists_changed_cases_in_corpus_order():
    old = {
        "A10|gql": rows([1]),
        "A2|gql": rows([1]),
        "B1|cypher": rows([1]),
        "C1|gql": rows([1]),
    }
    new = {
        "A10|gql": rows([2]),
        "A2|gql": error("boom"),
        "B1|cypher": rows([1]),
        "D1|gql": rows(),
    }
    assert difftest.differing(old, new) == ["A2|gql", "A10|gql"]


# --- the reviewed list --------------------------------------------------------


def test_read_reviewed_skips_comments_and_blank_lines(tmp_path):
    path = tmp_path / "reviewed.txt"
    path.write_text(
        "# 0.5.44 against 0.5.43\n\nA1|gql 0123456789 Edges keep their values (#482)\n",
        encoding="utf-8",
    )
    assert difftest.read_reviewed(path) == {
        "A1|gql": ("0123456789", "Edges keep their values (#482)")
    }


@pytest.mark.parametrize(
    "text",
    [
        "A1|gql 0123456789\n",  # no reason
        "A1 0123456789 no language\n",
        "A1|gql 0123456789 one\nA1|gql 0123456789 two\n",  # listed twice
    ],
)
def test_read_reviewed_rejects_malformed_lines(tmp_path, text):
    path = tmp_path / "reviewed.txt"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        difftest.read_reviewed(path)


def gate_files(tmp_path, reviewed_lines):
    old = write_results(
        tmp_path / "old.json", {"A1|gql": rows([1]), "A2|gql": rows([5])}
    )
    new = write_results(
        tmp_path / "new.json", {"A1|gql": rows([2]), "A2|gql": rows([5])}
    )
    reviewed = tmp_path / "reviewed.txt"
    reviewed.write_text(
        "".join(f"{line}\n" for line in reviewed_lines), encoding="utf-8"
    )
    return old, new, reviewed


def test_compare_passes_when_every_difference_is_reviewed(tmp_path, capsys):
    digest = difftest.fingerprint(rows([2]))
    old, new, reviewed = gate_files(tmp_path, [f"A1|gql {digest} A1 now returns 2"])
    assert difftest.compare(old, new, reviewed) == 0
    assert "all reviewed" in capsys.readouterr().out


def test_compare_fails_on_a_difference_nobody_reviewed(tmp_path, capsys):
    old, new, reviewed = gate_files(tmp_path, [])
    assert difftest.compare(old, new, reviewed) == 1
    out = capsys.readouterr().out
    assert "[NOT REVIEWED]" in out
    assert f"to review: A1|gql {difftest.fingerprint(rows([2]))}" in out


def test_compare_fails_when_a_reviewed_result_changed_since(tmp_path, capsys):
    digest = difftest.fingerprint(rows([3]))
    old, new, reviewed = gate_files(
        tmp_path, [f"A1|gql {digest} A1 returned 3 when reviewed"]
    )
    assert difftest.compare(old, new, reviewed) == 1
    assert "[CHANGED SINCE THE REVIEW]" in capsys.readouterr().out


def test_compare_fails_when_a_reviewed_difference_is_gone(tmp_path, capsys):
    digest = difftest.fingerprint(rows([2]))
    old, new, reviewed = gate_files(
        tmp_path,
        [f"A1|gql {digest} A1 now returns 2", f"A2|gql {digest} A2 changed once"],
    )
    assert difftest.compare(old, new, reviewed) == 1
    assert "A2|gql [NO LONGER DIFFERENT]" in capsys.readouterr().out


def test_a_varying_case_passes_whether_or_not_it_differs(tmp_path, capsys):
    """A `~` line: the old build's result varies, so the case may also not differ."""
    digest = difftest.fingerprint(rows([2]))
    varies = difftest.fingerprint(rows([5]))
    old, new, reviewed = gate_files(
        tmp_path,
        [
            f"A1|gql ~{digest} A1 now returns 2",
            f"A2|gql ~{varies} A2 varies in the old build",
        ],
    )
    assert difftest.compare(old, new, reviewed) == 0
    out = capsys.readouterr().out
    assert "=== A1|gql [reviewed]" in out
    assert "A2|gql" not in out
    assert "all reviewed" in out


@pytest.mark.parametrize("key", ["A1|gql", "A2|gql"])  # A1 differs, A2 does not
def test_a_varying_case_fails_when_its_new_result_changed(tmp_path, capsys, key):
    """A `~` line still checks the new result, also when the old build agrees."""
    reviewed_a1 = f"A1|gql {difftest.fingerprint(rows([2]))} A1 now returns 2"
    varying = f"{key} ~{difftest.fingerprint(rows([3]))} returned 3 when reviewed"
    lines = [varying] if key == "A1|gql" else [reviewed_a1, varying]
    old, new, reviewed = gate_files(tmp_path, lines)
    assert difftest.compare(old, new, reviewed) == 1
    assert f"=== {key} [CHANGED SINCE THE REVIEW]" in capsys.readouterr().out


def test_compare_without_a_reviewed_list_only_reports(tmp_path, capsys):
    old, new, _ = gate_files(tmp_path, [])
    assert difftest.compare(old, new) == 0
    out = capsys.readouterr().out
    assert "=== A1|gql [changed]" in out
    assert "REVIEW" not in out


# --- running a case ------------------------------------------------------------


class PanicException(BaseException):
    """Stands in for pyo3's PanicException, which a Rust panic raises: a BaseException."""


class Database:
    """Answers `execute` from a list: an exception is raised, anything else returned."""

    def __init__(self, *answers):
        self.answers = list(answers)

    def execute(self, query, params=None):
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    execute_cypher = execute_sql = execute_sparql = execute


def test_a_query_that_panics_is_an_error_result_and_the_run_goes_on():
    db = Database(
        PanicException("assertion failed: count <= Self::MAX_CAPACITY"), [{"n": 1}]
    )
    assert difftest.run_case(db, "gql", "q") == {
        "error": "assertion failed: count <= Self::MAX_CAPACITY"
    }
    assert difftest.run_case(db, "gql", "q") == {"columns": ["n"], "rows": [[1]]}


def test_a_query_that_fails_is_an_error_result():
    db = Database(ValueError("GRAFEO-Q001: syntax error\n  --> query:1:1"))
    assert difftest.run_case(db, "gql", "q") == {"error": "GRAFEO-Q001: syntax error"}


@pytest.mark.parametrize("stop", [KeyboardInterrupt(), SystemExit(1)])
def test_an_interrupt_or_exit_stops_the_run(stop):
    with pytest.raises(type(stop)):
        difftest.run_case(Database(stop), "gql", "q")


# --- parity --------------------------------------------------------------------


def test_parity_reports_languages_that_disagree(tmp_path, capsys):
    results = {
        "A1|gql": rows([1], columns=("n",)),
        "A1|cypher": rows([1], columns=("a.n",)),  # column names may differ
        "A2|gql": rows([1]),
        "A2|cypher": rows([2]),
        "A3|gql": error("gql error"),
        "A3|cypher": error("cypher error"),  # both fail: they agree
        "A4|gql": rows([1]),
        "A4|cypher": error("unsupported"),
        "A5|gql": rows([1]),  # GQL only
    }
    path = write_results(tmp_path / "results.json", results)
    assert difftest.parity(path) == 1
    out = capsys.readouterr().out
    assert "=== A2:" in out and "=== A4:" in out
    assert "=== A1:" not in out and "=== A3:" not in out
    assert "2 cases where GQL and Cypher disagree" in out


# --- the corpus ------------------------------------------------------------------


def test_case_ids_are_unique():
    ids = [case.id for case in corpus.CASES]
    assert len(ids) == len(set(ids))


def test_cases_name_known_languages_and_fixtures():
    for case in corpus.CASES:
        assert case.languages and set(case.languages) <= corpus.LANGUAGES, case.id
        assert case.fixture in corpus.FIXTURES, case.id
        assert re.fullmatch(r"[A-Z]+\d+", case.id), case.id


WRITES = re.compile(r"\b(INSERT|CREATE|SET|REMOVE|DELETE|MERGE|DROP)\b", re.IGNORECASE)
# A quoted string, with backslash escapes: query text inside one is a value.
STRING_LITERAL = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"")


def writes_outside_strings(query: str) -> bool:
    return WRITES.search(STRING_LITERAL.sub("''", query)) is not None


def test_a_write_keyword_counts_only_outside_a_string():
    assert writes_outside_strings("MATCH (n) DETACH DELETE n")
    assert writes_outside_strings("CALL p('x') YIELD v SET v.a = 1")
    assert not writes_outside_strings(
        r"CALL p('it\'s\' DETACH DELETE n') YIELD v RETURN v"
    )
    assert not writes_outside_strings('RETURN "CREATE (n)" AS text')


def test_only_the_write_fixtures_have_writing_cases():
    # Each fixture is built once and shared by its cases, so a write would change
    # what later cases see. The write fixtures (`corpus.WRITE_FIXTURES`) are the
    # exception: databases of their own, whose cases run in corpus order and read
    # what the writes before them left. A write keyword inside a string literal is
    # a value (BZ2 passes query text as an argument that must run nothing).
    for case in corpus.CASES:
        if case.fixture in corpus.WRITE_FIXTURES:
            continue
        assert not writes_outside_strings(case.query), case.id


def test_a_write_fixture_serves_only_its_sections():
    # A write fixture's cases read what the writes before them left, so a case of
    # another section on it would see those writes: each one is used by the
    # sections it names only.
    for case in corpus.CASES:
        sections = corpus.WRITE_FIXTURES.get(case.fixture)
        if sections is not None:
            section = re.match(r"[A-Z]+", case.id).group()
            assert section in sections, (case.id, case.fixture)
    for fixture in corpus.WRITE_FIXTURES:
        assert fixture in corpus.FIXTURES, fixture
