"""Every kind of Python object is read as its type says, alone and inside a list, a tuple, a dict
and a property. A subclass is read as its base, unless it is an RDF term or stands for a number."""

import collections
import decimal
import enum

import grafeo
import pytest


class Text(str):
    pass


class Ratio(float):
    pass


class Row(dict):
    pass


class Rows(list):
    pass


class Colour(enum.StrEnum):
    RED = "red"


class Level(enum.IntEnum):
    HIGH = 3


# The next three are read as the numbers they stand for: pinned as it is today, not as a rule.
class TextThatCounts(str):
    def __index__(self):
        return 7


class RowWithARatio(dict):
    def __float__(self):
        return 2.5


class RowsWithARatio(list):
    def __float__(self):
        return 2.5


Point2 = collections.namedtuple("Point2", "x y")

KINDS = {
    "none": (None, None),
    "bool": (True, True),
    "int": (-5, -5),
    "int-64-bits": (2**63 - 1, 2**63 - 1),
    "int-past-64-bits": (2**63, decimal.Decimal(2**63)),
    "int-enum": (Level.HIGH, 3),
    "decimal": (decimal.Decimal("1.50"), decimal.Decimal("1.50")),
    "float": (0.1, 0.1),
    "whole-float": (2.0, 2.0),
    "float-subclass": (Ratio(0.1), 0.1),
    "text": ("Zo\u00eb \U0001f600", "Zo\u00eb \U0001f600"),
    "empty-text": ("", ""),
    "text-of-a-number": ("5", "5"),
    "text-with-a-zero": ("a\0b", "a\0b"),
    "text-subclass": (Text("Alix"), "Alix"),
    "text-enum": (Colour.RED, "red"),
    "text-that-counts": (TextThatCounts("Alix"), 7),
    "iri": (grafeo.IRI("http://ex.org/alix"), grafeo.IRI("http://ex.org/alix")),
    "literal": (grafeo.Literal("chat", "fr"), grafeo.Literal("chat", "fr")),
    "bytes": (b"G\0", b"G\0"),
    "list": ([1, "a", 0.1, None], [1, "a", 0.1, None]),
    "empty-list": ([], []),
    "list-of-floats": ([0.1, 2.5], [0.1, 2.5]),
    "list-subclass": (Rows([1, 0.1]), [1, 0.1]),
    "list-with-a-ratio": (RowsWithARatio([1]), 2.5),
    "vector": (grafeo.vector([0.1, 2]), [0.10000000149011612, 2.0]),
    "tuple": ((1, "a"), [1, "a"]),
    "tuple-of-floats": ((0.1, 2.5), [0.1, 2.5]),
    "named-tuple": (Point2(1, 0.1), [1, 0.1]),
    "dict": ({"b": 1, "a": {"c": [0.1]}}, {"a": {"c": [0.1]}, "b": 1}),
    "empty-dict": ({}, {}),
    "dict-with-a-subclass-key": ({Text("k"): 1}, {"k": 1}),
    "dict-subclass": (Row(a=1), {"a": 1}),
    "ordered-dict": (collections.OrderedDict(b=1, a=2), {"a": 2, "b": 1}),
    "default-dict": (collections.defaultdict(int, a=1), {"a": 1}),
    "dict-with-a-ratio": (RowWithARatio(a=1), 2.5),
}

REFUSED = {
    "int-past-38-digits": (10**39, "has more than 38 digits"),
    "text-that-is-no-unicode": ("\ud800", "Unsupported Python type: str"),
    "set": ({1}, "Unsupported Python type: set"),
    "key-that-is-no-text": ({1: 2}, "Dict key must be string: TypeError"),
    "key-that-is-no-unicode": ({"\ud800": 1}, "Dict key must be string: UnicodeEncodeError"),
}

PLACES = {
    "alone": lambda value: value,
    "in-a-list": lambda value: [value, 1],
    "beside-a-float": lambda value: [2.5, value],
    "in-a-dict": lambda value: {"k": value},
}


def kinds(cases):
    return pytest.mark.parametrize("value, expected", cases.values(), ids=cases.keys())


def in_places():
    return pytest.mark.parametrize("place", PLACES.values(), ids=PLACES.keys())


def assert_same(back, expected):
    """Equal, and of the same types all the way down: `1 == 1.0 == True`."""
    assert repr(back) == repr(expected)


@in_places()
@kinds(KINDS)
def test_a_parameter_is_read_as_its_type(value, expected, place):
    db = grafeo.GrafeoDB()
    back = db.execute("RETURN $x AS v", {"x": place(value)}).scalar()
    assert_same(back, place(expected))


@kinds(KINDS)
def test_a_tuple_reads_its_items_as_a_list_does(value, expected):
    db = grafeo.GrafeoDB()
    assert_same(db.execute("RETURN $x AS v", {"x": (value, 1)}).scalar(), [expected, 1])


@kinds(KINDS)
def test_a_property_is_read_as_a_parameter_is(value, expected):
    db = grafeo.GrafeoDB()
    db.create_node(["K"], {"v": value})
    assert_same(db.execute("MATCH (n:K) RETURN n.v AS v").scalar(), expected)


@in_places()
@kinds(REFUSED)
def test_a_value_grafeo_has_no_type_for_is_refused(value, expected, place):
    db = grafeo.GrafeoDB()
    with pytest.raises(ValueError, match=expected) as error:
        db.execute("RETURN $x AS v", {"x": place(value)})
    assert str(error.value).startswith("parameter 'x': ")
