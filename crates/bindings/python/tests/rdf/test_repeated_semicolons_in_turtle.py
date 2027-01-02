"""Turtle allows an empty verb after a semicolon in a predicate-object list.

Turtle 1.1 grammar rule 7, predicateObjectList ::= verb objectList (';' (verb
objectList)?)*, lets the verb after a ';' be missing, so a repeated ';' is not
an error: "a ;; b" is two pairs and a trailing ';' adds nothing. Published 0.6.5
rejects a second ';' with a Turtle parse error ("the text is no Turtle"), so
both pairs are lost. A single trailing ';' already parses, so it is the control.

Turtle text is loaded through load_rdf_text, an API call a gtest cannot make, so
this is a binding test; the SPARQL half of the same rule is the gtest
repeated_semicolons_in_a_property_list.gtest.
"""

import grafeo
import pytest

pytestmark = pytest.mark.skipif(
    not hasattr(grafeo.GrafeoDB(), "load_rdf_text"),
    reason="grafeo built without the RDF triple store",
)

PREFIX = "@prefix ex: <http://ex.org/> .\n"
P = "PREFIX ex: <http://ex.org/> "

SEMICOLON_XFAIL = pytest.mark.xfail(
    strict=True,
    raises=grafeo.GrafeoError,
    reason=(
        "spec: Turtle 1.1 grammar rule 7 predicateObjectList allows an empty "
        "verb after the semicolon; issue: fix in 0.6.7"
    ),
)


def _count(db):
    # COUNT comes back as an xsd:integer Literal; int() gives the plain value.
    return int(list(db.execute_sparql("SELECT (COUNT(*) AS ?n) WHERE { ?s ?p ?o }"))[0]["n"])


def _matches(db, pattern):
    q = P + f"SELECT (COUNT(*) AS ?n) WHERE {{ {pattern} }}"
    return int(list(db.execute_sparql(q))[0]["n"])


class TestRepeatedSemicolons:
    @SEMICOLON_XFAIL
    def test_two_semicolons_keep_both_pairs(self):
        db = grafeo.GrafeoDB()
        db.load_rdf_text(PREFIX + "ex:vincent ex:knows ex:jules ;; ex:age 42 .", "turtle")
        assert _count(db) == 2
        assert _matches(db, "ex:vincent ex:knows ex:jules") == 1
        assert _matches(db, "ex:vincent ex:age 42") == 1

    @SEMICOLON_XFAIL
    def test_repeated_trailing_semicolons_keep_one_pair(self):
        db = grafeo.GrafeoDB()
        db.load_rdf_text(PREFIX + "ex:vincent ex:age 42 ; ; .", "turtle")
        assert _count(db) == 1
        assert _matches(db, "ex:vincent ex:age 42") == 1

    @SEMICOLON_XFAIL
    def test_two_semicolons_in_a_blank_node_property_list(self):
        db = grafeo.GrafeoDB()
        db.load_rdf_text(
            PREFIX + "ex:vincent ex:knows [ ex:age 42 ;; ex:city ex:amsterdam ] .",
            "turtle",
        )
        assert _count(db) == 3
        assert _matches(db, "ex:vincent ex:knows ?b . ?b ex:age 42 . ?b ex:city ex:amsterdam") == 1


class TestSingleTrailingSemicolon:
    """Control, right on 0.6.5: one trailing semicolon parses and loses nothing."""

    def test_keeps_both_pairs(self):
        db = grafeo.GrafeoDB()
        db.load_rdf_text(PREFIX + "ex:vincent ex:knows ex:jules ; ex:age 42 ; .", "turtle")
        assert _count(db) == 2
        assert _matches(db, "ex:vincent ex:knows ex:jules") == 1
        assert _matches(db, "ex:vincent ex:age 42") == 1
