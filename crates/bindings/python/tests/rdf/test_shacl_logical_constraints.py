"""SHACL's logical constraints test each value node (SHACL 1.0 sections 4.6.1 to 4.6.4).

In a property shape, `sh:not`, `sh:and`, `sh:or` and `sh:xone` are checked against every value
the path reaches, and a failing value is reported with its `value`. On a node shape the focus
node is the value, and the result carries it too.

The data: `ex:a ex:p ex:v1, ex:v2`, where `ex:v1` is an `ex:Good` and `ex:v2` an `ex:Bad`. The
member shapes: `ex:IsGood` (class `ex:Good`), `ex:IsBad` (class `ex:Bad`), `ex:IsIri` (an IRI),
`ex:IsLiteral` (a literal).
"""

import pytest
from grafeo import GrafeoDB

pytestmark = pytest.mark.requires("shacl")

PREFIXES = """
@prefix ex: <urn:ex:> .
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
"""
DATA = (
    PREFIXES
    + """
ex:a ex:p ex:v1 , ex:v2 .
ex:v1 rdf:type ex:Good .
ex:v2 rdf:type ex:Bad .
"""
)
MEMBERS = """
ex:IsGood sh:class ex:Good .
ex:IsBad sh:class ex:Bad .
ex:IsIri sh:nodeKind sh:IRI .
ex:IsLiteral sh:nodeKind sh:Literal .
"""
SHAPES = "urn:shapes"
SH = "http://www.w3.org/ns/shacl#"


def validate(shapes: str) -> dict:
    db = GrafeoDB()
    db.load_rdf_text(DATA, "turtle")
    db.load_rdf_text(PREFIXES + MEMBERS + shapes, "turtle", SHAPES)
    return db.validate_shacl(SHAPES)


def on_values(constraint: str) -> dict:
    """A property shape on `ex:p` of `ex:a` holding `constraint`."""
    return validate(
        f"ex:S a sh:NodeShape ; sh:targetNode ex:a ; sh:property [ sh:path ex:p ; {constraint} ] ."
    )


def failing(report: dict) -> list[tuple[str, str | None]]:
    return sorted((result["focus_node"], result.get("value")) for result in report["results"])


def of_a(value: str) -> tuple[str, str]:
    return ("<urn:ex:a>", f"<urn:ex:{value}>")


@pytest.mark.parametrize(
    ("constraint", "component", "failing_values"),
    [
        ("sh:not ex:IsLiteral", "Not", []),
        ("sh:not ex:IsIri", "Not", ["v1", "v2"]),
        ("sh:not ex:IsBad", "Not", ["v2"]),
        ("sh:and ( ex:IsGood ex:IsIri )", "And", ["v2"]),
        ("sh:and ( ex:IsIri )", "And", []),
        ("sh:or ( ex:IsGood ex:IsBad )", "Or", []),
        ("sh:or ( ex:IsGood )", "Or", ["v2"]),
        ("sh:xone ( ex:IsGood ex:IsBad )", "Xone", []),
        ("sh:xone ( ex:IsGood ex:IsIri )", "Xone", ["v1"]),
    ],
)
def test_a_logical_constraint_in_a_property_shape_tests_each_value(
    constraint, component, failing_values
):
    report = on_values(constraint)
    assert failing(report) == [of_a(value) for value in failing_values], report["results_text"]
    assert report["conforms"] is (not failing_values)
    for result in report["results"]:
        assert result["source_constraint_component"] == f"{SH}{component}ConstraintComponent"


def test_sh_not_fails_every_value_that_conforms_to_its_shape():
    # Both values are IRIs.
    assert failing(on_values("sh:not ex:IsIri ; sh:not ex:IsGood")) == [
        of_a("v1"),
        of_a("v1"),
        of_a("v2"),
    ]


def test_a_logical_constraint_on_a_node_shape_reports_the_focus_node_as_its_value():
    report = validate("ex:S a sh:NodeShape ; sh:targetNode ex:v2 ; sh:not ex:IsBad .")
    assert failing(report) == [("<urn:ex:v2>", "<urn:ex:v2>")], report["results_text"]
    assert report["conforms"] is False
