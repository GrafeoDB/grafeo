"""SHACL conformance: `conforms` is true only when validation gives no result (SHACL 1.0, 3.6.1).

The severity of a result says how serious it is; it has no part in conformance, so a warning or
an info makes a report not conform, as a violation does.
"""

import pytest
from grafeo import GrafeoDB

pytestmark = pytest.mark.requires("shacl")

PREFIXES = """
@prefix ex: <urn:ex:> .
@prefix sh: <http://www.w3.org/ns/shacl#> .
"""
DATA = PREFIXES + "ex:alix a ex:Person . ex:gus a ex:Person ; ex:city 'Amsterdam' ."
SHAPES = "urn:shapes"


def validate(severity: str) -> dict:
    """Every person needs a city, with `severity`: Alix has none."""
    db = GrafeoDB()
    db.load_rdf_text(DATA, "turtle")
    db.load_rdf_text(
        PREFIXES
        + "ex:S a sh:NodeShape ; sh:targetClass ex:Person ; sh:property [ "
        + f"sh:path ex:city ; sh:minCount 1 ; sh:severity sh:{severity} ] .",
        "turtle",
        SHAPES,
    )
    return db.validate_shacl(SHAPES)


@pytest.mark.parametrize("severity", ["Violation", "Warning", "Info"])
def test_a_result_of_any_severity_makes_the_report_not_conform(severity):
    report = validate(severity)
    assert [(r["focus_node"], r["severity"]) for r in report["results"]] == [
        ("<urn:ex:alix>", severity)
    ]
    assert report["conforms"] is False


def test_a_report_without_results_conforms():
    db = GrafeoDB()
    db.load_rdf_text(DATA, "turtle")
    db.load_rdf_text(
        PREFIXES
        + "ex:S a sh:NodeShape ; sh:targetClass ex:Person ; sh:property [ "
        + "sh:path ex:city ; sh:maxCount 1 ; sh:severity sh:Warning ] .",
        "turtle",
        SHAPES,
    )
    report = db.validate_shacl(SHAPES)
    assert report["results"] == []
    assert report["conforms"] is True
