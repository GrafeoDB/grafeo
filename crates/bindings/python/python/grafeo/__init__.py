"""
Grafeo - A high-performance, embeddable graph database.

This module provides Python bindings for the Grafeo graph database,
offering a Pythonic interface for graph operations and GQL queries.

Example:
    >>> from grafeo import GrafeoDB
    >>> db = GrafeoDB()
    >>> node = db.create_node(["Person"], {"name": "Alix", "age": 30})
    >>> result = db.execute("MATCH (n:Person) RETURN n")
    >>> for row in result:
    ...     print(row)
"""

from grafeo.grafeo import (
    DatabaseClosedError,
    Date,
    Duration,
    Edge,
    GrafeoCorruptionError,
    GrafeoDB,
    GrafeoError,
    GrafeoLockedError,
    GrafeoPermissionError,
    GraphHandle,
    Node,
    Point,
    QueryResult,
    QueryWarning,
    ResultStream,
    Session,
    Time,
    Timestamp,
    Value,
    ZonedDateTime,
    __version__,
    build_info,
    features,
    simd_support,
    vector,
)
from grafeo.terms import IRI, BlankNode, Literal

__all__ = [
    "GrafeoDB",
    "GrafeoError",
    "DatabaseClosedError",
    "GrafeoCorruptionError",
    "GrafeoLockedError",
    "GrafeoPermissionError",
    "GraphHandle",
    "Node",
    "Edge",
    "QueryResult",
    "QueryWarning",
    "ResultStream",
    "Session",
    "Value",
    "Date",
    "Duration",
    "Point",
    "Time",
    "Timestamp",
    "ZonedDateTime",
    "__version__",
    "build_info",
    "features",
    "simd_support",
    "vector",
    "IRI",
    "BlankNode",
    "Literal",
]
