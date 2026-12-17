"""Write `0.6.3/before-lazy-open.grafeo` and its sidecar WAL: a file with eager-open chunks (#713).

0.6.3 writes section version 4 of the graph store, without counts. The file holds what a first
checkpoint in version 5 and the kept copy must get right: rows of two labels, deleted rows, a
unique constraint, a property, a vector and a text index, edges, and a named graph. Two more
sessions then end without `close()`, so the WAL holds their writes. Run it with the released
wheel, from the repository root:

    uv run --no-project --python 3.13 --with grafeo==0.6.3 python \\
        crates/grafeo-engine/tests/fixtures/released/write_before_lazy_open.py

Regenerate it only to add content: `tests/lazy_open.rs` describes what it holds.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import grafeo

TARGET = Path(
    "crates/grafeo-engine/tests/fixtures/released/0.6.3/before-lazy-open.grafeo"
)

CLOSED = [
    "CREATE CONSTRAINT person_name FOR (p:Person) ON (p.name) UNIQUE",
    "CREATE INDEX person_city FOR (p:Person) ON (p.city)",
    (
        "UNWIND range(0, 299) AS i INSERT (:Person {name: 'person ' || CAST(i AS STRING),"
        " city: CASE WHEN i % 3 = 0 THEN 'Amsterdam' WHEN i % 3 = 1 THEN 'Berlin' ELSE 'Prague' END,"
        " commits: i * 7, emb: vector([i % 7 + 0.5, i % 11 + 0.5, i % 5 + 0.5])})"
    ),
    "MATCH (p:Person) WHERE p.commits % 70 = 0 SET p:Founder",
    (
        "MATCH (a:Person), (b:Person) WHERE b.commits = a.commits + 7"
        " INSERT (a)-[:WORKS_WITH {since: 2014 + a.commits % 6}]->(b)"
    ),
    "MATCH (a:Person {name: 'person 8'}), (b:Person {name: 'person 88'}) INSERT (a)-[:FUNDS]->(b)",
    (
        "INSERT (:Product {name: 'Nucleus', pitch: 'compression in the cloud'}),"
        " (:Product {name: 'Pied Piper', pitch: 'lossless compression for everyone'}),"
        " (:Product {name: 'Not Hotdog', pitch: 'tells a hotdog from other food'})"
    ),
    "CREATE VECTOR INDEX person_emb ON :Person(emb) DIMENSION 3 METRIC 'euclidean'",
    "CREATE INDEX product_pitch FOR (p:Product) ON (p.pitch) USING TEXT",
    "MATCH (p:Person) WHERE p.commits % 91 = 0 DETACH DELETE p",
    "CREATE GRAPH hooli",
    "USE hooli INSERT (:Person {name: 'Gavin'})-[:OWNS]->(:Product {name: 'Nucleus'})",
]

#: What each session that ends without `close()` writes: it changes, adds and deletes rows of the
#: closed file, in both graphs.
UNCLOSED = [
    [
        "INSERT (:Person {name: 'Dinesh', city: 'Amsterdam', commits: 1001, emb: vector([0.1, 0.2, 0.3])})",
        "MATCH (p:Person {name: 'person 1'}) SET p.city = 'Vienna', p:Founder",
        "MATCH (p:Person {name: 'person 2'}) DETACH DELETE p",
        "USE hooli INSERT (:Person {name: 'Hoover'})",
    ],
    [
        "INSERT (:Product {name: 'Box', pitch: 'compression in a data center'})",
        "MATCH (p:Person {name: 'person 4'}) REMOVE p.city",
        "MATCH (a:Person {name: 'Dinesh'}), (b:Person {name: 'person 5'}) INSERT (a)-[:FUNDS]->(b)",
        "MATCH (:Person {name: 'person 5'})-[w:WORKS_WITH]->() DELETE w",
    ],
]


def run(path: Path, statements: list[str]) -> grafeo.GrafeoDB:
    db = grafeo.GrafeoDB(str(path))
    for statement in statements:
        db.execute(statement)
    return db


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--unclosed":
        # Leave the writes in the WAL: no close, no checkpoint.
        db = run(TARGET, UNCLOSED[int(sys.argv[2])])  # noqa: F841 (kept open to the exit)
        os._exit(0)
    if len(sys.argv) != 1:
        print("usage: write_before_lazy_open.py", file=sys.stderr)
        sys.exit(2)
    if TARGET.exists():
        print(f"{TARGET} exists; remove it first to regenerate it", file=sys.stderr)
        sys.exit(2)
    run(TARGET, CLOSED).close()
    for session in range(len(UNCLOSED)):
        subprocess.run(
            [sys.executable, __file__, "--unclosed", str(session)], check=True
        )
    for spill in TARGET.parent.glob("before-lazy-open.grafeo.spill*"):
        spill.rmdir()


if __name__ == "__main__":
    main()
