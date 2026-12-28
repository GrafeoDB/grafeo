"""Write `<version>/many-cuts.grafeo`: a row group in several runs of chunks.

A chunk holds at most 1 MiB, counted before its values are encoded, so the few long texts
the 8,000 people and as many edges share cut both tables in several runs of rows while
the file stays small. Run this with the released wheel, from the repository root:

    uv run --no-project --python 3.13 --with grafeo==0.6.4 python \\
        crates/grafeo-engine/tests/fixtures/released/write_many_cuts.py

Regenerate it only to add content.
"""

from __future__ import annotations

from pathlib import Path

import grafeo

OUT = Path("crates/grafeo-engine/tests/fixtures/released")
PEOPLE = 8_000


def text(row: int) -> str:
    """One of three texts of about 400 characters."""
    return ["Vincent Vega ", "Jules Winnfield ", "Mia Wallace "][row % 3] * 30


def main() -> None:
    target = OUT / grafeo.__version__ / "many-cuts.grafeo"
    db = grafeo.GrafeoDB(str(target))
    rows = [[i, text(i)] for i in range(PEOPLE)]
    db.execute(
        "UNWIND $rows AS row INSERT (:Person {i: row[0], bio: row[1]})", {"rows": rows}
    )
    db.execute(
        "MATCH (a:Person), (b:Person) WHERE b.i = a.i + 1 INSERT (a)-[:KNOWS {i: a.i, note: a.bio}]->(b)"
    )
    db.close()


if __name__ == "__main__":
    main()
