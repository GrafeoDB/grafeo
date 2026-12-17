"""Write `0.6.3/backed-up.grafeo`, its WAL and `0.6.3/backed-up-chain/`: a full backup whose
chain a later release continues (#713).

The WAL directory holds the backup cursor, so the next incremental backup of the database goes on
from the full one. Run it with the released wheel, from the repository root:

    uv run --no-project --python 3.13 --with grafeo==0.6.3 python \\
        crates/grafeo-engine/tests/fixtures/released/write_backed_up.py

Regenerate it only to add content: `tests/kept_copy.rs` describes what it holds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import grafeo

TARGET = Path("crates/grafeo-engine/tests/fixtures/released/0.6.3/backed-up.grafeo")
CHAIN = TARGET.with_name("backed-up-chain")

STATEMENTS = [
    "INSERT (:Person {name: 'Richard', city: 'Amsterdam'})-[:WORKS_WITH]->(:Person {name: 'Jared', city: 'Berlin'})",
    "INSERT (:Person {name: 'Gilfoyle', city: 'Prague'})",
]


def main() -> None:
    if len(sys.argv) != 1:
        print("usage: write_backed_up.py", file=sys.stderr)
        sys.exit(2)
    if TARGET.exists() or CHAIN.exists():
        print(
            f"{TARGET} or {CHAIN} exists; remove both first to regenerate them",
            file=sys.stderr,
        )
        sys.exit(2)
    db = grafeo.GrafeoDB(str(TARGET))
    for statement in STATEMENTS:
        db.execute(statement)
    db.backup_full(str(CHAIN))
    db.close()
    (CHAIN / "backup.lock").unlink()
    # JSON ignores the final newline the end-of-file hook would add, so the committed bytes are
    # the ones written here.
    wal = TARGET.with_name(TARGET.name + ".wal")
    for text in (CHAIN / "backup_manifest.json", wal / "backup_cursor.meta"):
        text.write_bytes(text.read_bytes() + b"\n")


if __name__ == "__main__":
    main()
