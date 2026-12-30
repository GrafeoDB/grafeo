"""Write `<version>/float-lists*.grafeo`: what 0.6.4 made of Python lists of floats.

The Python package stored a list of only floats as a vector of 32-bit floats before
0.6.5, also inside a dict, where GQL stored the same list as a list: one UNIQUE or NODE
KEY rule could then hold both. `float-lists-twice.grafeo` does, closed, and
`float-lists-twice-unflushed.grafeo` with all of it in the WAL. Run this with the released
wheel, from the repository root:

    uv run --no-project --python 3.13 --with grafeo==0.6.4 python \\
        crates/grafeo-engine/tests/fixtures/released/write_float_lists.py

Regenerate it only to add content.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import grafeo

OUT = Path("crates/grafeo-engine/tests/fixtures/released")


def write_twice(target: Path) -> grafeo.GrafeoDB:
    """Each rule's nodes: Gus with the vector, Mia with the list it equals."""
    db = grafeo.GrafeoDB(str(target))
    db.execute("CREATE CONSTRAINT one_row FOR (r:Reading) ON (r.row) UNIQUE")
    db.execute("CREATE CONSTRAINT room_key FOR (r:Room) ON (r.row) NODE KEY")
    db.execute("CREATE CONSTRAINT seat_key FOR (s:Seat) ON (s.city, s.row) NODE KEY")
    for label in ["Reading", "Room", "Seat"]:
        db.create_node(
            [label], {"name": "Gus", "city": "Amsterdam", "row": [19.99, 5.25]}
        )
        db.execute(
            f"INSERT (:{label} {{name: 'Mia', city: 'Amsterdam', row: [19.99, 5.25]}})"
        )
    return db


def main() -> None:
    folder = OUT / grafeo.__version__
    if sys.argv[1:] == ["unflushed"]:
        _open = write_twice(folder / "float-lists-twice-unflushed.grafeo")
        # while it is open: a close, or the last use of it gone, checkpoints
        os._exit(0)
    folder.mkdir(exist_ok=True)
    wanted = {
        name: folder / f"float-lists{name}.grafeo"
        for name in ["", "-twice", "-twice-unflushed"]
    }
    missing = {name: target for name, target in wanted.items() if not target.exists()}
    if not missing:
        print(f"{folder} has every file; remove one to regenerate it", file=sys.stderr)
        sys.exit(2)
    if "" in missing:
        write_forms(missing[""])
    if "-twice" in missing:
        write_twice(missing["-twice"]).close()
    if "-twice-unflushed" in missing:
        subprocess.run([sys.executable, __file__, "unflushed"], check=True)


def write_forms(target: Path) -> None:
    db = grafeo.GrafeoDB(str(target))
    db.create_node(
        ["Doc"],
        {
            "name": "Alix",
            "emb": [19.99, 5.25, 0.1],
            "meta": {"row": [0.1, 0.2], "counts": [1, 2]},
        },
    )
    db.execute("CREATE CONSTRAINT one_row FOR (r:Reading) ON (r.row) UNIQUE")
    db.create_node(["Reading"], {"name": "Gus", "row": [19.99, 5.25]})
    db.create_node(["Event"], {"name": "Mia", "at": [1766500000000, 7]})
    db.create_node(["Event"], {"name": "Jules", "at": [1766500000001, 7]})
    db.create_node(["Item"], {"name": "Django", "emb": [1.0, 0.5], "tag": [0.1, 0.2]})
    db.execute(
        "CREATE VECTOR INDEX item_emb ON :Item(emb) DIMENSION 2 METRIC 'euclidean'"
    )
    db.close()


if __name__ == "__main__":
    main()
