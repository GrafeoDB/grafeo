"""Write `<version>/vectors.grafeo` and `<version>/vectors-directory/`: a vector index (#711).

Releases before 0.6.4 do not save vector indexes: an open builds them from the rows.
Both databases hold the rows and index of `0.6.3/vectors.grafeo`, written the same way:
50 docs and a vector index on `:Doc(emb)` of 3 dimensions, then `close()`. One is a
single file, the other a WAL directory. Run this with the released wheel, from the
repository root:

    uv run --no-project --python 3.13 --with grafeo==0.5.44 python \\
        crates/grafeo-engine/tests/fixtures/released/write_vectors.py

Regenerate it only to add content.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import grafeo

OUT = Path("crates/grafeo-engine/tests/fixtures/released")


def write(target: Path) -> None:
    db = grafeo.GrafeoDB(str(target))
    for n in range(50):
        db.execute(
            f"INSERT (:Doc {{n: {n}, emb: vector([{n % 7}.0, {n % 11}.0, {n % 5}.0])}})"
        )
    db.execute(
        "CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 3 METRIC 'euclidean'"
    )
    db.close()
    spill = target.with_name(target.name + ".spill")
    if spill.exists():
        shutil.rmtree(spill)


def main() -> None:
    if len(sys.argv) != 1:
        print("usage: write_vectors.py", file=sys.stderr)
        sys.exit(2)
    out = OUT / grafeo.__version__
    targets = [out / "vectors.grafeo", out / "vectors-directory"]
    for target in targets:
        if target.exists():
            print(f"{target} exists; remove it first to regenerate it", file=sys.stderr)
            sys.exit(2)
    out.mkdir(parents=True, exist_ok=True)
    for target in targets:
        write(target)
        print(target)


if __name__ == "__main__":
    main()
