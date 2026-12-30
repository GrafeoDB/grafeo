"""Write `0.6.4/constraint-on-a-declared-label.grafeo`: a constraint 0.6.4 did not check.

A graph type declares `Stop`, a UNIQUE constraint is on it, and the default graph holds two stops
of one name. The graph `plain`, which has no graph type, holds one stop. Run it with the released wheel, from the repository root:

    uv run --no-project --python 3.13 --with grafeo==0.6.4 python \\
        crates/grafeo-engine/tests/fixtures/released/write_constraint_on_a_declared_label.py

`tests/constraints_on_declared_labels.rs` describes what it holds.
"""

from __future__ import annotations

from pathlib import Path

import grafeo

TARGET = Path(
    "crates/grafeo-engine/tests/fixtures/released/0.6.4/constraint-on-a-declared-label.grafeo"
)

if TARGET.exists():
    raise SystemExit(f"{TARGET} exists: remove it first")
db = grafeo.GrafeoDB(str(TARGET))
for statement in [
    "CREATE GRAPH TYPE lines { (:Stop {name STRING, k INT64}) }",
    "CREATE CONSTRAINT r FOR (n:Stop) ON (n.name) UNIQUE",
    "INSERT (:Stop {name: 'a', k: 1}), (:Stop {name: 'a', k: 2}), (:Stop {name: 'b', k: 3})",
    "CREATE GRAPH plain",
    "USE GRAPH plain INSERT (:Stop {name: 'a', k: 4})",
]:
    db.execute(statement)
db.close()
