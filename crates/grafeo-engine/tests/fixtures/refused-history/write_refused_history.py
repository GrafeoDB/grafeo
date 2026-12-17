"""Writes database files that 0.6.0 to 0.6.3 refuse to open, each with the content it had.

A deleted edge that history keeps is in three places of a file: its own row group and the edge lists
of its two ends. When the start of the history moved past the delete (time passed, or the setting
changed), those releases rewrote only the row groups that had changed, and then refused the file. The
test `refused_history_files` opens each one with today's code:

    uv run --no-project --python 3.12 --with grafeo==0.6.3 python write_refused_history.py OUT_DIR

writes OUT_DIR/<version>/<case>.grafeo and beside it <case>.txt: the rows of READS from the open
database just before its close, and where the file still has history, the same at the epoch after the
delete. A file that opens after all is an error, so the fixtures are only made with a release that
refuses them.
"""

import datetime
import os
import sys
import time

import grafeo

WINDOW = datetime.timedelta(seconds=4)
GROUP = 122_880  # rows of one row group

EDGE_ROWS = (
    "RETURN type(x) AS t, x.id AS x, x.stars AS s, x.note AS note, "
    "labels(a)[0] AS la, a.id AS a, labels(b)[0] AS lb, b.id AS b ORDER BY t, x"
)
READS = {
    "nodes": "MATCH (n) RETURN labels(n)[0] AS l, n.id AS id, n.name AS name, n.about AS about, n.score AS score, "
    "n.open AS open, n.tags AS tags, CAST(n.since AS STRING) AS since ORDER BY l, id",
    "edges": f"MATCH (a)-[x]->(b) {EDGE_ROWS}",
    "backwards": f"MATCH (b)<-[x]-(a) {EDGE_ROWS}",
    "by value": "MATCH (d:Dev) WHERE d.name IN ['dev 10', 'dev 11'] RETURN d.id AS id ORDER BY id",
    "by text": "MATCH (p:Project) WHERE text_score(p.about, 'hotdog') > 0.0 RETURN p.id AS id ORDER BY id",
    "by vector": "MATCH (d:Dev) WHERE euclidean_distance(d.taste, vector([10.0, 1.0])) < 1.5 RETURN d.id AS id ORDER BY id",
}

PEOPLE = (
    "UNWIND range(1, 50) AS i INSERT (:Dev {id: i, name: 'dev ' || CAST(i AS STRING), score: i + 0.5, "
    "open: i % 2 = 0, tags: ['rust', 'wasm'], since: DATE '2016-04-24', taste: vector([i, 1.0])})"
)
PROJECTS = (
    "UNWIND range(1, 50) AS i INSERT (:Project {id: i, about: "
    "CASE WHEN i % 10 = 0 THEN 'hotdog' ELSE 'middle out' END || ' ' || CAST(i AS STRING)})"
)
STARRED = (
    "MATCH (d:Dev), (p:Project) WHERE d.id = p.id "
    "INSERT (d)-[:STARRED {id: p.id, stars: p.id * 7, note: 'note ' || CAST(p.id AS STRING)}]->(p)"
)
FOLLOWS = [
    "MATCH (a:Dev), (b:Dev) WHERE b.id = a.id + 1 INSERT (a)-[:FOLLOWS {id: a.id}]->(b)",
    "MATCH (d:Dev {id: 10}) INSERT (d)-[:FOLLOWS {id: 99, note: 'themselves'}]->(d)",
]
DATA = [PEOPLE, PROJECTS, STARRED, *FOLLOWS]
# Rows that are gone before history starts: they only move the next ids to the second row group.
NODE_FILLER = [
    f"UNWIND range(1, {GROUP}) AS i INSERT (:Filler)",
    "MATCH (f:Filler) DELETE f",
]
EDGE_FILLER = [
    f"MATCH (d:Dev {{id: 1}}) UNWIND range(1, {GROUP}) AS i INSERT (d)-[:FILLER]->(d)",
    "MATCH ()-[x:FILLER]->() DELETE x",
]
TWO_NODE_GROUPS = [PEOPLE, *NODE_FILLER, PROJECTS, STARRED, *FOLLOWS]
TWO_EDGE_GROUPS = [PEOPLE, PROJECTS, STARRED, *EDGE_FILLER, *FOLLOWS]

ONE = ["MATCH ()-[x:STARRED {id: 10}]->() DELETE x"]
BOTH_TYPES = [*ONE, "MATCH ()-[x:FOLLOWS {id: 20}]->() DELETE x"]
EVERY = ["MATCH ()-[x:STARRED]->() DELETE x"]
LOOP = ["MATCH ()-[x:FOLLOWS {id: 99}]->() DELETE x"]
START = ["MATCH (d:Dev {id: 10}) DETACH DELETE d"]
END = ["MATCH (p:Project {id: 10}) DETACH DELETE p"]
NEW = [
    "MATCH (d:Dev {id: 4}), (p:Project {id: 9}) INSERT (d)-[:STARRED {id: 60}]->(p)",
    "MATCH ()-[x:STARRED {id: 60}]->() DELETE x",
]
NODE = "MATCH (d:Dev {id: 3}) SET d.name = 'Gilfoyle'"
EDGE = "MATCH ()-[x:STARRED {id: 3}]->() SET x.stars = 5"

# case: (data, the setting at the delete, deleted, the setting after it, written then)
CASES = {
    "edge-left-over": (DATA, WINDOW, ONE, WINDOW, [NODE]),
    "entries-left-over": (DATA, WINDOW, ONE, WINDOW, [EDGE]),
    "every-edge-left-over": (DATA, WINDOW, EVERY, WINDOW, [NODE]),
    "start-node-edges-left-over": (DATA, WINDOW, START, WINDOW, [NODE]),
    "start-node-entries-left-over": (DATA, WINDOW, START, WINDOW, [EDGE]),
    "end-node-edges-left-over": (DATA, WINDOW, END, WINDOW, [NODE]),
    "self-loop-edge-left-over": (DATA, WINDOW, LOOP, WINDOW, [NODE]),
    "self-loop-entries-left-over": (DATA, WINDOW, LOOP, WINDOW, [EDGE]),
    "new-edge-left-over": (DATA, WINDOW, NEW, WINDOW, [NODE]),
    "two-node-groups-end-entry-and-edge-left-over": (
        TWO_NODE_GROUPS,
        WINDOW,
        ONE,
        WINDOW,
        [NODE],
    ),
    "two-node-groups-end-entry-left-over": (
        TWO_NODE_GROUPS,
        WINDOW,
        ONE,
        WINDOW,
        [NODE, EDGE],
    ),
    "two-edge-groups-one-left-over": (
        TWO_EDGE_GROUPS,
        WINDOW,
        BOTH_TYPES,
        WINDOW,
        [EDGE],
    ),
    "forever-then-off": (DATA, "forever", ONE, "off", []),
    "forever-then-a-duration": (DATA, "forever", ONE, WINDOW, [NODE]),
    "named-graph-edge-left-over": (DATA, WINDOW, START, WINDOW, [NODE]),
    "named-graph-entries-left-over": (DATA, WINDOW, START, WINDOW, [EDGE]),
    "indexed-edges-left-over": (DATA, WINDOW, START, WINDOW, [NODE]),
    "indexed-entries-left-over": (DATA, WINDOW, END, WINDOW, [EDGE]),
}


def text(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(text(item) for item in value) + "]"
    return str(value)


def rows(result):
    for row in result:
        yield "|".join(
            text(value) for value in (row.values() if isinstance(row, dict) else row)
        )


def content(db, deleted_at, indexed):
    # By a query: the database's own counts are those of the default graph.
    nodes = next(rows(db.execute("MATCH (n) RETURN count(n)")))
    edges = next(rows(db.execute("MATCH ()-[x]->() RETURN count(x)")))
    lines = [f"# counts\n{nodes}|{edges}"]
    for name, read in READS.items():
        if name == "by text" and not indexed:
            continue  # the function needs a text index
        lines.append(f"# {name}")
        lines.extend(rows(db.execute(read)))
    if deleted_at is not None:
        lines.append(f"# epoch {deleted_at}")
        lines.extend(rows(db.execute_at_epoch(READS["nodes"], deleted_at)))
        lines.extend(rows(db.execute_at_epoch(READS["edges"], deleted_at)))
    return "\n".join(lines) + "\n"


def opened(path, case, statements, retention):
    db = grafeo.GrafeoDB(path, history_retention=retention)
    if case.startswith("named-graph"):
        db.create_graph("museums")
        db.set_graph("museums")
    for statement in statements:
        db.execute(statement)
    return db


def main(out):
    out = os.path.join(out, grafeo.__version__)
    os.makedirs(out, exist_ok=True)
    paths = {case: os.path.join(out, f"{case}.grafeo") for case in CASES}
    epochs = {}
    for case, (data, *_) in CASES.items():
        db = opened(paths[case], case, data, "off")
        if case.startswith("indexed"):
            db.create_property_index("name")
            db.create_text_index("Project", "about")
            db.create_vector_index("Dev", "taste", 2, "euclidean")
        db.close()
    for case, (_, first, deleted, _, _) in CASES.items():
        db = opened(paths[case], case, deleted, first)
        epochs[case] = db.current_epoch()
        db.close()
    time.sleep(WINDOW.total_seconds() + 0.5)
    opens = []
    for case, (_, _, _, second, then) in CASES.items():
        db = opened(paths[case], case, then, second)
        db.wal_checkpoint()
        with open(
            paths[case].replace(".grafeo", ".txt"), "w", encoding="utf-8", newline="\n"
        ) as file:
            deleted_at = None if second == "off" else epochs[case]
            file.write(content(db, deleted_at, case.startswith("indexed")))
        db.close()
        try:
            grafeo.GrafeoDB(paths[case]).close()
            opens.append(case)
        except Exception as error:  # the refusal is what the fixture is for
            print(
                f"{grafeo.__version__} {case}: {str(error).split('damaged: ')[-1][:150]}"
            )
    if opens:
        sys.exit(
            f"grafeo {grafeo.__version__} opens these, so they are no fixtures: {opens}"
        )


if __name__ == "__main__":
    main(sys.argv[1])
