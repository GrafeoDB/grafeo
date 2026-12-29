"""Writes `0.6.4-scalar/vectors.grafeo` with the published 0.6.4 wheel (see README.md)."""

import os
import sys

import grafeo

path = sys.argv[1]


def vector(n):
    return [((n * n * 7 + n * 37 * (i + 1) + i * 113) % 1000) / 10 for i in range(4)]


def doc(n, values):
    db.execute(
        "INSERT (:Doc {n: $n, emb: $emb})", {"n": n, "emb": grafeo.vector(values)}
    )


db = grafeo.GrafeoDB(path)
db.create_vector_index(
    "Doc", "emb", dimensions=4, metric="euclidean", m=4, quantization="scalar"
)
for n in range(1_100):
    doc(n, [-50.123 - i * 0.377 for i in range(4)] if n == 500 else vector(n))
db.execute("MATCH (d:Doc {n: 500}) DELETE d")
db.gc()
db.wal_checkpoint()
for n in range(1_100, 1_103):
    doc(n, vector(n * 3))
db.execute(
    "MATCH (d:Doc {n: 7}) SET d.emb = $emb", {"emb": grafeo.vector(vector(4_321))}
)
db.execute("MATCH (d:Doc {n: 12}) DELETE d")
os._exit(0)  # no close: it would checkpoint the last writes into the file
