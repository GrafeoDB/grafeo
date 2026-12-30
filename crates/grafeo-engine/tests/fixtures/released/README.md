# Databases written by released versions

Each directory holds databases a released version wrote, named after that version. The tests that open them say
what each holds.

## Vector indexes (#711)

Releases before 0.6.4 do not save vector indexes: an open builds them from the rows. Each of these databases holds 50
docs and a vector index on `:Doc(emb)` of 3 dimensions, written with the released wheel and closed:

- `0.6.3/vectors.grafeo`: a single file.
- `0.5.44/vectors.grafeo`: a single file.
- `0.5.44/vectors-directory/`: a WAL directory.

`write_vectors.py` writes the 0.5.44 databases with the statements `0.6.3/vectors.grafeo` was written with. To write
them again, remove them and run, from the repository root:

```bash
uv run --no-project --python 3.13 --with grafeo==0.5.44 python \
    crates/grafeo-engine/tests/fixtures/released/write_vectors.py
```

## A file from before the lazy open (#713)

`0.6.3/before-lazy-open.grafeo`, with its WAL, holds a graph section of version 4, which has no counts: people with a
unique name and an index on their city, products, a vector and a text index, deleted rows, and the named graph
`hooli`. The writes of two sessions that ended without `close()` are in the WAL only. `tests/lazy_open.rs` opens copies
of it and checks the copy the first checkpoint keeps against its bytes, so never open the file itself.

`write_before_lazy_open.py` wrote it with the released wheel. To write it again, remove the file and its WAL and run,
from the repository root:

```bash
uv run --no-project --python 3.13 --with grafeo==0.6.3 python \
    crates/grafeo-engine/tests/fixtures/released/write_before_lazy_open.py
```

`0.6.3/encrypted.grafeo`, with its WAL, is a smaller one with encryption at rest: 40 people in the file, 2 in the WAL.
The wheels have no encryption, so `write_encrypted_before_lazy_open.rs` wrote it as a program on the released crates;
its first lines say how.

`0.6.3/backed-up.grafeo`, with its WAL, and its full backup `0.6.3/backed-up-chain/` hold three people at epoch 2. The
WAL directory has the backup cursor, so a later release continues the chain. `write_backed_up.py` wrote them with the
released wheel, run in the same way.

## Float lists stored as vectors

`0.6.4/float-lists.grafeo` holds what the Python package of 0.6.4 made of lists of floats: vectors, also inside a dict,
where a list with an integer stayed a list. It has a document, a reading under a UNIQUE rule, two events with
timestamps, and an item with a vector index and a list to filter by. `tests/list_equals_vector.rs` and the Python
package's `test_float_lists.py` open copies of it and look its values up with the lists they were written from.

`0.6.4/float-lists-twice.grafeo` and `0.6.4/float-lists-twice-unflushed.grafeo` hold one value twice under a UNIQUE rule
and two NODE KEY rules, as 0.6.4 allowed: the vector the Python package stored for a list, and the same list written in
GQL. The first was closed; of the second all of it is in the WAL. `tests/list_equals_vector.rs` opens copies of both.

`write_float_lists.py` wrote them with the released wheel, run in the same way with `grafeo==0.6.4`.

## A row group in several runs of chunks

`0.6.4/many-cuts.grafeo` holds 8,000 people and as many edges whose texts, counted before they are encoded, cut both
tables in several runs of rows, as 0.6.4 cut them. `tests/row_group_cuts.rs` continues a copy of it: a checkpoint after a
few new and deleted rows keeps the runs they do not touch. `write_many_cuts.py` wrote it with the released wheel, run
in the same way with `grafeo==0.6.4`.

## A constraint 0.6.4 did not check

`0.6.4/constraint-on-a-declared-label.grafeo` holds a graph type that declares `Stop`, a UNIQUE constraint on its name,
two stops of one name in the default graph and one stop in the graph `plain`, which has no graph type. Neither graph has
the constraint's index. `tests/constraints_on_declared_labels.rs` opens copies of it.
`write_constraint_on_a_declared_label.py` wrote it with the released wheel, run in the same way with `grafeo==0.6.4`.
