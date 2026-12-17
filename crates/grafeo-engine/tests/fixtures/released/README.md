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
