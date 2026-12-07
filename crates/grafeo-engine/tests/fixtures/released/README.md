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
