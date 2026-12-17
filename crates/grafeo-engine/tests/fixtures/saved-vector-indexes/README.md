# A database with saved vector indexes

`tests/saved_vector_index_fixture.rs` opens this database: the first use after the open must restore every vector
index from the `VectorStore` section (version 4) and enter the WAL's writes on top, so each index equals the one the
same changes make in memory, and not the one a build from the same rows makes. Each directory holds one database,
`vectors.grafeo`, with its WAL `vectors.grafeo.wal/`:

- `0.6.4/`: written by a 0.6.4 development build (2026-12-03), the first release that saves vector indexes.

The database went through these steps, in a persistent database (`Config::persistent`) of a build with
`vector-index`:

1. `CREATE GRAPH trips`.
2. Five vector indexes: on `:Doc` the properties `emb_none`, `emb_scalar`, `emb_binary` and `emb_product`, each
   with 8 dimensions, the Euclidean distance and the quantization its name says; in `trips`, `CREATE VECTOR INDEX
   stop_position ON :Stop(position) DIMENSION 4 METRIC 'euclidean'`.
3. 64 docs (`n` 0 to 63) with a vector in each of the four properties, then new vectors for docs 0 to 7; in
   `trips`, 20 stops (`n` 0 to 19) with a `position`, then new positions for stops 0 to 3. The values come from
   `vector_text` in the test file.
4. `wal_checkpoint()`: the file holds the indexes in its `VectorStore` section.
5. Four more docs (`n` 64 to 67), new vectors for docs 10 and 11, doc 12 deleted, and stop 20 in `trips`.
6. No `close()`: the writes of step 5 are in the WAL only.

Write it again (after a change of the file format, which `the_fixture_holds_five_saved_vector_indexes_and_a_wal`
reports) with the test that runs these steps. It writes a new database, so the old file and its WAL go first:

```bash
FIXTURE=$PWD/crates/grafeo-engine/tests/fixtures/saved-vector-indexes/0.6.4/vectors.grafeo
rm -rf "$FIXTURE" "$FIXTURE.wal"
GRAFEO_WRITE_SAVED_VECTOR_INDEX_FIXTURE=$FIXTURE \
  cargo test -p grafeo-engine --all-features --test main saved_vector_index_fixture::write_the_fixture
```
