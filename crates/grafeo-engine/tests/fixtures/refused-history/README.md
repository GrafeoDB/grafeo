# Files that 0.6.0 to 0.6.3 refuse to open

A deleted edge that history keeps is in three places of a file: its own row group and the edge lists of its two ends.
When the start of the history moved past the delete, because time passed or the setting changed, these releases wrote
only the row groups that had changed since. The edge is then left over in one or two of the places, and the next open
refuses the file as damaged. All other data is in the file.

Each directory is named after the release that wrote it. Beside every `<case>.grafeo` is `<case>.txt`: the rows of a
few queries, read from the open database just before its close. `refused_history_files.rs` opens each file and compares.

- `*-edge-left-over`, `*-edges-left-over`: the edge table has the deleted edges, and the lists do not.
- `*-entries-left-over`, `forever-then-off`: the lists name the deleted edges, and the edge table does not have them.
- `two-node-groups-*`: the ends are in two row groups, and only the group of the start was written again.
- `two-edge-groups-one-left-over`: one of two deleted edges is in a row group that was written again.
- `named-graph-*` and `indexed-*`: the same in a named graph, and with a property, a text and a vector index.
- `edge-deleted-refused`, `node-deleted-refused`: history was turned on beside an older reader. A list lacks an edge
  deleted inside the history, and in the second file the node row of one end is missing too, so that file keeps no
  rows before the delete. The engine of 0.6.3 wrote them, not the script; their reads are hubs, ports, capitals, roads
  and cities, and the first file also has the rows at epoch 13, before the delete.

0.6.0 writes the same kinds; three of them are kept. To write the files again, run in this directory:

```bash
uv run --no-project --python 3.12 --with grafeo==0.6.3 python write_refused_history.py .
```
