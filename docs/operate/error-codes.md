# Error Codes

Every error Grafeo raises carries a machine-readable code of the form
`GRAFEO-<Category><Number>`, and its message starts with that code
(`GRAFEO-Q002: semantic error: ...`), so every binding can tell the kind of
an error from its message. The code is stable across releases: once a
number is assigned to a failure mode, it does not move.

In Python, catch `grafeo.GrafeoError` (subclass of `RuntimeError`) to inspect
the structured attributes:

```python
import grafeo

db = grafeo.GrafeoDB()
try:
    db.execute("NOT VALID GQL")
except grafeo.GrafeoError as e:
    print(e.error_code)    # "GRAFEO-Q001"
    print(e.gql_status)    # "42001", see GQLSTATUS below
    print(e.is_retryable)  # False
```

Categories:

| Prefix | Category    | Meaning                                      |
| ------ | ----------- | -------------------------------------------- |
| `Q`    | Query       | Parser, planner, or executor rejected a query|
| `T`    | Transaction | Transaction lifecycle or isolation violation |
| `S`    | Storage     | On-disk state, WAL, or recovery              |
| `V`    | Validation  | Input or reference does not resolve          |
| `X`    | Internal    | Bug, I/O, or serialization                   |

## Query (Q)

| Code          | Name                | Retryable | Meaning                                                    |
| ------------- | ------------------- | --------- | ---------------------------------------------------------- |
| `GRAFEO-Q001` | QuerySyntax         | no        | Parser rejected the query. Check the reported line/column. |
| `GRAFEO-Q002` | QuerySemantic       | no        | Parsed but invalid: unknown label, graph or procedure, a variable nothing binds (in a stored procedure's body too), a call with another number of arguments, an unknown `YIELD` column, a statement or a name longer than its limit (`Config::with_max_query_length`, `Config::with_max_identifier_length`), etc. GQLSTATUS `42002` for a name that resolves to nothing, `42000` for the rest. |
| `GRAFEO-Q003` | QueryTimeout        | **yes**   | Query exceeded its deadline. Raise `query_timeout` or narrow the pattern. |
| `GRAFEO-Q004` | QueryUnsupported    | no        | The database or this build cannot run the statement: a feature the build leaves out (vector or text indexes, procedures, RDF, an import format), a language of another graph model (GQL on an RDF database), an operation the database cannot do (a backup of an in-memory database), or an isolation level that is not available yet (`SERIALIZABLE`). |
| `GRAFEO-Q005` | QueryOptimization   | no        | Optimizer could not produce a plan. Report with the query text if you hit this. |
| `GRAFEO-Q006` | QueryExecution      | no        | A valid statement failed while it ran, on its data: a file to load that cannot be read, a SPARQL graph that exists already or does not exist, a write to a node the transaction deleted, an integer or decimal result out of range, a float converted to an integer outside its range, a division by zero, or text a cast cannot read as a number (GQLSTATUS `22003`, `22012` and `22018`). |
| `GRAFEO-Q007` | QueryPermissionDenied | no      | The session may not do what the statement does: a write, DDL or a writing procedure on a read-only session (`Role::ReadOnly`, Python `db.session(read_only=True)`), an administration statement without the admin role, or a graph its grants do not cover (GQLSTATUS `42501`). Python raises `GrafeoPermissionError`, a subclass of `GrafeoError`. |
| `GRAFEO-Q008` | QueryExternalAccessDenied | no  | The statement reads or writes outside the database (a load of a file, a procedure that reaches a file, a URL or a model) on a session without external access (`Identity::with_external_access(false)`, Python `db.session(external_access=False)`); GQLSTATUS `42501`. `CALL grafeo.procedures()` lists what each procedure reaches in its `external_access` column. Python raises `GrafeoPermissionError`. |
| `GRAFEO-Q009` | QueryLimit          | no        | The statement's path searches passed the path expansion limit (`Config::with_path_expansion_limit`, 100 million by default): the edges they read to extend paths and the path elements they returned. Bound the quantifier, keep fewer paths or return `DISTINCT` targets, or raise the limit; GQLSTATUS `22000`. |

## Transaction (T)

| Code          | Name                     | Retryable | Meaning                                                    |
| ------------- | ------------------------ | --------- | ---------------------------------------------------------- |
| `GRAFEO-T001` | TransactionConflict      | **yes**   | Write-write conflict with another transaction, or two MERGEs of one pattern. Retry the statement or the whole transaction. A transaction that lost a key or MERGE claim to an older one is rolled back at its next call, a read too, and every call fails with this code until `ROLLBACK` or `COMMIT` ends it: retry the whole transaction. |
| `GRAFEO-T002` | TransactionTimeout       | **yes**   | Transaction exceeded its TTL. |
| `GRAFEO-T003` | TransactionReadOnly      | no        | Attempted a write inside `START TRANSACTION READ ONLY`. |
| `GRAFEO-T004` | TransactionInvalidState  | no        | `COMMIT` / `ROLLBACK` without an active transaction, a transaction command outside GQL, `START TRANSACTION`, `COMMIT` or `ROLLBACK` run through a transaction object's `execute` (end it with its `commit()` or `rollback()` call), or a call that needs no other work open: a snapshot restore while a transaction, stream, iterator, view or running query is open. |
| `GRAFEO-T005` | TransactionSerialization | no        | Reserved for Serializable isolation, which is refused for now (`GRAFEO-Q004`): no commit fails with this code until it returns. |
| `GRAFEO-T006` | TransactionDeadlock      | **yes**   | Lock manager detected a cycle. Retry. |
| `GRAFEO-T007` | DatabaseClosed           | no        | A call on a database after its `close()`, or on a session, transaction, stream, graph handle or view it handed out; in Rust also a write through a session still held after the database was dropped. Open it again. A C function without an error return answers its neutral value with this as the last error (`grafeo.h` lists them). Python raises `DatabaseClosedError`, a subclass of `GrafeoError`; the C API returns `GRAFEO_ERROR_DATABASE`. |
| `GRAFEO-T008` | IncompleteCommit         | no        | An earlier commit or restore did not complete, so nothing commits until the database is reopened (reads still work). After a commit, nothing checkpoints, saves or copies the database either (`to_memory()`, snapshots). After a `restore_snapshot` whose checkpoint failed in a known way, the restored state stays in memory and checkpoints and copies go on, except `backup_full()`; when its outcome is unknown the error is `GRAFEO-S008`. Python raises `GrafeoError`; the C API returns `GRAFEO_ERROR_DATABASE`. |
| `GRAFEO-T009` | LogWriteFailed           | **yes**   | The commit could not be written to the write-ahead log (a full disk, an I/O error) and was rolled back: nothing of it is in the log or the database. Retry the transaction once the cause is gone. |
| `GRAFEO-T010` | CommitOutcomeUnknown     | no        | The commit was written to the write-ahead log, but the log could not be made durable. Nobody sees the commit, and whether it exists is known only after the database is reopened; nothing commits until then. Do not retry before the reopen: the commit may already be there. The C API returns `GRAFEO_ERROR_DATABASE`. |
| `GRAFEO-T011` | LogUnavailable           | no        | The write-ahead log takes no more writes after an earlier failure. Nothing of this commit was written, and nothing commits until the database is reopened. The C API returns `GRAFEO_ERROR_DATABASE`. |
| `GRAFEO-T012` | SnapshotExpired          | **yes**   | The transaction's snapshot expired: the commits since it began replaced more data it could still read than the snapshot retention limit allows, so the database stopped keeping that data for it. The transaction is rolled back at this error, so its writes and claims are gone, and every call fails with it until `ROLLBACK` or `COMMIT` ends it. Run it again; the new transaction reads a new snapshot. |

## Storage (S)

| Code          | Name                  | Retryable | Meaning                                                    |
| ------------- | --------------------- | --------- | ---------------------------------------------------------- |
| `GRAFEO-S001` | StorageFull           | no        | Buffer budget, disk, or memory limit reached. |
| `GRAFEO-S002` | StorageCorrupted      | no        | A file Grafeo wrote is damaged: a checksum, a header, a section or a WAL record that does not read back as written. The message names the file and, when known, the byte. Python raises `GrafeoCorruptionError`, a subclass of `GrafeoError`; the C API returns `GRAFEO_ERROR_STORAGE`. The database may need a restore from a backup. When a checkpoint or `close()` fails with it, the commits since the last good checkpoint are in the write-ahead log only: keep the `.wal` directory with the file (see [Persistent Storage](persistence/persistent.md)). |
| `GRAFEO-S003` | StorageRecoveryFailed | no        | WAL replay failed during `GrafeoDB::open`. Inspect the logs. |
| `GRAFEO-S004` | DatabaseLocked        | no        | The database file is open elsewhere: in this process (close the other handle first) or in another process (close it there). Python raises `GrafeoLockedError`, a subclass of `GrafeoError`. For several processes on one database, run grafeo-server. |
| `GRAFEO-S005` | BackupChainBroken     | no        | An incremental backup cannot continue its chain, and the message names the cause: the database has no backup cursor (none was written, `release_backup_cursor()` released it, `restore_snapshot` replaced the data, or an open salvaged a damaged WAL), the cursor is of the WAL format before 0.6.0, the chain ends before the cursor, the WAL from the cursor on passed its retention limit and a checkpoint removed it (see `Config::with_wal_retention_limit`), the segment where the last backup ended was removed from outside, or the log has a gap. Nothing is written; take a new full backup to start a new chain. |
| `GRAFEO-S006` | CdcFeedTruncated      | no        | The durable change feed cannot go on from its cursor: a checkpoint removed the write-ahead log there, because the log kept for the cursor passed its retention limit (see `Config::with_wal_retention_limit`), the WAL was gone at an open (removed from outside, or by a 0.6.3 close), or an open salvaged a damaged WAL (`Config::with_wal_salvage`), which drops commits the feed may have given already. Read the state from the database again. The message names the position of the first commit still there (`<lsn>:<epoch>`); acknowledging it with `acknowledge_cdc_feed` goes on from it. |
| `GRAFEO-S007` | CdcCursorPending      | no        | Turning change data capture off stored the setting, but the cursor of its feed could not be removed (the message names the cause). The cursor keeps no log while the setting is off; the next open, or `set_cdc(false)` again, removes it. |
| `GRAFEO-S008` | CheckpointOutcomeUnknown | no        | A checkpoint failed between writing its header and syncing it, so its outcome is unknown: the next open finds the new image or the previous one, whole, with the WAL replayed on top. Until then the database takes no more checkpoints, `set_cdc`, `set_stored_config` or `restore_snapshot`, and `close()` keeps the WAL; a database without a WAL also takes no commits. Reads and copies go on; after a `restore_snapshot` with this error no database takes commits or a full backup. Reopen the database. |

## Validation (V)

| Code          | Name             | Retryable | Meaning                                                    |
| ------------- | ---------------- | --------- | ---------------------------------------------------------- |
| `GRAFEO-V001` | InvalidInput     | no        | A value or name a call gives does not fit: wrong vector dimensionality, oversized property, a missing or ill-typed procedure argument, an index, named graph or embedding model that does not exist, an invalid setting, an import line or snapshot that is not valid, the manifest, cursor or full backup a restore needs that is missing, a write the graph's schema or a constraint refuses (GQLSTATUS `G2000`), and a `DELETE` of a node that still has edges (`G1001`). |
| `GRAFEO-V002` | NodeNotFound     | no        | `NodeId` does not exist in the current graph (a direct write to it, or an edge to it). |
| `GRAFEO-V003` | EdgeNotFound     | no        | `EdgeId` does not exist in the current graph (a direct write to it). |
| `GRAFEO-V004` | PropertyNotFound | no        | Referenced property key is not declared for this label/type. |
| `GRAFEO-V005` | LabelNotFound    | no        | Referenced label is not declared. |
| `GRAFEO-V006` | TypeMismatch     | no        | Value type does not match the schema declaration. |

## Internal (X)

| Code          | Name                | Retryable | Meaning                                                    |
| ------------- | ------------------- | --------- | ---------------------------------------------------------- |
| `GRAFEO-X001` | Internal            | no        | A bug in Grafeo: an invariant of the engine does not hold. A mistake in a query, a call or its input never has this code. Please file a bug with the query and stack trace. |
| `GRAFEO-X002` | SerializationError  | no        | Could not encode/decode a value (snapshot, WAL, or binding boundary). |
| `GRAFEO-X003` | IoError             | no        | Underlying I/O call failed. |

## GQLSTATUS

Every error also carries its GQLSTATUS, the five-character status of ISO GQL (section 23): a class of two
characters and a subclass of three. The Grafeo code says which part of Grafeo refused the statement, the
GQLSTATUS says what kind of condition it is, as SQL's SQLSTATE does:

| GQLSTATUS | Condition                      | Example                                          |
| --------- | ------------------------------ | ------------------------------------------------ |
| `22003`   | numeric value out of range     | `RETURN 9223372036854775807 + 1`, an integer `sum` past 64 bits, a decimal `sum` past 38 digits, `CAST(1.0e19 AS INT64)`, `toInteger(Infinity)` |
| `22007`   | invalid datetime format        | `CAST('Alix' AS DATE)`, `CAST('2024-13-01' AS DATE)`: text that gives no value of the date, time or datetime type it is cast to (`date('Alix')` is null instead) |
| `22008`   | datetime field overflow        | `localtime.truncate('second', t, {millisecond: 1000})` in Cypher: a field of a temporal value outside its range; the message names the field, the value and the range; `CAST('2024-13-01' AS DATE)` in SQL/PGQ |
| `22009`   | invalid time zone displacement value | `SESSION SET TIME ZONE 'Europe/Amsterdam'`: a time zone that is not a UTC offset, or one past 14 hours (18 in `datetime({..., timezone: '+19:00'})`) |
| `22012`   | division by zero               | `RETURN 10 / 0`, `RETURN 10 % 0`                 |
| `22018`   | invalid character value for cast | `CAST('Alix' AS INT64)`: text that spells no number, cast to an integer, a float or a decimal (`toInteger('Alix')` is null instead) |
| `22023`   | invalid parameter value        | a procedure argument outside the values it allows, `CALL grafeo.pagerank(2.0)` (a damping above 1); an edge weight an algorithm cannot use, such as NaN, an infinity, or a negative weight for `grafeo.dijkstra`; a negative-cost cycle in `grafeo.min_cost_max_flow` |
| `22G02`   | negative limit value           | `LIMIT $k` with `k = -1`                         |
| `22G03`   | invalid value type             | `LIMIT $k` with `k = 'three'`, a procedure argument of another type |
| `22G04`   | values not comparable          | two values a comparison cannot compare: values of different kinds in SQL/PGQ, `=` included |
| `22G05`   | invalid date, time, or datetime function field name | `date({year: 2024, week: 2, month: 3})`: fields of a date, time or datetime map that cannot be given together |
| `22G0H`   | invalid duration format        | `DURATION '1 day'`, `CAST('1 day' AS DURATION)`: text that gives no duration (`duration('1 day')` is null instead) |
| `22G12`   | invalid value type             | an operator or a list index given an operand of a kind it does not take, found as the statement runs: `RETURN true + 1`, `RETURN -'a'`, `RETURN [1, 2, 3][1.5]`; a node, an edge or a path written to a property: `SET a.friend = b` (store `id(b)`) |
| `22000`   | data exception                 | other failures on the statement's data, such as a vector of another size than its index or a property value past its size limit, and a statement past the path expansion limit (`GRAFEO-Q009`) |
| `G2000`   | graph type violation           | a write the graph's schema refuses: a property of another type than its node or edge type declares, a missing `NOT NULL` property, a label, edge type or property a closed graph type does not declare, a `UNIQUE`, `NOT NULL` or key constraint |
| `G1001`   | dependent object error: edges still exist | `DELETE` of a node with an edge the clause does not delete (use `DETACH DELETE`) |
| `02000`   | no data                        | a node or edge that does not exist               |
| `25000`   | invalid transaction state      | a call on a closed database, `START TRANSACTION`, `COMMIT` or `ROLLBACK` inside a transaction object (end it with its `commit()` or `rollback()` call), a commit or rollback of a transaction that already ended, a transaction past its timeout |
| `08000`   | connection exception           | a database file another handle or process holds open (`GRAFEO-S004`) |
| `25G03`   | read-only transaction          | a write or DDL in a read-only transaction or database |
| `40000`   | transaction rollback           | a write conflict, a deadlock, a commit the write-ahead log could not take (`GRAFEO-T009`, `GRAFEO-T011`), a transaction whose snapshot expired (`GRAFEO-T012`) |
| `40003`   | transaction completion unknown | a commit written to the log but not made durable (`GRAFEO-T010`), and every commit after an earlier one that did not complete (`GRAFEO-T008`) |
| `42001`   | syntax error                   | `MATCH (n RETURN n`                              |
| `42002`   | invalid reference              | a name that resolves to nothing: an undefined variable, an unknown function, procedure, parameter, graph or type |
| `42501`   | insufficient privilege         | a statement the session may not run: a write on a read-only session, a graph its grants do not cover (`GRAFEO-Q007`), external access the session does not have (`GRAFEO-Q008`) |
| `42000`   | syntax error or access rule violation | any other rule a statement breaks beyond the grammar (an aggregate in a `WHERE`, a literal whose text gives no value, such as `DATE '2024-13-01'`, a wrong number of arguments, a pattern `MERGE` cannot take), and a feature Grafeo lacks |

`42000` is the code ISO GQL gives a violated syntax or access rule that names no condition of its own; the
message says which rule it is. `42501` is SQL's code for insufficient privilege, which GQL's class 42 leaves
without a subclass of its own.

Python has it as `GrafeoError.gql_status`, Node.js and WASM as the `gqlStatus` property of the thrown `Error` (in
Node.js next to `errorCode`, the Grafeo code, and `isRetryable`), C as
`grafeo_last_error_gql_status()` (next to `grafeo_last_error()`), Go as the `GQLStatus` field of `*grafeo.Error`
(get it with `errors.As`), C# as `GrafeoException.GqlStatus` and Dart as `GrafeoException.gqlStatus`. A
float operation keeps its IEEE result (`toFloat(1) / 0` is `Infinity`, `1.5e0 % 0` is NaN), and SPARQL leaves a variable unbound
when its expression fails, as SPARQL 1.1 specifies, instead of raising one of these errors.

## Retry guidance

Only codes flagged **yes** above are worth retrying automatically.
Everything else signals a logical or structural issue that retrying will
not fix. In Python:

```python
import time

for attempt in range(3):
    try:
        db.execute(my_query)
        break
    except grafeo.GrafeoError as e:
        if not e.is_retryable or attempt == 2:
            raise
        time.sleep(0.05 * (2 ** attempt))
```

## Stability

The codes above are stable API. New codes will be added for new failure
modes; existing codes will not be renamed or reassigned. `ErrorCode` in
Rust is `#[non_exhaustive]`, and the Python string form is the canonical
identifier to match against.
