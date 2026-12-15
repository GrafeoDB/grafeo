# Transactions in Grafeo

Grafeo provides ACID transactions with **Snapshot Isolation** semantics. This guide explains how transactions work, their guarantees and important limitations to be aware of.

## Quick Start

```python
from grafeo import GrafeoDB

db = GrafeoDB()

# Explicit transaction
with db.begin_transaction() as tx:
    tx.execute("CREATE (n:Person {name: 'Alix'})")
    tx.execute("CREATE (n:Person {name: 'Gus'})")
    tx.commit()  # All changes visible atomically

# Auto-commit mode (default)
db.execute("CREATE (n:Person {name: 'Vincent'})")  # Commits immediately
```

## Isolation Levels

Grafeo supports two isolation levels, configurable per transaction:

| Level | Description |
|-------|-------------|
| `read_committed` | See committed data; non-repeatable reads possible |
| `snapshot` | Default: consistent snapshot at transaction start; the strongest level |

`serializable` is not available yet. Preventing write skew (two transactions that each read the same data and then each change something different based on it) needs the reads of queries recorded, and they are not yet, so asking for `serializable` fails with `GRAFEO-Q004` instead of running snapshot isolation under its name. Until then, a `UNIQUE` constraint keeps concurrent duplicates out, two MERGEs of one pattern conflict (see [MERGE and concurrent transactions](#merge-and-concurrent-transactions)), and a transaction that writes the data it decided on conflicts with one that writes it too.

```python
# Default (snapshot isolation)
tx = db.begin_transaction()

# Explicit isolation level
tx = db.begin_transaction(isolation_level="read_committed")
```

```rust
use grafeo::IsolationLevel;

session.begin_transaction_with_isolation(IsolationLevel::ReadCommitted)?;
```

## Read-Only Transactions

Mark a transaction as read-only to reject mutations at the session level:

```sql
START TRANSACTION READ ONLY
```

DDL operations like `CREATE GRAPH` and `DROP GRAPH` are also blocked in read-only transactions.

## Snapshot Isolation

Grafeo's default isolation level is **Snapshot Isolation (SI)**, which provides strong consistency while maintaining high concurrency.

### Guarantees

| Guarantee | Description |
|-----------|-------------|
| **Repeatable Reads** | Reading the same data twice in a transaction returns the same result |
| **No Dirty Reads** | Uncommitted changes from other transactions are never visible |
| **No Lost Updates** | Write-write conflicts are detected and one transaction is aborted |
| **Consistent Snapshot** | All reads see the database as of transaction start time |

### How It Works

1. When a transaction starts, it receives a **start epoch** representing the current database state
2. All reads within the transaction see data as of that epoch
3. Writes are buffered and only become visible after commit
4. At commit time, the system checks for **write-write conflicts**
5. If another committed transaction wrote to the same entity, the commit fails

## Write-Write Conflict Detection

Grafeo automatically detects when two transactions try to modify the same entity:

```python
# Thread 1
tx1 = db.begin_transaction()
tx1.execute("MATCH (n:Counter {id: 1}) SET n.value = n.value + 10")

# Thread 2 (concurrent)
tx2 = db.begin_transaction()
tx2.execute("MATCH (n:Counter {id: 1}) SET n.value = n.value + 20")

tx1.commit()  # Succeeds
tx2.commit()  # Fails with WriteConflict error
```

When a conflict is detected, the application should:
1. Catch the exception
2. Optionally retry the transaction
3. Or report the conflict

## RDF and SPARQL

The same guarantees hold for RDF data. A SPARQL query in a transaction reads the triples and named graphs as they were when the transaction started, with its own updates, and at the same point as its property graph queries; what other transactions commit meanwhile stays invisible to it. A SPARQL query outside a transaction reads one committed state for its whole run.

Two transactions conflict on a triple when both write it in the same graph and one of them deletes it: the second to commit fails with a write conflict (`GRAFEO-T001`). Two inserts of the same triple both commit, and the triple is stored once. A bulk load (`load_rdf_text`, `load_rdf_into`, `batch_insert_rdf`) counts as a commit of the triples it adds: a transaction open across it conflicts with it by the same rule. The load itself is never refused: it applies to the newest state at its own point. Graph operations (`CREATE`, `DROP`, `CLEAR`, `COPY`, `MOVE`) conflict when two transactions change the same graph; see [SPARQL updates](../model-and-query/sparql/update.md#graph-operations-and-transactions).

## Important Limitation: Write Skew

Snapshot Isolation does **not** prevent all anomalies. The **write skew** anomaly can occur when transactions read overlapping data but write to different entities.

### Example: The Classic Write Skew

Consider a constraint where `A + B >= 0`:

```python
# Initial: A = 50, B = 50

# Transaction 1
tx1 = db.begin_transaction()
a = tx1.execute("MATCH (n:Account {name: 'A'}) RETURN n.balance").scalar()  # 50
b = tx1.execute("MATCH (n:Account {name: 'B'}) RETURN n.balance").scalar()  # 50
# Check: 50 + 50 - 100 = 0 >= 0, OK
tx1.execute("MATCH (n:Account {name: 'A'}) SET n.balance = -50")

# Transaction 2 (concurrent, sees same snapshot)
tx2 = db.begin_transaction()
a = tx2.execute("MATCH (n:Account {name: 'A'}) RETURN n.balance").scalar()  # 50
b = tx2.execute("MATCH (n:Account {name: 'B'}) RETURN n.balance").scalar()  # 50
# Check: 50 + 50 - 100 = 0 >= 0, OK
tx2.execute("MATCH (n:Account {name: 'B'}) SET n.balance = -50")

tx1.commit()  # Success (wrote to A)
tx2.commit()  # Success (wrote to B, no conflict with A)

# Result: A = -50, B = -50, constraint violated!
```

### Workarounds for Write Skew

**Option 1: Promote Reads to Writes**

Add a dummy write to read entities to force conflict detection:

```python
tx = db.begin_transaction()
# Read both accounts
a = tx.execute("MATCH (n:Account {name: 'A'}) RETURN n").scalar()
b = tx.execute("MATCH (n:Account {name: 'B'}) RETURN n").scalar()

# "Touch" both accounts to register them in write set
tx.execute("MATCH (n:Account {name: 'A'}) SET n._touched = timestamp()")
tx.execute("MATCH (n:Account {name: 'B'}) SET n._touched = timestamp()")

# Now make actual change
tx.execute("MATCH (n:Account {name: 'A'}) SET n.balance = -50")
tx.commit()  # Will conflict if another tx touched A or B
```

**Option 2: Application-Level Validation**

Re-check constraints before commit:

```python
import random
import time

def withdraw(db, account, amount):
    pause = 0.001
    while True:
        tx = db.begin_transaction()
        try:
            # Read current state
            a = tx.execute("MATCH (n:Account {name: 'A'}) RETURN n.balance").scalar()
            b = tx.execute("MATCH (n:Account {name: 'B'}) RETURN n.balance").scalar()

            # Make change
            if account == 'A':
                new_a = a - amount
                if new_a + b < 0:
                    raise ValueError("Would violate constraint")
                tx.execute(f"MATCH (n:Account {{name: 'A'}}) SET n.balance = {new_a}")

            tx.commit()
            return  # Success
        except WriteConflictError:
            # Retry after a random pause that grows with each try
            time.sleep(random.uniform(0, pause))
            pause = min(pause * 2, 0.1)
```

**Option 3: External Locking**

Use database-external locks for critical operations:

```python
import threading

account_lock = threading.Lock()

def withdraw(db, account, amount):
    with account_lock:  # Serializes all withdrawals
        tx = db.begin_transaction()
        # ... perform withdrawal ...
        tx.commit()
```

### MERGE and concurrent transactions

Two transactions that `MERGE` the same pattern do not both create it: a MERGE that finds no match claims its
pattern before it creates it. Values under a `UNIQUE`, `PRIMARY KEY` or `NODE KEY` constraint are claimed the same
way. Of two open transactions that claim one pattern or key value, the one that began first wins, and the other
fails with the retryable `GRAFEO-T001`:

- A transaction that claims second fails at once, when the holder began first or is committing.
- A transaction that claimed first, but began after the one that claims now, fails at its next call, a read too,
  and is rolled back then, so its writes no longer hold other writers off. Every call fails with the same error
  until `ROLLBACK` or `COMMIT` ends it.
- A commit fails when a transaction that claimed the same pattern or key value committed after this one began.

So a cycle of such claims always lets one transaction commit. A MERGE that only matches claims nothing.
Grafeo does not retry for the application: retry the statement (auto-commit) or the whole transaction (explicit),
and the retry matches what the other one created. Retry after a short random pause that grows with each try:
statements that claim several patterns or keys in different orders, such as a bulk `UNWIND ... MERGE`, keep failing
each other when every loser retries at once. This holds for node, relationship and path MERGEs in GQL and Cypher, for `upsert_nodes` and
`upsert_edges`, and for inserts under key constraints.

Two MERGEs claim one pattern when each would match what the other creates: the same labels in any order, the same
match properties by value (`1` and `1.0` are one value, `'1'` and `1` are two), and a path read either way. What
stays out:

- `INSERT` and `CREATE` of the same node still add one each time.
- A concurrent `SET` that makes an existing node match a MERGE's pattern is not seen.
- Different patterns that each match what the other creates (`MERGE (n:A {k: 1}) ON CREATE SET n:B` against
  `MERGE (:A:B {k: 1})`) do not conflict.
- A Gremlin `coalesce(V().has(...), addV(...))` upsert is a read and a create, not a MERGE.
- Updates of existing nodes keep first-writer-wins until 0.6.4: transactions that update the same nodes in
  overlapping orders (`MERGE ... ON MATCH SET`, `SET n += ...`, `upsert_nodes` over existing keys) can fail on
  every retry.

For a guarantee against every writer, add a `UNIQUE` or `NODE KEY` constraint.

## What Gets Rolled Back

When a transaction is rolled back (either fully or to a savepoint), all mutations made within the rollback scope are undone:

| Mutation | Rolled Back? |
| -------- | ------------ |
| `SET n.prop = value` (property update) | Yes |
| `SET n.prop = value` (new property) | Yes, property removed |
| `REMOVE n.prop` | Yes, property restored |
| `SET n:Label` (add label) | Yes, label removed |
| `REMOVE n:Label` | Yes, label restored |
| `MERGE ... ON MATCH SET` | Yes, properties restored |
| `INSERT` (new node/edge) | Yes, entity removed |
| `DELETE` (remove node/edge) | Yes, entity restored |

## Savepoints

Savepoints let you create named checkpoints within a transaction. Rolling back to a savepoint undoes only the changes made after it while preserving earlier work.

### Usage (Python)

```python
tx = db.begin_transaction()
tx.execute("MATCH (a:Account {id: 'A001'}) SET a.balance = 1000")

tx.savepoint("before_bonus")
tx.execute("MATCH (a:Account {id: 'A001'}) SET a.bonus = 500")

# Undo only the bonus, keep the balance change
tx.rollback_to_savepoint("before_bonus")

tx.commit()  # balance = 1000, no bonus property
```

### Usage (Rust)

```rust
let mut session = db.session();
session.begin_transaction()?;

session.execute("MATCH (a:Account {id: 'A001'}) SET a.balance = 1000")?;

session.savepoint("before_bonus")?;

session.execute("MATCH (a:Account {id: 'A001'}) SET a.bonus = 500")?;

// Undo only the bonus, keep the balance change
session.rollback_to_savepoint("before_bonus")?;

// Release discards the savepoint but keeps changes
// session.release_savepoint("before_bonus")?;

session.commit()?;  // balance = 1000, no bonus property
```

### Usage (Python via GQL)

```python
tx = db.begin_transaction()

tx.execute("MATCH (a:Account {id: 'A001'}) SET a.balance = 1000")
tx.execute("SAVEPOINT before_bonus")
tx.execute("MATCH (a:Account {id: 'A001'}) SET a.bonus = 500")

# Undo only the bonus, keep the balance change
tx.execute("ROLLBACK TO SAVEPOINT before_bonus")

tx.commit()  # balance = 1000, no bonus property
```

### Savepoint Rules

1. Names must be unique within a transaction
2. Rolling back to a savepoint also releases all savepoints created after it
3. A full `ROLLBACK` undoes everything, including changes before any savepoints
4. What a rollback to a savepoint undid, or what a failed statement wrote, no longer blocks other transactions: they can write it. What earlier statements of the transaction wrote stays protected

## Transaction Lifecycle

### States

| State | Description |
|-------|-------------|
| `Active` | Transaction is in progress, can read and write |
| `Committed` | Transaction completed successfully, changes visible |
| `Aborted` | Transaction was rolled back, changes discarded |

### Best Practices

1. **Keep transactions short**: Long transactions increase conflict probability
2. **Batch related changes**: Group related writes in a single transaction
3. **Handle conflicts gracefully**: Retry a write conflict after a short random pause that grows with each try
4. **Use auto-commit for single operations**: Simpler and equally safe
5. **Don't hold transactions open during user interaction**: Risk of blocking GC

### Session Drop Safety

If a session is dropped (goes out of scope) while a transaction is active, the transaction is automatically rolled back. This prevents data corruption from forgotten commits:

```python
def do_work(db):
    tx = db.begin_transaction()
    tx.execute("CREATE (n:Temp {data: 'test'})")
    # Oops, forgot to commit!
    # When tx goes out of scope, the transaction is rolled back automatically

do_work(db)
# No Temp nodes exist, the uncommitted data was discarded
```

In Rust, the same behavior applies when a `Session` is dropped:

```rust
{
    let mut session = db.session();
    session.begin_transaction()?;
    session.execute("INSERT (:Temp {data: 'test'})")?;
    // session dropped here, transaction auto-rolled back
}
```

## Two-Phase Commit

!!! note "Rust-only API"
    `prepare_commit()` is available on the Rust `Session` type. It is not exposed in the Python, Node.js, or WASM bindings.

For workflows that need to inspect pending mutations before finalizing, use `prepare_commit()`:

```rust
let mut session = db.session();
session.begin_transaction()?;
session.execute("INSERT (:Person {name: 'Alix'})")?;
session.execute("MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'}) INSERT (a)-[:KNOWS]->(b)")?;

// Inspect what would be committed
let prepared = session.prepare_commit()?;
println!("Pending: {} nodes, {} edges", prepared.node_count(), prepared.edge_count());

// Finalize
prepared.commit()?;
```

## GQL Transaction Syntax

Transactions can also be managed via GQL statements:

```sql
-- Start a transaction
START TRANSACTION

-- Start read-only
START TRANSACTION READ ONLY

-- Commit
COMMIT

-- Rollback
ROLLBACK

-- Savepoints
SAVEPOINT my_save
ROLLBACK TO SAVEPOINT my_save
RELEASE SAVEPOINT my_save
```

## API Reference

### Python

```python
# Start explicit transaction
tx = db.begin_transaction()

# With isolation level
tx = db.begin_transaction(isolation_level="read_committed")

# Execute within transaction
result = tx.execute("MATCH (n) RETURN n")

# Commit changes
tx.commit()

# Or rollback
tx.rollback()

# Context manager (auto-rollback on exception)
with db.begin_transaction() as tx:
    tx.execute("CREATE (n:Test)")
    tx.commit()

# Savepoints via GQL (no dedicated Python methods)
tx = db.begin_transaction()
tx.execute("SAVEPOINT sp1")
tx.execute("ROLLBACK TO SAVEPOINT sp1")
tx.execute("RELEASE SAVEPOINT sp1")
```

### Rust

```rust
// Start transaction
session.begin_transaction()?;

// With isolation level
session.begin_transaction_with_isolation(IsolationLevel::ReadCommitted)?;

// Execute queries
let result = session.execute("MATCH (n) RETURN n")?;

// Commit
session.commit()?;

// Or rollback
session.rollback()?;

// Savepoints
session.savepoint("sp1")?;
session.rollback_to_savepoint("sp1")?;
session.release_savepoint("sp1")?;
```

## Garbage Collection

Grafeo automatically garbage collects old transaction metadata and version chains:

- Aborted transactions are cleaned up immediately
- Committed transaction metadata is retained until no active transaction can see it
- Version chains are pruned based on the oldest active transaction's start epoch
- GC runs every N commits (default 100, configurable); manual trigger via `db.gc()` in Rust

!!! note
    The `gc()` method is only available on the Rust `GrafeoDB` type. Python and other bindings rely on automatic GC.

### The snapshot retention limit

An open transaction reads the data as it was when the transaction began, so the database keeps every version that later
commits replace or delete while the transaction can still read it. The snapshot retention limit bounds those bytes per
snapshot. Once the commits since a transaction began replaced more than the limit of data it can still read, its
snapshot expires: its next call fails with the retryable `GRAFEO-T012` and rolls it back, which lets that data go.
Every call then fails with the same error until `ROLLBACK` ends the transaction (or `COMMIT`, which fails). Run the
transaction again: it reads a new snapshot.

The limit is a quarter of the memory limit by default, at least 1 MiB, and is set per open; below 1 MiB the open
fails:

| Binding | Setting |
| --- | --- |
| Rust | `Config::with_snapshot_retention_limit(bytes)` |
| Python | `GrafeoDB(snapshot_retention_limit=bytes)` |
| Node.js | `GrafeoDB.create(path, { snapshotRetentionLimit })` |
| C | `grafeo_options_set_snapshot_retention_limit` |
| C#, Go, Dart | `GrafeoOptions.SetSnapshotRetentionLimit`, `Options.SnapshotRetentionLimit`, `GrafeoOptions(snapshotRetentionLimit:)` |
| WebAssembly | `new Database({ snapshotRetentionLimit })` |

What does not expire:

- A statement outside an explicit transaction, whose transaction ends with the statement.
- A snapshot, a time-travel view, a stream outside a transaction, the node and edge iterators and an export. When one
  of those holds data past the limit, the statement whose commit passed it carries a notice, `01Y02` ("drop it when
  done"), once per epoch. A write call that returns no result reports it to `tracing` only.
- With history kept, a transaction inside the retention window does not expire on labeled property graph data, which
  the window keeps anyway; RDF data still counts.

## Error Codes

Transaction errors use standardized `GRAFEO-TXXX` codes:

| Code | Description | Retryable? |
|------|-------------|------------|
| `GRAFEO-T001` | Write-write conflict detected | Yes |
| `GRAFEO-T002` | Transaction timeout | Yes |
| `GRAFEO-T003` | Read-only transaction attempted mutation | No |
| `GRAFEO-T004` | Invalid transaction state (e.g., already committed or rolled back) | No |
| `GRAFEO-T005` | Reserved for Serializable isolation, which is refused for now (`GRAFEO-Q004`) | Yes |
| `GRAFEO-T006` | Deadlock detected | Yes |
| `GRAFEO-T007` | Database closed: a call after `close()` | No |
| `GRAFEO-T008` | Incomplete commit: an earlier commit or restore did not complete, reopen the database | No |
| `GRAFEO-T009` | The commit could not be written to the write-ahead log and was rolled back | Yes |
| `GRAFEO-T010` | Commit outcome unknown: the log could not be made durable, reopen the database before retrying | No |
| `GRAFEO-T011` | The write-ahead log takes no more writes after an earlier failure, reopen the database | No |
| `GRAFEO-T012` | The transaction's snapshot expired past the [snapshot retention limit](#the-snapshot-retention-limit); it was rolled back, run it again | Yes |

In Rust, error codes expose an `is_retryable()` method to indicate whether the operation can be safely retried. This method is not currently exposed in the Python bindings.
