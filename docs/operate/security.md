---
title: Security Best Practices
description: Security considerations for Grafeo deployments.
tags:
  - security
  - best-practices
---

# Security Best Practices

Grafeo is an embedded database without built-in authentication. Security depends on how it is deployed and used.

---

## Understanding Grafeo's Security Model

Grafeo is designed as an **embedded library**, not a network-accessible server:

- **Role-based access control** - Sessions can be scoped to `Admin`, `ReadWrite` or `ReadOnly` roles
- **Per-graph grants** - Identities can be restricted to specific named graphs
- **No built-in authentication** - The caller is trusted to assign roles; no credentials or crypto at this layer
- **No network protocol** - No TCP/HTTP ports to secure
- **Optional encryption at rest**: a `.grafeo` database and its WAL can be encrypted (see [Encryption at Rest](#encryption-at-rest))
- **File-based access control** - Database files rely on filesystem permissions

This model is appropriate for:

- Single-user applications
- Microservices with internal graph state
- Data science environments
- Multi-tenant applications that assign roles based on their own authentication

---

## Role-Based Access Control

Grafeo provides session-level role-based access control (RBAC). Each session can be scoped to a role that restricts which operations are allowed. Permission checks run after parsing but before execution, across all query languages.

### Roles

| Role | Reads | Writes | Schema DDL |
|------|-------|--------|------------|
| `Admin` | Yes | Yes | Yes |
| `ReadWrite` | Yes | Yes | No |
| `ReadOnly` | Yes | No | No |

### Creating Role-Scoped Sessions (Rust)

```rust
use grafeo::{GrafeoDB, auth::{Identity, Role, Grant}};

let db = GrafeoDB::new_in_memory();

// Convenience: session with a specific role
let reader = db.session_with_role(Role::ReadOnly);

// Full control: session with an identity
let identity = Identity::new("api-user", [Role::ReadWrite]);
let writer = db.session_with_identity(identity);
```

### Per-Graph Access Grants

Identities can be restricted to specific named graphs. When grants are present, only the listed graphs are accessible. Empty grants means unrestricted access (backward compatible).

```rust
use grafeo::auth::{Identity, Role, Grant};

let identity = Identity::new("analyst", [Role::ReadWrite])
    .with_grants([
        Grant::new("social", Role::ReadWrite),
        Grant::new("public", Role::ReadOnly),
    ]);

let session = db.session_with_identity(identity);
// This session can write to "social", read from "public", and nothing else
```

### GQL Syntax

Graph projections and named graph operations respect grants:

```sql
-- These are enforced when the session has grants:
USE GRAPH social;
CREATE GRAPH analytics;
DROP GRAPH old_data;
```

!!! note "No credentials at this layer"
    Grafeo does not handle authentication (passwords, tokens, certificates). The caller is trusted to assign the correct role. Use your application's auth layer to map users to Grafeo identities.

---

## Encryption at Rest

Grafeo can encrypt a persistent database (a single file, as every database is since 0.6) and its WAL with AES-256-GCM. Enable the `encryption` feature of `grafeo` and pass a key chain built from a 32-byte master key to `Config::with_encryption`:

```rust
use std::sync::Arc;

use grafeo::{Config, EncryptionConfig, GrafeoDB, KeyChain};

// 32 bytes from your key management (a KMS, a secrets manager, an HSM).
let master_key: [u8; 32] = load_master_key();

let config = Config::persistent("social.grafeo")
    .with_encryption(EncryptionConfig::new(Arc::new(KeyChain::new(master_key))));
let db = GrafeoDB::with_config(config)?;
```

Grafeo stores no key material: keep the master key safe, as the database cannot be opened without it. To derive the master key from a passphrase, `grafeo::PasswordKeyProvider::derive_with_salt` (Argon2id) gives the same key for the same passphrase and salt; store the salt with the database:

```rust
use grafeo::{KeyChain, PasswordKeyProvider};

// The salt is not secret: 16 random bytes, stored next to the database.
let master_key = PasswordKeyProvider::new(passphrase).derive_with_salt(&salt)?;
let keys = KeyChain::new(*master_key);
```

### What Is Encrypted

| Encrypted | Not encrypted |
|-----------|---------------|
| The database file: every section (data, schema, indexes) and the directory that lists them | The file header (format version, the encrypted flag, the database id, the creation time and Grafeo version) and the two database headers (checkpoint counters and time, node and edge counts) |
| The sidecar WAL (`<file>.wal/`): every record | Each WAL segment's header (database id, log position, salt, key check) and the backup cursor |
| A copy written by `save()` | The bytes `export_snapshot()` returns: plaintext, to be stored as safely as the data |
| Full backups (`backup_full()`, an image of the database encrypted with its keys) and incremental segments (`backup_incremental()`, encrypted WAL segments) | The backup manifest (segment names, epochs, sizes, checksums) |
| A database restored with `restore_to_epoch_with()`, and the WAL it writes next to it | An in-memory copy made with `to_memory()`: it has no key, so a copy saved from it is plaintext (call `save()` on the encrypted database instead) |
| | The `.pre-0.6` files a migration keeps of a database written by 0.5.x: the file and, if they existed, its WAL, a pending checkpoint image and its spill directory, or the whole WAL directory (and its spill directory) |

An encrypted database writes no spill files: spill files are not encrypted, so it gets no spill path (`<file>.spill/` for other databases), and `Config::validate` refuses an explicit `spill_path`, or a section pinned to `TierOverride::ForceDisk`, together with `encryption`. In 0.6.0 a memory limit therefore cannot move the data of an encrypted database to disk.

### What Encryption Protects Against

Encryption keeps the data confidential: someone who can only read the files (a stolen disk, a copied backup) learns nothing beyond what the table above lists as not encrypted. Each encrypted section and WAL record is also authenticated, so a changed byte in it fails to decrypt instead of being read.

It does not protect against someone who can write the files:

- **Headers**: the file and database headers carry only a checksum, not a keyed signature, so they can be rewritten. A damaged active database header makes Grafeo open the other header slot, the checkpoint before it.
- **Freshness**: an older copy of the database file and its WAL can be put back, or the WAL cut short, and Grafeo opens it as the current state. A keyed header signature, planned for the 0.7 format revision ([#676](https://github.com/GrafeoDB/grafeo/issues/676)), will stop rewritten headers and switched slots, but not a whole older copy put back: telling that apart needs a reference kept outside the files.

If that matters, keep write access to the files to the database process (see [File System Permissions](#1-file-system-permissions)), and record the epoch the database reached (`current_epoch()`) somewhere the files' attacker cannot write, such as your application's own store or a key management service, to compare after each open.

### Keys

The key chain derives the keys with HKDF-SHA256, one per database and component: `"grafeo-container"` for the file, with the database id from the file header, and `"grafeo-wal-segment"` for each segment of its WAL, with the database id and the segment's random salt. Two databases configured with the same master key therefore have different keys, and a copy made with `save()` gets a new database id and keys of its own.

### Opening an Encrypted Database

- A database created with a key is encrypted, one created without a key is not, and that stays so: changing the key, or encrypting an existing 0.6 database, is not supported yet.
- Opening an encrypted database without a key fails with "the database is encrypted and needs its key". With another master key it fails while reading the file ("wrong key or corrupted data"). Neither changes the file.
- Opening an unencrypted database with a key fails with "the database is not encrypted", so plaintext data is never taken for encrypted data.
- A read-only open (`Config::read_only`) needs the key as well, and works with it.
- A database written by 0.5.x is never encrypted. A read-write open with a key migrates it into an encrypted 0.6 file, a WAL directory included. The migration keeps the old files unencrypted: the file as `<file>.pre-0.6`, its WAL as `<file>.pre-0.6.wal` and, if present, a checkpoint 0.5.44 left pending as `<file>.pre-0.6.checkpoint` and the spill directory (which may hold embeddings) as `<file>.pre-0.6.spill`, or a WAL directory as `<path>.pre-0.6/` (and its spill directory as `<path>.pre-0.6.spill/`). Remove all of them once you no longer need to go back to 0.5.x. A read-only open with a key fails with "the database is not encrypted".
- Encryption needs a persistent database: `Config::validate` refuses it for an in-memory database.
- `GrafeoDB::open_in_memory` takes no key: open an encrypted database with its key and call `to_memory()` instead.

### Backups of an Encrypted Database

`backup_full()` and `backup_incremental()` of an encrypted database write encrypted backups, and need no key. To restore them, pass the same key chain to `restore_to_epoch_with`:

```rust
use std::path::Path;
use std::sync::Arc;

use grafeo::{EncryptionConfig, GrafeoDB, KeyChain};

let encryption = EncryptionConfig::new(Arc::new(KeyChain::new(master_key)));
let output = Path::new("restored.grafeo");
GrafeoDB::restore_to_epoch_with(backup_dir, target_epoch, output, &encryption)?;
```

The key is checked against the full backup before anything is written. The restored database is encrypted with the backup's keys: open it with the same key chain. `restore_to_epoch` without a key refuses an encrypted backup when it has incremental segments to replay; a restore that needs only the full backup copies the encrypted file.

---

## Securing a Deployment

### 1. File System Permissions

Protect database files with appropriate permissions:

=== "Linux/macOS"
    ```bash
    # Create a data directory the service owns, with restricted permissions
    mkdir -p /var/lib/myapp/data
    chmod 700 /var/lib/myapp/data
    chown myapp:myapp /var/lib/myapp/data

    # Set umask for new files
    umask 077
    ```

=== "Windows"
    ```powershell
    # Create directory
    New-Item -ItemType Directory -Path "C:\ProgramData\MyApp\Data"

    # Set permissions (restrict to current user)
    $acl = Get-Acl "C:\ProgramData\MyApp\Data"
    $acl.SetAccessRuleProtection($true, $false)
    $rule = New-Object System.Security.AccessControl.FileSystemAccessRule(
        $env:USERNAME, "FullControl", "ContainerInherit,ObjectInherit", "None", "Allow"
    )
    $acl.AddAccessRule($rule)
    Set-Acl "C:\ProgramData\MyApp\Data" $acl
    ```

Put the database inside that directory, for example at `/var/lib/myapp/data/graph.grafeo` (`C:\ProgramData\MyApp\Data\graph.grafeo`). The directory itself is not a database path, and the database writes its WAL (`graph.grafeo.wal/`) and other side files next to the file, so the service needs write access to the directory, not only to the file. A database written by 0.5.x as a WAL directory at `/var/lib/myapp/data` is migrated to a file at that same path, which needs write access to `/var/lib/myapp`: see [Special Cases](persistence/persistent.md#special-cases).

### 2. Input Validation

**Always use parameterized queries** to prevent injection:

```python
# DANGEROUS - SQL injection risk
user_input = request.form["name"]
db.execute(f"MATCH (n:Person {{name: '{user_input}'}}) RETURN n")  # DON'T DO THIS

# SAFE - Parameterized query
user_input = request.form["name"]
db.execute("MATCH (n:Person {name: $name}) RETURN n", {"name": user_input})  # DO THIS
```

### 3. Validate Property Values

Sanitize data before storing:

```python
def sanitize_string(value: str, max_length: int = 1000) -> str:
    """Sanitize string input."""
    if not isinstance(value, str):
        raise ValueError("Expected string")
    # Limit length
    value = value[:max_length]
    # Remove null bytes
    value = value.replace("\x00", "")
    return value

def create_user(db, name: str, email: str):
    """Create user with validated input."""
    name = sanitize_string(name, max_length=100)
    email = sanitize_string(email, max_length=255)

    # Validate email format
    if "@" not in email or "." not in email:
        raise ValueError("Invalid email format")

    return db.create_node(["User"], {"name": name, "email": email})
```

### 4. Limit Query Complexity

Prevent denial-of-service via expensive queries:

```python
def safe_execute(db, query: str, params: dict = None, max_results: int = 10000):
    """Execute query with result limit."""
    # Add LIMIT if not present
    if "LIMIT" not in query.upper():
        query = f"{query} LIMIT {max_results}"

    return db.execute(query, params)

# Usage
result = safe_execute(db, "MATCH (n) RETURN n")  # Limited to 10000 results
```

### 5. Audit Logging

Log database operations for security auditing:

```python
import logging
from datetime import datetime
from functools import wraps

logger = logging.getLogger("grafeo.audit")

def audit_query(func):
    """Decorator to audit database queries."""
    @wraps(func)
    def wrapper(self, query: str, params: dict = None, *args, **kwargs):
        start = datetime.now()
        try:
            result = func(self, query, params, *args, **kwargs)
            logger.info(
                "QUERY",
                extra={
                    "query": query[:500],  # Truncate long queries
                    "params": str(params)[:200] if params else None,
                    "duration_ms": (datetime.now() - start).total_seconds() * 1000,
                    "result_count": len(result) if hasattr(result, "__len__") else None,
                }
            )
            return result
        except Exception as e:
            logger.error(
                "QUERY_ERROR",
                extra={
                    "query": query[:500],
                    "error": str(e),
                }
            )
            raise
    return wrapper
```

---

## Sensitive Data Handling

### Don't Store Secrets in Properties

```python
# BAD - Storing plaintext password
db.create_node(["User"], {"email": "user@example.com", "password": "secret123"})

# GOOD - Store only hashed password
import hashlib
password_hash = hashlib.sha256(b"secret123").hexdigest()
db.create_node(["User"], {"email": "user@example.com", "password_hash": password_hash})
```

### Mask Sensitive Data in Logs

```python
def mask_sensitive(data: dict, sensitive_keys: set = {"password", "token", "secret"}):
    """Mask sensitive values in dictionaries."""
    return {
        k: "***MASKED***" if k.lower() in sensitive_keys else v
        for k, v in data.items()
    }

# Usage in logging
logger.info(f"Creating user: {mask_sensitive(user_data)}")
```

### Consider Encryption for Sensitive Properties

```python
from cryptography.fernet import Fernet

# Generate key (store securely!)
key = Fernet.generate_key()
cipher = Fernet(key)

def encrypt_value(value: str) -> str:
    return cipher.encrypt(value.encode()).decode()

def decrypt_value(encrypted: str) -> str:
    return cipher.decrypt(encrypted.encode()).decode()

# Store encrypted
ssn_encrypted = encrypt_value("123-45-6789")
db.create_node(["Person"], {"name": "Alix", "ssn_encrypted": ssn_encrypted})

# Retrieve and decrypt
node = db.get_node(node_id)
ssn = decrypt_value(node.properties["ssn_encrypted"])
```

---

## Deleting Data

What Grafeo removes when data is deleted (`DELETE`, `DETACH DELETE`, `REMOVE`, an overwritten property, a SPARQL `DELETE`), and when.

### On Disk

- After `compact()`, the database file and its WAL hold no deleted value that history retention no longer keeps. With the default (`HistoryRetention::Off`) that is every deleted value. With history retention, the file keeps past states, deleted values included, for as long as the retention keeps them; a reopen keeps them, and a query reads them from the file. See [History Retention](temporal.md#history-retention). The next two points are the exceptions.
- A vector index with `product` [quantization](../model-and-query/search/quantization.md) keeps what it learned from the first 1,000 vectors it held: the centers of groups of vectors. The numbers of a deleted vector unlike the others can therefore stay in the file after `compact()`. To clear them, call `rebuild_vector_index()` for that index, then `compact()`. An index without quantization, or with `binary` or `scalar`, learns nothing from its vectors. A file from 0.6.4 can hold the least and greatest number at each position for a `scalar` one: it is clean after its first `compact()` in 0.6.5.
- The WAL (`<file>.wal/`) keeps what the next incremental backup or the [durable change feed](cdc.md#the-durable-change-feed) has not read yet, deleted values included, also after `compact()` and `close()`. Past `Config::with_wal_retention_limit` a checkpoint removes the oldest of those segments anyway; the next incremental backup then fails with `GRAFEO-S005`, and the change feed with `GRAFEO-S006`. To clear them from the WAL, take away every reason to keep it, then call `compact()`:
    - after a backup, the WAL from where that backup ended: take a new backup, or call `release_backup_cursor()`, after which the next backup must be a full one. An incremental backup copies that WAL, so the backup then holds the deleted values;
    - while change data capture is stored on, the WAL from the last acknowledged commit: acknowledge every commit the feed gives (Rust only), or [turn change data capture off](cdc.md#enabling-cdc).
- Spill files (`<file>.spill/`, or a read-only open's directory in the system temp directory) go when the database closes. After a crash they stay until the next read-write open of the database cleans its spill directory or, for a read-only open's directory, until the next read-only open by the same user removes it (directories made by 0.6.3 and earlier, or on a file system without file locks, stay until you delete them).
- Backups and exports you made, and the copies a format migration keeps (such as `<file>.pre-0.6`), are yours to manage: deleting data does not change them.

### In Memory

- After `close()`, or once the database object is dropped, the memory Grafeo allocated holds no deleted value. This holds in every binding and for in-memory databases too. In Rust, until 0.7.0, a `Snapshot` or a node or edge iterator taken before `close()` keeps the graph in memory until it is dropped (see [After `close()`](persistence/persistent.md#after-close)).
- While the database is open, some structures keep deleted values by design:
    - history retention, as on disk;
    - a vector index with `product` quantization, as on disk, until `rebuild_vector_index()`;
    - the change feed (CDC), which keeps change events up to its [memory bound](cdc.md#memory-bound); when it is stored on, the WAL holds them too, as on disk above;
    - the RDF term dictionary, which keeps a deleted literal until `close()`;
    - the shared query plan cache, which keeps the literals of the statements it planned until `compact()` or `close()` empties it, and a transaction's private plan cache, which keeps them until the transaction ends.

### Outside Grafeo

- The host language's own objects: a Python or JavaScript string you passed as a parameter, or a value a query returned to you, lives until that language frees it.
- Freed memory: Grafeo frees what it no longer needs, but the memory allocator does not overwrite a freed block until it reuses it, so a scan of the process can still find deleted values there. The same goes for stale copies left in thread stacks and in the saved registers of switched-out threads. Grafeo does not claim that the process memory is clean. To keep freed memory free of values, run with an allocator that overwrites what it frees (on Linux with glibc, `MALLOC_PERTURB_`), or end the process.
- Storage below the file: a copy-on-write file system, a file system snapshot or an SSD's remapping of blocks can keep old blocks that no write to the file reaches; `compact()` overwrites the file's pages, not the device's blocks.

## Network Security

If exposing Grafeo through an API:

### 1. Add Authentication Layer

```python
from flask import Flask, request, jsonify
from functools import wraps
from grafeo import GrafeoDB

app = Flask(__name__)
db = GrafeoDB("./mydb")

def require_api_key(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        api_key = request.headers.get("X-API-Key")
        if api_key != os.environ["API_KEY"]:
            return jsonify({"error": "Invalid API key"}), 401
        return f(*args, **kwargs)
    return decorated

@app.route("/query", methods=["POST"])
@require_api_key
def query():
    data = request.json
    result = db.execute(data["query"], data.get("params"))
    return jsonify(result.to_list())
```

### 2. Use HTTPS

Always use TLS when exposing over network:

```python
# Use gunicorn with SSL
# gunicorn --certfile cert.pem --keyfile key.pem app:app
```

### 3. Rate Limiting

```python
from flask_limiter import Limiter

limiter = Limiter(app, key_func=lambda: request.headers.get("X-API-Key"))

@app.route("/query", methods=["POST"])
@limiter.limit("100/minute")
@require_api_key
def query():
    ...
```

---

## Backup Security

### Secure Backup Storage

```python
import shutil
import os

def secure_backup(db_path: str, backup_path: str):
    """Create a secure backup."""
    # Create backup
    db.save(backup_path)

    # Set restrictive permissions
    os.chmod(backup_path, 0o600)

    # Optionally encrypt
    # gpg --encrypt --recipient admin@example.com backup_path
```

### Secure Backup Transfer

```bash
# Encrypt before transfer
gpg --encrypt --recipient admin@example.com backup.db

# Transfer encrypted file
scp backup.db.gpg backup-server:/backups/
```

---

## Security Checklist

Before deploying:

- [ ] Sessions use appropriate roles (`ReadOnly` for read paths, `ReadWrite` for mutations)
- [ ] Per-graph grants restrict multi-tenant access where needed
- [ ] Database files have restricted permissions (700 or 600)
- [ ] Databases holding sensitive data are encrypted at rest (`Config::encryption`) and the master key is kept away from the database files
- [ ] All queries use parameterization (no string interpolation)
- [ ] Input validation on all user-provided data
- [ ] Query results are limited to prevent DoS
- [ ] Sensitive data is encrypted or hashed
- [ ] Audit logging is enabled
- [ ] API endpoints require authentication
- [ ] HTTPS is enabled for network access
- [ ] Rate limiting is configured
- [ ] Backups are encrypted and access-controlled
- [ ] Error messages don't expose internal details

---

## Reporting Security Issues

To report a security vulnerability:

1. **Do not** open a public GitHub issue
2. Email security concerns to security@grafeo.dev
3. Include steps to reproduce
4. Allow time for a fix before public disclosure

Security issues are taken seriously and will receive a prompt response.
