import { readFileSync } from 'node:fs'
import { describe, it, expect, beforeEach, afterEach } from 'vitest'
import { GrafeoDB, version, simdSupport } from '../grafeo.js'
import type { GrafeoDB as Database, GrafeoError, JsNode, QueryResult } from '../grafeo.js'

// Rows, maps and property objects read in shapes the declarations leave open.
type Row = Record<string, any>

const packageVersion = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version

// ── Helpers ──────────────────────────────────────────────────────────

/** Create a fresh in-memory database with some seed data. */
function seedDb() {
  const db = GrafeoDB.create()
  // People
  const alix = db.createNode(['Person'], { name: 'Alix', age: 30 })
  const gus = db.createNode(['Person'], { name: 'Gus', age: 25 })
  const vincent = db.createNode(['Person'], { name: 'Vincent', age: 35 })
  // Company
  const acme = db.createNode(['Company'], { name: 'Acme Corp', founded: 2010 })
  // Relationships
  const knows1 = db.createEdge(alix.id, gus.id, 'KNOWS', { since: 2020 })
  const knows2 = db.createEdge(gus.id, vincent.id, 'KNOWS', { since: 2021 })
  const worksAt = db.createEdge(alix.id, acme.id, 'WORKS_AT', { role: 'Engineer' })
  return { db, alix, gus, vincent, acme, knows1, knows2, worksAt }
}

// ── Module-level exports ─────────────────────────────────────────────

describe('module exports', () => {
  it('should export version()', () => {
    expect(version()).toBe(packageVersion)
  })

  it('should export simdSupport()', () => {
    const simd = simdSupport()
    expect(typeof simd).toBe('string')
    expect(simd.length).toBeGreaterThan(0)
  })
})

// ── Database lifecycle ───────────────────────────────────────────────

describe('database lifecycle', () => {
  it('should create in-memory database', () => {
    const db = GrafeoDB.create()
    expect(db.nodeCount()).toBe(0)
    expect(db.edgeCount()).toBe(0)
    db.close()
  })

  it('should create persistent database', async () => {
    const fs = await import('fs')
    const os = await import('os')
    const path = await import('path')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'grafeo-test-'))
    const dbPath = path.join(dir, 'test.db')

    const db = GrafeoDB.create(dbPath)
    db.createNode(['Test'], { val: 42 })
    expect(db.nodeCount()).toBe(1)
    db.close()

    // Reopen
    const db2 = GrafeoDB.open(dbPath)
    expect(db2.nodeCount()).toBe(1)
    db2.close()

    // Cleanup — best-effort; Windows may hold WAL file locks briefly after close
    try { fs.rmSync(dir, { recursive: true, force: true }) } catch { /* ignore */ }
  })

  it('should close without error', () => {
    const db = GrafeoDB.create()
    expect(() => db.close()).not.toThrow()
  })

  it('should report a damaged database file as GRAFEO-S002, naming the file', async () => {
    const fs = await import('fs')
    const os = await import('os')
    const path = await import('path')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'grafeo-test-'))
    const dbPath = path.join(dir, 'paris.grafeo')

    const db = GrafeoDB.create(dbPath)
    db.createNode(['Person'], { name: 'Shosanna' })
    db.close()
    // Inside the database id, which the file header checksum covers.
    const bytes = fs.readFileSync(dbPath)
    bytes[20] ^= 0x5a
    fs.writeFileSync(dbPath, bytes)

    expect(() => GrafeoDB.open(dbPath)).toThrow(/GRAFEO-S002: the file .*paris\.grafeo is damaged at byte 0/)

    try { fs.rmSync(dir, { recursive: true, force: true }) } catch { /* ignore */ }
  })

  it('should report a vector search without a vector index as GRAFEO-V001', async () => {
    const db = GrafeoDB.create()
    db.createNode(['Paper'], { title: 'Graphs in Amsterdam' })
    const error = await db.vectorSearch('Paper', 'embedding', [0.3, 0.19, 0.88], 3).catch((e) => e)
    expect(error).toBeInstanceOf(Error)
    expect(error.message).toMatch(/GRAFEO-V001: .*no vector index on :Paper\(embedding\)/)
    // It names no Rust method, as JavaScript spells them otherwise.
    expect(error.message).not.toMatch(/create_vector_index|\(\)/)
    db.close()
  })

  it('should refuse every call after close of a persistent database', async () => {
    const fs = await import('fs')
    const os = await import('os')
    const path = await import('path')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'grafeo-test-'))
    const dbPath = path.join(dir, 'closed.grafeo')

    const db = GrafeoDB.create(dbPath)
    db.createNode(['Person'], { name: 'Alix' })
    db.close()

    expect(() => db.createNode(['Person'], { name: 'Gus' })).toThrow(/Database closed/)
    await expect(db.execute("INSERT (:Person {name: 'Gus'})")).rejects.toThrow(/Database closed/)
    expect(() => db.nodeCount()).toThrow(/Database closed/)

    const reopened = GrafeoDB.open(dbPath)
    expect(reopened.nodeCount()).toBe(1)
    reopened.close()

    try { fs.rmSync(dir, { recursive: true, force: true }) } catch { /* ignore */ }
  })

  it('should refuse SPARQL updates, checkpoints and saves after close', async () => {
    const fs = await import('fs')
    const os = await import('os')
    const path = await import('path')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'grafeo-test-'))
    const dbPath = path.join(dir, 'closed-rdf.grafeo')

    const db = GrafeoDB.create(dbPath)
    db.close()

    await expect(
      db.executeSparql('INSERT DATA { <http://ex.org/gus> <http://ex.org/city> "Berlin" . }'),
    ).rejects.toThrow(/Database closed/)
    expect(() => db.walCheckpoint()).toThrow(/Database closed/)
    expect(() => db.save(path.join(dir, 'copy.grafeo'))).toThrow(/Database closed/)
    expect(fs.existsSync(path.join(dir, 'copy.grafeo'))).toBe(false)

    try { fs.rmSync(dir, { recursive: true, force: true }) } catch { /* ignore */ }
  })

  it('should refuse every call after close of an in-memory database too', () => {
    const db = GrafeoDB.create()
    db.close()
    expect(() => db.createNode(['Person'], { name: 'Gus' })).toThrow(/Database closed/)
    expect(() => db.nodeCount()).toThrow(/Database closed/)
  })
})

// ── Node CRUD ────────────────────────────────────────────────────────

describe('node CRUD', () => {
  let db: Database

  beforeEach(() => {
    db = GrafeoDB.create()
  })

  afterEach(() => {
    db.close()
  })

  it('should create a node with labels', () => {
    const node = db.createNode(['Person'])
    expect(node.id).toBeGreaterThanOrEqual(0)
    expect(node.labels).toEqual(['Person'])
    expect(db.nodeCount()).toBe(1)
  })

  it('should create a node with multiple labels', () => {
    const node = db.createNode(['Person', 'Employee'])
    expect(node.labels).toContain('Person')
    expect(node.labels).toContain('Employee')
  })

  it('should create a node with properties', () => {
    const node = db.createNode(['Person'], { name: 'Alix', age: 30 })
    expect(node.get('name')).toBe('Alix')
    expect(node.get('age')).toBe(30)
  })

  it('should get a node by ID', () => {
    const created = db.createNode(['Person'], { name: 'Alix' })
    const fetched = db.getNode(created.id)!
    expect(fetched).not.toBeNull()
    expect(fetched.id).toBe(created.id)
    expect(fetched.get('name')).toBe('Alix')
  })

  it('should return null for nonexistent node', () => {
    expect(db.getNode(99999)).toBeNull()
  })

  it('should delete a node', () => {
    const node = db.createNode(['Person'])
    expect(db.deleteNode(node.id)).toBe(true)
    expect(db.getNode(node.id)).toBeNull()
    expect(db.nodeCount()).toBe(0)
  })

  it('should return false when deleting nonexistent node', () => {
    expect(db.deleteNode(99999)).toBe(false)
  })

  it('should hasLabel work correctly', () => {
    const node = db.createNode(['Person', 'Employee'])
    expect(node.hasLabel('Person')).toBe(true)
    expect(node.hasLabel('Company')).toBe(false)
  })

  it('should toString produce readable output', () => {
    const node = db.createNode(['Person'])
    const str = node.toString()
    expect(str).toContain('Person')
  })
})

// ── Edge CRUD ────────────────────────────────────────────────────────

describe('edge CRUD', () => {
  let db: Database, alix: JsNode, gus: JsNode

  beforeEach(() => {
    db = GrafeoDB.create()
    alix = db.createNode(['Person'], { name: 'Alix' })
    gus = db.createNode(['Person'], { name: 'Gus' })
  })

  afterEach(() => {
    db.close()
  })

  it('should create an edge', () => {
    const edge = db.createEdge(alix.id, gus.id, 'KNOWS')
    expect(edge.id).toBeGreaterThanOrEqual(0)
    expect(edge.edgeType).toBe('KNOWS')
    expect(edge.sourceId).toBe(alix.id)
    expect(edge.targetId).toBe(gus.id)
    expect(db.edgeCount()).toBe(1)
  })

  it('should create an edge with properties', () => {
    const edge = db.createEdge(alix.id, gus.id, 'KNOWS', { since: 2020 })
    expect(edge.get('since')).toBe(2020)
  })

  it('should get an edge by ID', () => {
    const created = db.createEdge(alix.id, gus.id, 'KNOWS', { weight: 0.5 })
    const fetched = db.getEdge(created.id)!
    expect(fetched).not.toBeNull()
    expect(fetched.edgeType).toBe('KNOWS')
    expect(fetched.get('weight')).toBeCloseTo(0.5)
  })

  it('should return null for nonexistent edge', () => {
    expect(db.getEdge(99999)).toBeNull()
  })

  it('should delete an edge', () => {
    const edge = db.createEdge(alix.id, gus.id, 'KNOWS')
    expect(db.deleteEdge(edge.id)).toBe(true)
    expect(db.getEdge(edge.id)).toBeNull()
    expect(db.edgeCount()).toBe(0)
  })

  it('should toString produce readable output', () => {
    const edge = db.createEdge(alix.id, gus.id, 'KNOWS')
    const str = edge.toString()
    expect(str).toContain('KNOWS')
  })
})

// ── Properties ───────────────────────────────────────────────────────

describe('properties', () => {
  let db: Database

  beforeEach(() => {
    db = GrafeoDB.create()
  })

  afterEach(() => {
    db.close()
  })

  it('should set and get node property', () => {
    const node = db.createNode(['Person'])
    db.setNodeProperty(node.id, 'name', 'Alix')
    const updated = db.getNode(node.id)!
    expect(updated.get('name')).toBe('Alix')
  })

  it('should overwrite node property', () => {
    const node = db.createNode(['Person'], { name: 'Alix' })
    db.setNodeProperty(node.id, 'name', 'Gus')
    const updated = db.getNode(node.id)!
    expect(updated.get('name')).toBe('Gus')
  })

  it('should set and get edge property', () => {
    const a = db.createNode(['A'])
    const b = db.createNode(['B'])
    const edge = db.createEdge(a.id, b.id, 'REL')
    db.setEdgeProperty(edge.id, 'weight', 3.14)
    const updated = db.getEdge(edge.id)!
    expect(updated.get('weight')).toBeCloseTo(3.14)
  })

  it('should handle multiple property types', () => {
    const node = db.createNode(['Test'], {
      str: 'hello',
      int: 42,
      float: 3.14,
      bool: true,
      nil: null,
    })
    expect(node.get('str')).toBe('hello')
    expect(node.get('int')).toBe(42)
    expect(node.get('float')).toBeCloseTo(3.14)
    expect(node.get('bool')).toBe(true)
    // A null value is not stored: a property with a null value does not exist.
    expect(node.get('nil')).toBeUndefined()
  })

  it('should return undefined for missing property', () => {
    const node = db.createNode(['Person'])
    expect(node.get('nonexistent')).toBeUndefined()
  })

  it('should return all properties as object', () => {
    const node = db.createNode(['Person'], { name: 'Alix', age: 30 })
    const props = node.properties() as Row
    expect(props.name).toBe('Alix')
    expect(props.age).toBe(30)
  })
})

// ── GQL Queries ──────────────────────────────────────────────────────

describe('GQL queries', () => {
  it('should execute INSERT and MATCH', async () => {
    const db = GrafeoDB.create()
    await db.execute("INSERT (:Person {name: 'Alix', age: 30})")
    await db.execute("INSERT (:Person {name: 'Gus', age: 25})")
    const result = await db.execute('MATCH (p:Person) RETURN p.name, p.age')

    expect(result.length).toBe(2)
    expect(result.columns.length).toBe(2)

    const rows = result.toArray()
    const names = rows.map((r) => r[result.columns[0]])
    expect(names).toContain('Alix')
    expect(names).toContain('Gus')
    db.close()
  })

  it('should execute with parameters', async () => {
    const db = GrafeoDB.create()
    await db.execute("INSERT (:Person {name: 'Alix', age: 30})")
    await db.execute("INSERT (:Person {name: 'Gus', age: 25})")
    const result = await db.execute(
      'MATCH (p:Person) WHERE p.age > $minAge RETURN p.name',
      { minAge: 28 }
    )

    expect(result.length).toBe(1)
    const name = result.scalar()
    expect(name).toBe('Alix')
    db.close()
  })

  it('should pass decimals as { $decimal } both ways, keeping the scale', async () => {
    const db = GrafeoDB.create()
    const sum = await db.execute('RETURN $a + $b AS total', {
      a: { $decimal: '0.10' },
      b: { $decimal: '0.2' },
    })
    expect(sum.scalar()).toEqual({ $decimal: '0.30' })
    const back = await db.execute('RETURN $d AS d', { d: sum.scalar() })
    expect(back.scalar()).toEqual({ $decimal: '0.30' })
    // An object with other keys is a map, not a decimal.
    const map = await db.execute('RETURN $m AS m', { m: { $decimal: '1', other: 2 } })
    expect(map.scalar()).toEqual({ $decimal: '1', other: 2 })
    db.close()
  })

  it('should return scalar value', async () => {
    const db = GrafeoDB.create()
    await db.execute("INSERT (:Person {name: 'Alix'})")
    const result = await db.execute('MATCH (p:Person) RETURN p.name')
    expect(result.scalar()).toBe('Alix')
    db.close()
  })

  it('should return execution time', async () => {
    const db = GrafeoDB.create()
    const result = await db.execute('MATCH (n) RETURN n')
    expect(result.executionTimeMs).not.toBeNull()
    expect(result.executionTimeMs).toBeGreaterThanOrEqual(0)
    db.close()
  })

  it('should match relationships', async () => {
    const { db } = seedDb()
    const result = await db.execute(
      "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.name = 'Alix' RETURN b.name"
    )
    expect(result.length).toBe(1)
    expect(result.scalar()).toBe('Gus')
    db.close()
  })

  it('should return rows as arrays', async () => {
    const db = GrafeoDB.create()
    await db.execute("INSERT (:Person {name: 'Alix'})")
    const result = await db.execute('MATCH (p:Person) RETURN p.name')
    const rows = result.rows()
    expect(rows.length).toBe(1)
    expect(rows[0][0]).toBe('Alix')
    db.close()
  })

  it('should get row by index', async () => {
    const db = GrafeoDB.create()
    await db.execute("INSERT (:Person {name: 'Alix'})")
    const result = await db.execute('MATCH (p:Person) RETURN p.name')
    const row = result.get(0)
    expect(Object.values(row)).toContain('Alix')
    db.close()
  })

  it('should throw on invalid query', async () => {
    const db = GrafeoDB.create()
    await expect(db.execute('THIS IS NOT VALID')).rejects.toThrow()
    db.close()
  })
})

// ── Previously undeclared methods ───────────────────────────────────

describe('previously undeclared methods', () => {
  it('should call clearPlanCache without error', () => {
    const db = GrafeoDB.create()
    expect(() => db.clearPlanCache()).not.toThrow()
    db.close()
  })

  it('should set and get schema', async () => {
    const db = GrafeoDB.create()
    await db.execute('CREATE SCHEMA test')
    db.setSchema('test')
    expect(db.currentSchema()).toBe('test')
    db.resetSchema()
    expect(db.currentSchema()).toBeNull()
    db.close()
  })

  it('should call toString on QueryResult', async () => {
    const db = GrafeoDB.create()
    await db.execute("INSERT (:Person {name: 'Alix'})")
    const result = await db.execute('MATCH (p:Person) RETURN p.name')
    const str = result.toString()
    expect(typeof str).toBe('string')
    expect(str.length).toBeGreaterThan(0)
    db.close()
  })
})

// ── Transactions ─────────────────────────────────────────────────────

describe('transactions', () => {
  it('should commit transaction', async () => {
    const db = GrafeoDB.create()
    const tx = db.beginTransaction()
    expect(tx.isActive).toBe(true)

    await tx.execute("INSERT (:Person {name: 'Alix'})")
    tx.commit()

    expect(tx.isActive).toBe(false)
    expect(db.nodeCount()).toBe(1)
    db.close()
  })

  it('should rollback transaction', async () => {
    const db = GrafeoDB.create()
    const tx = db.beginTransaction()
    await tx.execute("INSERT (:Person {name: 'Alix'})")
    tx.rollback()

    expect(tx.isActive).toBe(false)
    expect(db.nodeCount()).toBe(0)
    db.close()
  })

  it('should error on double commit', async () => {
    const db = GrafeoDB.create()
    const tx = db.beginTransaction()
    await tx.execute("INSERT (:Person {name: 'Alix'})")
    tx.commit()
    expect(() => tx.commit()).toThrow(/Already committed/)
    db.close()
  })

  it('should error on commit after rollback', async () => {
    const db = GrafeoDB.create()
    const tx = db.beginTransaction()
    tx.rollback()
    expect(() => tx.commit()).toThrow(/Already rolled back/)
    db.close()
  })

  it('should execute multiple operations', async () => {
    const db = GrafeoDB.create()
    const tx = db.beginTransaction()
    await tx.execute("INSERT (:Person {name: 'Alix'})")
    await tx.execute("INSERT (:Person {name: 'Gus'})")
    await tx.execute("INSERT (:Person {name: 'Vincent'})")
    tx.commit()

    expect(db.nodeCount()).toBe(3)
    db.close()
  })

  it('should execute with parameters in transaction', async () => {
    const db = GrafeoDB.create()
    await db.execute("INSERT (:Person {name: 'Alix', age: 30})")
    await db.execute("INSERT (:Person {name: 'Gus', age: 25})")

    const tx = db.beginTransaction()
    const result = await tx.execute(
      'MATCH (p:Person) WHERE p.age > $minAge RETURN p.name',
      { minAge: 28 }
    )
    tx.commit()

    expect(result.length).toBe(1)
    expect(result.scalar()).toBe('Alix')
    db.close()
  })
})

// ── QueryResult metadata & entity extraction ────────────────────────

describe('QueryResult metadata', () => {
  it('should return rowsScanned', async () => {
    const { db } = seedDb()
    const result = await db.execute('MATCH (p:Person) RETURN p.name')
    // rowsScanned may be null or a number depending on the query
    if (result.rowsScanned !== null) {
      expect(typeof result.rowsScanned).toBe('number')
      expect(result.rowsScanned).toBeGreaterThanOrEqual(0)
    }
    db.close()
  })

  it('should extract nodes from MATCH result', async () => {
    const { db } = seedDb()
    const result = await db.execute('MATCH (p:Person) RETURN p')
    const nodes = result.nodes()
    expect(nodes.length).toBe(3)
    const names = nodes.map((n) => n.get('name'))
    expect(names).toContain('Alix')
    expect(names).toContain('Gus')
    expect(names).toContain('Vincent')
    db.close()
  })

  it('should return edges() accessor without error', async () => {
    const { db } = seedDb()
    const result = await db.execute(
      'MATCH (a:Person)-[r:KNOWS]->(b:Person) RETURN a.name, b.name'
    )
    // edges() should be callable even when no edge columns are returned
    const edges = result.edges()
    expect(Array.isArray(edges)).toBe(true)
    db.close()
  })

  it('should deduplicate extracted nodes', async () => {
    const { db } = seedDb()
    // Query that returns same nodes in multiple rows
    const result = await db.execute(
      'MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN a, b'
    )
    const nodes = result.nodes()
    const ids = nodes.map((n) => n.id)
    const uniqueIds = [...new Set(ids)]
    expect(ids.length).toBe(uniqueIds.length)
    db.close()
  })

  // A property named like a structural key never replaces the identity, and
  // a property whose name starts with `_` is kept (#254).
  it('keeps the identity of nodes with properties named like structural keys', async () => {
    const db = GrafeoDB.create()
    await db.execute(
      "INSERT (:Person {name: 'Alix', _id: 'x', _created: 2020})-[:KNOWS {_note: 'Paris'}]->(:Person {name: 'Gus', _id: 0})"
    )
    const ids = Object.fromEntries(
      (await db.execute('MATCH (p:Person) RETURN p.name AS name, id(p) AS id'))
        .toArray()
        .map((row) => [row.name, Number(row.id)])
    )
    const nodes = (await db.execute('MATCH (p:Person) RETURN p')).nodes()
    const byName = Object.fromEntries(nodes.map((n) => [n.get('name'), n]))
    expect(Object.keys(byName).sort()).toEqual(['Alix', 'Gus'])
    expect(Number(byName.Alix.id)).toBe(ids.Alix)
    expect(Number(byName.Gus.id)).toBe(ids.Gus)
    expect(byName.Alix.get('_created')).toBe(2020)
    const edges = (await db.execute('MATCH ()-[e:KNOWS]->() RETURN e')).edges()
    expect(edges.length).toBe(1)
    expect(edges[0].get('_note')).toBe('Paris')
    db.close()
  })

  // A returned edge names its stored endpoints (#268), also when the pattern
  // reads it from its target.
  it('returns edges with their source, target and properties', async () => {
    const db = GrafeoDB.create()
    await db.execute("INSERT (:Person {name: 'Alix'})-[:KNOWS {since: 2020}]->(:Person {name: 'Gus'})")
    const ids = Object.fromEntries(
      (await db.execute('MATCH (p:Person) RETURN p.name AS name, id(p) AS id'))
        .toArray()
        .map((row) => [row.name, Number(row.id)])
    )
    for (const query of ['MATCH (a)-[r:KNOWS]->(b) RETURN a, r, b', 'MATCH (b)<-[r:KNOWS]-(a) RETURN a, r, b']) {
      const edges = (await db.executeCypher(query)).edges()
      expect(edges.length, query).toBe(1)
      expect(edges[0].edgeType, query).toBe('KNOWS')
      expect(Number(edges[0].sourceId), query).toBe(ids.Alix)
      expect(Number(edges[0].targetId), query).toBe(ids.Gus)
      expect(edges[0].get('since'), query).toBe(2020)
    }
    db.close()
  })

  it('should return empty nodes/edges for scalar queries', async () => {
    const db = GrafeoDB.create()
    await db.execute("INSERT (:Person {name: 'Alix'})")
    const result = await db.execute('MATCH (p:Person) RETURN p.name')
    expect(result.nodes().length).toBe(0)
    expect(result.edges().length).toBe(0)
    db.close()
  })
  it('should report what the writes changed in counters', async () => {
    const db = GrafeoDB.create()
    const insert = await db.execute(
      "INSERT (:Person {name: 'Alix'})-[:KNOWS]->(:Person {name: 'Gus'})"
    )
    expect(insert.counters).toEqual({
      nodesCreated: 2,
      nodesDeleted: 0,
      edgesCreated: 1,
      edgesDeleted: 0,
      propertiesSet: 2,
      labelsAdded: 2,
      labelsRemoved: 0,
    })
    const merge = await db.execute(
      "UNWIND ['Alix', 'Vincent'] AS name MERGE (:Person {name: name})"
    )
    expect(merge.counters.nodesCreated).toBe(1)
    const read = await db.execute('MATCH (p:Person) RETURN p.name')
    expect(read.counters.propertiesSet).toBe(0)
    db.close()
  })
})

// ── Advanced type round-trips ───────────────────────────────────────

describe('advanced type round-trips', () => {
  let db: Database

  beforeEach(() => {
    db = GrafeoDB.create()
  })

  afterEach(() => {
    db.close()
  })

  it('should round-trip array/list values', () => {
    const node = db.createNode(['Test'])
    db.setNodeProperty(node.id, 'tags', [1, 'two', true])
    const fetched = db.getNode(node.id)!
    const tags = fetched.get('tags')
    expect(Array.isArray(tags)).toBe(true)
    expect(tags).toEqual([1, 'two', true])
  })

  it('should round-trip nested object/map values', () => {
    const node = db.createNode(['Test'])
    db.setNodeProperty(node.id, 'meta', { a: 1, b: 'two' })
    const fetched = db.getNode(node.id)!
    const meta = fetched.get('meta') as Row
    expect(typeof meta).toBe('object')
    expect(meta.a).toBe(1)
    expect(meta.b).toBe('two')
  })

  it('should round-trip Date values', () => {
    const node = db.createNode(['Test'])
    const date = new Date('2024-01-15T12:00:00.000Z')
    db.setNodeProperty(node.id, 'created', date)
    const fetched = db.getNode(node.id)!
    const result = fetched.get('created') as Date
    expect(result instanceof Date).toBe(true)
    // Millisecond precision
    expect(result.getTime()).toBe(date.getTime())
  })

  it('should round-trip Buffer values', () => {
    const node = db.createNode(['Test'])
    const buf = Buffer.from([1, 2, 3, 4, 5])
    db.setNodeProperty(node.id, 'data', buf)
    const fetched = db.getNode(node.id)!
    const result = fetched.get('data') as Buffer
    expect(Buffer.isBuffer(result)).toBe(true)
    expect([...result]).toEqual([1, 2, 3, 4, 5])
  })

  it.each([
    ['Float32Array', new Float32Array([0.5, 0.1, 2])],
    ['Float64Array', new Float64Array([0.5, 0.1, 2])],
  ])('takes a %s parameter as a vector', async (_kind, vec) => {
    // #586: a typed array parameter is a VECTOR. 0.1 is exact in neither
    // width: a Float64Array element becomes the nearest 32-bit float.
    const result = await db.execute('RETURN $v AS v, size($v) AS n', { v: vec })
    const row = result.toArray()[0]
    expect(row.n).toBe(3)
    const v = row.v as Float32Array
    expect(v).toBeInstanceOf(Float32Array)
    expect([...v]).toEqual([...new Float32Array([0.5, 0.1, 2])])
  })

  it('should round-trip Float32Array/vector values', () => {
    const node = db.createNode(['Test'])
    const vec = new Float32Array([1.0, 2.0, 3.0])
    db.setNodeProperty(node.id, 'embedding', vec)
    const fetched = db.getNode(node.id)!
    const result = fetched.get('embedding') as Float32Array
    // A vector, not the bytes of one (#586: Node-API calls every typed array
    // a buffer, and the property was stored as BYTES).
    expect(result).toBeInstanceOf(Float32Array)
    expect([...result]).toEqual([1, 2, 3])
  })

  it.each([
    ['Buffer', Buffer.from([1, 2, 3])],
    ['Uint8Array', new Uint8Array([1, 2, 3])],
  ])('keeps a %s parameter as bytes', async (_kind, bytes) => {
    const result = await db.execute('RETURN $b AS b, $b IS TYPED BYTES AS isBytes', { b: bytes })
    const row = result.toArray()[0]
    expect(row.isBytes).toBe(true)
    expect(Buffer.isBuffer(row.b)).toBe(true)
    expect([...(row.b as Buffer)]).toEqual([1, 2, 3])
  })

  it('should round-trip BigInt values', () => {
    const node = db.createNode(['Test'])
    db.setNodeProperty(node.id, 'big', 42n)
    const fetched = db.getNode(node.id)!
    // BigInt gets truncated to i64, returned as number if in safe range
    expect(fetched.get('big')).toBe(42)
  })

  it('should handle MAX_SAFE_INTEGER boundary', () => {
    const node = db.createNode(['Test'])
    db.setNodeProperty(node.id, 'big', Number.MAX_SAFE_INTEGER)
    const fetched = db.getNode(node.id)!
    expect(fetched.get('big')).toBe(Number.MAX_SAFE_INTEGER)
  })

  it('should return edge properties() as object', () => {
    const a = db.createNode(['A'])
    const b = db.createNode(['B'])
    const edge = db.createEdge(a.id, b.id, 'REL', { w: 1.5, tag: 'x' })
    const props = edge.properties() as Row
    expect(props.w).toBeCloseTo(1.5)
    expect(props.tag).toBe('x')
  })
})

// ── Cypher queries ───────────────────────────────────────────────────

describe('Cypher queries', () => {
  it('should execute Cypher CREATE and MATCH', async () => {
    const db = GrafeoDB.create()
    await db.executeCypher("CREATE (a:Person {name: 'Alix'})")
    const result = await db.executeCypher('MATCH (p:Person) RETURN p.name')
    expect(result.scalar()).toBe('Alix')
    db.close()
  })

  it('should execute Cypher with parameters', async () => {
    const db = GrafeoDB.create()
    await db.executeCypher("CREATE (:Person {name: 'Alix', age: 30})")
    await db.executeCypher("CREATE (:Person {name: 'Gus', age: 25})")
    const result = await db.executeCypher(
      'MATCH (p:Person) WHERE p.age > $min RETURN p.name',
      { min: 28 }
    )
    expect(result.length).toBe(1)
    expect(result.scalar()).toBe('Alix')
    db.close()
  })
})

// ── Gremlin queries ─────────────────────────────────────────────────

describe('Gremlin queries', () => {
  it('should execute basic Gremlin traversal', async () => {
    const db = GrafeoDB.create()
    await db.execute("INSERT (:Person {name: 'Alix'})")
    await db.execute("INSERT (:Person {name: 'Gus'})")
    const result = await db.executeGremlin(
      "g.V().hasLabel('Person').values('name')"
    )
    expect(result.length).toBe(2)
    db.close()
  })
})

// ── SPARQL queries ──────────────────────────────────────────────────

describe('SPARQL queries', () => {
  it('should execute basic SPARQL SELECT', async () => {
    const db = GrafeoDB.create()
    // SPARQL works against the RDF triple store
    const result = await db.executeSparql('SELECT ?x WHERE { ?x ?y ?z }')
    // Empty triple store returns 0 rows
    expect(result.length).toBe(0)
    db.close()
  })
})

// ── Transaction edge cases ──────────────────────────────────────────

describe('transaction edge cases', () => {
  it('should error on execute after commit', async () => {
    const db = GrafeoDB.create()
    const tx = db.beginTransaction()
    await tx.execute("INSERT (:Person {name: 'Alix'})")
    tx.commit()
    await expect(
      tx.execute("INSERT (:Person {name: 'Gus'})")
    ).rejects.toThrow(/no longer active/)
    db.close()
  })

  it('should error on execute after rollback', async () => {
    const db = GrafeoDB.create()
    const tx = db.beginTransaction()
    tx.rollback()
    await expect(
      tx.execute("INSERT (:Person {name: 'Alix'})")
    ).rejects.toThrow(/no longer active/)
    db.close()
  })

  it('should error on double rollback', () => {
    const db = GrafeoDB.create()
    const tx = db.beginTransaction()
    tx.rollback()
    expect(() => tx.rollback()).toThrow(/Already rolled back/)
    db.close()
  })

  it('should error on rollback after commit', async () => {
    const db = GrafeoDB.create()
    const tx = db.beginTransaction()
    await tx.execute("INSERT (:Person {name: 'Alix'})")
    tx.commit()
    expect(() => tx.rollback()).toThrow(/Already committed/)
    db.close()
  })

  it('should never run an in-flight query outside a committed transaction', async () => {
    for (let i = 0; i < 20; i++) {
      const db = GrafeoDB.create()
      const tx = db.beginTransaction()
      const pending = tx.execute("INSERT (:Person {name: 'Vincent'})")
      let commitError: GrafeoError | null = null
      try {
        tx.commit()
      } catch (e) {
        commitError = e as GrafeoError
      }
      if (commitError) {
        // The query held the session: commit refused instead of blocking.
        expect(commitError.message).toMatch(/still running/)
        expect(tx.isActive).toBe(true)
        await pending
        tx.commit()
        const r = await db.execute('MATCH (p:Person) RETURN p.name')
        expect(r.length).toBe(1)
      } else {
        // Commit went first. A query that had not started yet must fail, not
        // run auto-committed; one that had already finished ran inside the
        // transaction and was committed with it. (The rollback test below shows
        // that a query never runs after its transaction ended.)
        const ran = await pending.then(
          () => true,
          (e: GrafeoError) => {
            expect(e.message).toMatch(/no longer active/)
            return false
          },
        )
        const r = await db.execute('MATCH (p:Person) RETURN p.name')
        expect(r.length).toBe(ran ? 1 : 0)
      }
      db.close()
    }
  })

  it('should refuse rollback while a query is running, then allow it', async () => {
    for (let i = 0; i < 20; i++) {
      const db = GrafeoDB.create()
      const tx = db.beginTransaction()
      const pending = tx.execute("INSERT (:Person {name: 'Jules'})")
      try {
        tx.rollback()
      } catch (e) {
        expect((e as GrafeoError).message).toMatch(/still running/)
        await pending
        tx.rollback()
      }
      // Whether the query ran before the rollback, was still running or had not
      // started, nothing it wrote survives.
      await pending.catch(() => {})
      expect(tx.isActive).toBe(false)
      const r = await db.execute('MATCH (p:Person) RETURN p.name')
      expect(r.length).toBe(0)
      db.close()
    }
  })
})

// ── Persistence and checkpoint ──────────────────────────────────────

describe('detach delete (#465)', () => {
  it('should delete a node with its edges', () => {
    const db = GrafeoDB.create()
    const alix = db.createNode(['Person'], { name: 'Alix' })
    const gus = db.createNode(['Person'], { name: 'Gus' })
    const vincent = db.createNode(['Person'], { name: 'Vincent' })
    db.createEdge(alix.id, gus.id, 'KNOWS')
    db.createEdge(alix.id, vincent.id, 'KNOWS')
    db.createEdge(vincent.id, gus.id, 'KNOWS')
    expect(() => db.deleteNode(gus.id)).toThrow()
    expect(db.detachDeleteNode(gus.id)).toBe(true)
    expect(db.nodeCount()).toBe(2)
    expect(db.edgeCount()).toBe(1)
    expect(db.detachDeleteNode(gus.id)).toBe(false)
  })
})

describe('automatic checkpoints (#426)', () => {
  it('should set the triggers on an open database, checkpoint and read them back', async () => {
    const fs = await import('fs')
    const os = await import('os')
    const path = await import('path')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'grafeo-triggers-'))
    const db = GrafeoDB.create(path.join(dir, 'paris.grafeo'))

    let status = db.checkpointStatus()
    expect(status.intervalMs).toBeUndefined()
    expect(status.walBytes).toBe(256 * 1024 * 1024)
    expect(status.failures).toBe(0)
    expect(status.stopped).toBe(false)

    db.createNode(['Person'], { name: 'Gus' })
    db.setCheckpointTriggers({ intervalMs: 300, walBytes: 64 * 1024 * 1024 })
    status = db.checkpointStatus()
    expect(status.intervalMs).toBe(300)
    expect(status.walBytes).toBe(64 * 1024 * 1024)

    const deadline = Date.now() + 10000
    while (db.checkpointStatus().lastCheckpoint === undefined && Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    expect(db.checkpointStatus().lastCheckpoint).toBeDefined()

    db.setCheckpointTriggers({})
    expect(db.checkpointStatus().intervalMs).toBeUndefined()
    db.close()
    try { fs.rmSync(dir, { recursive: true, force: true }) } catch { /* ignore */ }
  })

  it('should refuse triggers where nothing checkpoints, and fractions', () => {
    const db = GrafeoDB.create()
    expect(() => db.setCheckpointTriggers({ walBytes: 1024 * 1024 })).toThrow(/nothing to checkpoint/)
    expect(() => db.setCheckpointTriggers({ intervalMs: 1.5 })).toThrow(/whole number/)
  })
})

describe('persistence and checkpoint', () => {
  it('should checkpoint and reopen with data intact', async () => {
    const fs = await import('fs')
    const os = await import('os')
    const path = await import('path')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'grafeo-ckpt-'))
    const dbPath = path.join(dir, 'ckpt.grafeo')

    const db = GrafeoDB.create(dbPath)
    db.createNode(['Person'], { name: 'Alix', age: 30 })
    db.createNode(['Person'], { name: 'Gus', age: 25 })
    db.walCheckpoint()
    db.close()

    const db2 = GrafeoDB.open(dbPath)
    expect(db2.nodeCount()).toBe(2)

    const result = await db2.execute('MATCH (p:Person) RETURN p.name')
    const names = result.toArray().map((r) => r['p.name']).sort()
    expect(names).toEqual(['Alix', 'Gus'])
    db2.close()

    try { fs.rmSync(dir, { recursive: true, force: true }) } catch { /* ignore */ }
  })

  it('should save in-memory database to file', async () => {
    const fs = await import('fs')
    const os = await import('os')
    const path = await import('path')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'grafeo-save-'))
    const dbPath = path.join(dir, 'saved.grafeo')

    const db = GrafeoDB.create()
    db.createNode(['Person'], { name: 'Alix', age: 30 })
    db.createNode(['Person'], { name: 'Gus', age: 25 })
    db.save(dbPath)

    const db2 = GrafeoDB.open(dbPath)
    expect(db2.nodeCount()).toBe(2)

    const result = await db2.execute('MATCH (p:Person) RETURN p.name')
    const names = result.toArray().map((r) => r['p.name']).sort()
    expect(names).toEqual(['Alix', 'Gus'])
    db2.close()

    try { fs.rmSync(dir, { recursive: true, force: true }) } catch { /* ignore */ }
  })

  it('should handle multiple checkpoints', async () => {
    const fs = await import('fs')
    const os = await import('os')
    const path = await import('path')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'grafeo-multi-'))
    const dbPath = path.join(dir, 'multi.grafeo')

    const db = GrafeoDB.create(dbPath)

    // Phase 1
    db.createNode(['Person'], { name: 'Alix' })
    db.walCheckpoint()

    // Phase 2
    db.createNode(['Person'], { name: 'Gus' })
    db.createNode(['Person'], { name: 'Vincent' })
    db.walCheckpoint()

    db.close()

    const db2 = GrafeoDB.open(dbPath)
    expect(db2.nodeCount()).toBe(3)

    const result = await db2.execute('MATCH (p:Person) RETURN p.name')
    const names = result.toArray().map((r) => r['p.name']).sort()
    expect(names).toEqual(['Alix', 'Gus', 'Vincent'])
    db2.close()

    try { fs.rmSync(dir, { recursive: true, force: true }) } catch { /* ignore */ }
  })

  it('should checkpoint empty database without error', async () => {
    const fs = await import('fs')
    const os = await import('os')
    const path = await import('path')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'grafeo-empty-'))
    const dbPath = path.join(dir, 'empty.grafeo')

    const db = GrafeoDB.create(dbPath)
    expect(() => db.walCheckpoint()).not.toThrow()
    db.close()

    try { fs.rmSync(dir, { recursive: true, force: true }) } catch { /* ignore */ }
  })

  it('should create, close, and reopen with data intact', async () => {
    const fs = await import('fs')
    const os = await import('os')
    const path = await import('path')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'grafeo-reopen-'))
    const dbPath = path.join(dir, 'reopen.grafeo')

    const db = GrafeoDB.create(dbPath)
    await db.execute("INSERT (:Person {name: 'Alix', age: 30})")
    await db.execute("INSERT (:Person {name: 'Gus', age: 25})")
    await db.execute(
      "MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'}) INSERT (a)-[:KNOWS]->(b)"
    )
    expect(db.nodeCount()).toBe(2)
    expect(db.edgeCount()).toBe(1)
    db.close()

    const db2 = GrafeoDB.open(dbPath)
    expect(db2.nodeCount()).toBe(2)
    expect(db2.edgeCount()).toBe(1)

    const result = await db2.execute('MATCH (p:Person) RETURN p.name')
    const names = result.toArray().map((r) => r['p.name']).sort()
    expect(names).toEqual(['Alix', 'Gus'])
    db2.close()

    try { fs.rmSync(dir, { recursive: true, force: true }) } catch { /* ignore */ }
  })

  it('should accumulate data across multiple reopen cycles', async () => {
    const fs = await import('fs')
    const os = await import('os')
    const path = await import('path')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'grafeo-cycles-'))
    const dbPath = path.join(dir, 'cycles.grafeo')

    // Cycle 1
    let db = GrafeoDB.create(dbPath)
    await db.execute("INSERT (:Person {name: 'Alix'})")
    db.close()

    // Cycle 2
    db = GrafeoDB.open(dbPath)
    expect(db.nodeCount()).toBe(1)
    await db.execute("INSERT (:Person {name: 'Gus'})")
    db.close()

    // Cycle 3
    db = GrafeoDB.open(dbPath)
    expect(db.nodeCount()).toBe(2)
    await db.execute("INSERT (:Person {name: 'Vincent'})")
    db.close()

    // Final check
    db = GrafeoDB.open(dbPath)
    expect(db.nodeCount()).toBe(3)
    const result = await db.execute('MATCH (p:Person) RETURN p.name')
    const names = result.toArray().map((r) => r['p.name']).sort()
    expect(names).toEqual(['Alix', 'Gus', 'Vincent'])
    db.close()

    try { fs.rmSync(dir, { recursive: true, force: true }) } catch { /* ignore */ }
  })

  it('should persist edge properties across close/reopen', async () => {
    const fs = await import('fs')
    const os = await import('os')
    const path = await import('path')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'grafeo-edgeprops-'))
    const dbPath = path.join(dir, 'edgeprops.grafeo')

    const db = GrafeoDB.create(dbPath)
    await db.execute("INSERT (:Person {name: 'Alix'})")
    await db.execute("INSERT (:Person {name: 'Gus'})")
    await db.execute(
      "MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'}) " +
      "INSERT (a)-[:KNOWS {since: 2020}]->(b)"
    )
    db.close()

    const db2 = GrafeoDB.open(dbPath)
    const result = await db2.execute('MATCH ()-[e:KNOWS]->() RETURN e.since')
    const rows = result.toArray()
    expect(rows).toHaveLength(1)
    expect(rows[0]['e.since']).toBe(2020)
    db2.close()

    try { fs.rmSync(dir, { recursive: true, force: true }) } catch { /* ignore */ }
  })

  it('should produce a single .grafeo file, not a directory', async () => {
    const fs = await import('fs')
    const os = await import('os')
    const path = await import('path')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'grafeo-single-'))
    const dbPath = path.join(dir, 'single.grafeo')

    const db = GrafeoDB.create(dbPath)
    await db.execute("INSERT (:Node {x: 1})")
    db.close()

    const stat = fs.statSync(dbPath)
    expect(stat.isFile()).toBe(true)

    try { fs.rmSync(dir, { recursive: true, force: true }) } catch { /* ignore */ }
  })
})

// ── Error handling ───────────────────────────────────────────────────

describe('error handling', () => {
  it('should throw on out-of-range row index', async () => {
    const db = GrafeoDB.create()
    const result = await db.execute('MATCH (n) RETURN n')
    expect(() => result.get(999)).toThrow()
    db.close()
  })

  it('should throw on scalar with no rows', async () => {
    const db = GrafeoDB.create()
    const result = await db.execute('MATCH (n:NonExistent) RETURN n')
    expect(() => result.scalar()).toThrow()
    db.close()
  })

  it('should throw on invalid params type', async () => {
    const db = GrafeoDB.create()
    // Passing a non-object as params
    await expect(
      db.execute('MATCH (n) RETURN n', 'not-an-object')
    ).rejects.toThrow()
    db.close()
  })
})

// ── Counts ──────────────────────────────────────────────────────────

describe('database counts', () => {
  it('should track nodeCount and edgeCount', () => {
    const { db } = seedDb()
    expect(db.nodeCount()).toBe(4) // Alix, Gus, Vincent, Acme
    expect(db.edgeCount()).toBe(3) // knows1, knows2, worksAt
    db.close()
  })
})

// ── Vector operations ───────────────────────────────────────────────

describe('vector operations', () => {
  it('should create vector index and search', async () => {
    const db = GrafeoDB.create()
    await db.batchCreateNodes('Doc', 'embedding', [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ])

    await db.createVectorIndex('Doc', 'embedding', 3, 'cosine')
    const results = await db.vectorSearch('Doc', 'embedding', [1, 0, 0], 3)

    expect(results.length).toBe(3)
    // Each result is [nodeId, distance]
    expect(results[0].length).toBe(2)
    // Closest should have near-zero distance
    expect(results[0][1]).toBeLessThan(0.01)
    db.close()
  })

  it('should search with explicit ef parameter', async () => {
    const db = GrafeoDB.create()
    await db.batchCreateNodes('Doc', 'embedding', [
      [1, 0, 0],
      [0, 1, 0],
    ])

    await db.createVectorIndex('Doc', 'embedding', 3, 'cosine')
    const results = await db.vectorSearch('Doc', 'embedding', [1, 0, 0], 2, 200)

    expect(results.length).toBe(2)
    db.close()
  })

  it('should create vector index with HNSW tuning params', async () => {
    const db = GrafeoDB.create()
    await db.batchCreateNodes('Doc', 'embedding', [[1, 0, 0]])

    // Pass m and ef_construction
    await db.createVectorIndex('Doc', 'embedding', 3, 'cosine', 32, 200)
    const results = await db.vectorSearch('Doc', 'embedding', [1, 0, 0], 1)
    expect(results.length).toBe(1)
    db.close()
  })

  it('should create vector index with euclidean metric', async () => {
    const db = GrafeoDB.create()
    await db.batchCreateNodes('Doc', 'embedding', [
      [1, 0, 0],
      [0, 1, 0],
    ])

    await db.createVectorIndex('Doc', 'embedding', 3, 'euclidean')
    const results = await db.vectorSearch('Doc', 'embedding', [1, 0, 0], 2)
    expect(results.length).toBe(2)
    // Identical vector should have distance ~0
    expect(results[0][1]).toBeLessThan(0.01)
    db.close()
  })

  it('should batch create nodes with vectors', async () => {
    const db = GrafeoDB.create()
    const vectors = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]
    const ids = await db.batchCreateNodes('Doc', 'embedding', vectors)
    expect(ids.length).toBe(3)
    expect(db.nodeCount()).toBe(3)
    // All unique IDs
    expect(new Set(ids).size).toBe(3)
    db.close()
  })

  it('should batch create empty list', async () => {
    const db = GrafeoDB.create()
    const ids = await db.batchCreateNodes('Doc', 'embedding', [])
    expect(ids.length).toBe(0)
    db.close()
  })

  it('should batch vector search', async () => {
    const db = GrafeoDB.create()
    const vectors = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]
    await db.batchCreateNodes('Doc', 'embedding', vectors)
    await db.createVectorIndex('Doc', 'embedding', 3, 'cosine')

    const queries = [
      [1, 0, 0],
      [0, 1, 0],
    ]
    const results = await db.batchVectorSearch('Doc', 'embedding', queries, 2)
    expect(results.length).toBe(2)
    for (const result of results) {
      expect(result.length).toBe(2)
      // Each result entry is [nodeId, distance]
      expect(result[0].length).toBe(2)
    }
    db.close()
  })

  it('should batch search closest match correctly', async () => {
    const db = GrafeoDB.create()
    await db.batchCreateNodes('Doc', 'embedding', [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ])
    await db.createVectorIndex('Doc', 'embedding', 3, 'cosine')

    const queries = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]
    const results = await db.batchVectorSearch('Doc', 'embedding', queries, 1)
    expect(results.length).toBe(3)
    for (const result of results) {
      expect(result.length).toBe(1)
      // Each query matches its vector exactly
      expect(result[0][1]).toBeLessThan(0.01)
    }
    db.close()
  })

  it('should batch search with explicit ef', async () => {
    const db = GrafeoDB.create()
    await db.batchCreateNodes('Doc', 'embedding', [
      [1, 0, 0],
      [0, 1, 0],
    ])
    await db.createVectorIndex('Doc', 'embedding', 3, 'cosine')

    const results = await db.batchVectorSearch(
      'Doc',
      'embedding',
      [[1, 0, 0]],
      2,
      200
    )
    expect(results.length).toBe(1)
    expect(results[0].length).toBe(2)
    db.close()
  })

  it.each([
    ['Float32Array', (xs: number[]) => new Float32Array(xs)],
    ['Float64Array', (xs: number[]) => new Float64Array(xs)],
  ])('indexes %s embeddings from createNode and setNodeProperty', async (_kind, make) => {
    // #586: a typed array embedding is a VECTOR, so the index finds it.
    const db = GrafeoDB.create()
    const first = db.createNode(['Doc'], { embedding: make([1, 0, 0]) })
    const second = db.createNode(['Doc'])
    db.setNodeProperty(second.id, 'embedding', make([0, 1, 0]))
    await db.createVectorIndex('Doc', 'embedding', 3, 'cosine')
    const results = await db.vectorSearch('Doc', 'embedding', [1, 0, 0], 5)
    expect(results.map(([id]) => id).sort()).toEqual([first.id, second.id].sort())
    expect(results[0][0]).toBe(first.id)
    expect(results[0][1]).toBeLessThan(0.01)
    db.close()
  })

  it('indexes plain array embeddings and refuses another dimension', async () => {
    // #587: a JavaScript array of numbers on an indexed property is a VECTOR
    // (it used to be stored as a LIST the index left out, with no error).
    const db = GrafeoDB.create()
    db.createNode(['Doc'], { name: 'anchor', embedding: new Float32Array([0, 0, 1]) })
    await db.createVectorIndex('Doc', 'embedding', 3, 'cosine')
    const alix = db.createNode(['Doc'], { name: 'Alix', embedding: [1, 0, 0] })
    const gus = db.createNode(['Doc'], { name: 'Gus' })
    db.setNodeProperty(gus.id, 'embedding', [0, 0.5, 0])
    await db.execute("INSERT (:Doc {name: 'Vincent', embedding: $e})", { e: [1, 1, 0] })
    const nearest = async (query: number[]) => {
      const [[id, distance]] = await db.vectorSearch('Doc', 'embedding', query, 1)
      expect(distance).toBeLessThan(1e-6)
      return db.getNode(id)!.get('name')
    }
    expect(await nearest([1, 0, 0])).toBe('Alix')
    expect(await nearest([0, 1, 0])).toBe('Gus')
    expect(await nearest([1, 1, 0])).toBe('Vincent')
    expect(db.getNode(alix.id)!.get('embedding')).toBeInstanceOf(Float32Array)

    expect(() => db.createNode(['Doc'], { name: 'Mia', embedding: [1, 0] })).toThrow(
      /has a vector index of 3 dimensions, got a vector of 2/
    )
    // Without a vector index an array stays a list.
    const draft = db.createNode(['Draft'], { embedding: [1, 0, 0] })
    expect(db.getNode(draft.id)!.get('embedding')).toEqual([1, 0, 0])
    db.close()
  })

  it('should error on vector search without index', async () => {
    const db = GrafeoDB.create()
    db.createNode(['Doc'], { embedding: new Float32Array([1, 0, 0]) })
    await expect(
      db.vectorSearch('Doc', 'embedding', [1, 0, 0], 1)
    ).rejects.toThrow()
    db.close()
  })
})

// ── GraphQL queries ─────────────────────────────────────────────────

describe('GraphQL queries', () => {
  it('should execute basic GraphQL query', async () => {
    const db = GrafeoDB.create()
    await db.execute("INSERT (:Person {name: 'Alix', age: 30})")
    await db.execute("INSERT (:Person {name: 'Gus', age: 25})")
    const result = await db.executeGraphql('{ Person { name } }')
    expect(result.length).toBeGreaterThanOrEqual(1)
    db.close()
  })
})

// ── Text search ──────────────────────────────────────────────────────

describe('text search', () => {
  it('should create text index and search', async () => {
    const db = GrafeoDB.create()
    db.createNode(['Article'], { title: 'Rust graph database engine' })
    db.createNode(['Article'], { title: 'Python machine learning' })
    db.createNode(['Article'], { title: 'Rust systems programming' })

    await db.createTextIndex('Article', 'title')
    const results = await db.textSearch('Article', 'title', 'Rust', 10)
    expect(results.length).toBeGreaterThanOrEqual(2)
    db.close()
  })

  it('should return empty for no matches', async () => {
    const db = GrafeoDB.create()
    db.createNode(['Article'], { title: 'Rust graph database' })
    await db.createTextIndex('Article', 'title')

    const results = await db.textSearch('Article', 'title', 'nonexistentxyz', 10)
    expect(results.length).toBe(0)
    db.close()
  })

  it('should error without text index', async () => {
    const db = GrafeoDB.create()
    db.createNode(['Article'], { title: 'test' })
    await expect(
      db.textSearch('Article', 'title', 'test', 10)
    ).rejects.toThrow()
    db.close()
  })

  it('should find new nodes after mutation', async () => {
    const db = GrafeoDB.create()
    db.createNode(['Article'], { title: 'Rust graph' })
    await db.createTextIndex('Article', 'title')

    db.createNode(['Article'], { title: 'Rust web framework' })

    const results = await db.textSearch('Article', 'title', 'Rust', 10)
    expect(results.length).toBeGreaterThanOrEqual(2)
    db.close()
  })

  // Notes in Chinese and Russian, with a city and a rank.
  function notes() {
    const db = GrafeoDB.create()
    for (const [owner, city, rank, body] of [
      ['Alix', 'Berlin', 3, '阿利克斯住在柏林'],
      ['Gus', 'Amsterdam', 19, '古斯住在阿姆斯特丹'],
      ['Vincent', 'Berlin', 88, 'Винсент живёт в Берлине'],
      ['Mia', 'Prague', 19, 'Мия и Жюль в Праге'],
    ]) {
      db.createNode(['Note'], { owner, city, rank, body })
    }
    return db
  }

  const noteOwners = (db: Database, results: number[][]) =>
    results.map(([id]) => db.getNode(id)!.get('owner')).sort()

  it('should take BM25, tokenizer and stop word options', async () => {
    const db = notes()
    await db.createTextIndex('Note', 'body', {
      k1: 0.3,
      b: 0.19,
      tokenizer: 'cjk_bigram',
      stopWords: ['住在', 'и'],
    })
    expect(noteOwners(db, await db.textSearch('Note', 'body', '柏林', 10))).toEqual(['Alix'])
    expect(await db.textSearch('Note', 'body', '住在', 10)).toEqual([])
    expect(noteOwners(db, await db.textSearch('Note', 'body', 'БЕРЛИНЕ', 10))).toEqual(['Vincent'])
    await expect(db.createTextIndex('Note', 'body', { k1: -0.3 })).rejects.toThrow('GRAFEO-V001')
    await expect(db.createTextIndex('Note', 'body', { tokenizer: 'jieba' })).rejects.toThrow(
      "Unknown tokenizer 'jieba'"
    )
    db.close()
  })

  it('should search only the nodes its filters match', async () => {
    const db = notes()
    await db.createTextIndex('Note', 'body', { tokenizer: 'cjk_bigram' })
    expect(noteOwners(db, await db.textSearch('Note', 'body', '住在', 10))).toEqual(['Alix', 'Gus'])
    expect(
      noteOwners(db, await db.textSearch('Note', 'body', '住在', 10, { city: 'Berlin' }))
    ).toEqual(['Alix'])
    expect(
      noteOwners(db, await db.textSearch('Note', 'body', '住在', 1, { rank: { $gt: 3 } }))
    ).toEqual(['Gus'])
    db.close()
  })
})

// ── Hybrid search ────────────────────────────────────────────────────

describe('hybrid search', () => {
  it('takes ef as the beam of the vector half', async () => {
    // A seeded generator: the same vectors on every run.
    let state = 19
    const next = () => {
      state = (state * 48271) % 2147483647
      return state / 2147483647 - 0.5
    }
    const vector = () => Array.from({ length: 24 }, next)
    const db = GrafeoDB.create()
    for (let number = 0; number < 1500; number += 1) {
      db.createNode(['Doc'], { text: `page ${number}`, emb: new Float32Array(vector()) })
    }
    await db.createTextIndex('Doc', 'text')
    await db.createVectorIndex('Doc', 'emb', 24, 'cosine', 4, 16)

    const k = 5
    const nodes = (results: number[][]) => results.map(([node]) => node)
    const found: Record<string, number[][]> = { narrow: [], wide: [] }
    for (let search = 0; search < 20; search += 1) {
      const query = vector()
      for (const [beam, ef] of [['narrow', 2 * k], ['wide', 1500]] as const) {
        // No text matches, so the result is the vector half's: the first k of the 2k it takes.
        const hybrid = nodes(
          await db.hybridSearch('Doc', 'text', 'emb', 'Reykjavik', k, query, null, null, null, ef)
        )
        const nearest = nodes(await db.vectorSearch('Doc', 'emb', query, 2 * k, ef))
        expect(hybrid).toEqual(nearest.slice(0, k))
        found[beam].push(hybrid)
      }
    }
    expect(found.narrow).not.toEqual(found.wide)
    db.close()
  })

  it('should combine text and vector search', async () => {
    const db = GrafeoDB.create()
    db.createNode(['Doc'], {
      content: 'Rust graph database',
      emb: new Float32Array([1, 0, 0]),
    })
    db.createNode(['Doc'], {
      content: 'Python machine learning',
      emb: new Float32Array([0, 1, 0]),
    })
    db.createNode(['Doc'], {
      content: 'Rust systems programming',
      emb: new Float32Array([0.9, 0.1, 0]),
    })

    await db.createTextIndex('Doc', 'content')
    await db.createVectorIndex('Doc', 'emb', 3, 'cosine')

    const results = await db.hybridSearch(
      'Doc', 'content', 'emb', 'Rust graph', 4, [1, 0, 0]
    )
    expect(results.length).toBeGreaterThan(0)
    db.close()
  })

  it('should work with text only (no vector query)', async () => {
    const db = GrafeoDB.create()
    db.createNode(['Doc'], {
      content: 'Rust graph database',
      emb: new Float32Array([1, 0, 0]),
    })
    db.createNode(['Doc'], {
      content: 'Python machine learning',
      emb: new Float32Array([0, 1, 0]),
    })

    await db.createTextIndex('Doc', 'content')
    await db.createVectorIndex('Doc', 'emb', 3, 'cosine')

    const results = await db.hybridSearch(
      'Doc', 'content', 'emb', 'Rust', 4
    )
    expect(results.length).toBeGreaterThan(0)
    db.close()
  })

  // For "canals" the text index ranks Alix, Vincent, Jules; for [1, 0] the
  // vector index ranks Gus, Mia, Vincent, Jules. Alix (a text match only) and
  // Gus (a vector match only) live in Amsterdam.
  async function cityNotes() {
    const db = GrafeoDB.create()
    const notes = [
      ['Alix', 'Amsterdam', 3, 'Alix rides along canals, canals and canals', [0, 1]],
      ['Gus', 'Amsterdam', 19, 'Gus buys museum tickets', [1, 0]],
      ['Vincent', 'Berlin', 88, 'Vincent paints canals', [0.8, 0.6]],
      ['Mia', 'Berlin', 3, 'Mia dances in Berlin clubs', [0.95, 0.31]],
      ['Jules', 'Berlin', 19, 'Jules swims past the old canals of Berlin at dawn', [0.6, 0.8]],
    ]
    // batchCreateNodes stores the embeddings as vectors.
    const ids = await db.batchCreateNodes('Doc', 'emb', notes.map((note) => note[4] as number[]))
    notes.forEach(([owner, city, rank, text], i) => {
      db.setNodeProperty(ids[i], 'owner', owner)
      db.setNodeProperty(ids[i], 'city', city)
      db.setNodeProperty(ids[i], 'rank', rank)
      db.setNodeProperty(ids[i], 'text', text)
    })
    await db.createTextIndex('Doc', 'text')
    await db.createVectorIndex('Doc', 'emb', 2, 'cosine')
    return db
  }

  const owners = (db: Database, results: number[][]) => results.map(([id]) => db.getNode(id)!.get('owner'))

  it('should narrow the text and the vector search with filters', async () => {
    const db = await cityNotes()
    const unfiltered = owners(db, await db.hybridSearch('Doc', 'text', 'emb', 'canals', 10, [1, 0]))
    expect(unfiltered).toContain('Alix')
    expect(unfiltered).toContain('Gus')

    const berlin = await db.hybridSearch(
      'Doc', 'text', 'emb', 'canals', 10, [1, 0], null, null, { city: 'Berlin' }
    )
    expect(owners(db, berlin).sort()).toEqual(['Jules', 'Mia', 'Vincent'])
    db.close()
  })

  it('should return k matching nodes with filters', async () => {
    const db = await cityNotes()
    const topTwo = await db.hybridSearch('Doc', 'text', 'emb', 'canals', 2, [1, 0])
    expect(owners(db, topTwo)).toEqual(['Vincent', 'Jules'])

    const amsterdam = await db.hybridSearch(
      'Doc', 'text', 'emb', 'canals', 2, [1, 0], null, null, { city: 'Amsterdam' }
    )
    expect(owners(db, amsterdam)).toEqual(['Alix', 'Gus'])

    const ranked = await db.hybridSearch(
      'Doc', 'text', 'emb', 'canals', 10, [1, 0], 'weighted', null, { rank: { $gt: 3 } }
    )
    expect(owners(db, ranked)).toEqual(['Vincent', 'Gus', 'Jules'])
    db.close()
  })
})

// ── CDC operations ───────────────────────────────────────────────────

describe('CDC operations', () => {
  it('should track node creation history', async () => {
    const db = GrafeoDB.create()
    db.enableCdc()
    const node = db.createNode(['Person'], { name: 'Alix' })

    const history = await db.nodeHistory(node.id)
    expect(history.length).toBeGreaterThanOrEqual(1)
    db.close()
  })

  it('should track node update history', async () => {
    const db = GrafeoDB.create()
    db.enableCdc()
    const node = db.createNode(['Person'], { name: 'Alix' })
    db.setNodeProperty(node.id, 'age', 30)

    const history = await db.nodeHistory(node.id)
    expect(history.length).toBeGreaterThanOrEqual(2)
    db.close()
  })

  it('should track edge creation history', async () => {
    const db = GrafeoDB.create()
    db.enableCdc()
    const a = db.createNode(['N'])
    const b = db.createNode(['N'])
    const edge = db.createEdge(a.id, b.id, 'R')

    const history = await db.edgeHistory(edge.id)
    expect(history.length).toBeGreaterThanOrEqual(1)
    db.close()
  })

  it('should return changes between epochs', async () => {
    const db = GrafeoDB.create()
    db.enableCdc()
    db.createNode(['Person'], { name: 'Alix' })
    db.createNode(['Person'], { name: 'Gus' })

    const changes = await db.changesBetween(0, 1000)
    expect(changes.length).toBeGreaterThanOrEqual(2)
    db.close()
  })

  it('should return empty history for nonexistent node', async () => {
    const db = GrafeoDB.create()
    const history = await db.nodeHistory(9999)
    expect(history.length).toBe(0)
    db.close()
  })

  it('should describe the deleted node and edge', async () => {
    const db = GrafeoDB.create()
    db.enableCdc()
    const alix = db.createNode(['Person'], { name: 'Alix' })
    const gus = db.createNode(['Person'], { name: 'Gus' })
    const edge = db.createEdge(alix.id, gus.id, 'KNOWS', { since: 2020 })
    db.deleteEdge(edge.id)
    db.deleteNode(gus.id)

    const changes = await db.changesBetween(0, 1000)
    const find = (type: string, kind: string, id: number) =>
      changes.find((c) => c.entity_type === type && c.kind === kind && c.entity_id === id)
    const edgeDeleted = find('edge', 'delete', edge.id)
    expect([edgeDeleted.edge_type, edgeDeleted.src_id, edgeDeleted.dst_id]).toEqual([
      'KNOWS',
      alix.id,
      gus.id,
    ])
    expect(edgeDeleted.before).toEqual({ since: 2020 })
    const nodeDeleted = find('node', 'delete', gus.id)
    expect(nodeDeleted.labels).toEqual(['Person'])
    expect(nodeDeleted.before).toEqual({ name: 'Gus' })
    expect(nodeDeleted.edge_type).toBeNull()
    db.close()
  })
})

// ── Label management ────────────────────────────────────────────────

describe('label management', () => {
  let db: Database

  beforeEach(() => {
    db = GrafeoDB.create()
  })

  afterEach(() => {
    db.close()
  })

  it('should add a label to an existing node', () => {
    const node = db.createNode(['Person'])
    const added = db.addNodeLabel(node.id, 'Employee')
    expect(added).toBe(true)
    const labels = db.getNodeLabels(node.id)
    expect(labels).toContain('Person')
    expect(labels).toContain('Employee')
  })

  it('should return false when adding duplicate label', () => {
    const node = db.createNode(['Person'])
    const added = db.addNodeLabel(node.id, 'Person')
    expect(added).toBe(false)
  })

  it('should remove a label from a node', () => {
    const node = db.createNode(['Person', 'Employee'])
    const removed = db.removeNodeLabel(node.id, 'Employee')
    expect(removed).toBe(true)
    const labels = db.getNodeLabels(node.id)
    expect(labels).toContain('Person')
    expect(labels).not.toContain('Employee')
  })

  it('should return false when removing nonexistent label', () => {
    const node = db.createNode(['Person'])
    const removed = db.removeNodeLabel(node.id, 'NoSuchLabel')
    expect(removed).toBe(false)
  })

  it('should return null for labels of nonexistent node', () => {
    const labels = db.getNodeLabels(99999)
    expect(labels).toBeNull()
  })
})

// ── Property removal ────────────────────────────────────────────────

describe('property removal', () => {
  let db: Database

  beforeEach(() => {
    db = GrafeoDB.create()
  })

  afterEach(() => {
    db.close()
  })

  it('should remove a node property', () => {
    const node = db.createNode(['Person'], { name: 'Alix', age: 30 })
    const removed = db.removeNodeProperty(node.id, 'age')
    expect(removed).toBe(true)
    const fetched = db.getNode(node.id)!
    expect(fetched.get('name')).toBe('Alix')
    expect(fetched.get('age')).toBeUndefined()
  })

  it('should return false when removing nonexistent property', () => {
    const node = db.createNode(['Person'])
    const removed = db.removeNodeProperty(node.id, 'noSuchProp')
    expect(removed).toBe(false)
  })

  it('should remove an edge property', () => {
    const a = db.createNode(['A'])
    const b = db.createNode(['B'])
    const edge = db.createEdge(a.id, b.id, 'REL', { weight: 1.5, tag: 'x' })
    const removed = db.removeEdgeProperty(edge.id, 'weight')
    expect(removed).toBe(true)
    const fetched = db.getEdge(edge.id)!
    expect(fetched.get('tag')).toBe('x')
    expect(fetched.get('weight')).toBeUndefined()
  })
})

// ── SPARQL with parameters ──────────────────────────────────────────

describe('SPARQL with parameters', () => {
  it('should execute SPARQL with params argument', async () => {
    const db = GrafeoDB.create()
    // Even if params aren't used in this query, the API should accept them
    const result = await db.executeSparql(
      'SELECT ?x WHERE { ?x ?y ?z }',
      { limit: 10 }
    )
    expect(result.length).toBe(0) // empty triple store
    db.close()
  })

  it('should execute SPARQL without params (backward compat)', async () => {
    const db = GrafeoDB.create()
    const result = await db.executeSparql('SELECT ?x WHERE { ?x ?y ?z }')
    expect(result.length).toBe(0)
    db.close()
  })
})

// ── SQL/PGQ queries ─────────────────────────────────────────────────

describe('SQL/PGQ queries', () => {
  it('should execute basic SQL/PGQ query', async () => {
    const db = GrafeoDB.create()
    await db.execute("INSERT (:Person {name: 'Alix', age: 30})")
    const result = await db.executeSql(
      "SELECT * FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.name AS name))"
    )
    expect(result.length).toBe(1)
    expect(result.scalar()).toBe('Alix')
    db.close()
  })

  it('should execute SQL/PGQ relationship query', async () => {
    const db = GrafeoDB.create()
    await db.execute("INSERT (:Person {name: 'Alix', age: 30})")
    await db.execute("INSERT (:Person {name: 'Gus', age: 25})")
    await db.execute(
      "MATCH (a:Person), (b:Person) WHERE a.name = 'Alix' AND b.name = 'Gus' INSERT (a)-[:KNOWS]->(b)"
    )
    const result = await db.executeSql(
      "SELECT * FROM GRAPH_TABLE (MATCH (a:Person)-[:KNOWS]->(b:Person) COLUMNS (a.name AS person, b.name AS friend))"
    )
    expect(result.length).toBe(1)
    db.close()
  })
})

// ── Admin operations ─────────────────────────────────────────────────

describe('admin operations', () => {
  it('should return node and edge counts', () => {
    const { db } = seedDb()
    expect(db.nodeCount()).toBeGreaterThan(0)
    expect(db.edgeCount()).toBeGreaterThan(0)
    db.close()
  })

  it('should close database without error', () => {
    const db = GrafeoDB.create()
    db.createNode(['Person'], { name: 'Test' })
    expect(() => db.close()).not.toThrow()
  })

  it('should return info as JSON', () => {
    const { db } = seedDb()
    const info = db.info()
    expect(info).toBeDefined()
    expect(typeof info).toBe('object')
    expect(info.node_count).toBe(4)
    expect(info.edge_count).toBe(3)
    db.close()
  })

  it('should return schema as JSON', () => {
    const { db } = seedDb()
    const schema = db.schema()
    expect(schema).toBeDefined()
    expect(typeof schema).toBe('object')
    db.close()
  })

  it('should return version string', () => {
    const db = GrafeoDB.create()
    const ver = db.version()
    expect(ver).toBe(packageVersion)
    db.close()
  })
})

// ── ID validation ───────────────────────────────────────────────────

describe('ID validation', () => {
  let db: Database

  beforeEach(() => {
    db = GrafeoDB.create()
  })

  afterEach(() => {
    db.close()
  })

  it('should reject negative node ID', () => {
    expect(() => db.getNode(-1)).toThrow(/Invalid node ID/)
  })

  it('should reject NaN node ID', () => {
    expect(() => db.getNode(NaN)).toThrow(/Invalid node ID/)
  })

  it('should reject Infinity node ID', () => {
    expect(() => db.getNode(Infinity)).toThrow(/Invalid node ID/)
  })

  it('should reject negative edge ID', () => {
    expect(() => db.getEdge(-1)).toThrow(/Invalid edge ID/)
  })

  it('should reject a fractional ID instead of truncating it', async () => {
    expect(() => db.getNode(1.5)).toThrow(/Invalid node ID/)
    expect(() => db.getEdge(0.5)).toThrow(/Invalid edge ID/)
    const alix = db.createNode(['Person']).id
    const gus = db.createNode(['Person']).id
    await expect(
      db.batchCreateEdges([{ src: alix + 0.9, dst: gus, type: 'KNOWS' }])
    ).rejects.toThrow(/Invalid node ID/)
    expect(db.edgeCount()).toBe(0)
  })
})

// ── Concurrent database instances ───────────────────────────────────

describe('concurrent instances', () => {
  it('should support multiple independent databases', async () => {
    const db1 = GrafeoDB.create()
    const db2 = GrafeoDB.create()

    db1.createNode(['A'], { val: 1 })
    db2.createNode(['B'], { val: 2 })

    expect(db1.nodeCount()).toBe(1)
    expect(db2.nodeCount()).toBe(1)

    const r1 = await db1.execute('MATCH (n:A) RETURN n.val')
    const r2 = await db2.execute('MATCH (n:B) RETURN n.val')
    expect(r1.scalar()).toBe(1)
    expect(r2.scalar()).toBe(2)
    db1.close()
    db2.close()
  })
})

// -- Upserts -----------------------------------------------------------

describe('upserts', () => {
  let db: Database

  beforeEach(() => {
    db = GrafeoDB.create()
  })

  afterEach(() => {
    db.close()
  })

  it('should create then update nodes and edges by key', async () => {
    const nodes = await db.upsertNodes(
      ['Graph', 'File'],
      [{ id: 'f1', size: 3 }, { size: 4 }, { id: 'f2' }, { id: 'f1', lang: 'rs' }]
    )
    expect(nodes).toEqual({ created: 2, updated: 1, skipped: 1, skippedRows: [1] })

    const edges = await db.upsertEdges('Graph:USES', [
      { src: 'f1', dst: 'f2', id: 'u1', w: 1 },
      { src: 'f1', dst: 'missing', id: 'u2' },
      { src: 'f1', dst: 'f2', id: 'u1', w: 5 },
    ])
    expect(edges).toEqual({ created: 1, updated: 1, skipped: 1, skippedRows: [1] })
    const rows = (await db.execute('MATCH ()-[r]->() RETURN r.id, r.w')).toArray()
    expect(rows).toEqual([{ 'r.id': 'u1', 'r.w': 5 }])

    await db.upsertNodes(['Graph', 'File'], [{ id: 'f1', size: 9 }], { replace: true })
    const file = (await db.execute("MATCH (n:File {id: 'f1'}) RETURN n.size, n.lang")).toArray()
    expect(file).toEqual([{ 'n.size': 9, 'n.lang': null }])
  })

  it('should take edge options', async () => {
    await db.upsertNodes(['File'], [{ id: 'f1' }, { id: 'f2' }])
    const result = await db.upsertEdges('CALLS', [{ from: 'f1', to: 'f2', rid: 'c1' }], {
      key: 'rid',
      endpointLabels: ['File'],
      srcField: 'from',
      dstField: 'to',
    })
    expect(result.created).toBe(1)
  })
})

// -- Batch writes --------------------------------------------------------

describe('batch writes', () => {
  let db: Database

  beforeEach(() => {
    db = GrafeoDB.create()
  })

  afterEach(() => {
    db.close()
  })

  it('should create nodes with several labels and edges with their own types', async () => {
    const [alix, gus, vincent] = await db.batchCreateNodesWithProps(
      ['Graph', 'Person'],
      [{ name: 'Alix' }, { name: 'Gus' }, { name: 'Vincent' }]
    )
    const ids = await db.batchCreateEdges([
      { src: alix, dst: gus, type: 'KNOWS', properties: { since: 2020 } },
      { src: gus, dst: vincent, type: 'LIKES' },
    ])
    expect(ids.length).toBe(2)
    const rows = (
      await db.execute(
        'MATCH (a:Graph:Person)-[r]->(b) RETURN a.name, type(r), r.since ORDER BY a.name'
      )
    ).toArray()
    expect(rows).toEqual([
      { 'a.name': 'Alix', 'type(r)': 'KNOWS', 'r.since': 2020 },
      { 'a.name': 'Gus', 'type(r)': 'LIKES', 'r.since': null },
    ])
  })

  it('should create no edge of a failing batch', async () => {
    const [alix, gus] = await db.batchCreateNodesWithProps('Person', [{}, {}])
    await expect(
      db.batchCreateEdges([
        { src: alix, dst: gus, type: 'KNOWS' },
        { src: alix, dst: 999, type: 'KNOWS' },
      ])
    ).rejects.toThrow(/GRAFEO-V002: Node not found: 999/)
    expect(db.edgeCount()).toBe(0)
  })
})

describe('row order', () => {
  const orders = async (db: Database, query: string) => {
    const seen = new Set<string>()
    for (let i = 0; i < 5; i++) {
      const result = await db.execute(query)
      seen.add(JSON.stringify(result.toArray().map((row) => row.v)))
    }
    return seen
  }

  it('should shuffle results without ORDER BY when asked', async () => {
    const db = GrafeoDB.create(undefined, { shuffleUnordered: true })
    await db.execute('UNWIND range(0, 49) AS v INSERT (:A {v: v})')
    expect((await orders(db, 'MATCH (n:A) RETURN n.v AS v')).size).toBeGreaterThan(1)
    const ordered = await orders(db, 'MATCH (n:A) RETURN n.v AS v ORDER BY v')
    expect([...ordered]).toEqual([JSON.stringify([...Array(50).keys()])])
    db.close()
  })

  it('should not shuffle by default', async () => {
    const db = GrafeoDB.create()
    await db.execute('UNWIND range(0, 49) AS v INSERT (:A {v: v})')
    expect((await orders(db, 'MATCH (n:A) RETURN n.v AS v')).size).toBe(1)
    db.close()
  })
})

// ── Nodes and edges inside lists, maps and paths ─────────────────────

// A node or edge in a list or map literal, a whole path and what startNode
// and endNode return come back as node and edge objects (`_id`, `_labels` or
// `_type`, the properties), as `RETURN n` gives them; they used to come back
// as bare IDs. A path keeps its object shape, `{ nodes, edges }`.
describe('values that hold nodes and edges', () => {
  const props = (value: Row) =>
    Object.fromEntries(Object.entries(value).filter(([key]) => !key.startsWith('_')))
  const node = (value: Row) => [value._labels, props(value)]
  const edge = (value: Row) => [value._type, props(value)]
  const ALIX = [['Person'], { name: 'Alix', age: 19 }]
  const GUS = [['Person'], { name: 'Gus', age: 88 }]
  const KNOWS = ['KNOWS', { w: 3 }]
  let db: Database

  beforeEach(async () => {
    db = GrafeoDB.create()
    await db.execute(
      "INSERT (:Person {name: 'Alix', age: 19})-[:KNOWS {w: 3}]->(:Person {name: 'Gus', age: 88})"
    )
  })

  afterEach(() => db.close())

  it('should return the node and edge in a list literal', async () => {
    const [row] = (
      await db.execute("MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) RETURN [a, r, 3] AS l")
    ).toArray() as Row[]
    expect(node(row.l[0])).toEqual(ALIX)
    expect(edge(row.l[1])).toEqual(KNOWS)
    expect(row.l[2]).toBe(3)
  })

  it('should return the node in a map literal and read its property', async () => {
    const [row] = (
      await db.execute(
        "MATCH (a:Person {name: 'Gus'}) WITH {msg: a, t: 19} AS x RETURN x, x.msg.name AS n"
      )
    ).toArray() as Row[]
    expect(node(row.x.msg)).toEqual(GUS)
    expect(row.x.t).toBe(19)
    expect(row.n).toBe('Gus')
  })

  it('should return a path with its nodes and edges', async () => {
    const [row] = (
      await db.execute(
        "MATCH p = (:Person {name: 'Alix'})-[:KNOWS]->() RETURN p, nodes(p) AS ns, relationships(p) AS rs"
      )
    ).toArray() as Row[]
    expect(Object.keys(row.p).sort()).toEqual(['edges', 'nodes'])
    expect(row.p.nodes.map(node)).toEqual([ALIX, GUS])
    expect(row.p.edges.map(edge)).toEqual([KNOWS])
    expect(row.p.nodes).toEqual(row.ns)
    expect(row.p.edges).toEqual(row.rs)
  })

  it('should return nodes from startNode and endNode', async () => {
    const [row] = (
      await db.executeCypher('MATCH ()-[r:KNOWS]->() RETURN startNode(r) AS s, endNode(r) AS e')
    ).toArray() as Row[]
    expect(node(row.s)).toEqual(ALIX)
    expect(node(row.e)).toEqual(GUS)
  })

  it('should list the nodes and edges inside returned values', async () => {
    const result = await db.execute("MATCH p = (:Person {name: 'Alix'})-[:KNOWS]->() RETURN p")
    expect(result.nodes().map((n) => n.get('name')).sort()).toEqual(['Alix', 'Gus'])
    expect(result.edges().map((e) => e.edgeType)).toEqual(['KNOWS'])
  })
})

// ── Procedure arguments from parameters ─────────────────────────────

describe('procedure arguments from parameters', () => {
  const CHAIN =
    "INSERT (a:Person {name: 'Alix'})-[:KNOWS]->(:Person {name: 'Gus'})" +
    "-[:KNOWS]->(:Person {name: 'Vincent'})-[:KNOWS]->(:Person {name: 'Mia'}), " +
    "(a)-[:KNOWS]->(:Person {name: 'Jules'})"
  const PAGERANK = (args: string) =>
    `CALL grafeo.pagerank(${args}) YIELD node_id, score RETURN node_id, score ORDER BY node_id`
  const scores = (result: QueryResult) => result.toArray().map((row) => [row.node_id, row.score])

  it('should run positional parameters like the same literals', async () => {
    const db = GrafeoDB.create()
    await db.execute(CHAIN)
    const literal = scores(await db.execute(PAGERANK('0.5, 1, 0.0001')))
    const params = scores(await db.execute(PAGERANK('$d, $m, $t'), { d: 0.5, m: 1, t: 0.0001 }))
    expect(params).toEqual(literal)
    expect(scores(await db.execute(PAGERANK('')))).not.toEqual(literal)
    const cypher = scores(
      await db.executeCypher(PAGERANK('$d, $m, $t'), { d: 0.5, m: 1, t: 0.0001 })
    )
    expect(cypher).toEqual(literal)
    db.close()
  })

  it('should run a required argument from a parameter', async () => {
    const db = GrafeoDB.create()
    await db.execute(CHAIN)
    const alix = (await db.execute("MATCH (p:Person {name: 'Alix'}) RETURN id(p)")).scalar()
    const result = await db.execute(
      'CALL grafeo.bfs($s) YIELD node_id, depth RETURN node_id, depth ORDER BY node_id',
      { s: alix }
    )
    expect(result.toArray().map((row) => row.depth)).toEqual([0, 1, 2, 3, 1])
    db.close()
  })

  it('should refuse a missing parameter and a value of the wrong type', async () => {
    const db = GrafeoDB.create()
    await db.execute(CHAIN)
    await expect(db.execute('CALL grafeo.pagerank($d) YIELD score RETURN score')).rejects.toThrow(
      /Missing parameter: \$d/
    )
    await expect(
      db.execute('CALL grafeo.pagerank($d) YIELD score RETURN score', { d: 'high' })
    ).rejects.toThrow(/Argument 'damping' of grafeo.pagerank/)
    db.close()
  })
})

describe('graph handles', () => {
  let db: Database

  beforeEach(async () => {
    db = GrafeoDB.create()
    await db.execute('CREATE GRAPH trips')
  })

  afterEach(() => {
    db.close()
  })

  it('should refuse a graph that does not exist', () => {
    expect(() => db.graph('nowhere')).toThrow()
  })

  it('should work in its graph without switching the current graph', async () => {
    const trips = db.graph('trips')
    expect(trips.name).toBe('trips')
    const prague = trips.createNode(['City'], { name: 'Prague' })
    const berlin = trips.createNode(['City'], { name: 'Berlin' })
    const route = trips.createEdge(prague.id, berlin.id, 'ROUTE', { km: 350 })
    expect([route.sourceId, route.targetId, route.edgeType]).toEqual([prague.id, berlin.id, 'ROUTE'])

    trips.setNodeProperty(prague.id, 'country', 'CZ')
    expect(trips.getNode(prague.id)!.get('country')).toBe('CZ')
    trips.setEdgeProperty(route.id, 'km', 349)
    expect(trips.getEdge(route.id)!.get('km')).toBe(349)
    expect(trips.addNodeLabel(prague.id, 'Capital')).toBe(true)
    expect(trips.addNodeLabel(prague.id, 'Capital')).toBe(false)
    expect(trips.removeNodeLabel(prague.id, 'Capital')).toBe(true)
    expect(trips.removeNodeProperty(prague.id, 'country')).toBe(true)
    expect(trips.removeEdgeProperty(route.id, 'missing')).toBe(false)

    const result = await trips.execute(
      'MATCH (c:City {name: $name})-[:ROUTE]->(d) RETURN d.name AS d',
      { name: 'Prague' }
    )
    expect(result.toArray()).toEqual([{ d: 'Berlin' }])
    const cypher = await trips.executeLanguage('cypher', 'MATCH (c:City) RETURN count(c) AS n')
    expect(cypher.toArray()).toEqual([{ n: 2 }])

    expect(db.nodeCount()).toBe(0)
    expect(db.getNode(prague.id)).toBeNull()
    expect(trips.getNode(88888)).toBeNull()
  })

  it('should batch, upsert and delete in its graph', async () => {
    const trips = db.graph('trips')
    const ids = await trips.batchCreateNodesWithProps(['City', 'Stop'], [{ name: 'Paris' }, { name: 'Amsterdam' }])
    expect(trips.getNode(ids[1])!.labels.sort()).toEqual(['City', 'Stop'])
    const edgeIds = await trips.batchCreateEdges([{ src: ids[0], dst: ids[1], type: 'ROUTE', properties: { km: 500 } }])
    expect(trips.getEdge(edgeIds[0])!.get('km')).toBe(500)
    await expect(trips.batchCreateEdges([{ src: ids[0], dst: 88888, type: 'ROUTE' }])).rejects.toThrow()

    const upserted = await trips.upsertNodes(['City'], [{ name: 'Paris', country: 'FR' }, { country: 'NL' }], { key: 'name' })
    expect(upserted).toEqual({ created: 0, updated: 1, skipped: 1, skippedRows: [1] })
    const edges = await trips.upsertEdges('ROUTE', [{ id: 'p-a', src: 'Paris', dst: 'Amsterdam' }], {
      endpointKey: 'name',
      endpointLabels: ['City'],
    })
    expect(edges.created).toBe(1)

    expect(() => trips.deleteNode(ids[0])).toThrow()
    expect(trips.detachDeleteNode(ids[0])).toBe(true)
    expect(trips.detachDeleteNode(ids[0])).toBe(false)
    expect(trips.deleteEdge(edgeIds[0])).toBe(false)
    expect(db.nodeCount()).toBe(0)
  })

  it('should group writes in a transaction in its graph', async () => {
    const trips = db.graph('trips')
    const tx = trips.beginTransaction()
    await tx.execute("INSERT (:City {name: 'Barcelona'})")
    await tx.rollback()
    expect((await trips.execute('MATCH (c:City) RETURN count(c) AS n')).toArray()).toEqual([{ n: 0 }])

    const committed = trips.beginTransaction()
    await committed.execute("INSERT (:City {name: 'Barcelona'})")
    await committed.commit()
    expect((await trips.execute('MATCH (c:City) RETURN c.name AS name')).toArray()).toEqual([{ name: 'Barcelona' }])
    expect(db.nodeCount()).toBe(0)
  })

  it('should throw once its graph is dropped', async () => {
    const trips = db.graph('trips')
    await db.execute('DROP GRAPH trips')
    await expect(trips.execute('RETURN 1')).rejects.toThrow()
    expect(() => trips.createNode(['City'])).toThrow()
    expect(() => trips.getNode(0)).toThrow()
  })
})

describe('getNodeEdges', () => {
  let db: Database
  let ids: Record<string, number>

  beforeEach(() => {
    db = GrafeoDB.create()
    const alix = db.createNode(['Person'], { name: 'Alix' }).id
    const gus = db.createNode(['Person'], { name: 'Gus' }).id
    const vincent = db.createNode(['Person'], { name: 'Vincent' }).id
    ids = {
      alix,
      gus,
      vincent,
      knowsGus: db.createEdge(alix, gus, 'KNOWS').id,
      knowsVincent: db.createEdge(alix, vincent, 'KNOWS').id,
      worksWith: db.createEdge(gus, alix, 'WORKS_WITH').id,
      note: db.createEdge(alix, alix, 'NOTE').id,
    }
  })

  afterEach(() => {
    db.close()
  })

  const sorted = (pairs: number[][]) => [...pairs].sort((a, b) => a[1] - b[1])

  it('should list outgoing edges by default as [neighborId, edgeId] pairs', () => {
    const { alix, gus, vincent, knowsGus, knowsVincent, note } = ids
    expect(sorted(db.getNodeEdges(alix))).toEqual(
      sorted([
        [gus, knowsGus],
        [vincent, knowsVincent],
        [alix, note],
      ])
    )
  })

  it('should take a direction and list a self-loop once for both', () => {
    const { alix, gus, vincent, knowsGus, knowsVincent, worksWith, note } = ids
    expect(sorted(db.getNodeEdges(alix, { direction: 'in' }))).toEqual(sorted([[gus, worksWith], [alix, note]]))
    expect(sorted(db.getNodeEdges(alix, { direction: 'both' }))).toEqual(
      sorted([
        [gus, knowsGus],
        [vincent, knowsVincent],
        [gus, worksWith],
        [alix, note],
      ])
    )
    expect(() => db.getNodeEdges(alix, { direction: 'sideways' })).toThrow(/direction/)
  })

  it('should keep only the given edge types and skip deleted edges', () => {
    const { alix, gus, vincent, knowsGus, knowsVincent } = ids
    expect(sorted(db.getNodeEdges(alix, { direction: 'both', edgeTypes: ['KNOWS'] }))).toEqual(
      sorted([
        [gus, knowsGus],
        [vincent, knowsVincent],
      ])
    )
    db.deleteEdge(knowsGus)
    expect(db.getNodeEdges(alix, { edgeTypes: ['KNOWS'] })).toEqual([[vincent, knowsVincent]])
    expect(db.getNodeEdges(88888, { direction: 'both' })).toEqual([])
  })

  it('should list the edges of a graph handle\'s graph', async () => {
    await db.execute('CREATE GRAPH trips')
    const trips = db.graph('trips')
    const prague = trips.createNode(['City'], { name: 'Prague' }).id
    const berlin = trips.createNode(['City'], { name: 'Berlin' }).id
    const route = trips.createEdge(prague, berlin, 'ROUTE').id
    expect(trips.getNodeEdges(prague)).toEqual([[berlin, route]])
    expect(trips.getNodeEdges(berlin, { direction: 'in', edgeTypes: ['ROUTE'] })).toEqual([[prague, route]])
    await db.execute('DROP GRAPH trips')
    expect(() => trips.getNodeEdges(prague)).toThrow()
  })
})
