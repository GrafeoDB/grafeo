// The memory settings from Node (#751): GrafeoDB.create(path, { memoryLimit,
// queryMemoryLimit }), read back through memoryUsage(). The default limit is
// enforced; a write past the limit throws GRAFEO-S001 naming the memory limit
// and changes nothing; the query limit defaults to the global one and never
// exceeds it.

import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { describe, it, expect } from 'vitest'
import { GrafeoDB } from '../grafeo.js'
import type { GrafeoDB as Database, GrafeoError } from '../grafeo.js'

const MIB = 1024 * 1024
const BATCH = `UNWIND range(1, 1024) AS i INSERT (:Fill {text: '${'x'.repeat(1000)}'})`

async function count(db: Database, label: string) {
  return (await db.execute(`MATCH (n:${label}) RETURN count(n) AS c`)).toArray()[0].c
}

describe('memory settings', () => {
  it('read back through memoryUsage()', () => {
    const db = GrafeoDB.create(undefined, { memoryLimit: 64 * MIB, queryMemoryLimit: 8 * MIB })
    const usage = db.memoryUsage()
    expect(usage.limitBytes).toBe(64 * MIB)
    expect(usage.queryLimitBytes).toBe(8 * MIB)
  })

  it('have enforced defaults, the query limit equal to the global one', () => {
    const usage = GrafeoDB.create().memoryUsage()
    expect(usage.limitBytes).toBeGreaterThan(0)
    expect(usage.queryLimitBytes).toBe(usage.limitBytes)
  })

  it('never let the query limit exceed the global one', () => {
    const usage = GrafeoDB.create(undefined, { memoryLimit: 32 * MIB, queryMemoryLimit: 256 * MIB }).memoryUsage()
    expect(usage.queryLimitBytes).toBe(32 * MIB)
  })

  it('refuse a write past the limit and change nothing', async () => {
    const db = GrafeoDB.create(undefined, { memoryLimit: 64 * MIB })
    let refusal: GrafeoError | undefined
    for (let i = 0; i < 10000 && !refusal; i++) {
      try {
        await db.execute(BATCH)
      } catch (error) {
        refusal = error as GrafeoError
      }
    }
    expect(refusal, 'the limit bound').toBeInstanceOf(Error)
    expect(refusal?.errorCode).toBe('GRAFEO-S001')
    expect(refusal?.message).toContain('memory limit')
    const held = await count(db, 'Fill')
    await expect(db.execute(BATCH)).rejects.toThrow()
    expect(await count(db, 'Fill')).toBe(held)
  })

  it('read the plan cache limit back, capped at the memory limit, 0 turning it off (#674)', async () => {
    const caches = (db: Database) => db.memoryUsage().caches
    const db = GrafeoDB.create(undefined, { memoryLimit: 64 * MIB, planCacheLimit: 8 * MIB })
    expect(caches(db).planCacheLimitBytes).toBe(8 * MIB)
    const capped = GrafeoDB.create(undefined, { memoryLimit: 32 * MIB, planCacheLimit: 1024 * MIB })
    expect(caches(capped).planCacheLimitBytes).toBe(32 * MIB)
    expect(caches(GrafeoDB.create()).planCacheLimitBytes).toBeGreaterThan(0)
    const off = GrafeoDB.create(undefined, { planCacheLimit: 0 })
    await off.execute('RETURN 1 AS one')
    await off.execute('RETURN 1 AS one')
    expect(caches(off).planCacheLimitBytes).toBe(0)
    expect(caches(off).cachedPlanCount).toBe(0)
    expect(() => GrafeoDB.create(undefined, { planCacheLimit: -1 })).toThrow()
  })

  it('read the CDC memory limit back, a sixteenth by default, capped, 0 refused (#679)', () => {
    // cdc is in every build these tests run on
const cdc = (db: Database) => db.memoryUsage().cdc!
    const db = GrafeoDB.create(undefined, { memoryLimit: 64 * MIB, cdcMemoryLimit: 512 * 1024 })
    expect(cdc(db).limitBytes).toBe(512 * 1024)
    expect(cdc(GrafeoDB.create(undefined, { memoryLimit: 64 * MIB })).limitBytes).toBe(4 * MIB)
    const capped = GrafeoDB.create(undefined, { memoryLimit: 32 * MIB, cdcMemoryLimit: 1024 * MIB })
    expect(cdc(capped).limitBytes).toBe(32 * MIB)
    expect(() => GrafeoDB.create(undefined, { cdcMemoryLimit: 0 })).toThrow()
  })
})

describe('spill settings', () => {
  it('read back through memoryUsage().spill, for a database file', () => {
    const dir = mkdtempSync(join(tmpdir(), 'grafeo-spill-'))
    try {
      const zero = GrafeoDB.create(join(dir, 'zero.grafeo'), { spillLimit: 0 })
      expect(zero.memoryUsage().spill.limitBytes).toBe(0)
      zero.close()
      const unlimited = GrafeoDB.create(join(dir, 'unlimited.grafeo'), {
        spillLimit: 16 * MIB,
        unlimitedSpill: true,
      })
      expect(unlimited.memoryUsage().spill.limitBytes).toBeNull()
      unlimited.close()
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('spill nothing in memory, whatever the settings', () => {
    const db = GrafeoDB.create(undefined, { unlimitedSpill: true })
    expect(db.memoryUsage().spill.limitBytes).toBe(0)
  })
})

describe('open warnings', () => {
  // Distinct 1 KiB strings: 20 MB of data, far past a 1 MiB limit once read.
  const FILLER = `UNWIND range(1, 20000) AS i INSERT (:Fill {i: i, text: CAST(i AS STRING) || '${'x'.repeat(1000)}'})`

  // The open leaves the data in the file, so it holds less than the limit and does not warn
  // (MEMORY_LIMIT_PASSED comes from an open that replays a log past the limit); every row reads.
  it('leave a file past the limit on file, and it reads', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'grafeo-memory-'))
    try {
      const path = join(dir, 'over.grafeo')
      const db = GrafeoDB.create(path)
      await db.execute(FILLER)
      db.close()

      const tight = GrafeoDB.create(path, { memoryLimit: MIB })
      expect(tight.openWarnings().map((warning) => warning.code)).not.toContain('MEMORY_LIMIT_PASSED')
      expect(await count(tight, 'Fill')).toBe(20000)
      tight.close()
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  // What an open keeps resident counts in grants of 4 KiB at least, so a 1 KiB limit is passed
  // at the open: it lists MEMORY_LIMIT_PASSED, and reads.
  it('name an open that holds more than the limit, which still reads', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'grafeo-memory-'))
    try {
      const path = join(dir, 'small.grafeo')
      const db = GrafeoDB.create(path)
      await db.execute('UNWIND range(1, 100) AS i INSERT (:Fill {i: i})')
      db.close()

      const tiny = GrafeoDB.create(path, { memoryLimit: 1024 })
      expect(tiny.openWarnings().map((warning) => warning.code)).toContain('MEMORY_LIMIT_PASSED')
      expect(await count(tiny, 'Fill')).toBe(100)
      tiny.close()
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })
})
