/**
 * Result comparison logic for .gtest spec tests.
 *
 * Mirrors the assertion helpers in grafeo-spec-tests/src/lib.rs so that
 * the Node.js runner validates results identically to the Rust runner.
 */

import { SpecFailure } from './xfail.ts'
import { matches, parse as parseCell, tableRows, toNeutral } from './tck_values.ts'
import type { CellType, Neutral, NeutralNode, NeutralRelationship, TckValue } from './tck_values.ts'
import type { Expect } from './parser.ts'
import { createHash } from 'crypto'

/** The part of a binding's query result the comparator reads (Node.js and WASM). */
export interface ResultRows {
  columns: string[]
  toArray(): Record<string, unknown>[]
}

/** A result that also gives each cell's type (`values:`). */
export interface TypedResult extends ResultRows {
  cellType(row: number, column: number): CellType
}

/** What the graph holds, as `observation` gives it. */
export interface Observation {
  nodes: Set<unknown>
  relationships: Set<unknown>
  labels: Set<unknown>
  properties: Set<unknown>
}

/**
 * Convert a duration from {months, days, nanos} to ISO 8601 format.
 * Matches Rust's Display impl for Duration.
 */
function durationToIso(totalMonths: number, days: number, nanos: number): string {
  const years = Math.floor(totalMonths / 12)
  const months = totalMonths % 12
  const hours = Math.floor(nanos / 3_600_000_000_000)
  let rem = nanos % 3_600_000_000_000
  const minutes = Math.floor(rem / 60_000_000_000)
  rem = rem % 60_000_000_000
  const seconds = Math.floor(rem / 1_000_000_000)
  const subNanos = rem % 1_000_000_000

  let result = 'P'
  if (years) result += `${years}Y`
  if (months) result += `${months}M`
  if (days) result += `${days}D`

  let timePart = ''
  if (hours) timePart += `${hours}H`
  if (minutes) timePart += `${minutes}M`
  if (seconds || subNanos) {
    if (subNanos) {
      const frac = String(subNanos).padStart(9, '0').replace(/0+$/, '')
      timePart += `${seconds}.${frac}S`
    } else {
      timePart += `${seconds}S`
    }
  }
  if (timePart) result += 'T' + timePart

  return result === 'P' ? 'P0D' : result
}

/**
 * Convert a JS value to its canonical string for comparison.
 * Must match Rust's value_to_string in lib.rs.
 */
export function valueToString(val: unknown): string {
  if (val === null || val === undefined) return 'null'
  if (typeof val === 'boolean') return val ? 'true' : 'false'
  if (typeof val === 'bigint') return val.toString()
  if (typeof val === 'number') {
    if (isNaN(val)) return 'NaN'
    if (!isFinite(val)) return val > 0 ? 'Infinity' : '-Infinity'
    // Rust: format!("{}", 15.0_f64) -> "15" (no trailing .0)
    if (Number.isInteger(val)) return val.toString()
    return val.toString()
  }
  if (Array.isArray(val)) {
    const inner = val.map(valueToString).join(', ')
    return `[${inner}]`
  }
  if (typeof val === 'object' && val !== null) {
    // Date-like objects
    if (val instanceof Date) return val.toISOString()
    // Duration: {months, days, nanos} -> ISO 8601
    const keys = Object.keys(val)
    const v = val as Record<string, unknown>
    // Decimal: {$decimal: '1.50'} -> its text, as Rust prints it
    if (keys.length === 1 && typeof v.$decimal === 'string') return v.$decimal
    // A date, time, duration or zoned datetime: {$date: '2024-01-15'} -> its text
    for (const tag of ['$date', '$time', '$duration', '$zoned_datetime']) {
      if (keys.length === 1 && typeof v[tag] === 'string') return v[tag]
    }
    // A timestamp with microseconds, which a Date cannot hold: written as a Date is, six digits
    if (keys.length === 1 && v.$timestamp_us !== undefined) {
      const micros = BigInt(v.$timestamp_us as string | number | bigint)
      let millis = micros / 1000n
      if (micros % 1000n < 0n) millis -= 1n
      const rest = String(micros - millis * 1000n).padStart(3, '0')
      return new Date(Number(millis)).toISOString().replace('Z', `${rest}Z`)
    }
    // RDF/JS term: its lexical form, a blank node as `_:` and its label
    if (typeof v.termType === 'string' && typeof v.value === 'string') {
      return v.termType === 'BlankNode' ? `_:${v.value}` : v.value
    }
    if (keys.length === 3 && 'months' in val && 'days' in val && 'nanos' in val) {
      return durationToIso(v.months as number, v.days as number, v.nanos as number)
    }
    // Plain object (map)
    const entries = Object.entries(val)
      .map(([k, v]) => `${k}: ${valueToString(v)}`)
      .sort()
    return `{${entries.join(', ')}}`
  }
  return String(val)
}

/** Convert a GrafeoDB QueryResult (from `db.execute()`) to rows of canonical strings. */
export function resultToRows(result: ResultRows): string[][] {
  const columns = result.columns
  const rows: string[][] = []
  const arr = result.toArray()
  for (const row of arr) {
    const r: string[] = []
    for (const col of columns) {
      r.push(valueToString(row[col]))
    }
    rows.push(r)
  }
  return rows
}

/**
 * Assert rows match after sorting both sides.
 */
export function assertRowsSorted(result: ResultRows, expected: string[][]): void {
  const actual = resultToRows(result)
  const sortedActual = [...actual].sort((a, b) => a.join('|').localeCompare(b.join('|')))
  const sortedExpected = [...expected].sort((a, b) => a.join('|').localeCompare(b.join('|')))

  if (sortedActual.length !== sortedExpected.length) {
    throw new SpecFailure(
      `Row count mismatch: got ${sortedActual.length}, expected ${sortedExpected.length}\n` +
      `Actual: ${JSON.stringify(sortedActual)}\nExpected: ${JSON.stringify(sortedExpected)}`
    )
  }
  for (let i = 0; i < sortedActual.length; i++) {
    // Both sides have the same number of rows
    const actualRow = sortedActual[i] as string[]
    const expectedRow = sortedExpected[i] as string[]
    for (let j = 0; j < actualRow.length; j++) {
      if (actualRow[j] !== expectedRow[j]) {
        throw new SpecFailure(
          `Mismatch at sorted row ${i}, col ${j}: got '${actualRow[j]}', expected '${expectedRow[j]}'\n` +
          `Actual row: ${JSON.stringify(actualRow)}\nExpected row: ${JSON.stringify(expectedRow)}`
        )
      }
    }
  }
}

/**
 * Assert rows match with floating-point tolerance.
 * Cells that parse as numbers on both sides are compared within 10^(-precision).
 */
export function assertRowsWithPrecision(result: ResultRows, expected: string[][], precision: number): void {
  const actual = resultToRows(result)
  const tolerance = Math.pow(10, -precision)
  if (actual.length !== expected.length) {
    throw new SpecFailure(
      `Row count mismatch: got ${actual.length}, expected ${expected.length}`
    )
  }
  for (let i = 0; i < actual.length; i++) {
    const actualRow = actual[i] as string[]
    for (let j = 0; j < actualRow.length; j++) {
      const a = actualRow[j] as string
      // A missing expected cell reads as undefined, which parses as NaN and differs
      const e = (expected[i] as string[])[j] as string
      const af = parseFloat(a)
      const ef = parseFloat(e)
      if (!isNaN(af) && !isNaN(ef)) {
        if (Math.abs(af - ef) >= tolerance) {
          throw new SpecFailure(
            `Float mismatch at row ${i}, col ${j}: got ${af}, expected ${ef} (tolerance ${tolerance})`
          )
        }
      } else if (a !== e) {
        throw new SpecFailure(
          `Mismatch at row ${i}, col ${j}: got '${a}', expected '${e}'`
        )
      }
    }
  }
}

/**
 * Assert that the MD5 hash of sorted, pipe-delimited rows matches.
 * Mirrors assert_hash in the Rust runner.
 */
export function assertHash(result: ResultRows, expectedHash: string): void {
  const rows = resultToRows(result)
  rows.sort((a, b) => a.join('|').localeCompare(b.join('|')))
  const hasher = createHash('md5')
  for (const row of rows) {
    hasher.update(row.join('|'))
    hasher.update('\n')
  }
  const actualHash = hasher.digest('hex')
  if (actualHash !== expectedHash) {
    throw new SpecFailure(
      `Hash mismatch: got '${actualHash}', expected '${expectedHash}'\nRows: ${JSON.stringify(rows)}`
    )
  }
}

/**
 * Assert rows match in exact order.
 */
export function assertRowsOrdered(result: ResultRows, expected: string[][]): void {
  const actual = resultToRows(result)
  if (actual.length !== expected.length) {
    throw new SpecFailure(
      `Row count mismatch: got ${actual.length}, expected ${expected.length}\n` +
      `Actual: ${JSON.stringify(actual)}\nExpected: ${JSON.stringify(expected)}`
    )
  }
  for (let i = 0; i < actual.length; i++) {
    const actualRow = actual[i] as string[]
    const expectedRow = expected[i] as string[]
    for (let j = 0; j < actualRow.length; j++) {
      if (actualRow[j] !== expectedRow[j]) {
        throw new SpecFailure(
          `Mismatch at row ${i}, col ${j}: got '${actualRow[j]}', expected '${expectedRow[j]}'\n` +
          `Actual row: ${JSON.stringify(actualRow)}\nExpected row: ${JSON.stringify(expectedRow)}`
        )
      }
    }
  }
}

/**
 * What an error case expects, for its failure message.
 */
export function describeError(expect: Expect): string {
  const parts: string[] = []
  if (expect.error != null) parts.push(`containing '${expect.error}'`)
  if (expect.gqlStatus != null) parts.push(`with GQLSTATUS ${expect.gqlStatus}`)
  return parts.join(' ')
}

/**
 * Assert that an error carries the GQLSTATUS `expected` (its `gqlStatus`). An
 * error without one fails the case: a status the binding does not expose is a
 * gap, not a pass.
 */
export function assertGqlStatus(err: unknown, expected: string): void {
  const e = err as { gqlStatus?: unknown; message?: string } | null | undefined
  const status = e == null ? undefined : e.gqlStatus
  if (status == null) {
    throw new SpecFailure(`Error '${e?.message ?? String(err)}' has no GQLSTATUS`)
  }
  // Two characters name a class (`42`), five a status (`42001`)
  const holds = expected.length === 2 ? String(status).startsWith(expected) : String(status) === expected
  if (!holds) {
    throw new SpecFailure(`Error '${e?.message}' has GQLSTATUS ${String(status)}, expected ${expected}`)
  }
}

// ---------------------------------------------------------------------------
// Typed rows (values:) and side effects (side_effects:), the openCypher TCK's forms
// ---------------------------------------------------------------------------

/**
 * Assert the result holds the rows of `table`, a `values:` table in the TCK's value notation
 * whose first row names the columns: in order when `ordered`, otherwise as a bag. `toText`
 * writes each value the way the file compares it (in the TCK dialect, temporals as their
 * Cypher `toString()`; otherwise unchanged), which needs the runner's own binding.
 */
export async function assertValues(
  result: TypedResult,
  table: string,
  ordered: boolean,
  unorderedLists: boolean,
  toText: (value: unknown) => unknown,
): Promise<void> {
  const columns = result.columns ? [...result.columns] : []
  const values: unknown[][] = []
  for (const row of result.toArray()) {
    const written: unknown[] = []
    for (const column of columns) written.push(await toText(row[column]))
    values.push(written)
  }
  assertValueRows(columns, values, table, ordered, unorderedLists, (row, column) => result.cellType(row, column))
}

/**
 * `assertValues` for rows already in hand, each a list of values in column order (the WASM
 * runner, whose binding is synchronous); `cellType(row, column)` is each value's cell type.
 */
export function assertValueRows(
  columns: string[],
  values: unknown[][],
  table: string,
  ordered: boolean,
  unorderedLists: boolean,
  cellType: (row: number, column: number) => CellType,
): void {
  const [header, ...rows] = tableRows(table)
  // A values: table always has its header row (the parser reads it from a non-empty block)
  const names = (header as string[]).filter(Boolean)
  if (JSON.stringify(columns) !== JSON.stringify(names)) {
    throw new SpecFailure(`Columns differ: ${JSON.stringify(columns)}, expected ${JSON.stringify(names)}`)
  }
  const expected = rows.map((row) => row.map((cell) => parseCell(cell)))
  const actual = values.map((row, r) => row.map((value, c) => toNeutral(value, cellType(r, c))))
  const flags = { unorderedLists }
  const rowMatches = (cells: TckValue[], values: Neutral[]) =>
    cells.length === values.length && cells.every((c, i) => matches(c, values[i] as Neutral, flags))
  let holds = expected.length === actual.length
  if (holds && ordered) {
    holds = expected.every((cells, i) => rowMatches(cells, actual[i] as Neutral[]))
  } else if (holds) {
    const left = [...actual]
    for (const cells of expected) {
      const hit = left.findIndex((values) => rowMatches(cells, values))
      if (hit < 0) { holds = false; break }
      left.splice(hit, 1)
    }
  }
  if (!holds) {
    const shown = JSON.stringify(actual, (_, v) => (typeof v === 'bigint' ? `${v}n` : v))
    throw new SpecFailure(`Rows differ${ordered ? ' (in order)' : ''}:\nactual:   ${shown}\nexpected: ${table}`)
  }
}

/**
 * What the graph holds, as the openCypher TCK observes side effects, from the rows of
 * `MATCH (n) RETURN n` and `MATCH ()-[r]->() RETURN r`, each a `[value, cellType]` pair: node
 * and relationship ids, the label names in use, and the properties as (entity, key, value)
 * triples.
 */
export function observation(
  nodeValues: [unknown, CellType][],
  relationshipValues: [unknown, CellType][],
): Observation {
  const seen: Observation = { nodes: new Set(), relationships: new Set(), labels: new Set(), properties: new Set() }
  const json = (v: unknown) => JSON.stringify(v, (_, x) => (typeof x === 'bigint' ? `${x}n` : x))
  for (const [value, ty] of [...nodeValues, ...relationshipValues]) {
    // A node or edge cell type makes a node or a relationship; anything else is skipped
    const neutral = toNeutral(value, ty) as { node?: NeutralNode; relationship?: NeutralRelationship }
    const [kind, key] = 'node' in neutral ? (['node', 'nodes'] as const) : (['relationship', 'relationships'] as const)
    const entity: (NeutralNode | NeutralRelationship) | undefined = neutral[kind]
    if (!entity) continue
    seen[key].add(entity.id)
    for (const label of (entity as { labels?: string[] }).labels ?? []) seen.labels.add(label)
    for (const [name, prop] of Object.entries(entity.properties)) {
      seen.properties.add(json([kind, entity.id, name, prop]))
    }
  }
  return seen
}

/** Assert the side effects from `before` to `after` are `expected` ([key, count] pairs). */
export function assertSideEffects(before: Observation, after: Observation, expected: [string, number][]): void {
  const want = Object.fromEntries(expected)
  const differ: string[] = []
  for (const key of ['nodes', 'relationships', 'labels', 'properties'] as const) {
    const added = [...after[key]].filter((x) => !before[key].has(x)).length
    const removed = [...before[key]].filter((x) => !after[key].has(x)).length
    for (const [name, count] of [[`+${key}`, added], [`-${key}`, removed]] as const) {
      if (count !== (want[name] ?? 0)) differ.push(`${name}: ${count}, expected ${want[name] ?? 0}`)
    }
  }
  if (differ.length) throw new SpecFailure(`Side effects differ: ${differ.join('; ')}`)
}

// ---------------------------------------------------------------------------
// RDF terms (mirrors term_to_string, normalize_expected_term and assert_terms
// in grafeo-spec-tests/src/lib.rs)
// ---------------------------------------------------------------------------

const XSD = 'http://www.w3.org/2001/XMLSchema#'
const RDF = 'http://www.w3.org/1999/02/22-rdf-syntax-ns#'
const ESCAPES: Record<string, string> = { '\\': '\\\\', '"': '\\"', '\n': '\\n', '\r': '\\r', '\t': '\\t' }

/** A literal's text as N-Triples writes it, between the quotes. */
function escapeLexical(text: string): string {
  return [...text].map((c) => ESCAPES[c] ?? c).join('')
}

/** An RDF/JS term as a binding gives it. */
interface Term {
  termType?: string
  value: string
  language?: string
  datatype?: { value: string }
}

/**
 * A result cell as the N-Triples form of the RDF/JS term it holds: `<iri>`,
 * `_:label`, `"text"` (an xsd:string), `"text"@tag` or `"text"^^<datatype>`;
 * `null` when unbound. Anything that is not an RDF/JS term fails: a `terms:`
 * expectation compares terms only.
 */
export function termToString(cell: unknown): string {
  if (cell === null || cell === undefined) return 'null'
  // Checked by termType below: anything that is not a term fails the case
  const val = cell as Term
  switch (val.termType) {
    case 'NamedNode':
      return `<${val.value}>`
    case 'BlankNode':
      return `_:${val.value}`
    case 'Literal': {
      const text = escapeLexical(val.value)
      if (val.language) return `"${text}"@${val.language.toLowerCase()}`
      const datatype = val.datatype?.value ?? `${XSD}string`
      if (datatype === `${XSD}string`) return `"${text}"`
      return `"${text}"^^<${datatype}>`
    }
    default:
      throw new SpecFailure(`a terms: expectation got a value that is not an RDF term: ${JSON.stringify(val)}`)
  }
}

/**
 * An expected term in the form `termToString` gives: an `xsd:` or `rdf:`
 * datatype expanded, an explicit xsd:string dropped and a language tag
 * lowercased.
 */
export function normalizeExpectedTerm(expected: string | null | undefined): string {
  if (expected === null || expected === undefined || expected === 'null') return 'null'
  if (!expected.startsWith('"')) return expected
  const end = expected.lastIndexOf('"')
  if (end === 0) return expected
  const text = expected.slice(1, end)
  const suffix = expected.slice(end + 1)
  if (suffix.startsWith('@')) return `"${text}"@${suffix.slice(1).toLowerCase()}`
  if (suffix.startsWith('^^')) {
    const datatype = suffix.slice(2)
    let iri: string
    if (datatype.startsWith('xsd:')) iri = XSD + datatype.slice(4)
    else if (datatype.startsWith('rdf:')) iri = RDF + datatype.slice(4)
    else iri = datatype.replace(/^</, '').replace(/>$/, '')
    if (iri === `${XSD}string`) return `"${text}"`
    return `"${text}"^^<${iri}>`
  }
  return expected
}

/**
 * Assert that each cell holds the exact RDF term `expected` names, in order
 * when `ordered`, as a multiset otherwise. A blank node matches a blank node;
 * in order, the labels must also correspond one to one.
 */
export function assertTerms(result: ResultRows, expected: string[][], ordered: boolean): void {
  const columns = result.columns
  const actual = result.toArray().map((row) => columns.map((col) => termToString(row[col])))
  const want = expected.map((row) => row.map(normalizeExpectedTerm))
  const withoutLabels = (rows: string[][]) => rows.map((row) => row.map((cell) => (cell.startsWith('_:') ? '_:' : cell)))
  let got: unknown[] = withoutLabels(actual)
  let exp: unknown[] = withoutLabels(want)
  if (!ordered) {
    const key = (row: unknown) => JSON.stringify(row)
    got = got.map(key).sort()
    exp = exp.map(key).sort()
  }
  if (JSON.stringify(got) !== JSON.stringify(exp)) {
    throw new SpecFailure(`terms differ\nactual:   ${JSON.stringify(actual)}\nexpected: ${JSON.stringify(want)}`)
  }
  if (ordered) {
    const pairs = new Map<string, string>()
    const back = new Map<string, string>()
    actual.forEach((row, i) => {
      row.forEach((a, j) => {
        if (!a.startsWith('_:')) return
        const e = (want[i] as string[])[j] as string
        if ((pairs.get(e) ?? a) !== a) throw new SpecFailure(`${e} names two blank nodes\nactual: ${JSON.stringify(actual)}`)
        if ((back.get(a) ?? e) !== e) throw new SpecFailure(`blank node ${a} has two names\nactual: ${JSON.stringify(actual)}`)
        pairs.set(e, a)
        back.set(a, e)
      })
    })
  }
}
