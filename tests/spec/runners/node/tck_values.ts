/**
 * The openCypher TCK's value notation, for `values:`: parse a cell and compare it to a
 * result value. Mirrors tests/spec/runners/python/tck_values.py and the Rust runner's
 * src/tck.rs; every runner checks itself against tests/spec/runners/values_cases.json.
 *
 * JavaScript has one number type, so a number cell matches by value here: `1` and
 * `1.0` both match the number 1. The Rust runner keeps them apart.
 */

/** A value a TCK cell writes: an integer is a BigInt, a float a `Float`. */
export type TckValue =
  | null
  | boolean
  | bigint
  | string
  | Float
  | Node
  | Relationship
  | Path
  | TckValue[]
  | { [key: string]: TckValue }

/** A float cell, kept apart from an integer cell. */
export class Float {
  value: number
  constructor(value: number) { this.value = value }
}

export class Node {
  labels: Set<string>
  properties: Record<string, TckValue>
  constructor(labels: Set<string>, properties: Record<string, TckValue>) { this.labels = labels; this.properties = properties }
}

export class Relationship {
  type: string
  properties: Record<string, TckValue>
  constructor(type: string, properties: Record<string, TckValue>) { this.type = type; this.properties = properties }
}

export class Path {
  nodes: Node[]
  relationships: Relationship[]
  /** `forward[i]` is true when relationship i starts at node i (`-[]->`). */
  forward: boolean[]
  constructor(nodes: Node[], relationships: Relationship[], forward: boolean[]) {
    this.nodes = nodes; this.relationships = relationships; this.forward = forward
  }
}

/** A node or relationship of a result, in the neutral form. */
interface NeutralEntity {
  id: number
  properties: Record<string, Neutral>
}
export interface NeutralNode extends NeutralEntity {
  labels: string[]
}
export interface NeutralRelationship extends NeutralEntity {
  type: string
  source: number
  target: number
}

/**
 * A result value in the neutral form `matches` compares: null, a boolean, a list, or an
 * object with one key naming its kind (a `cypher` value only in values_cases.json).
 */
export type Neutral =
  | null
  | boolean
  | Neutral[]
  | { number: number | bigint }
  | { string: string }
  | { node: NeutralNode }
  | { relationship: NeutralRelationship }
  | { path: { nodes: NeutralNode[]; relationships: NeutralRelationship[] } }
  | { map: Record<string, Neutral> }
  | { other: string }
  | { cypher: string }

/** A value's cell type: a name (`'node'`, `'edge'`, `'path'`, `'any'`, ...) or the types inside it. */
export type CellType =
  | string
  | { struct?: Record<string, CellType>; map?: CellType; list?: CellType; tuple?: CellType[] }

/** The cell types of a result: the columns before the first run, then each run's own. */
export interface CellTypes {
  columns: CellType[]
  runs: { from: number; columns: CellType[] }[]
}

/** A value of values_cases.json, or a neutral one: null, a boolean, a list, or one key naming its kind. */
export type CaseValue = null | boolean | CaseValue[] | { [kind: string]: unknown }

/** One case of values_cases.json (`cases`). */
export interface ValueCase {
  cell: string
  actual: CaseValue
  match: boolean
  dialect?: string
  unordered_lists?: boolean
  runner_gaps?: Record<string, string>
}

/** values_cases.json: the value cases, the temporal round trips and the parameter cases. */
export interface CaseFile {
  cases: ValueCase[]
  round_trips: { cypher: string; text: string; runner_gaps: Record<string, string> }[]
  params: { param: string; value: { string: string } | null }[]
}

/** How `matches` compares lists. */
export interface MatchFlags {
  unorderedLists: boolean
}

/** A value from a binding, before `toNeutral`; entities carry `_id`, `_labels` and the like. */
type Raw = Record<string, unknown>

const ESCAPES: Record<string, string> = { "'": "'", '"': '"', '\\': '\\', n: '\n', t: '\t', r: '\r', b: '\b', f: '\f' }

class Parser {
  text: string
  at: number
  constructor(text: string) { this.text = text; this.at = 0 }
  fail(what: string): Error { return new Error(`${what} at ${this.at} in '${this.text}'`) }
  skip(): void { while (this.at < this.text.length && /\s/.test(this.text[this.at] as string)) this.at++ }
  peek(token: string): boolean { this.skip(); return this.text.startsWith(token, this.at) }
  take(token: string): void {
    if (!this.peek(token)) throw this.fail(`expected '${token}'`)
    this.at += token.length
  }

  name(): string {
    this.skip()
    if (this.peek('`')) {
      const end = this.text.indexOf('`', this.at + 1)
      if (end < 0) throw this.fail('unterminated name')
      const name = this.text.slice(this.at + 1, end)
      this.at = end + 1
      return name
    }
    // By code point: a letter outside the BMP is two code units
    const name = /[\p{L}\p{N}_]*/uy
    name.lastIndex = this.at
    // The pattern matches the empty string, so exec always matches
    const found = (name.exec(this.text) as RegExpExecArray)[0]
    if (!found) throw this.fail('expected a name')
    this.at += found.length
    return found
  }

  word(word: string): boolean {
    const rest = this.text.slice(this.at)
    if (rest.startsWith(word) && !/^[\p{L}\p{N}]/u.test(rest.slice(word.length))) {
      this.at += word.length
      return true
    }
    return false
  }

  value(): TckValue {
    this.skip()
    if (this.word('null')) return null
    if (this.word('true')) return true
    if (this.word('false')) return false
    for (const [word, value] of [['NaN', NaN], ['-Inf', -Infinity], ['Inf', Infinity]] as const) {
      if (this.text.startsWith(word, this.at)) { this.at += word.length; return new Float(value) }
    }
    const rest = this.text.slice(this.at)
    if (rest.startsWith("'")) return this.string()
    if (rest.startsWith('{')) return this.map()
    if (rest.startsWith('(')) return this.node()
    if (rest.startsWith('<')) return this.path()
    if (rest.startsWith('[:')) return this.relationship()
    if (rest.startsWith('[')) return this.list()
    return this.number()
  }

  string(): string {
    this.take("'")
    let out = ''
    while (this.at < this.text.length) {
      const c = this.text[this.at]
      if (c === "'") { this.at++; return out }
      if (c === '\\') {
        const code = this.text[this.at + 1] as string
        if (code === 'u') {
          out += String.fromCharCode(parseInt(this.text.slice(this.at + 2, this.at + 6), 16))
          this.at += 6
          continue
        }
        out += ESCAPES[code] ?? `\\${code}`
        this.at += 2
        continue
      }
      out += c
      this.at++
    }
    throw this.fail('unterminated string')
  }

  number(): Float | bigint {
    const match = /^[+\-0-9.eE]+/.exec(this.text.slice(this.at))
    if (!match) throw this.fail('expected a value')
    const text = match[0]
    this.at += text.length
    if (/[.eE]/.test(text)) {
      const value = Number(text)
      if (Number.isNaN(value)) throw this.fail('bad float')
      return new Float(value)
    }
    if (!/^[+-]?[0-9]+$/.test(text)) throw this.fail('bad integer')
    return BigInt(text)
  }

  items<T>(close: string, item: () => T): T[] {
    const out: T[] = []
    if (this.peek(close)) { this.take(close); return out }
    for (;;) {
      out.push(item())
      if (this.peek(',')) { this.take(','); continue }
      this.take(close)
      return out
    }
  }

  list(): TckValue[] { this.take('['); return this.items(']', () => this.value()) }

  map(): Record<string, TckValue> {
    this.take('{')
    const entries = this.items('}', () => {
      const key = this.name()
      this.take(':')
      return [key, this.value()] as const
    })
    return Object.fromEntries(entries)
  }

  properties(): Record<string, TckValue> { return this.peek('{') ? this.map() : {} }

  node(): Node {
    this.take('(')
    const labels = new Set<string>()
    while (this.peek(':')) { this.take(':'); labels.add(this.name()) }
    const properties = this.properties()
    this.take(')')
    return new Node(labels, properties)
  }

  relationship(): Relationship {
    this.take('[')
    this.take(':')
    const type = this.name()
    const properties = this.properties()
    this.take(']')
    return new Relationship(type, properties)
  }

  path(): Path {
    this.take('<')
    const nodes = [this.node()]
    const relationships: Relationship[] = []
    const forward: boolean[] = []
    while (!this.peek('>')) {
      if (this.peek('<-')) {
        this.take('<-'); relationships.push(this.relationship()); this.take('-'); forward.push(false)
      } else {
        this.take('-'); relationships.push(this.relationship()); this.take('->'); forward.push(true)
      }
      nodes.push(this.node())
    }
    this.take('>')
    return new Path(nodes, relationships, forward)
  }
}

/** The value a TCK cell writes; throws on anything else. An integer is a BigInt. */
export function parse(text: string): TckValue {
  const parser = new Parser(text)
  const value = parser.value()
  parser.skip()
  if (parser.at !== text.length) throw parser.fail('unexpected text')
  return value
}

const isPlainObject = (v: unknown): v is Raw => v !== null && typeof v === 'object' && !Array.isArray(v)

function entity(v: Raw, reserved: string[], ty: CellType): NeutralEntity {
  const properties: Record<string, Neutral> = {}
  for (const [k, p] of Object.entries(v)) if (!reserved.includes(k)) properties[k] = toNeutral(p, member(ty, k))
  return { id: Number(v._id), properties }
}

/** The type of a map's value at `key`: by key in a struct, the one type of a map. */
function member(ty: CellType, key: string): CellType {
  if (typeof ty === 'string' || ty == null) return 'any'
  if (ty.struct) return ty.struct[key] ?? 'any'
  if (ty.map) return ty.map
  return 'any'
}

/** The type of a list's item at `index`: the one type of a list, by position in a tuple. */
function item(ty: CellType, index: number): CellType {
  if (typeof ty === 'string' || ty == null) return 'any'
  if (ty.list) return ty.list
  if (ty.tuple) return ty.tuple[index] ?? 'any'
  return 'any'
}

const nodeOf = (v: Raw): NeutralNode => ({ ...entity(v, ['_id', '_labels'], 'any'), labels: [...(v._labels as Iterable<string>)] })
const relationshipOf = (v: Raw): NeutralRelationship => ({
  ...entity(v, ['_id', '_type', '_source', '_target'], 'any'),
  type: v._type as string,
  source: Number(v._source),
  target: Number(v._target),
})

/**
 * A result value as the Node or WASM binding gives it, in the neutral form `matches`
 * compares. `ty` is the value's cell type (`cellType(row, column)`, a WASM result's
 * `cellTypes`): the one place that recognises entities. An object is a node where its type
 * is `'node'`, a relationship where it is `'edge'` and a path (`{nodes, edges}`) where it is
 * `'path'`; anywhere else it is a map, whatever its keys. Lists and maps hand their items the
 * types inside theirs. A temporal (Node's `{$date: ...}` tags, a Date) becomes `{other}`,
 * which no cell matches: the TCK dialect writes temporals as their Cypher `toString()` first.
 */
export function toNeutral(value: unknown, ty: CellType = 'any'): Neutral {
  if (value === null || value === undefined || typeof value === 'boolean') return value ?? null
  if (typeof value === 'bigint' || typeof value === 'number') return { number: value }
  if (typeof value === 'string') return { string: value }
  if (Array.isArray(value)) return value.map((v, i) => toNeutral(v, item(ty, i)))
  if (isPlainObject(value)) {
    if (ty === 'node') return { node: nodeOf(value) }
    if (ty === 'edge') return { relationship: relationshipOf(value) }
    if (ty === 'path') {
      return { path: { nodes: (value.nodes as Raw[]).map(nodeOf), relationships: (value.edges as Raw[]).map(relationshipOf) } }
    }
    const map: Record<string, Neutral> = {}
    for (const [k, v] of Object.entries(value)) map[k] = toNeutral(v, member(ty, k))
    return { map }
  }
  return { other: String(value) }
}

/**
 * The type of the cell at `row`, `column` in a result's cell types (`{columns, runs}`): the
 * rows before the first run have `columns`, a run's rows its own.
 */
export function cellTypeAt(types: CellTypes, row: number, column: number): CellType {
  let columns = types.columns
  for (const run of types.runs) if (run.from <= row) columns = run.columns
  return columns[column] ?? 'any'
}

/**
 * The cell type the engine would give a value of `values_cases.json` in its neutral form: a
 * node, a relationship and a path by their kind, the items of a list and a map by position
 * and key, a `cypher` value the engine's own (`cypherType(text)`).
 */
export async function caseCellType(
  actual: CaseValue,
  cypherType: (text: string) => CellType | Promise<CellType>,
): Promise<CellType> {
  if (Array.isArray(actual)) return { tuple: await Promise.all(actual.map((a) => caseCellType(a, cypherType))) }
  if (actual === null || typeof actual === 'boolean') return 'any'
  // A neutral object has one key, its kind
  const [kind, inner] = Object.entries(actual)[0] as [string, unknown]
  if (kind === 'map') {
    const struct: Record<string, CellType> = {}
    for (const [k, v] of Object.entries(inner as Record<string, CaseValue>)) struct[k] = await caseCellType(v, cypherType)
    return { struct }
  }
  if (kind === 'cypher') return cypherType(inner as string)
  return ({ node: 'node', relationship: 'edge', path: 'path' } as Record<string, string>)[kind] ?? 'any'
}

function kindOf(actual: Neutral): string {
  if (actual === null) return 'null'
  if (typeof actual === 'boolean') return 'bool'
  if (Array.isArray(actual)) return 'list'
  return Object.keys(actual)[0] as string
}

function numberMatches(expected: Float | bigint, actual: number | bigint): boolean {
  if (expected instanceof Float) {
    const n = Number(actual)
    return n === expected.value || (Number.isNaN(n) && Number.isNaN(expected.value))
  }
  // An integer cell: a BigInt, compared exactly against a BigInt or a safe integer
  return typeof actual === 'bigint' ? actual === expected : Number.isInteger(actual) && BigInt(actual) === expected
}

function propertiesMatch(expected: Record<string, TckValue>, actual: Record<string, Neutral>, flags: MatchFlags): boolean {
  const keys = Object.keys(expected)
  return keys.length === Object.keys(actual).length &&
    keys.every((k) => k in actual && matches(expected[k] as TckValue, actual[k] as Neutral, flags))
}

function sameLabels(expected: Set<string>, actual: string[]): boolean {
  return expected.size === actual.length && actual.every((l) => expected.has(l))
}

function pathMatches(
  expected: Path,
  actual: { nodes: NeutralNode[]; relationships: NeutralRelationship[] },
  flags: MatchFlags,
): boolean {
  const { nodes, relationships } = actual
  if (nodes.length !== expected.nodes.length || relationships.length !== expected.relationships.length) return false
  for (let i = 0; i < relationships.length; i++) {
    // The lengths match, so every index below is in range
    const [start, end] = (expected.forward[i] ? [nodes[i], nodes[i + 1]] : [nodes[i + 1], nodes[i]]) as [NeutralNode, NeutralNode]
    const rel = relationships[i] as NeutralRelationship
    const expectedRel = expected.relationships[i] as Relationship
    if (rel.source !== start.id || rel.target !== end.id) return false
    if (rel.type !== expectedRel.type) return false
    if (!propertiesMatch(expectedRel.properties, rel.properties, flags)) return false
  }
  return expected.nodes.every((n, i) => {
    const node = nodes[i] as NeutralNode
    return sameLabels(n.labels, node.labels) && propertiesMatch(n.properties, node.properties, flags)
  })
}

function bagMatches(expected: TckValue[], actual: Neutral[], flags: MatchFlags): boolean {
  if (expected.length !== actual.length) return false
  const left = [...actual]
  for (const item of expected) {
    const hit = left.findIndex((a) => matches(item, a, flags))
    if (hit < 0) return false
    left.splice(hit, 1)
  }
  return true
}

/** Whether a parsed TCK cell matches a result value in the neutral form. */
export function matches(expected: TckValue, actual: Neutral, flags: MatchFlags = { unorderedLists: false }): boolean {
  const kind = kindOf(actual)
  // `kind` names the variant of `actual`; the casts below read the field it names
  const a = actual as unknown as Record<string, unknown>
  if (expected === null || typeof expected === 'boolean') return actual === expected
  if (typeof expected === 'bigint' || expected instanceof Float) {
    return kind === 'number' && numberMatches(expected, a.number as number | bigint)
  }
  if (typeof expected === 'string') return kind === 'string' && (a.string as string) === expected
  if (Array.isArray(expected)) {
    if (kind !== 'list') return false
    const list = actual as Neutral[]
    if (flags.unorderedLists) return bagMatches(expected, list, flags)
    return expected.length === list.length && expected.every((e, i) => matches(e, list[i] as Neutral, flags))
  }
  if (expected instanceof Node) {
    if (kind !== 'node') return false
    const node = a.node as NeutralNode
    return sameLabels(expected.labels, node.labels) && propertiesMatch(expected.properties, node.properties, flags)
  }
  if (expected instanceof Relationship) {
    if (kind !== 'relationship') return false
    const relationship = a.relationship as NeutralRelationship
    return relationship.type === expected.type && propertiesMatch(expected.properties, relationship.properties, flags)
  }
  if (expected instanceof Path) {
    return kind === 'path' && pathMatches(expected, a.path as { nodes: NeutralNode[]; relationships: NeutralRelationship[] }, flags)
  }
  if (isPlainObject(expected)) {
    return kind === 'map' && propertiesMatch(expected as Record<string, TckValue>, a.map as Record<string, Neutral>, flags)
  }
  throw new Error(`not a TCK value: ${String(expected)}`)
}

/** The rows of a `values:` table, each a list of cell texts (`\|` is a pipe in a cell). */
export function tableRows(table: string): string[][] {
  return table.split('\n').map((l) => l.trim()).filter(Boolean).map((line) => {
    const inner = line.startsWith('|') && line.endsWith('|') ? line.slice(1, -1) : line
    const cells: string[] = []
    let cell = ''
    for (let i = 0; i < inner.length; i++) {
      if (inner[i] === '\\' && inner[i + 1] === '|') { cell += '|'; i++; continue }
      if (inner[i] === '|') { cells.push(cell.trim()); cell = ''; continue }
      cell += inner[i]
    }
    cells.push(cell.trim())
    return cells
  })
}
