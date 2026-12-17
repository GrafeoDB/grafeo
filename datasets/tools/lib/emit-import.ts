import { EDGE_DATE_FIELDS, EDGE_TYPES, FLOAT_PROPS, NODE_DATE_FIELDS } from './model.ts';
import { NAMESPACES, dataTriples } from './emit-turtle.ts';
import { cmp, compareEdges, compareNodes } from './sort.ts';
import type { Source } from './model.ts';

/** A property value as the import payload holds it. */
type ImportValue = string | number | boolean | { $date: string };

/** A property name and its value. */
type Pair = [string, ImportValue];

const RDF_TYPE = 'http://www.w3.org/1999/02/22-rdf-syntax-ns#type';
const XSD_STRING = `${NAMESPACES.xsd}string`;

/**
 * A property as JSON, as the GQL file writes it: a date is `{"$date": day}` (a month-only date is the first
 * of the month plus `<name>_precision: "month"`); other values stay as they are.
 * JSON has one number type, and the importer reads a whole number as an integer, so a float prop must not be
 * whole and an integer must stay exact. Dates are strings in a valid source.
 */
function properties(name: string, value: string | number | boolean, dateFields: readonly string[]): Pair[] {
  if (dateFields.includes(name)) {
    const day = value as string;
    if (day.length === 7) return [[name, { $date: `${day}-01` }], [`${name}_precision`, 'month']];
    return [[name, { $date: day }]];
  }
  if (FLOAT_PROPS.includes(name) && Number.isInteger(value)) {
    throw new Error(`float prop ${name} = ${value} is whole: the JSON import would read it as an integer`);
  }
  if (typeof value === 'number' && Number.isInteger(value) && !Number.isSafeInteger(value)) {
    throw new Error(`prop ${name} = ${value} is past 2^53: JSON cannot hold it exactly`);
  }
  return [[name, value]];
}

/**
 * The payload of `importLpg` in @grafeo-db/wasm: the same nodes, edges and properties as the GQL file, with
 * edge ends as indexes into `nodes`.
 */
export function emitLpgImport(source: Source) {
  const nodes = [...source.nodes].sort(compareNodes);
  const index = new Map(nodes.map((n, i) => [n.key, i]));
  return {
    nodes: nodes.map((n) => {
      const props = n.props ?? {};
      const list: Pair[] = [['key', n.key], ['name', n.name], ['description', n.description]];
      for (const name of Object.keys(props).sort(cmp)) list.push(...properties(name, props[name], NODE_DATE_FIELDS));
      return { labels: [n.label], properties: Object.fromEntries(list) };
    }),
    edges: [...source.edges].sort(compareEdges).map((e) => {
      for (const key of [e.source, e.target]) {
        if (!index.has(key)) throw new Error(`edge ${e.type} ${e.source} -> ${e.target}: no node with key ${key}`);
      }
      const props = e.props ?? {};
      const list: Pair[] = [];
      for (const name of EDGE_TYPES[e.type].props) {
        if (props[name] !== undefined) list.push(...properties(name, props[name], EDGE_DATE_FIELDS));
      }
      // Both keys were checked above.
      return { source: index.get(e.source) as number, target: index.get(e.target) as number, type: e.type, properties: Object.fromEntries(list) };
    }),
  };
}

/** `svr:anton` to its full IRI. */
function expand(name: string): string {
  const [prefix, rest] = [name.slice(0, name.indexOf(':')), name.slice(name.indexOf(':') + 1)];
  if (!NAMESPACES[prefix]) throw new Error(`no namespace for ${name}`);
  return `${NAMESPACES[prefix]}${rest}`;
}

/**
 * The payload of `importRdf` in @grafeo-db/wasm: the triples of the Turtle file with full IRIs. A plain
 * string has no datatype; every other literal names its XSD type.
 */
export function emitRdfImport(source: Source) {
  return {
    triples: dataTriples(source).map(([s, p, o]) => {
      let object: string | { value: string; datatype?: string };
      if ('iri' in o) {
        object = expand(o.iri);
      } else {
        const datatype = expand(o.datatype);
        object = datatype === XSD_STRING ? { value: o.lexical } : { value: o.lexical, datatype };
      }
      return { subject: expand(s), predicate: p === 'a' ? RDF_TYPE : expand(p), object };
    }),
  };
}
