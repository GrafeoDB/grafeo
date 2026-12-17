import { cmp } from './sort.ts';
import { compareDates } from './validate.ts';
import type { Source } from './model.ts';

/** One dated fact of the timeline. */
export interface Fact {
  subject: string;
  relation: string;
  object: string;
  from?: string;
  to?: string;
}

/**
 * One fact per edge that has `from`, `to` or `date`; a `date` gives `from = to = date`.
 * A fact with only `to` has no `from` and sorts as if `from` were its `to`. Dates are strings in a valid
 * source.
 */
export function emitTimeline(source: Source): Fact[] {
  const facts: Fact[] = [];
  for (const e of source.edges) {
    const p = e.props ?? {};
    const fact: Fact = { subject: e.source, relation: e.type, object: e.target };
    if (p.date !== undefined) {
      fact.from = p.date as string;
      fact.to = p.date as string;
    } else if (p.from !== undefined || p.to !== undefined) {
      if (p.from !== undefined) fact.from = p.from as string;
      if (p.to !== undefined) fact.to = p.to as string;
    } else {
      continue;
    }
    facts.push(fact);
  }
  const start = (f: Fact): string => (f.from ?? f.to) as string;
  return facts.sort(
    (a, b) =>
      compareDates(start(a), start(b)) ||
      cmp(a.subject, b.subject) ||
      cmp(a.relation, b.relation) ||
      cmp(a.object, b.object),
  );
}
