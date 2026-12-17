import { emitStatements } from './emit-statements.ts';
import type { Source } from './model.ts';

/** GQL statements, one per line, no trailing semicolon. */
export const emitGql = (source: Source): string[] =>
  emitStatements(source, { insert: 'INSERT', dateLiteral: (d: string) => `DATE '${d}'` });
