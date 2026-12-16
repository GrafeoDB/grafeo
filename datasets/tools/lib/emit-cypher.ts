import { emitStatements } from './emit-statements.ts';
import type { Source } from './model.ts';

/** Cypher statements, one per line, no trailing semicolon. */
export const emitCypher = (source: Source): string[] =>
  emitStatements(source, { insert: 'CREATE', dateLiteral: (d: string) => `date('${d}')` });
