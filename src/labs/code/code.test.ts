import { execFileSync } from 'node:child_process';
import { describe, expect, it } from 'vitest';
import { labs } from '../registry';
import { labSchema } from '../schema';
import { buildProgram, type CodeExercise, type CodeTestResult } from './schema';

// The browser grades with Pyodide; CI runs the same program on CPython with NumPy, which is much faster to start.
const hasPython = (() => {
  try {
    execFileSync('python3', ['-c', 'import numpy'], { stdio: 'ignore' });
    return true;
  } catch {
    return false;
  }
})();

const grade = (ex: CodeExercise, code: string): CodeTestResult[] =>
  JSON.parse(execFileSync('python3', ['-'], { input: `${buildProgram(ex, code)}\nprint(__result)`, encoding: 'utf8' }));

const withCode = labs.map((l) => labSchema.parse(l)).filter((l) => l.code).map((l) => [l.id, l.code!] as const);

describe('code mode', () => {
  it('at least 8 labs offer Code mode', () => {
    expect(withCode.length).toBeGreaterThanOrEqual(8);
  });

  describe.skipIf(!hasPython).each(withCode)('%s', (_id, ex) => {
    it('TC-CODE-01: reference solution passes every test', () => {
      const failed = grade(ex, ex.solution).filter((r) => !r.ok);
      expect(failed).toEqual([]);
    });

    it('TC-CODE-02: the starter passes no test', () => {
      expect(grade(ex, ex.starter).filter((r) => r.ok).map((r) => r.name)).toEqual([]);
    });

    it('TC-CODE-03: a syntax error fails every test with a message', () => {
      const results = grade(ex, 'def broken(:\n');
      expect(results.every((r) => !r.ok && r.message.includes('SyntaxError'))).toBe(true);
    });
  });
});
