import { execFileSync } from 'node:child_process';
import { describe, expect, it } from 'vitest';
import { labs } from '../registry';
import { labSchema } from '../schema';
import { buildNotebook, type NotebookText } from './notebook';
import type { CodeExercise } from './schema';

const hasPython = (() => {
  try {
    execFileSync('python3', ['-c', 'import numpy'], { stdio: 'ignore' });
    return true;
  } catch {
    return false;
  }
})();

const text: NotebookText = { title: 'T', intro: 'I', task: 'Task', yourCode: 'Code', tests: 'Tests', hintsTitle: 'Hint', hints: ['h1'], solutionTitle: 'Solution' };

/** Runs the notebook's code cells in order, the learner cell replaced by `learner`; returns the last printed line. */
const runNotebook = (ex: CodeExercise, learner: string) => {
  const nb = buildNotebook(ex, text);
  const src = nb.cells.filter((c) => c.cell_type === 'code').map((c) => c.source.join(''));
  src[0] = learner;
  return execFileSync('python3', ['-'], { input: src.join('\n\n'), encoding: 'utf8' }).trim().split('\n').at(-1);
};

const withCode = labs.map((l) => labSchema.parse(l)).filter((l) => l.code).map((l) => [l.id, l.code!] as const);

describe('notebook exercises', () => {
  it('at least 8 labs export a notebook', () => {
    expect(withCode.length).toBeGreaterThanOrEqual(8);
  });

  it('builds valid nbformat 4 with the starter as the first code cell', () => {
    const [, ex] = withCode[0]!;
    const nb = JSON.parse(JSON.stringify(buildNotebook(ex, text)));
    expect(nb.nbformat).toBe(4);
    expect(nb.cells.find((c: { cell_type: string }) => c.cell_type === 'code').source.join('')).toBe(ex.starter.replace(/\n+$/, ''));
  });

  describe.skipIf(!hasPython).each(withCode)('%s', (_id, ex) => {
    const total = ex.tests.length + ex.hiddenTests.length;

    it('TC-CODE-01: reference solution passes every test', () => {
      expect(runNotebook(ex, ex.solution)).toBe(`${total}/${total}`);
    });

    it('TC-CODE-02: the starter passes no test', () => {
      expect(runNotebook(ex, ex.starter)).toBe(`0/${total}`);
    });
  });
});
