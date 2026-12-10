import { execFileSync } from 'node:child_process';
import { describe, expect, it } from 'vitest';
import { sklearnNotebook } from '@/labs/code/sklearn';
import { type Pipeline, runPipeline } from './pipeline';

const full: Pipeline = { dataset: 'customers', steps: [{ kind: 'impute', strategy: 'median' }, { kind: 'onehot' }, { kind: 'scale', method: 'standard' }, { kind: 'select', k: 5 }], model: { kind: 'logistic' } };
const text = { title: 'T', intro: 'I', data: 'D', pipeline: 'P', evaluate: 'E' };

const hasSklearn = (() => {
  try {
    execFileSync('python3', ['-c', 'import sklearn, pandas'], { stdio: 'ignore' });
    return true;
  } catch {
    return false;
  }
})();

describe('pipeline builder', () => {
  it('with no steps, rows with missing values and text columns are dropped', () => {
    const r = runPipeline({ ...full, steps: [] });
    expect(r.metrics.rows_dropped).toBeGreaterThan(0);
    expect(r.finalCols).not.toContain('plan');
  });

  it('impute + one-hot + scale beats the raw data', () => {
    const raw = runPipeline({ ...full, steps: [] }).metrics.test_accuracy;
    const good = runPipeline(full);
    expect(good.metrics.rows_dropped).toBe(0);
    expect(good.metrics.test_accuracy).toBeGreaterThan(raw + 0.2);
    expect(good.metrics.features).toBe(5);
    expect(good.stages.map((s) => s.label)).toEqual(['input', 'impute', 'onehot', 'scale', 'select']);
  });

  it('one-hot adds a column per category', () => {
    const r = runPipeline({ ...full, steps: [{ kind: 'onehot' }] });
    expect(r.finalCols).toEqual(expect.arrayContaining(['plan_basic', 'plan_family', 'plan_pro']));
  });

  it('is deterministic', () => {
    expect(runPipeline(full)).toEqual(runPipeline(full));
  });

  it('exports notebook code that is valid Python', () => {
    for (const p of [full, { ...full, steps: [] }, { ...full, dataset: 'students', model: { kind: 'tree', depth: 3 } } as Pipeline]) {
      const nb = sklearnNotebook(p, runPipeline(p), text);
      const src = nb.cells.filter((c) => c.cell_type === 'code').map((c) => c.source.join('')).join('\n\n');
      execFileSync('python3', ['-c', 'import ast, sys; ast.parse(sys.stdin.read())'], { input: src });
    }
  });

  it.skipIf(!hasSklearn)('the sklearn notebook runs and scores close to the browser', () => {
    const nb = sklearnNotebook(full, runPipeline(full), text);
    const out = execFileSync('python3', ['-'], { input: nb.cells.filter((c) => c.cell_type === 'code').map((c) => c.source.join('')).join('\n\n'), encoding: 'utf8' });
    expect(out).toMatch(/test accuracy: 0\.[89]/);
  });
});
