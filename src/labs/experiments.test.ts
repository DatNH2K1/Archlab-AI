import { describe, expect, it } from 'vitest';
import { bestRun, varyingKeys } from './experiments';

const lab = { stars: [[{ metric: 'test_accuracy' as const, op: '>=' as const, value: 0.9 }], [{ metric: 'test_loss' as const, op: '<=' as const, value: 0.2 }]] };
const run = (id: string, stars: number, metrics: Record<string, number>, config: Record<string, unknown> = {}) => ({ id, stars, metrics, config });

describe('experiments', () => {
  it('lists only config keys that differ', () => {
    expect(varyingKeys([{ lr: 0.1, opt: 'adam', layers: [4] }, { lr: 0.01, opt: 'adam', layers: [4] }, { lr: 0.1, opt: 'adam', layers: [8] }])).toEqual(['lr', 'layers']);
    expect(varyingKeys([{ a: 1 }])).toEqual([]);
  });

  it('ranks by stars, then by the hardest challenge metric in its direction', () => {
    const runs = [run('a', 1, { test_loss: 0.1 }), run('b', 2, { test_loss: 0.3 }), run('c', 2, { test_loss: 0.15 }), run('d', 2, { test_loss: Number.NaN })];
    expect(bestRun(lab, runs)?.id).toBe('c');
    expect(bestRun(lab, [])).toBeUndefined();
    // Ties on the hardest metric fall back to the easier star's metric; a full tie has no best run.
    expect(bestRun(lab, [run('a', 0, { test_loss: 1, test_accuracy: 0.5 }), run('b', 0, { test_loss: 1, test_accuracy: 0.7 })])?.id).toBe('b');
    expect(bestRun(lab, [run('a', 0, { test_loss: 1 }), run('b', 0, { test_loss: 1 })])).toBeUndefined();
    // A loss outside the challenge breaks the tie, lower first.
    const steps = { stars: [[{ metric: 'converge_steps' as const, op: '<=' as const, value: 50 }]] };
    expect(bestRun(steps, [run('a', 0, { converge_steps: Infinity, final_loss: 5 }), run('b', 0, { converge_steps: Infinity, final_loss: 0.01 })])?.id).toBe('b');
  });
});
