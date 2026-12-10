import { describe, expect, it } from 'vitest';
import en from '@/locales/en.json';
import vi from '@/locales/vi.json';
import { labHints } from './hints';
import { labs } from './registry';
import { labSchema, type MetricLab } from './schema';

const metricLabs = labs.map((l) => labSchema.parse(l)).filter((l): l is MetricLab => l.playground !== 'backprop');

describe('hints (FR-L-05)', () => {
  it('every lab gets at least one hint, and every hinted setting has a name in both languages', () => {
    for (const lab of metricLabs) {
      const h = labHints(lab);
      // 6.5 is scored on mistakes the learner finds by looking, not on settings, so it has no hints.
      if (lab.id !== 'ch06.what-model-sees') expect(h.moves.length > 0 || h.hasAnswers, lab.id).toBe(true);
      for (const m of h.moves) {
        expect((en.Hints.fields as Record<string, string>)[m.key], `${lab.id} ${m.key}`).toBeTruthy();
        expect((vi.Hints.fields as Record<string, string>)[m.key], `${lab.id} ${m.key}`).toBeTruthy();
      }
    }
  });

  it('gives the direction of each change and hides answer keys', () => {
    const h = labHints({ initialConfig: { lr: 0.1, on: false, opt: 'sgd', answers: [0], fixed: 1 }, solution: { lr: 0.01, on: true, opt: 'adam', answers: [1], fixed: 2 }, locked: ['fixed'] } as never);
    expect(h.moves).toEqual([{ key: 'lr', kind: 'down' }, { key: 'on', kind: 'on' }, { key: 'opt', kind: 'change' }]);
    expect(h.hasAnswers).toBe(true);
  });
});
