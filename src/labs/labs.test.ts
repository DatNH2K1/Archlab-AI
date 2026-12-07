import { describe, expect, it } from 'vitest';
import { runToEnd } from '@/engine/train';
import { scoreStars } from './evaluate';
import { labs } from './registry';
import { labSchema } from './schema';

describe.each(labs.map((l) => [l.id, l] as const))('lab %s', (_id, lab) => {
  it('matches the schema', () => {
    expect(() => labSchema.parse(lab)).not.toThrow();
  });

  it('TC-LAB-ALL: reference solution earns every star', () => {
    const m = runToEnd(lab.solution, lab.seed);
    expect(scoreStars(lab, m), JSON.stringify(m)).toBe(lab.stars.length);
  });

  it('TC-LAB-ALL: naive configs earn no stars', () => {
    for (const cfg of lab.naive) {
      const m = runToEnd(cfg, lab.seed);
      expect(scoreStars(lab, m), JSON.stringify(m)).toBe(0);
    }
  });

  it('TC-DET-01: same seed gives same result', () => {
    expect(runToEnd(lab.solution, lab.seed)).toEqual(runToEnd(lab.solution, lab.seed));
  });
});
