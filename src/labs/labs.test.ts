import { describe, expect, it } from 'vitest';
import { runToEnd } from '@/engine/train';
import { scoreStars } from './evaluate';
import { labs } from './registry';
import { labSchema, nn2dLabSchema } from './schema';

describe.each(labs.filter((l) => l.playground === 'nn2d').map((l) => [l.id, l] as const))('lab %s', (_id, def) => {
  const lab = nn2dLabSchema.parse(def);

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

describe('registry', () => {
  it('every lab matches the schema and ids/slugs are unique', () => {
    for (const l of labs) expect(() => labSchema.parse(l)).not.toThrow();
    expect(new Set(labs.map((l) => l.id)).size).toBe(labs.length);
    expect(new Set(labs.map((l) => `${l.chapter}/${l.slug}`)).size).toBe(labs.length);
  });
});
