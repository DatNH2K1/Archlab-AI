import { describe, expect, it } from 'vitest';
import { scoreStars } from './evaluate';
import { labs } from './registry';
import { runLabConfig } from './runners';
import { labSchema, type MetricLab } from './schema';

const metricLabs = labs.map((l) => labSchema.parse(l)).filter((l): l is MetricLab => l.playground !== 'backprop');

describe.each(metricLabs.map((l) => [l.id, l] as const))('lab %s', (_id, lab) => {
  it('TC-LAB-ALL: reference solution earns every star', () => {
    const m = runLabConfig(lab, lab.solution);
    expect(scoreStars(lab, m), JSON.stringify(m)).toBe(lab.stars.length);
  });

  it('TC-LAB-ALL: naive configs earn no stars', () => {
    for (const cfg of lab.naive) {
      const m = runLabConfig(lab, cfg);
      expect(scoreStars(lab, m), JSON.stringify(m)).toBe(0);
    }
  });

  it('TC-LAB-ALL: the starting config earns no stars', () => {
    expect(scoreStars(lab, runLabConfig(lab, lab.initialConfig))).toBe(0);
  });

  it('TC-DET-01: same seed gives same result', () => {
    expect(runLabConfig(lab, lab.solution)).toEqual(runLabConfig(lab, lab.solution));
  });
});

describe('registry', () => {
  it('every lab matches the schema and ids/slugs are unique', () => {
    for (const l of labs) expect(() => labSchema.parse(l)).not.toThrow();
    expect(new Set(labs.map((l) => l.id)).size).toBe(labs.length);
    expect(new Set(labs.map((l) => `${l.chapter}/${l.slug}`)).size).toBe(labs.length);
  });
});
