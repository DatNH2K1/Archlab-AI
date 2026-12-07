import { describe, expect, it } from 'vitest';
import { createRng } from '../random';
import { descend1D, df, f, F_MIN } from './derivative';
import { apply, determinant, matrixError } from './matrix';
import { moments, sampleMeans, stats } from './sampling';
import { correlation, generateStudents, rankFeatures } from './students';

describe('foundations', () => {
  it('TC-F-01: matrix basics', () => {
    const m = { a: 2, b: 1, c: 0, d: 3 };
    expect(apply(m, [1, 1])).toEqual([3, 3]);
    expect(determinant(m)).toBe(6);
    expect(matrixError(m, m)).toBe(0);
  });
  it('TC-F-02: derivative matches finite differences; start point picks the minimum', () => {
    for (const x of [-2, -0.5, 0.7, 2]) expect(df(x)).toBeCloseTo((f(x + 1e-6) - f(x - 1e-6)) / 2e-6, 5);
    const left = descend1D(-2, 0.1, 200);
    const right = descend1D(2, 0.1, 200);
    expect(f(left.xs.at(-1)!) - F_MIN).toBeLessThan(1e-3);
    expect(f(right.xs.at(-1)!) - F_MIN).toBeGreaterThan(0.5);
    expect(descend1D(2, 2, 50).diverged).toBe(true);
  });
  it('TC-F-03: sample means concentrate as n grows (CLT)', () => {
    const rng = createRng(1);
    const small = stats(sampleMeans('exponential', 2, 2000, rng).means);
    const big = stats(sampleMeans('exponential', 50, 2000, rng).means);
    expect(big.sd).toBeCloseTo(moments.exponential.sd / Math.sqrt(50), 1);
    expect(Math.abs(big.skew)).toBeLessThan(Math.abs(small.skew));
  });
  it('TC-F-04: correlation and the student data ranking', () => {
    expect(correlation([1, 2, 3], [2, 4, 6])).toBeCloseTo(1);
    expect(correlation([1, 2, 3], [3, 2, 1])).toBeCloseTo(-1);
    const top = rankFeatures(generateStudents(300, createRng(7))).slice(0, 3).map((x) => x.f).sort();
    expect(top).toEqual(['absences', 'phone', 'study']);
  });
});
