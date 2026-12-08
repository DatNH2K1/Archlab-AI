import { describe, expect, it } from 'vitest';
import { createRng } from './random';
import { centredMA, coverage, decompose, holtWinters, mae, naive, recursive, salesSeries, seasonalNaive, trainMLP, windows } from './timeseries';

describe('timeseries', () => {
  it('seasonal part of the synthetic series averages to zero', () => {
    const s = salesSeries(70, 0, createRng(1));
    expect(s.season.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 9);
  });

  it('centred moving average of a line is the line', () => {
    const y = Array.from({ length: 20 }, (_, i) => 2 * i + 1);
    for (const w of [3, 4, 7]) centredMA(y, w).forEach((v, i) => v !== null && expect(v).toBeCloseTo(y[i]!, 9));
  });

  it('decomposition recovers a noise-free weekly pattern', () => {
    const s = salesSeries(140, 0, createRng(2));
    const d = decompose(s.y, 7, 7);
    d.pattern.forEach((v, i) => expect(v).toBeCloseTo(s.season[i]!, 1));
  });

  it('baselines', () => {
    expect(naive([1, 2, 3], 2)).toEqual([3, 3]);
    expect(seasonalNaive([1, 2, 3, 4, 5, 6], 4, 3)).toEqual([4, 5, 6, 4]);
    // Holt-Winters with a trend continues a straight line.
    const line = Array.from({ length: 28 }, (_, i) => i);
    holtWinters(line, 3, 7, 0.5, 0.5, 0).forEach((v, i) => expect(v).toBeCloseTo(28 + i, 1));
  });

  it('windows never use the target inside the input', () => {
    const w = windows([0, 1, 2, 3, 4], 2);
    expect(w.X).toEqual([[0, 1], [1, 2], [2, 3]]);
    expect(w.t).toEqual([2, 3, 4]);
  });

  it('MLP learns a linear recurrence and forecasts recursively', () => {
    const y = Array.from({ length: 200 }, (_, i) => Math.sin(i / 3));
    const w = windows(y, 4);
    const f = trainMLP(w.X, w.t, 8, 60, 0.02, createRng(3));
    const pred = recursive(f, y.slice(0, 180), 4, 5);
    expect(mae(pred, y.slice(180, 185))).toBeLessThan(0.1);
  });

  it('quantile training moves the prediction toward the requested quantile', () => {
    const rng = createRng(4);
    const X = Array.from({ length: 300 }, () => [0]);
    const t = X.map(() => rng.normal());
    const hi = trainMLP(X, t, 2, 80, 0.02, createRng(5), 0.9)([0]);
    const lo = trainMLP(X, t, 2, 80, 0.02, createRng(5), 0.1)([0]);
    expect(hi).toBeGreaterThan(0.8);
    expect(lo).toBeLessThan(-0.8);
  });

  it('coverage counts values inside the band', () => {
    expect(coverage([1, 5, 9], [0, 0, 0], [2, 6, 8])).toBeCloseTo(2 / 3);
  });
});
