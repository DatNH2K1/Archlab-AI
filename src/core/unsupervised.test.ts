import { describe, expect, it } from 'vitest';
import { createRng } from './random';
import { adjustedRand, blobs, dbscan, isolationForest, kmeans, lowRank, moons, neighbourAccuracy, pca, symmetricEigen, tsne, withAnomalies } from './unsupervised';

describe('unsupervised', () => {
  it('k-means recovers well-separated blobs and inertia never rises', () => {
    const { X, y } = blobs(3, 150, 0.4, createRng(1));
    const steps = kmeans(X, 3, 'kmeans++', createRng(2));
    const last = steps.at(-1)!;
    expect(adjustedRand(y, last.labels)).toBeGreaterThan(0.95);
    for (let i = 1; i < steps.length; i++) expect(steps[i]!.inertia).toBeLessThanOrEqual(steps[i - 1]!.inertia + 1e-9);
  });

  it('DBSCAN separates moons that k-means cannot', () => {
    const { X, y } = moons(200, 0.05, createRng(3));
    expect(adjustedRand(y, dbscan(X, 0.5, 4))).toBeGreaterThan(0.9);
    expect(adjustedRand(y, kmeans(X, 2, 'kmeans++', createRng(4)).at(-1)!.labels)).toBeLessThan(0.6);
  });

  it('DBSCAN marks isolated points as noise', () => {
    expect(dbscan([[0, 0], [0.1, 0], [0, 0.1], [10, 10]], 0.5, 3)).toEqual([0, 0, 0, -1]);
  });

  it('adjusted Rand is 1 for a relabelled identical partition and near 0 for random', () => {
    expect(adjustedRand([0, 0, 1, 1], [5, 5, 3, 3])).toBe(1);
    const rng = createRng(5);
    const a = Array.from({ length: 2000 }, () => Math.floor(rng.next() * 3));
    const b = Array.from({ length: 2000 }, () => Math.floor(rng.next() * 3));
    expect(Math.abs(adjustedRand(a, b))).toBeLessThan(0.02);
  });

  it('symmetric eigen decomposition reconstructs the matrix', () => {
    const A = [[4, 1, 2], [1, 3, 0], [2, 0, 5]];
    const { values, vectors } = symmetricEigen(A);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      const r = values.reduce((s, l, k) => s + l * vectors[k]![i]! * vectors[k]![j]!, 0);
      expect(r).toBeCloseTo(A[i]![j]!, 8);
    }
    expect(values[0]).toBeGreaterThanOrEqual(values[1]!);
  });

  it('PCA finds the latent dimension of low-rank data', () => {
    const { X } = lowRank(300, 8, 2, 3, 0.05, createRng(6));
    const { ratios } = pca(X);
    expect(ratios[0]! + ratios[1]!).toBeGreaterThan(0.99);
    expect(ratios.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 8);
  });

  it('t-SNE keeps clusters apart', () => {
    const { X, y } = lowRank(90, 8, 3, 3, 0.1, createRng(7));
    const Y = tsne(X, 15, 300, createRng(8));
    expect(neighbourAccuracy(Y, y)).toBeGreaterThan(0.9);
  });

  it('isolation forest scores outliers above normal points', () => {
    const { X, y } = withAnomalies(300, 0.05, createRng(9));
    const score = isolationForest(X, 100, 128, createRng(10));
    const s = X.map(score);
    const mean = (k: number) => s.filter((_, i) => y[i] === k).reduce((a, b) => a + b, 0) / y.filter((v) => v === k).length;
    expect(mean(1)).toBeGreaterThan(mean(0) + 0.1);
  });
});
