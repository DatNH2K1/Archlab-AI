import type { Rng } from './random';

/** A data matrix: one row per sample. */
export type Matrix = number[][];

const sq = (a: number[], b: number[]) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i]! - b[i]!) ** 2;
  return s;
};

// ---------------------------------------------------------------- data

/** `k` Gaussian blobs in 2D with centres spread over [-4, 4]²; labels are the blob index. */
export function blobs(k: number, n: number, spread: number, rng: Rng) {
  const centres: number[][] = [];
  while (centres.length < k) {
    const c = [rng.next() * 8 - 4, rng.next() * 8 - 4];
    // Keep centres apart so the "right" k is visible.
    if (centres.every((o) => sq(o, c) > 6)) centres.push(c);
  }
  const X: Matrix = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const j = i % k;
    X.push([centres[j]![0]! + rng.normal() * spread, centres[j]![1]! + rng.normal() * spread]);
    y.push(j);
  }
  return { X, y };
}

/** Two interleaving half circles. */
export function moons(n: number, noise: number, rng: Rng) {
  const X: Matrix = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    const t = rng.next() * Math.PI;
    const [x1, x2] = c === 0 ? [Math.cos(t), Math.sin(t)] : [1 - Math.cos(t), 0.5 - Math.sin(t)];
    X.push([(x1 - 0.5) * 3 + rng.normal() * noise, (x2 - 0.25) * 3 + rng.normal() * noise]);
    y.push(c);
  }
  return { X, y };
}

/** Two concentric rings. */
export function rings(n: number, noise: number, rng: Rng) {
  const X: Matrix = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    const t = rng.next() * 2 * Math.PI;
    const r = c === 0 ? 1.2 : 3.4;
    X.push([r * Math.cos(t) + rng.normal() * noise, r * Math.sin(t) + rng.normal() * noise]);
    y.push(c);
  }
  return { X, y };
}

/**
 * `d`-dimensional data generated from `latent` hidden factors plus small noise, in `classes` groups. PCA should
 * find that about `latent` components explain almost all the variance.
 */
export function lowRank(n: number, d: number, latent: number, classes: number, noise: number, rng: Rng) {
  const W = Array.from({ length: latent }, () => Array.from({ length: d }, () => rng.normal()));
  const means = Array.from({ length: classes }, () => Array.from({ length: latent }, () => rng.normal() * 2.5));
  const X: Matrix = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % classes;
    const z = means[c]!.map((m, j) => m + rng.normal() * (1 / (j + 1)));
    X.push(Array.from({ length: d }, (_, k) => z.reduce((s, zj, j) => s + zj * W[j]![k]!, 0) + rng.normal() * noise));
    y.push(c);
  }
  return { X, y };
}

/** Normal points in a few blobs plus uniform outliers; label 1 marks an anomaly. */
export function withAnomalies(n: number, ratio: number, rng: Rng) {
  const nOut = Math.round(n * ratio);
  const { X } = blobs(3, n - nOut, 0.6, rng);
  const y = X.map(() => 0);
  const normal = X.slice();
  // An "anomaly" drawn inside a blob would be indistinguishable from normal data; keep them at least 1 unit away.
  while (y.length < n) {
    const p = [rng.next() * 12 - 6, rng.next() * 12 - 6];
    if (normal.some((q) => sq(p, q) < 1)) continue;
    X.push(p);
    y.push(1);
  }
  return { X, y };
}

// ---------------------------------------------------------------- clustering

export type KMeansStep = { centroids: Matrix; labels: number[]; inertia: number };

/** Lloyd's k-means; returns every iteration so the playground can step through them. */
export function kmeans(X: Matrix, k: number, init: 'random' | 'kmeans++', rng: Rng, maxIter = 50): KMeansStep[] {
  const pick = () => X[Math.floor(rng.next() * X.length)]!.slice();
  let centroids: Matrix;
  if (init === 'random') {
    centroids = Array.from({ length: k }, pick);
  } else {
    centroids = [pick()];
    while (centroids.length < k) {
      const d = X.map((x) => Math.min(...centroids.map((c) => sq(x, c))));
      const total = d.reduce((s, v) => s + v, 0);
      let r = rng.next() * total;
      let i = 0;
      while (i < d.length - 1 && (r -= d[i]!) > 0) i++;
      centroids.push(X[i]!.slice());
    }
  }
  const steps: KMeansStep[] = [];
  for (let it = 0; it < maxIter; it++) {
    const labels = X.map((x) => {
      let best = 0;
      for (let j = 1; j < k; j++) if (sq(x, centroids[j]!) < sq(x, centroids[best]!)) best = j;
      return best;
    });
    const inertia = X.reduce((s, x, i) => s + sq(x, centroids[labels[i]!]!), 0);
    steps.push({ centroids: centroids.map((c) => c.slice()), labels, inertia });
    const next = centroids.map((c, j) => {
      const members = X.filter((_, i) => labels[i] === j);
      // An empty cluster keeps its centroid.
      return members.length ? c.map((_, d) => members.reduce((s, m) => s + m[d]!, 0) / members.length) : c;
    });
    const moved = next.some((c, j) => sq(c, centroids[j]!) > 1e-12);
    centroids = next;
    if (!moved) break;
  }
  return steps;
}

/** DBSCAN; label -1 is noise, clusters are numbered from 0. */
export function dbscan(X: Matrix, eps: number, minPts: number): number[] {
  const e2 = eps * eps;
  const neighbours = X.map((x) => X.flatMap((o, j) => (sq(x, o) <= e2 ? [j] : [])));
  const labels = X.map(() => -2); // -2 = unvisited
  let cluster = 0;
  for (let i = 0; i < X.length; i++) {
    if (labels[i] !== -2) continue;
    if (neighbours[i]!.length < minPts) { labels[i] = -1; continue; }
    labels[i] = cluster;
    const queue = [...neighbours[i]!];
    while (queue.length) {
      const j = queue.pop()!;
      if (labels[j] === -1) labels[j] = cluster; // border point
      if (labels[j] !== -2) continue;
      labels[j] = cluster;
      if (neighbours[j]!.length >= minPts) queue.push(...neighbours[j]!);
    }
    cluster++;
  }
  return labels;
}

/** Adjusted Rand index between two labelings: 1 = identical partitions, about 0 = random. Noise (-1) counts as its own group. */
export function adjustedRand(a: number[], b: number[]) {
  const n = a.length;
  const table = new Map<string, number>();
  const ca = new Map<number, number>();
  const cb = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    const key = `${a[i]},${b[i]}`;
    table.set(key, (table.get(key) ?? 0) + 1);
    ca.set(a[i]!, (ca.get(a[i]!) ?? 0) + 1);
    cb.set(b[i]!, (cb.get(b[i]!) ?? 0) + 1);
  }
  const c2 = (m: number) => (m * (m - 1)) / 2;
  const sumIJ = [...table.values()].reduce((s, v) => s + c2(v), 0);
  const sumA = [...ca.values()].reduce((s, v) => s + c2(v), 0);
  const sumB = [...cb.values()].reduce((s, v) => s + c2(v), 0);
  const expected = (sumA * sumB) / c2(n);
  const max = (sumA + sumB) / 2;
  return max === expected ? 1 : (sumIJ - expected) / (max - expected);
}

// ---------------------------------------------------------------- PCA

/** Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations; eigenvalues sorted descending. */
export function symmetricEigen(A: Matrix) {
  const n = A.length;
  const a = A.map((r) => r.slice());
  const v: Matrix = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p]![q]! ** 2;
    if (off < 1e-20) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p]![q]!) < 1e-15) continue;
        const theta = (a[q]![q]! - a[p]![p]!) / (2 * a[p]![q]!);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k]![p]!, akq = a[k]![q]!;
          a[k]![p] = c * akp - s * akq;
          a[k]![q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p]![k]!, aqk = a[q]![k]!;
          a[p]![k] = c * apk - s * aqk;
          a[q]![k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k]![p]!, vkq = v[k]![q]!;
          v[k]![p] = c * vkp - s * vkq;
          v[k]![q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const order = a.map((r, i) => [r[i]!, i] as const).sort((x, y) => y[0] - x[0]);
  return { values: order.map(([val]) => val), vectors: order.map(([, i]) => v.map((r) => r[i]!)) };
}

/** PCA of standardized-by-centering data: component directions, explained variance ratios and the projection. */
export function pca(X: Matrix) {
  const n = X.length;
  const d = X[0]!.length;
  const mean = Array.from({ length: d }, (_, j) => X.reduce((s, x) => s + x[j]!, 0) / n);
  const C = X.map((x) => x.map((v, j) => v - mean[j]!));
  const cov = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => C.reduce((s, r) => s + r[i]! * r[j]!, 0) / (n - 1)));
  const { values, vectors } = symmetricEigen(cov);
  const total = values.reduce((s, v) => s + Math.max(0, v), 0) || 1;
  const ratios = values.map((v) => Math.max(0, v) / total);
  const project = (k: number) => C.map((r) => vectors.slice(0, k).map((w) => r.reduce((s, v, j) => s + v * w[j]!, 0)));
  return { mean, components: vectors, ratios, project };
}

// ---------------------------------------------------------------- t-SNE

/** Exact t-SNE (O(n²) per iteration, fine for a few hundred points). Returns the 2D embedding. */
export function tsne(X: Matrix, perplexity: number, iterations: number, rng: Rng) {
  const n = X.length;
  const D = X.map((x) => X.map((o) => sq(x, o)));
  // Conditional probabilities with a per-point bandwidth found by binary search on the perplexity.
  const P = Array.from({ length: n }, () => new Float64Array(n));
  const target = Math.log(perplexity);
  for (let i = 0; i < n; i++) {
    let lo = 0, hi = Infinity, beta = 1;
    for (let t = 0; t < 50; t++) {
      let sum = 0, h = 0;
      for (let j = 0; j < n; j++) if (j !== i) { const p = Math.exp(-D[i]![j]! * beta); P[i]![j] = p; sum += p; }
      sum ||= 1e-12;
      for (let j = 0; j < n; j++) if (j !== i) { P[i]![j]! /= sum; h -= P[i]![j]! > 1e-12 ? P[i]![j]! * Math.log(P[i]![j]!) : 0; }
      if (Math.abs(h - target) < 1e-5) break;
      if (h > target) { lo = beta; beta = hi === Infinity ? beta * 2 : (beta + hi) / 2; }
      else { hi = beta; beta = (beta + lo) / 2; }
    }
  }
  const Psym = Array.from({ length: n }, (_, i) => Float64Array.from({ length: n }, (_, j) => Math.max((P[i]![j]! + P[j]![i]!) / (2 * n), 1e-12)));
  const Y = Array.from({ length: n }, () => [rng.normal() * 1e-2, rng.normal() * 1e-2]);
  const gains = Y.map(() => [1, 1]);
  const vel = Y.map(() => [0, 0]);
  // Learning rate scaled with n (as in openTSNE); a fixed large rate makes small datasets diverge.
  const lr = Math.max(n / 12, 10);
  for (let it = 0; it < iterations; it++) {
    const exag = it < 100 ? 4 : 1;
    const num = Array.from({ length: n }, () => new Float64Array(n));
    let Z = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const q = 1 / (1 + sq(Y[i]!, Y[j]!));
      num[i]![j] = q; num[j]![i] = q; Z += 2 * q;
    }
    const momentum = it < 250 ? 0.5 : 0.8;
    for (let i = 0; i < n; i++) {
      let g0 = 0, g1 = 0;
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const m = 4 * (exag * Psym[i]![j]! - num[i]![j]! / Z) * num[i]![j]!;
        g0 += m * (Y[i]![0]! - Y[j]![0]!);
        g1 += m * (Y[i]![1]! - Y[j]![1]!);
      }
      const g = [g0, g1];
      for (let d = 0; d < 2; d++) {
        gains[i]![d] = Math.sign(g[d]!) === Math.sign(vel[i]![d]!) ? gains[i]![d]! * 0.8 : gains[i]![d]! + 0.2;
        gains[i]![d] = Math.max(gains[i]![d]!, 0.01);
        vel[i]![d] = momentum * vel[i]![d]! - lr * gains[i]![d]! * g[d]!;
        Y[i]![d] = Y[i]![d]! + vel[i]![d]!;
      }
    }
  }
  return Y;
}

/** Share of points whose nearest neighbour (in X) has the same label: how well an embedding keeps groups apart. */
export function neighbourAccuracy(X: Matrix, y: number[]) {
  let ok = 0;
  for (let i = 0; i < X.length; i++) {
    let best = -1, bd = Infinity;
    for (let j = 0; j < X.length; j++) if (j !== i) { const d = sq(X[i]!, X[j]!); if (d < bd) { bd = d; best = j; } }
    if (y[best] === y[i]) ok++;
  }
  return ok / X.length;
}

// ---------------------------------------------------------------- anomaly detection

type ITree = { split?: { dim: number; at: number; left: ITree; right: ITree }; size: number };

const harmonic = (n: number) => Math.log(n) + 0.5772156649;
/** Average path length of an unsuccessful binary-search-tree lookup among n points. */
const avgPath = (n: number) => (n > 2 ? 2 * harmonic(n - 1) - (2 * (n - 1)) / n : n === 2 ? 1 : 0);

function buildTree(X: Matrix, depth: number, maxDepth: number, rng: Rng): ITree {
  if (depth >= maxDepth || X.length <= 1) return { size: X.length };
  const dim = Math.floor(rng.next() * X[0]!.length);
  const vals = X.map((x) => x[dim]!);
  const lo = Math.min(...vals), hi = Math.max(...vals);
  if (lo === hi) return { size: X.length };
  const at = lo + rng.next() * (hi - lo);
  return {
    size: X.length,
    split: { dim, at, left: buildTree(X.filter((x) => x[dim]! < at), depth + 1, maxDepth, rng), right: buildTree(X.filter((x) => x[dim]! >= at), depth + 1, maxDepth, rng) },
  };
}

function pathLength(x: number[], t: ITree, depth: number): number {
  if (!t.split) return depth + avgPath(t.size);
  return pathLength(x, x[t.split.dim]! < t.split.at ? t.split.left : t.split.right, depth + 1);
}

/** Isolation forest anomaly scores in (0, 1): close to 1 = isolated quickly = likely anomaly. */
export function isolationForest(X: Matrix, nTrees: number, sampleSize: number, rng: Rng) {
  const m = Math.min(sampleSize, X.length);
  const maxDepth = Math.ceil(Math.log2(m));
  const trees = Array.from({ length: nTrees }, () => {
    const sample = Array.from({ length: m }, () => X[Math.floor(rng.next() * X.length)]!);
    return buildTree(sample, 0, maxDepth, rng);
  });
  return (x: number[]) => 2 ** (-trees.reduce((s, t) => s + pathLength(x, t, 0), 0) / nTrees / avgPath(m));
}
