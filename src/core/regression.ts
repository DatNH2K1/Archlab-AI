import { solve } from './linalg';
import { type Rng, shuffle } from './random';

/** A 1D regression sample; x is in [-1, 1]. */
export type XY = { x: number; y: number };
export type Curve1D = 'linear' | 'quadratic' | 'sine';

const truth: Record<Curve1D, (x: number) => number> = {
  linear: (x) => 0.8 * x + 0.3,
  quadratic: (x) => 1.2 * x * x - 0.5,
  sine: (x) => Math.sin(Math.PI * x),
};

/** Ground-truth function, drawn as a dashed hint in some labs. */
export const trueCurve = (name: Curve1D) => truth[name];

/** n points with x spread evenly over [-1, 1] plus Gaussian noise on y. `noise` is the std-dev. */
export function generate1D(name: Curve1D, n: number, noise: number, rng: Rng): XY[] {
  return Array.from({ length: n }, (_, i) => {
    const x = -1 + (2 * (i + rng.next())) / n;
    return { x, y: truth[name](x) + rng.normal() * noise };
  });
}

export function split1D(points: XY[], trainRatio: number, rng: Rng) {
  const s = shuffle(points, rng);
  const k = Math.max(2, Math.round(s.length * trainRatio));
  return { train: s.slice(0, k), test: s.slice(k) };
}

/** Polynomial coefficients c[0] + c[1] x + ... */
export const evalPoly = (c: number[], x: number) => c.reduceRight((acc, v) => acc * x + v, 0);

/**
 * Least-squares polynomial fit with an L2 (ridge) penalty λ on every coefficient but the intercept.
 * Normal equations (XᵀX + λI) c = Xᵀy; fine for degree ≤ 15 with x in [-1, 1].
 */
export function fitPoly(points: XY[], degree: number, lambda = 0): number[] {
  const d = degree + 1;
  const A = Array.from({ length: d }, () => new Array<number>(d).fill(0));
  const b = new Array<number>(d).fill(0);
  for (const { x, y } of points) {
    const pow = Array.from({ length: d }, (_, i) => x ** i);
    for (let i = 0; i < d; i++) {
      b[i]! += pow[i]! * y;
      for (let j = 0; j < d; j++) A[i]![j]! += pow[i]! * pow[j]!;
    }
  }
  const ridge = Math.max(lambda, 1e-9) * points.length;
  for (let i = 1; i < d; i++) A[i]![i]! += ridge;
  return solve(A, b);
}

export function mse(c: number[], pts: XY[]) {
  return pts.reduce((s, p) => s + (evalPoly(c, p.x) - p.y) ** 2, 0) / pts.length;
}

/** Coefficient of determination: 1 − SSE / SST. 1 is perfect, 0 is no better than predicting the mean. */
export function r2(c: number[], pts: XY[]) {
  const mean = pts.reduce((s, p) => s + p.y, 0) / pts.length;
  const sst = pts.reduce((s, p) => s + (p.y - mean) ** 2, 0);
  return 1 - (mse(c, pts) * pts.length) / sst;
}
