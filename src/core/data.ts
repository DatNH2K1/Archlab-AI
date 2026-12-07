import { type Rng, shuffle } from './random';

/** A 2D data point; label is 0/1 for classification, real-valued for regression. */
export type Point = { x1: number; x2: number; y: number };

export type DatasetName = 'circle' | 'xor' | 'gauss' | 'spiral';

/** Generates 2D data in [-6, 6], like TensorFlow Playground. `noise` ∈ [0, 1]. */
export function generate2D(name: DatasetName, n: number, noise: number, rng: Rng): Point[] {
  const pts: Point[] = [];
  const jitter = () => rng.normal() * noise * 1.5;
  if (name === 'circle') {
    for (let i = 0; i < n; i++) {
      const inner = i < n / 2;
      const r = inner ? rng.next() * 2.5 : 3.5 + rng.next() * 1.5;
      const a = rng.next() * 2 * Math.PI;
      pts.push({ x1: r * Math.cos(a) + jitter(), x2: r * Math.sin(a) + jitter(), y: inner ? 1 : 0 });
    }
  } else if (name === 'xor') {
    for (let i = 0; i < n; i++) {
      const pad = 0.3;
      let x1 = rng.next() * 10 - 5;
      let x2 = rng.next() * 10 - 5;
      x1 += x1 > 0 ? pad : -pad;
      x2 += x2 > 0 ? pad : -pad;
      pts.push({ x1: x1 + jitter(), x2: x2 + jitter(), y: x1 * x2 >= 0 ? 1 : 0 });
    }
  } else if (name === 'gauss') {
    for (let i = 0; i < n; i++) {
      const pos = i < n / 2;
      const c = pos ? 2 : -2;
      const s = 1 + noise * 2;
      pts.push({ x1: c + rng.normal() * s * 0.6, x2: c + rng.normal() * s * 0.6, y: pos ? 1 : 0 });
    }
  } else {
    const half = Math.floor(n / 2);
    for (const [label, delta] of [[1, 0], [0, Math.PI]] as const) {
      for (let i = 0; i < half; i++) {
        const r = (i / half) * 5;
        const t = 1.75 * (i / half) * 2 * Math.PI + delta;
        pts.push({ x1: r * Math.sin(t) + jitter(), x2: r * Math.cos(t) + jitter(), y: label });
      }
    }
  }
  return pts;
}

export function trainTestSplit(points: Point[], trainRatio: number, rng: Rng) {
  const s = shuffle(points, rng);
  const k = Math.round(s.length * trainRatio);
  return { train: s.slice(0, k), test: s.slice(k) };
}
