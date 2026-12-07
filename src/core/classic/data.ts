import { type DatasetName, generate2D, type Point } from '../data';
import type { Rng } from '../random';

export type ClassicDataset = DatasetName | 'moons' | 'imbalanced';

/** 2D datasets for classic models: the NN ones plus two moons and a 95/5 imbalanced set. */
export function generateClassic(name: ClassicDataset, n: number, noise: number, rng: Rng): Point[] {
  if (name === 'moons') {
    return Array.from({ length: n }, (_, i) => {
      const top = i < n / 2;
      const t = Math.PI * rng.next();
      const [x, y] = top ? [Math.cos(t), Math.sin(t)] : [1 - Math.cos(t), 0.5 - Math.sin(t)];
      // Map the classic [-1, 2] × [-0.5, 1] layout into [-6, 6].
      return { x1: (x - 0.5) * 3.6 + rng.normal() * noise * 1.5, x2: (y - 0.25) * 3.6 + rng.normal() * noise * 1.5, y: top ? 1 : 0 };
    });
  }
  if (name === 'imbalanced') {
    // 5% positives (e.g. a rare disease) overlapping the negatives.
    return Array.from({ length: n }, (_, i) => {
      const pos = i < Math.round(n * 0.05);
      const c = pos ? 1.5 : -0.8;
      const s = 1.2 + noise * 2;
      return { x1: c + rng.normal() * s, x2: c + rng.normal() * s, y: pos ? 1 : 0 };
    });
  }
  return generate2D(name, n, noise, rng);
}
