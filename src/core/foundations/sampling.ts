import type { Rng } from '../random';

export type DistributionName = 'uniform' | 'exponential' | 'dice' | 'coin';

/** One draw from each distribution; each has mean and std-dev listed in `moments`. */
export const draw: Record<DistributionName, (rng: Rng) => number> = {
  uniform: (rng) => rng.next(),
  exponential: (rng) => -Math.log(1 - rng.next()),
  dice: (rng) => 1 + Math.floor(rng.next() * 6),
  coin: (rng) => (rng.next() < 0.5 ? 1 : 0),
};
export const moments: Record<DistributionName, { mean: number; sd: number }> = {
  uniform: { mean: 0.5, sd: Math.sqrt(1 / 12) },
  exponential: { mean: 1, sd: 1 },
  dice: { mean: 3.5, sd: Math.sqrt(35 / 12) },
  coin: { mean: 0.5, sd: 0.5 },
};

export function sampleMeans(dist: DistributionName, n: number, repeats: number, rng: Rng) {
  const raw: number[] = [];
  const means = Array.from({ length: repeats }, () => {
    let s = 0;
    for (let i = 0; i < n; i++) {
      const v = draw[dist](rng);
      if (raw.length < 2000) raw.push(v);
      s += v;
    }
    return s / n;
  });
  return { raw, means };
}

export function stats(xs: number[]) {
  const n = xs.length;
  const mean = xs.reduce((s, v) => s + v, 0) / n;
  const m2 = xs.reduce((s, v) => s + (v - mean) ** 2, 0) / n;
  const m3 = xs.reduce((s, v) => s + (v - mean) ** 3, 0) / n;
  const sd = Math.sqrt(m2);
  return { mean, sd, skew: sd ? m3 / sd ** 3 : 0 };
}
