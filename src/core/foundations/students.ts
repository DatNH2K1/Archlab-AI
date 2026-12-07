import type { Rng } from '../random';

/** Synthetic student records for the data-exploration lab. `score` is the target; some columns are pure noise. */
export const studentFeatures = ['study', 'sleep', 'absences', 'phone', 'commute', 'shoe'] as const;
export type StudentFeature = (typeof studentFeatures)[number];
export type Student = Record<StudentFeature | 'score', number>;

export function generateStudents(n: number, rng: Rng): Student[] {
  return Array.from({ length: n }, () => {
    const study = rng.next() * 10;
    const sleep = 7 + rng.normal();
    const absences = Math.floor(rng.next() ** 2 * 15);
    const phone = rng.next() * 6;
    const commute = 5 + rng.next() * 55;
    const shoe = 40 + rng.normal() * 2;
    const score = 45 + 4 * study - 1.6 * absences - 2.5 * phone + 1.2 * (sleep - 7) + rng.normal() * 6;
    return { study, sleep, absences, phone, commute, shoe, score: Math.max(0, Math.min(100, score)) };
  });
}

/** Pearson correlation between two columns. */
export function correlation(xs: number[], ys: number[]) {
  const n = xs.length;
  const mx = xs.reduce((s, v) => s + v, 0) / n;
  const my = ys.reduce((s, v) => s + v, 0) / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) {
    sxy += (xs[i]! - mx) * (ys[i]! - my);
    sxx += (xs[i]! - mx) ** 2;
    syy += (ys[i]! - my) ** 2;
  }
  return sxy / Math.sqrt(sxx * syy || 1);
}

/** Features ranked by |correlation with score|, strongest first. */
export function rankFeatures(data: Student[]) {
  const score = data.map((d) => d.score);
  return studentFeatures.map((f) => ({ f, r: correlation(data.map((d) => d[f]), score) })).sort((a, b) => Math.abs(b.r) - Math.abs(a.r));
}
