import { z } from 'zod';
import { descend1D, df, f, F_MIN } from '@/core/foundations/derivative';
import { determinant, matrixError } from '@/core/foundations/matrix';
import { sampleMeans, stats } from '@/core/foundations/sampling';
import { generateStudents, rankFeatures, studentFeatures } from '@/core/foundations/students';
import { createRng } from '@/core/random';

// ---------- 0.1 matrix transform ----------
const entry = z.number().min(-2).max(2);
export const matrixConfigSchema = z.object({ a: entry, b: entry, c: entry, d: entry, ta: entry, tb: entry, tc: entry, td: entry });
export type MatrixConfig = z.infer<typeof matrixConfigSchema>;
export type MatrixMetrics = { matrix_error: number; determinant: number };
export function matrixMetrics(c: MatrixConfig): MatrixMetrics {
  const m = { a: c.a, b: c.b, c: c.c, d: c.d };
  return { matrix_error: matrixError(m, { a: c.ta, b: c.tb, c: c.tc, d: c.td }), determinant: determinant(m) };
}

// ---------- 0.2 derivative / 1D gradient descent ----------
export const derivativeConfigSchema = z.object({ x0: z.number().min(-2.5).max(2.5), learningRate: z.number().positive(), steps: z.number().int().min(1).max(200) });
export type DerivativeConfig = z.infer<typeof derivativeConfigSchema>;
/** gap = f(final x) − global minimum; converge_steps is Infinity if |f'| never got below the tolerance. */
export type DerivativeMetrics = { converge_steps: number; gap: number; slope: number };
export function derivativeMetrics(c: DerivativeConfig): DerivativeMetrics {
  const r = descend1D(c.x0, c.learningRate, c.steps);
  const x = r.xs.at(-1)!;
  return r.diverged ? { converge_steps: Infinity, gap: Infinity, slope: Infinity } : { converge_steps: r.converged ?? Infinity, gap: f(x) - F_MIN, slope: Math.abs(df(x)) };
}

// ---------- 0.3 sampling & the central limit theorem ----------
export const samplingConfigSchema = z.object({
  distribution: z.enum(['uniform', 'exponential', 'dice', 'coin']),
  sampleSize: z.number().int().min(1).max(200),
  repeats: z.number().int().min(10).max(5000),
});
export type SamplingConfig = z.infer<typeof samplingConfigSchema>;
export type SamplingMetrics = { abs_skew: number; std_error: number };
export function runSampling(c: SamplingConfig, seed: number) {
  const { raw, means } = sampleMeans(c.distribution, c.sampleSize, c.repeats, createRng(seed));
  const s = stats(means);
  return { raw, means, stats: s, metrics: { abs_skew: Math.abs(s.skew), std_error: s.sd } satisfies SamplingMetrics };
}

// ---------- 0.4 data exploration ----------
export const exploreConfigSchema = z.object({
  numRows: z.number().int().min(50).max(1000),
  xFeature: z.enum(studentFeatures),
  yFeature: z.enum([...studentFeatures, 'score']),
  /** The learner's answer: up to three features they think relate most strongly to the score. */
  picks: z.array(z.enum(studentFeatures)).max(3),
});
export type ExploreConfig = z.infer<typeof exploreConfigSchema>;
export type ExploreMetrics = { correct_picks: number };
export function runExplore(c: ExploreConfig, seed: number) {
  const data = generateStudents(c.numRows, createRng(seed));
  const ranking = rankFeatures(data);
  const top = new Set(ranking.slice(0, 3).map((r) => r.f));
  return { data, ranking, metrics: { correct_picks: c.picks.filter((p) => top.has(p)).length } satisfies ExploreMetrics };
}
