import { z } from 'zod';
import { kneeAngle, squatRep, type SquatRep, torsoLean } from '@/core/pose';
import { createRng, shuffle } from '@/core/random';

// ---------------------------------------------------------------- 8.3 movement classification

/** Features of one repetition, computed from the keypoints over time. */
export const squatFeatures = {
  minKnee: (r: SquatRep) => Math.min(...r.frames.map(kneeAngle)),
  maxLean: (r: SquatRep) => Math.max(...r.frames.map(torsoLean)),
  /** Lowest hip position (y grows downwards). */
  hipDrop: (r: SquatRep) => Math.max(...r.frames.map((f) => f.hip.y)) - r.frames[0]!.hip.y,
  duration: (r: SquatRep) => r.frames.length,
  /** Knee angle in the first frame only: what a single photo of the start position shows. */
  firstKnee: (r: SquatRep) => kneeAngle(r.frames[0]!),
} as const;
export type SquatFeature = keyof typeof squatFeatures;
export const squatFeatureNames = Object.keys(squatFeatures) as SquatFeature[];

export const squatConfigSchema = z.object({
  features: z.array(z.enum(squatFeatureNames as [SquatFeature, ...SquatFeature[]])),
  trainReps: z.number().int().min(10).max(200),
  epochs: z.number().int().min(1).max(500),
});
export type SquatConfig = z.infer<typeof squatConfigSchema>;
export type SquatMetrics = { test_accuracy: number; n_features: number };

export function squatData(seed: number, n: number) {
  const rng = createRng(seed);
  return shuffle(Array.from({ length: n }, (_, i) => squatRep(rng, i % 2 === 0)), rng);
}

/** Logistic regression on standardized features, full-batch gradient descent. */
function logistic(X: number[][], y: number[], epochs: number) {
  const d = X[0]?.length ?? 0;
  const mean = Array.from({ length: d }, (_, j) => X.reduce((s, x) => s + x[j]!, 0) / X.length);
  const std = Array.from({ length: d }, (_, j) => Math.sqrt(X.reduce((s, x) => s + (x[j]! - mean[j]!) ** 2, 0) / X.length) || 1);
  const Z = X.map((x) => x.map((v, j) => (v - mean[j]!) / std[j]!));
  const w = new Array(d).fill(0);
  let b = 0;
  const sig = (v: number) => 1 / (1 + Math.exp(-v));
  for (let e = 0; e < epochs; e++) {
    const gw = new Array(d).fill(0);
    let gb = 0;
    Z.forEach((z, i) => {
      const err = sig(z.reduce((s, v, j) => s + v * w[j], b)) - y[i]!;
      z.forEach((v, j) => { gw[j] += err * v; });
      gb += err;
    });
    w.forEach((_, j) => { w[j] -= (0.5 * gw[j]) / Z.length; });
    b -= (0.5 * gb) / Z.length;
  }
  return { w, b, mean, std, predict: (x: number[]) => sig(x.reduce((s, v, j) => s + ((v - mean[j]!) / std[j]!) * w[j], b)) };
}

export function runSquat(cfg: SquatConfig, seed: number) {
  const train = squatData(seed, cfg.trainReps);
  const test = squatData(seed + 1000, 200);
  const feats = squatFeatureNames.filter((f) => cfg.features.includes(f));
  const row = (r: SquatRep) => feats.map((f) => squatFeatures[f](r));
  const label = (r: SquatRep) => (r.good ? 1 : 0);
  const model = feats.length ? logistic(train.map(row), train.map(label), cfg.epochs) : null;
  const prob = (r: SquatRep) => (model ? model.predict(row(r)) : 0.5);
  // With no features the model can only guess one class.
  const pred = test.map((r) => (prob(r) > 0.5 ? 1 : 0));
  const metrics: SquatMetrics = { test_accuracy: pred.filter((p, i) => p === label(test[i]!)).length / test.length, n_features: feats.length };
  return { train, test, pred, metrics, feats, weights: model?.w ?? [] };
}
