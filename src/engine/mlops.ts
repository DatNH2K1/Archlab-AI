import { z } from 'zod';
import { logistic } from '@/core/classic/models';
import { generate2D, type Point, trainTestSplit } from '@/core/data';
import { lossAndGrad } from '@/core/loss';
import { backward, countParams, createMLP, forward, type MLP, predict, zeroGrads } from '@/core/nn';
import { createOptimizer } from '@/core/optim';
import { createRng, type Rng } from '@/core/random';

/** MLOps for chapter 13: reproducible experiment runs, data drift monitoring and model export. */

/** Trains a small 2-input MLP with mini-batch Adam; `rng` drives the init and the batch order. */
export function trainMlp(train: Point[], hidden: number[], epochs: number, rng: Rng, learningRate = 0.03, batchSize = 10) {
  const net = createMLP([2, ...hidden, 1], 'tanh', 'sigmoid', rng);
  const step = createOptimizer(net, { name: 'adam', learningRate, regularization: 'none', regRate: 0 });
  for (let e = 0; e < epochs; e++) {
    const order = train.slice();
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng.next() * (i + 1));
      [order[i], order[j]] = [order[j]!, order[i]!];
    }
    for (let s = 0; s < order.length; s += batchSize) {
      const batch = order.slice(s, s + batchSize);
      const grads = zeroGrads(net);
      for (const p of batch) {
        const cache = forward(net, [p.x1, p.x2]);
        backward(net, cache, lossAndGrad('bce', cache.post.at(-1)![0]!, p.y)[1], grads);
      }
      for (const g of [...grads.dW, ...grads.db]) for (let i = 0; i < g.length; i++) g[i]! /= batch.length;
      step(grads);
    }
  }
  return net;
}

const accuracyOf = (f: (p: Point) => number, pts: Point[]) => pts.filter((p) => (f(p) >= 0.5 ? 1 : 0) === p.y).length / pts.length;

// ---------------------------------------------------------------- 13.1 experiment tracking

export const reproConfigSchema = z.object({
  /** Fix the seed of weight init and batch shuffling. */
  fixSeed: z.boolean(),
  /** Fix the seed of the train/test split. */
  fixSplit: z.boolean(),
  /** How many times the same experiment is run and logged. */
  runs: z.number().int().min(1).max(10),
  epochs: z.number().int().min(1).max(100),
});
export type ReproConfig = z.infer<typeof reproConfigSchema>;
export type ReproMetrics = { runs_logged: number; run_spread: number; mean_accuracy: number };
export type ReproRun = { run: number; splitSeed: number; trainSeed: number; accuracy: number };

/** Runs one experiment `runs` times. An unfixed seed differs per run, as if taken from the clock. */
export function runRepro(cfg: ReproConfig, seed: number) {
  const all = generate2D('xor', 200, 0.35, createRng(seed));
  const runs: ReproRun[] = [];
  for (let k = 0; k < cfg.runs; k++) {
    const splitSeed = cfg.fixSplit ? seed : seed * 7919 + 101 * (k + 1);
    const trainSeed = cfg.fixSeed ? seed : seed * 104729 + 37 * (k + 1);
    const { train, test } = trainTestSplit(all, 0.6, createRng(splitSeed));
    const net = trainMlp(train, [4], cfg.epochs, createRng(trainSeed));
    runs.push({ run: k + 1, splitSeed, trainSeed, accuracy: accuracyOf((p) => predict(net, [p.x1, p.x2]), test) });
  }
  const acc = runs.map((r) => r.accuracy);
  const metrics: ReproMetrics = {
    runs_logged: runs.length,
    run_spread: Math.max(...acc) - Math.min(...acc),
    mean_accuracy: acc.reduce((s, a) => s + a, 0) / acc.length,
  };
  return { metrics, runs };
}

// ---------------------------------------------------------------- 13.2 data drift

export const driftConfigSchema = z.object({
  policy: z.enum(['never', 'scheduled', 'monitor']),
  /** Scheduled policy: retrain every this many weeks. */
  every: z.number().int().min(1).max(10),
  /** Monitor policy: retrain when the drift score of the week passes this threshold. */
  threshold: z.number().min(0.1).max(3),
  weeks: z.number().int().min(10).max(40),
});
export type DriftConfig = z.infer<typeof driftConfigSchema>;
export type DriftMetrics = { avg_accuracy: number; retrains: number };
export type DriftWeek = { week: number; accuracy: number; drift: number; retrained: boolean };

/** Where the class centres sit in week w: steady at first, then the whole population moves along x1. */
export const driftOffset = (w: number) => (w < 8 ? 0 : Math.min(6, (w - 7) * 0.5));

function weekData(w: number, n: number, rng: Rng): Point[] {
  const d = driftOffset(w);
  return Array.from({ length: n }, (_, i) => {
    const y = i % 2;
    const c = y ? 1.5 : -1.5;
    return { x1: c + d + rng.normal(), x2: c + rng.normal(), y };
  });
}

/** Largest shift of a feature mean, in standard deviations of the data the model was trained on. */
export function driftScore(ref: Point[], cur: Point[]) {
  const stat = (pts: Point[], k: 'x1' | 'x2') => {
    const m = pts.reduce((s, p) => s + p[k], 0) / pts.length;
    return { m, sd: Math.sqrt(pts.reduce((s, p) => s + (p[k] - m) ** 2, 0) / pts.length) || 1 };
  };
  return Math.max(...(['x1', 'x2'] as const).map((k) => { const a = stat(ref, k), b = stat(cur, k); return Math.abs(b.m - a.m) / a.sd; }));
}

/**
 * Simulates a deployed classifier for `weeks` weeks. Each week it scores new data, then (labels having arrived)
 * the policy decides whether to retrain on that week's data.
 */
export function runDrift(cfg: DriftConfig, seed: number) {
  const rng = createRng(seed);
  let ref = weekData(0, 200, rng);
  let model = logistic(ref);
  const weeks: DriftWeek[] = [];
  let retrains = 0;
  for (let w = 1; w <= cfg.weeks; w++) {
    const data = weekData(w, 200, rng);
    const accuracy = accuracyOf((p) => model.proba(p.x1, p.x2), data);
    const drift = driftScore(ref, data);
    const retrained = cfg.policy === 'scheduled' ? w % cfg.every === 0 : cfg.policy === 'monitor' && drift > cfg.threshold;
    if (retrained) {
      model = logistic(data);
      ref = data;
      retrains++;
    }
    weeks.push({ week: w, accuracy, drift, retrained });
  }
  const metrics: DriftMetrics = { avg_accuracy: weeks.reduce((s, x) => s + x.accuracy, 0) / weeks.length, retrains };
  return { metrics, weeks };
}

// ---------------------------------------------------------------- 13.3 model export

export const exportConfigSchema = z.object({
  /** Neurons in each of the two hidden layers. */
  width: z.number().int().min(2).max(16),
  precision: z.enum(['float32', 'float16', 'int8']),
});
export type ExportConfig = z.infer<typeof exportConfigSchema>;
export type ExportMetrics = { test_accuracy: number; size_bytes: number; export_error: number };

const bytesPer = { float32: 4, float16: 2, int8: 1 } as const;

/** Rounds to the nearest IEEE half-precision value (normal range; tiny values flush to 0). */
export function toFloat16(x: number) {
  if (x === 0 || !Number.isFinite(x)) return x;
  const e = Math.floor(Math.log2(Math.abs(x)));
  if (e < -14) return 0;
  const step = 2 ** (e - 10);
  return Math.round(x / step) * step;
}

/** Copy of the network with its weights stored at the given precision (int8: symmetric, one scale per tensor). */
export function quantizeNet(net: MLP, precision: ExportConfig['precision']): MLP {
  const q = (a: Float64Array) => {
    if (precision === 'float32') return Float64Array.from(a, (v) => Math.fround(v));
    if (precision === 'float16') return Float64Array.from(a, toFloat16);
    const scale = Math.max(...Array.from(a, Math.abs)) / 127 || 1;
    return Float64Array.from(a, (v) => Math.round(v / scale) * scale);
  };
  return { ...net, layers: net.layers.map((l) => ({ ...l, W: q(l.W), b: q(l.b) })) };
}

/** Stored size: weights at their precision, plus one float32 scale per tensor for int8. */
export const exportSize = (net: MLP, precision: ExportConfig['precision']) => countParams(net) * bytesPer[precision] + (precision === 'int8' ? net.layers.length * 2 * 4 : 0);

/** Trains the model to export, on circles; the same seed gives the same weights. */
export function exportModel(cfg: Pick<ExportConfig, 'width'>, seed: number) {
  const rng = createRng(seed);
  const { train, test } = trainTestSplit(generate2D('circle', 300, 0.15, rng), 0.6, rng);
  return { net: trainMlp(train, [cfg.width, cfg.width], 60, rng), train, test };
}

export function runExport(cfg: ExportConfig, seed: number) {
  const { net, test } = exportModel(cfg, seed);
  const exported = quantizeNet(net, cfg.precision);
  const export_error = Math.max(...test.map((p) => Math.abs(predict(exported, [p.x1, p.x2]) - predict(net, [p.x1, p.x2]))));
  const metrics: ExportMetrics = { test_accuracy: accuracyOf((p) => predict(exported, [p.x1, p.x2]), test), size_bytes: exportSize(net, cfg.precision), export_error };
  return { metrics, net, exported, test };
}
