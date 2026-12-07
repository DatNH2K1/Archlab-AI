import { z } from 'zod';
import { generateClassic } from '@/core/classic/data';
import { type Classifier, decisionTree, knn, logistic, randomForest, svm, treeDepth } from '@/core/classic/models';
import { trainTestSplit } from '@/core/data';
import { accuracy, confusion, f1, precision, recall } from '@/core/metrics';
import { createRng } from '@/core/random';

/** Classic ML playground: one model at a time on 2D data, plus a decision threshold for the metrics labs. */
export const classicConfigSchema = z.object({
  dataset: z.enum(['circle', 'xor', 'gauss', 'spiral', 'moons', 'imbalanced']),
  numPoints: z.number().int().min(20).max(1000),
  noise: z.number().min(0).max(1),
  trainRatio: z.number().min(0.1).max(0.9),
  model: z.enum(['knn', 'tree', 'forest', 'svm', 'logistic']),
  k: z.number().int().min(1).max(50).default(5),
  maxDepth: z.number().int().min(1).max(12).default(4),
  nTrees: z.number().int().min(1).max(50).default(10),
  kernel: z.enum(['linear', 'rbf']).default('rbf'),
  C: z.number().positive().default(1),
  gamma: z.number().positive().default(0.5),
  positiveWeight: z.number().min(1).max(50).default(1),
  threshold: z.number().min(0).max(1).default(0.5),
});
export type ClassicConfig = z.infer<typeof classicConfigSchema>;
export type ClassicMetrics = {
  test_accuracy: number; train_accuracy: number; precision: number; recall: number; f1: number;
  support_vectors: number; depth: number;
};

export function trainClassic(cfg: ClassicConfig, seed: number) {
  const rng = createRng(seed);
  const all = generateClassic(cfg.dataset, cfg.numPoints, cfg.noise, rng);
  const { train, test } = trainTestSplit(all, cfg.trainRatio, rng);
  let model: Classifier;
  let supportVectors = 0;
  let depth = 0;
  if (cfg.model === 'knn') model = knn(train, cfg.k);
  else if (cfg.model === 'tree') {
    const t = decisionTree(train, cfg.maxDepth);
    depth = treeDepth(t.tree);
    model = t;
  } else if (cfg.model === 'forest') {
    model = randomForest(train, cfg.nTrees, cfg.maxDepth, rng);
    depth = cfg.maxDepth;
  } else if (cfg.model === 'svm') {
    const s = svm(train, cfg.kernel, cfg.C, cfg.gamma, rng);
    supportVectors = s.supportVectors;
    model = s;
  } else model = logistic(train, cfg.positiveWeight);

  const score = (pts: typeof train) => pts.map((p) => model.proba(p.x1, p.x2));
  const testScores = score(test);
  const testLabels = test.map((p) => p.y);
  const c = confusion(testLabels, testScores, cfg.threshold);
  const trainC = confusion(train.map((p) => p.y), score(train), cfg.threshold);
  const metrics: ClassicMetrics = {
    test_accuracy: accuracy(c), train_accuracy: accuracy(trainC), precision: precision(c), recall: recall(c), f1: f1(c),
    support_vectors: supportVectors, depth,
  };
  return { train, test, model, testScores, testLabels, confusion: c, metrics };
}

/** Model output on a size×size grid over [-6, 6]², for the decision boundary. */
export function classicGrid(model: Classifier, size = 50): Float32Array {
  const g = new Float32Array(size * size);
  for (let r = 0; r < size; r++) for (let c = 0; c < size; c++) g[r * size + c] = model.proba(-6 + (12 * (c + 0.5)) / size, 6 - (12 * (r + 0.5)) / size);
  return g;
}
