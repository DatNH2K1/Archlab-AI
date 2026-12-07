import { generate2D, type Point, trainTestSplit } from '@/core/data';
import { toFeatures } from '@/core/features';
import { lossAndGrad } from '@/core/loss';
import { countParams, createMLP, forward, backward, type MLP, predict, zeroGrads } from '@/core/nn';
import { createOptimizer } from '@/core/optim';
import { createRng } from '@/core/random';
import type { NN2DConfig } from './config';

export type EpochMetrics = { epoch: number; trainLoss: number; testLoss: number; trainAccuracy: number; testAccuracy: number };
export type FinalMetrics = { test_loss: number; train_loss: number; test_accuracy: number; params: number; epochs: number };

/** Model output sampled on a grid over [-6, 6]², used to draw the decision boundary. */
export function boundaryGrid(net: MLP, cfg: NN2DConfig, size = 50): Float32Array {
  const grid = new Float32Array(size * size);
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const x1 = -6 + (12 * (c + 0.5)) / size;
      const x2 = 6 - (12 * (r + 0.5)) / size;
      grid[r * size + c] = predict(net, toFeatures(cfg.features, x1, x2));
    }
  }
  return grid;
}

/** Snapshot for the network view: per-neuron output heatmaps (post-activation) and weight matrices. */
export type NetworkSnapshot = { size: number; neurons: Float32Array[][]; weights: Float64Array[] };

export function networkSnapshot(net: MLP, cfg: NN2DConfig, size = 20): NetworkSnapshot {
  const neurons = net.layers.map((l) => Array.from({ length: l.nOut }, () => new Float32Array(size * size)));
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const x1 = -6 + (12 * (c + 0.5)) / size;
      const x2 = 6 - (12 * (r + 0.5)) / size;
      const cache = forward(net, toFeatures(cfg.features, x1, x2));
      cache.post.forEach((out, l) => out.forEach((v, j) => (neurons[l]![j]![r * size + c] = v)));
    }
  }
  return { size, neurons, weights: net.layers.map((l) => Float64Array.from(l.W)) };
}

function evaluate(net: MLP, cfg: NN2DConfig, pts: Point[]) {
  let loss = 0;
  let correct = 0;
  for (const p of pts) {
    const yHat = predict(net, toFeatures(cfg.features, p.x1, p.x2));
    loss += lossAndGrad('bce', yHat, p.y)[0];
    if ((yHat >= 0.5 ? 1 : 0) === p.y) correct++;
  }
  return { loss: loss / pts.length, accuracy: correct / pts.length };
}

/**
 * Creates a training session; data and model are built from the seed so runs are reproducible.
 * Pure: runs both in Node (tests) and in a Web Worker (UI).
 */
export function createSession(cfg: NN2DConfig, seed: number) {
  const rng = createRng(seed);
  const all = generate2D(cfg.dataset, cfg.numPoints, cfg.noise, rng);
  const { train, test } = trainTestSplit(all, cfg.trainRatio, rng);
  const net = createMLP([cfg.features.length, ...cfg.hiddenLayers, 1], cfg.activation, 'sigmoid', rng, cfg.init);
  const step = createOptimizer(net, { name: cfg.optimizer, learningRate: cfg.learningRate, regularization: cfg.regularization, regRate: cfg.regRate });
  let epoch = 0;

  function trainEpoch(): EpochMetrics {
    const order = train.slice();
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng.next() * (i + 1));
      [order[i], order[j]] = [order[j]!, order[i]!];
    }
    for (let s = 0; s < order.length; s += cfg.batchSize) {
      const batch = order.slice(s, s + cfg.batchSize);
      const grads = zeroGrads(net);
      for (const p of batch) {
        const cache = forward(net, toFeatures(cfg.features, p.x1, p.x2));
        const yHat = cache.post[cache.post.length - 1]![0]!;
        backward(net, cache, lossAndGrad('bce', yHat, p.y)[1], grads);
      }
      for (const g of [...grads.dW, ...grads.db]) for (let i = 0; i < g.length; i++) g[i]! /= batch.length;
      step(grads);
    }
    epoch++;
    const tr = evaluate(net, cfg, train);
    const te = evaluate(net, cfg, test);
    return { epoch, trainLoss: tr.loss, testLoss: te.loss, trainAccuracy: tr.accuracy, testAccuracy: te.accuracy };
  }

  function final(): FinalMetrics {
    const tr = evaluate(net, cfg, train);
    const te = evaluate(net, cfg, test);
    return { test_loss: te.loss, train_loss: tr.loss, test_accuracy: te.accuracy, params: countParams(net), epochs: epoch };
  }

  return { net, train, test, trainEpoch, final, grid: (size?: number) => boundaryGrid(net, cfg, size), snapshot: () => networkSnapshot(net, cfg) };
}

/** Runs all epochs (used by the lab balance tests). */
export function runToEnd(cfg: NN2DConfig, seed: number): FinalMetrics {
  const s = createSession(cfg, seed);
  for (let e = 0; e < cfg.epochs; e++) s.trainEpoch();
  return s.final();
}
