import { z } from 'zod';
import { createRng } from '@/core/random';
import {
  adjustedRand, blobs, dbscan, isolationForest, kmeans, lowRank, type Matrix, moons, neighbourAccuracy, pca, rings, tsne, withAnomalies,
} from '@/core/unsupervised';

// ---------------------------------------------------------------- clustering (4.1, 4.2)

export const clusterConfigSchema = z.object({
  dataset: z.enum(['blobs', 'moons', 'rings']),
  numPoints: z.number().int().min(30).max(600),
  noise: z.number().min(0).max(1.5),
  /** Number of blobs generated (hidden from the learner in 4.1). */
  hiddenK: z.number().int().min(2).max(8).default(4),
  algorithm: z.enum(['kmeans', 'dbscan']),
  k: z.number().int().min(1).max(10).default(3),
  init: z.enum(['random', 'kmeans++']).default('kmeans++'),
  eps: z.number().min(0.05).max(3).default(0.5),
  minPts: z.number().int().min(1).max(30).default(5),
});
export type ClusterConfig = z.infer<typeof clusterConfigSchema>;
export type ClusterMetrics = { ari: number; n_clusters: number; noise_ratio: number };

export function clusterData(cfg: ClusterConfig, seed: number) {
  const rng = createRng(seed);
  if (cfg.dataset === 'blobs') return blobs(cfg.hiddenK, cfg.numPoints, cfg.noise, rng);
  return cfg.dataset === 'moons' ? moons(cfg.numPoints, cfg.noise, rng) : rings(cfg.numPoints, cfg.noise, rng);
}

export function runCluster(cfg: ClusterConfig, seed: number) {
  const { X, y } = clusterData(cfg, seed);
  const steps = cfg.algorithm === 'kmeans' ? kmeans(X, cfg.k, cfg.init, createRng(seed + 1)) : null;
  const labels = steps ? steps.at(-1)!.labels : dbscan(X, cfg.eps, cfg.minPts);
  const metrics: ClusterMetrics = {
    ari: adjustedRand(y, labels),
    n_clusters: new Set(labels.filter((l) => l >= 0)).size,
    noise_ratio: labels.filter((l) => l < 0).length / labels.length,
  };
  return { X, y, labels, steps, metrics };
}

/** k-means inertia for k = 1..maxK on the same data, for the elbow chart. */
export function elbow(cfg: ClusterConfig, seed: number, maxK = 8) {
  const { X } = clusterData(cfg, seed);
  return Array.from({ length: maxK }, (_, i) => kmeans(X, i + 1, cfg.init, createRng(seed + 1)).at(-1)!.inertia);
}

// ---------------------------------------------------------------- PCA (4.3)

export const pcaConfigSchema = z.object({
  dims: z.number().int().min(3).max(12),
  latent: z.number().int().min(1).max(6),
  noise: z.number().min(0).max(2),
  numPoints: z.number().int().min(30).max(600),
  components: z.number().int().min(1).max(12),
});
export type PcaConfig = z.infer<typeof pcaConfigSchema>;
export type PcaMetrics = { explained_variance: number; components: number };

export function runPca(cfg: PcaConfig, seed: number) {
  const { X, y } = lowRank(cfg.numPoints, cfg.dims, cfg.latent, 3, cfg.noise, createRng(seed));
  const p = pca(X);
  const k = Math.min(cfg.components, cfg.dims);
  const metrics: PcaMetrics = { explained_variance: p.ratios.slice(0, k).reduce((s, v) => s + v, 0), components: k };
  return { y, ratios: p.ratios, projection: p.project(2), metrics };
}

// ---------------------------------------------------------------- embedding (4.4)

export const embedConfigSchema = z.object({
  dims: z.number().int().min(3).max(20),
  classes: z.number().int().min(2).max(8),
  numPoints: z.number().int().min(30).max(200),
  noise: z.number().min(0).max(3),
  method: z.enum(['pca', 'tsne']),
  perplexity: z.number().min(2).max(50).default(15),
  iterations: z.number().int().min(50).max(1000).default(300),
});
export type EmbedConfig = z.infer<typeof embedConfigSchema>;
export type EmbedMetrics = { neighbour_accuracy: number };

export function runEmbed(cfg: EmbedConfig, seed: number) {
  // Clusters live in a few latent directions but every dimension carries noise, so a linear 2D view blurs them.
  const { X, y } = lowRank(cfg.numPoints, cfg.dims, Math.min(cfg.classes, cfg.dims), cfg.classes, cfg.noise, createRng(seed));
  const Y: Matrix = cfg.method === 'pca' ? pca(X).project(2) : tsne(X, cfg.perplexity, cfg.iterations, createRng(seed + 1));
  return { y, Y, metrics: { neighbour_accuracy: neighbourAccuracy(Y, y) } satisfies EmbedMetrics };
}

// ---------------------------------------------------------------- anomaly detection (4.5)

export const anomalyConfigSchema = z.object({
  numPoints: z.number().int().min(50).max(800),
  anomalyRatio: z.number().min(0.01).max(0.3),
  nTrees: z.number().int().min(1).max(200),
  sampleSize: z.number().int().min(8).max(512),
  threshold: z.number().min(0.3).max(0.9),
});
export type AnomalyConfig = z.infer<typeof anomalyConfigSchema>;
export type AnomalyMetrics = { precision: number; recall: number; f1: number };

export function runAnomaly(cfg: AnomalyConfig, seed: number) {
  const { X, y } = withAnomalies(cfg.numPoints, cfg.anomalyRatio, createRng(seed));
  const score = isolationForest(X, cfg.nTrees, cfg.sampleSize, createRng(seed + 1));
  const scores = X.map(score);
  const flagged = scores.map((s) => s >= cfg.threshold);
  const tp = flagged.filter((f, i) => f && y[i] === 1).length;
  const fp = flagged.filter((f, i) => f && y[i] === 0).length;
  const fn = flagged.filter((f, i) => !f && y[i] === 1).length;
  const precision = tp + fp ? tp / (tp + fp) : 0;
  const recall = tp + fn ? tp / (tp + fn) : 0;
  const metrics: AnomalyMetrics = { precision, recall, f1: precision + recall ? (2 * precision * recall) / (precision + recall) : 0 };
  return { X, y, scores, flagged, score, metrics };
}
