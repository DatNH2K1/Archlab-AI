import type { LabDefinition } from '../schema';

const base = { dataset: 'moons', numPoints: 300, noise: 0.1, hiddenK: 4, algorithm: 'kmeans', k: 2, init: 'kmeans++', eps: 0.2, minPts: 5 } as const;

/** Lab 4.2 DBSCAN: density-based clustering finds non-convex shapes that k-means splits wrongly. */
export const dbscanLab: LabDefinition = {
  id: 'ch04.dbscan',
  slug: 'dbscan',
  chapter: 'ch04',
  modality: 'tabular',
  playground: 'cluster',
  seed: 5,
  initialConfig: base,
  locked: ['dataset', 'numPoints', 'noise', 'hiddenK', 'init'],
  algorithms: ['kmeans', 'dbscan'],
  stars: [
    [{ metric: 'ari', op: '>=', value: 0.9 }],
    [{ metric: 'ari', op: '>=', value: 0.95 }, { metric: 'noise_ratio', op: '<=', value: 0.05 }],
    [{ metric: 'ari', op: '>=', value: 0.99 }, { metric: 'noise_ratio', op: '<=', value: 0.01 }],
  ],
  solution: { ...base, algorithm: 'dbscan', eps: 0.5 },
  naive: [base, { ...base, k: 4 }, { ...base, algorithm: 'dbscan', eps: 0.2 }],
};
