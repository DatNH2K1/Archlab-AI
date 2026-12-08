import type { LabDefinition } from '../schema';

const base = { dataset: 'blobs', numPoints: 300, noise: 0.7, hiddenK: 5, algorithm: 'kmeans', k: 2, init: 'kmeans++', eps: 0.5, minPts: 5 } as const;

/** Lab 4.1 k-Means: find the hidden number of clusters with the elbow, and see why initialization matters. */
export const kmeansLab: LabDefinition = {
  id: 'ch04.kmeans',
  slug: 'k-means',
  chapter: 'ch04',
  modality: 'tabular',
  playground: 'cluster',
  seed: 11,
  initialConfig: { ...base, init: 'random' },
  locked: ['dataset', 'numPoints', 'noise', 'hiddenK', 'algorithm', 'eps', 'minPts'],
  algorithms: ['kmeans'],
  stars: [
    [{ metric: 'ari', op: '>=', value: 0.85 }],
    [{ metric: 'ari', op: '>=', value: 0.89 }],
  ],
  solution: { ...base, k: 5 },
  naive: [{ ...base, k: 2 }, { ...base, k: 7 }, { ...base, k: 5, init: 'random' }],
};
