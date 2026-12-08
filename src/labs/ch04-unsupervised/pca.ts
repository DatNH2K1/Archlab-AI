import type { LabDefinition } from '../schema';

const base = { dims: 10, latent: 3, noise: 0.3, numPoints: 300, components: 10 };

/** Lab 4.3 PCA: keep most of the variance with as few components as possible. */
export const pcaLab: LabDefinition = {
  id: 'ch04.pca',
  slug: 'pca',
  chapter: 'ch04',
  modality: 'tabular',
  playground: 'pca',
  seed: 3,
  initialConfig: base,
  locked: ['dims', 'latent', 'noise', 'numPoints'],
  stars: [
    [{ metric: 'explained_variance', op: '>=', value: 0.95 }, { metric: 'components', op: '<=', value: 4 }],
    [{ metric: 'explained_variance', op: '>=', value: 0.95 }, { metric: 'components', op: '<=', value: 3 }],
    [{ metric: 'explained_variance', op: '>=', value: 0.95 }, { metric: 'components', op: '<=', value: 2 }],
  ],
  solution: { ...base, components: 2 },
  naive: [base, { ...base, components: 1 }],
};
