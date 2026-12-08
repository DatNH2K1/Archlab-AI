import type { LabDefinition } from '../schema';

const base = { dims: 12, classes: 5, numPoints: 150, noise: 1.2, method: 'pca', perplexity: 2, iterations: 300 } as const;

/**
 * Lab 4.4 t-SNE: a non-linear 2D map keeps groups apart where a linear projection blurs them. t-SNE amplifies
 * last-digit float differences between engines (Node vs browser gave 0.993 vs 0.987), so tiers keep a margin.
 */
export const tsneLab: LabDefinition = {
  id: 'ch04.tsne',
  slug: 't-sne',
  chapter: 'ch04',
  modality: 'tabular',
  playground: 'embed',
  seed: 4,
  initialConfig: base,
  locked: ['dims', 'classes', 'numPoints', 'noise', 'iterations'],
  stars: [
    [{ metric: 'neighbour_accuracy', op: '>=', value: 0.93 }],
    [{ metric: 'neighbour_accuracy', op: '>=', value: 0.96 }],
    [{ metric: 'neighbour_accuracy', op: '>=', value: 0.98 }],
  ],
  solution: { ...base, method: 'tsne', perplexity: 15 },
  naive: [base, { ...base, method: 'tsne', perplexity: 2 }],
};
