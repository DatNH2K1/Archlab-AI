import type { LabDefinition } from '../schema';

const start = { dModel: 16, layers: 1, heads: 2, context: 8, positional: true, residual: true, layerNorm: true, steps: 200, learningRate: 0.001, dataFraction: 1 };

/** Lab 10.3 Train a mini GPT: a character-level Transformer on Vietnamese text, trained in the browser. */
export const miniGptLab: LabDefinition = {
  id: 'ch10.mini-gpt',
  slug: 'mini-gpt',
  chapter: 'ch10',
  modality: 'text',
  playground: 'gpttrain',
  seed: 0,
  initialConfig: start,
  locked: ['positional', 'residual', 'layerNorm', 'dataFraction'],
  // Measured in the browser: the starting model 15.2, the solution 1.95.
  stars: [
    [{ metric: 'perplexity', op: '<=', value: 6 }],
    [{ metric: 'perplexity', op: '<=', value: 3 }],
    [{ metric: 'perplexity', op: '<=', value: 2.1 }],
  ],
  solution: { ...start, dModel: 48, layers: 2, heads: 4, context: 32, steps: 1000, learningRate: 0.003 },
  naive: [start],
};
