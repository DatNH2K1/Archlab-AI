import type { LabDefinition } from '../schema';

const start = { dModel: 96, layers: 4, heads: 4, context: 32, positional: true, residual: true, layerNorm: true, steps: 100, learningRate: 0.003, dataFraction: 0.3 };

/** Lab 10.5 Scaling: model size, data and compute; find the best model within a fixed compute budget. */
export const scalingLab: LabDefinition = {
  id: 'ch10.scaling',
  slug: 'scaling',
  chapter: 'ch10',
  modality: 'text',
  playground: 'gptscale',
  seed: 0,
  initialConfig: start,
  locked: ['positional', 'residual', 'layerNorm', 'context', 'heads', 'learningRate'],
  // Measured in the browser: the start 1.87 (142 GFLOP); the big model for 300 steps on all data 0.85 (425 GFLOP);
  // the 48-wide 2-layer model for 1000 steps 0.67 (199 GFLOP).
  stars: [
    [{ metric: 'val_loss', op: '<=', value: 1.5 }, { metric: 'compute', op: '<=', value: 400 }],
    [{ metric: 'val_loss', op: '<=', value: 1 }, { metric: 'compute', op: '<=', value: 400 }],
    [{ metric: 'val_loss', op: '<=', value: 0.75 }, { metric: 'compute', op: '<=', value: 400 }],
  ],
  solution: { ...start, dModel: 48, layers: 2, steps: 1000, dataFraction: 1 },
  naive: [start],
};
