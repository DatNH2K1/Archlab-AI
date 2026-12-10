import type { LabDefinition } from '../schema';

const full = { dModel: 48, layers: 2, heads: 4, context: 32, positional: true, residual: true, layerNorm: true, steps: 400, learningRate: 0.003, dataFraction: 1 };
const start = { ...full, positional: false, residual: false, layerNorm: false, heads: 1 };

/** Lab 10.2 Transformer architecture: switch the building blocks on and off and see what each contributes. */
export const transformerLab: LabDefinition = {
  id: 'ch10.transformer',
  slug: 'transformer-architecture',
  chapter: 'ch10',
  modality: 'text',
  playground: 'gptarch',
  seed: 0,
  initialConfig: start,
  locked: ['dModel', 'layers', 'context', 'steps', 'learningRate', 'dataFraction'],
  // Measured in the browser (400 steps): all off 3.28, residual only 1.28, + layer norm 1.18, + position 0.83.
  stars: [
    [{ metric: 'val_loss', op: '<=', value: 1.5 }],
    [{ metric: 'val_loss', op: '<=', value: 1.23 }],
    [{ metric: 'val_loss', op: '<=', value: 0.95 }],
  ],
  solution: full,
  naive: [start],
};
