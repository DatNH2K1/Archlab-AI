import type { LabDefinition } from '../schema';

const start = { dataset: 'fashion', trainSize: 5000, filters1: 8, filters2: 16, dense: 32, dropout: 0, augment: false, epochs: 3, learningRate: 0.003 } as const;

/** Lab 6.5 What the model sees: first-layer filters, saliency maps, and hunting for the model's mistakes. */
export const inspectLab: LabDefinition = {
  id: 'ch06.what-model-sees',
  slug: 'what-the-model-sees',
  chapter: 'ch06',
  modality: 'image',
  playground: 'inspect',
  seed: 3,
  initialConfig: start,
  locked: ['dataset', 'augment', 'dropout'],
  stars: [
    [{ metric: 'mistakes_found', op: '>=', value: 1 }],
    [{ metric: 'mistakes_found', op: '>=', value: 3 }],
    [{ metric: 'mistakes_found', op: '>=', value: 5 }],
  ],
  solution: start,
  naive: [start],
};
