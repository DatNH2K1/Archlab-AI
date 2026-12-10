import type { LabDefinition } from '../schema';

const start = { hidden: 8, dSteps: 1, learningRate: 0.001, beta1: 0.9, steps: 500 };

/** Lab 11.3 GAN: generator vs discriminator on 8 blobs in a ring; avoid mode collapse. */
export const ganLab: LabDefinition = {
  id: 'ch11.gan',
  slug: 'gan',
  chapter: 'ch11',
  modality: 'generative',
  playground: 'gan',
  seed: 0,
  initialConfig: start,
  stars: [
    [{ metric: 'modes_covered', op: '>=', value: 5 }],
    [{ metric: 'modes_covered', op: '>=', value: 8 }],
    [{ metric: 'sample_quality', op: '>=', value: 0.8 }],
  ],
  solution: { hidden: 32, dSteps: 1, learningRate: 0.005, beta1: 0.5, steps: 1500 },
  naive: [start, { ...start, hidden: 32, steps: 300 }],
};
