import type { LabDefinition } from '../schema';

const start = { T: 50, schedule: 'linear', hidden: 16, steps: 300, learningRate: 0.003 } as const;

/** Lab 11.4 Diffusion: add noise step by step, train a network to remove it, then generate two-moons points. */
export const diffusionLab: LabDefinition = {
  id: 'ch11.diffusion',
  slug: 'diffusion',
  chapter: 'ch11',
  modality: 'generative',
  playground: 'diffusion',
  seed: 0,
  initialConfig: start,
  stars: [
    [{ metric: 'chamfer', op: '<=', value: 0.15 }],
    [{ metric: 'chamfer', op: '<=', value: 0.12 }],
    [{ metric: 'chamfer', op: '<=', value: 0.1 }],
  ],
  solution: { T: 50, schedule: 'cosine', hidden: 64, steps: 4000, learningRate: 0.003 },
  naive: [start],
};
