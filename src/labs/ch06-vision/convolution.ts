import type { LabDefinition } from '../schema';

const identity = [0, 0, 0, 0, 1, 0, 0, 0, 0];

/** Lab 6.2 Convolution and pooling: design a 3×3 kernel that finds vertical edges only. */
export const convolutionLab: LabDefinition = {
  id: 'ch06.convolution',
  slug: 'convolution-pooling',
  chapter: 'ch06',
  modality: 'image',
  playground: 'convolve',
  seed: 0,
  initialConfig: { kernel: identity, pool: false },
  stars: [
    [{ metric: 'selectivity', op: '>=', value: 3 }],
    [{ metric: 'selectivity', op: '>=', value: 20 }],
    [{ metric: 'selectivity', op: '>=', value: 90 }, { metric: 'kernel_sum', op: '<=', value: 0.01 }],
  ],
  // Sobel-x: a left-minus-right difference, smoothed vertically.
  solution: { kernel: [-1, 0, 1, -2, 0, 2, -1, 0, 1], pool: true },
  naive: [
    { kernel: identity, pool: true },
    { kernel: [1, 1, 1, 1, 1, 1, 1, 1, 1], pool: false },
    { kernel: [-1, -2, -1, 0, 0, 0, 1, 2, 1], pool: false },
  ],
};
