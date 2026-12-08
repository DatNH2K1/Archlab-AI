import type { LabDefinition } from '../schema';

/** Lab 6.1 Image as numbers: pixel values, inversion and normalization. */
export const pixelsLab: LabDefinition = {
  id: 'ch06.pixels',
  slug: 'image-as-numbers',
  chapter: 'ch06',
  modality: 'image',
  playground: 'pixels',
  seed: 0,
  initialConfig: { invert: false, normalization: 'none' },
  stars: [
    [{ metric: 'max_value', op: '<=', value: 3 }],
    [{ metric: 'abs_mean', op: '<=', value: 0.01 }],
    [{ metric: 'std_dev', op: '>=', value: 0.99 }, { metric: 'std_dev', op: '<=', value: 1.01 }],
  ],
  solution: { invert: false, normalization: 'standardize' },
  naive: [{ invert: true, normalization: 'none' }],
};
