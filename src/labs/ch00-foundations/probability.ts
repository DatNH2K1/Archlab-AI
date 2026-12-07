import type { LabDefinition } from '../schema';

/** Lab 0.3 Probability & the central limit theorem: averages of anything look normal. */
export const probabilityLab: LabDefinition = {
  id: 'ch00.probability',
  slug: 'probability-clt',
  chapter: 'ch00',
  modality: 'tabular',
  playground: 'sampling',
  seed: 7,
  initialConfig: {
    distribution: 'exponential',
    sampleSize: 1,
    repeats: 100,
  },
  locked: ['distribution'],
  stars: [
    [{ metric: 'abs_skew', op: '<=', value: 0.5 }],
    [{ metric: 'abs_skew', op: '<=', value: 0.3 }],
    [{ metric: 'abs_skew', op: '<=', value: 0.3 }, { metric: 'std_error', op: '<=', value: 0.12 }],
  ],
  solution: {
    distribution: 'exponential',
    sampleSize: 100,
    repeats: 1000,
  },
  naive: [{
    distribution: 'exponential',
    sampleSize: 1,
    repeats: 100,
  }, {
    distribution: 'exponential',
    sampleSize: 5,
    repeats: 1000,
  }],
};
