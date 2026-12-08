import type { LabDefinition } from '../schema';

const base = { days: 400, noise: 0.8, horizon: 30, model: 'naive', evaluation: 'multi', window: 7, alpha: 0.3, beta: 0, gamma: 0, lags: 7, hidden: 8, epochs: 30, learningRate: 0.01, split: 'time', interval: 'none', k: 1, level: 0.8 } as const;

/** Lab 5.5 Prediction intervals: an 80% interval should contain about 80% of the actual values. */
export const intervalsLab: LabDefinition = {
  id: 'ch05.intervals',
  slug: 'prediction-intervals',
  chapter: 'ch05',
  modality: 'timeseries',
  playground: 'forecast',
  seed: 2,
  initialConfig: { ...base, model: 'mlp', evaluation: 'rolling', interval: 'residual', k: 1 },
  locked: ['days', 'noise', 'horizon', 'model', 'evaluation', 'split', 'lags', 'hidden', 'epochs', 'learningRate', 'window', 'alpha', 'beta', 'gamma'],
  models: ['mlp'],
  stars: [
    [{ metric: 'coverage', op: '>=', value: 0.7 }, { metric: 'coverage', op: '<=', value: 0.9 }],
    [{ metric: 'coverage', op: '>=', value: 0.75 }, { metric: 'coverage', op: '<=', value: 0.85 }],
    [{ metric: 'coverage', op: '>=', value: 0.75 }, { metric: 'coverage', op: '<=', value: 0.85 }, { metric: 'width', op: '<=', value: 3.5 }],
  ],
  solution: { ...base, model: 'mlp', evaluation: 'rolling', interval: 'residual', k: 2 },
  naive: [{ ...base, model: 'mlp', evaluation: 'rolling', interval: 'residual', k: 1 }, { ...base, model: 'mlp', evaluation: 'rolling', interval: 'residual', k: 3 }],
};
