import type { LabDefinition } from '../schema';

const base = { days: 400, noise: 0.8, horizon: 30, model: 'naive', evaluation: 'multi', window: 7, alpha: 0.3, beta: 0, gamma: 0, lags: 7, hidden: 8, epochs: 30, learningRate: 0.01, split: 'time', interval: 'none', k: 1, level: 0.8 } as const;

/** Lab 5.3 Sliding window + MLP: turn a series into a supervised problem without leaking the future. */
export const slidingWindowLab: LabDefinition = {
  id: 'ch05.sliding-window',
  slug: 'sliding-window-mlp',
  chapter: 'ch05',
  modality: 'timeseries',
  playground: 'forecast',
  seed: 2,
  initialConfig: { ...base, model: 'mlp', evaluation: 'rolling', lags: 1, split: 'shuffle' },
  locked: ['days', 'noise', 'horizon', 'model', 'evaluation', 'interval', 'k', 'level', 'window', 'alpha', 'beta', 'gamma'],
  models: ['mlp'],
  stars: [
    [{ metric: 'mase', op: '<=', value: 0.8 }, { metric: 'leak', op: '<=', value: 0 }],
    [{ metric: 'mase', op: '<=', value: 0.7 }, { metric: 'leak', op: '<=', value: 0 }],
    [{ metric: 'mase', op: '<=', value: 0.65 }, { metric: 'leak', op: '<=', value: 0 }],
  ],
  solution: { ...base, model: 'mlp', evaluation: 'rolling', lags: 7 },
  naive: [{ ...base, model: 'mlp', evaluation: 'rolling', lags: 1 }, { ...base, model: 'mlp', evaluation: 'rolling', lags: 7, split: 'shuffle' }],
};
