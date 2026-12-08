import type { LabDefinition } from '../schema';

const base = { days: 400, noise: 0.8, horizon: 30, model: 'naive', evaluation: 'multi', window: 7, alpha: 0.3, beta: 0, gamma: 0, lags: 7, hidden: 8, epochs: 30, learningRate: 0.01, split: 'time', interval: 'none', k: 1, level: 0.8 } as const;

/** Lab 5.2 Baselines: any forecast must first beat the naive "same as yesterday" forecast. */
export const baselineLab: LabDefinition = {
  id: 'ch05.baselines',
  slug: 'baselines',
  chapter: 'ch05',
  modality: 'timeseries',
  playground: 'forecast',
  seed: 2,
  initialConfig: base,
  locked: ['days', 'noise', 'horizon', 'evaluation', 'lags', 'hidden', 'epochs', 'learningRate', 'split', 'interval', 'k', 'level'],
  models: ['naive', 'seasonalNaive', 'movingAverage', 'expSmoothing', 'holtWinters'],
  stars: [
    [{ metric: 'mase', op: '<=', value: 0.9 }],
    [{ metric: 'mase', op: '<=', value: 0.6 }],
    [{ metric: 'mase', op: '<=', value: 0.45 }],
  ],
  solution: { ...base, model: 'holtWinters', alpha: 0.1, beta: 0.01, gamma: 0.3 },
  naive: [base, { ...base, model: 'movingAverage', window: 1 }],
};
