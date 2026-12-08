import type { LabDefinition } from '../schema';

const base = { days: 400, noise: 0.8, horizon: 30, model: 'naive', evaluation: 'multi', window: 7, alpha: 0.3, beta: 0, gamma: 0, lags: 7, hidden: 8, epochs: 30, learningRate: 0.01, split: 'time', interval: 'none', k: 1, level: 0.8 } as const;

/** Lab 5.4 RNN: a recurrent network carries a hidden state and forecasts 30 days ahead by feeding itself. */
export const rnnLab: LabDefinition = {
  id: 'ch05.rnn',
  slug: 'rnn',
  chapter: 'ch05',
  modality: 'timeseries',
  playground: 'forecast',
  seed: 2,
  initialConfig: { ...base, model: 'rnn', hidden: 2, lags: 14, epochs: 40, learningRate: 0.02 },
  locked: ['days', 'noise', 'horizon', 'model', 'evaluation', 'split', 'interval', 'k', 'level', 'window', 'alpha', 'beta', 'gamma', 'lags'],
  models: ['rnn'],
  stars: [
    [{ metric: 'mase', op: '<=', value: 0.9 }],
    [{ metric: 'mase', op: '<=', value: 0.8 }],
    [{ metric: 'mase', op: '<=', value: 0.75 }],
  ],
  solution: { ...base, model: 'rnn', hidden: 16, lags: 14, epochs: 40, learningRate: 0.02 },
  naive: [{ ...base, model: 'rnn', hidden: 2, lags: 14, epochs: 40, learningRate: 0.02 }, { ...base, model: 'rnn', hidden: 8, lags: 14, epochs: 30, learningRate: 0.01 }],
};
