import type { LabDefinition } from '../schema';

const base = { days: 365, noise: 1, period: 5, trendWidth: 3 };

/** Lab 5.1 Decomposition: split a series into trend, seasonality and residual. */
export const decompositionLab: LabDefinition = {
  id: 'ch05.decomposition',
  slug: 'decomposition',
  chapter: 'ch05',
  modality: 'timeseries',
  playground: 'decompose',
  seed: 1,
  initialConfig: base,
  locked: ['days', 'noise'],
  stars: [
    [{ metric: 'season_error', op: '<=', value: 0.3 }],
    [{ metric: 'season_error', op: '<=', value: 0.15 }],
    [{ metric: 'season_error', op: '<=', value: 0.1 }],
  ],
  solution: { ...base, period: 7, trendWidth: 7 },
  naive: [base, { ...base, period: 7, trendWidth: 3 }],
};
