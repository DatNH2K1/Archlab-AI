import type { LabDefinition } from '../schema';

const start = { policy: 'never', every: 4, threshold: 1.5, weeks: 20 } as const;

/** Lab 13.2 Data drift: the input distribution moves after deployment; retrain only when monitoring says so. */
export const driftLab: LabDefinition = {
  id: 'ch13.drift',
  slug: 'data-drift',
  chapter: 'ch13',
  modality: 'tabular',
  playground: 'drift',
  seed: 3,
  initialConfig: start,
  locked: ['weeks'],
  stars: [
    [{ metric: 'avg_accuracy', op: '>=', value: 0.9 }],
    [{ metric: 'avg_accuracy', op: '>=', value: 0.95 }],
    [{ metric: 'retrains', op: '<=', value: 4 }],
  ],
  solution: { policy: 'monitor', every: 4, threshold: 0.6, weeks: 20 },
  naive: [start, { ...start, threshold: 0.3 }],
};
