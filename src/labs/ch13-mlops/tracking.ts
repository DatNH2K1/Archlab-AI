import type { LabDefinition } from '../schema';

const start = { fixSeed: false, fixSplit: false, runs: 1, epochs: 30 } as const;

/** Lab 13.1 Experiment tracking: log repeated runs and fix every source of randomness so results reproduce. */
export const trackingLab: LabDefinition = {
  id: 'ch13.tracking',
  slug: 'experiment-tracking',
  chapter: 'ch13',
  modality: 'tabular',
  playground: 'repro',
  seed: 13,
  initialConfig: start,
  locked: ['epochs'],
  stars: [
    [{ metric: 'runs_logged', op: '>=', value: 5 }],
    [{ metric: 'run_spread', op: '<=', value: 0.001 }],
  ],
  solution: { fixSeed: true, fixSplit: true, runs: 5, epochs: 30 },
  naive: [start, { ...start, fixSeed: true }],
};
