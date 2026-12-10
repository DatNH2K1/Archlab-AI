import type { LabDefinition } from '../schema';

const start = { gamma: 0.5, epsilon: 0.1, alpha: 0.5, episodes: 300, initialQ: 0, slip: 0 };

/** Lab 12.2 Q-learning gridworld: learn a Q-table that walks past a small nearby prize to the far goal. */
export const gridworldLab: LabDefinition = {
  id: 'ch12.gridworld',
  slug: 'gridworld',
  chapter: 'ch12',
  modality: 'rl',
  playground: 'qlearn',
  seed: 0,
  initialConfig: start,
  locked: ['slip'],
  stars: [
    [{ metric: 'success_rate', op: '>=', value: 0.9 }],
    [{ metric: 'path_length', op: '<=', value: 13 }],
    [{ metric: 'episodes', op: '<=', value: 100 }],
  ],
  solution: { gamma: 0.95, epsilon: 0.1, alpha: 0.5, episodes: 100, initialQ: 10, slip: 0 },
  naive: [start, { ...start, gamma: 0.99 }, { ...start, initialQ: 10, gamma: 0.5 }],
};
