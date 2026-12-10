import type { LabDefinition } from '../schema';

const start = { learningRate: 0.01, gamma: 0.99, baseline: false, normalize: false, episodes: 100 };

/** Lab 12.3 Policy gradient: REINFORCE trains a linear policy to balance a pole on a cart. */
export const cartpoleLab: LabDefinition = {
  id: 'ch12.cartpole',
  slug: 'cartpole',
  chapter: 'ch12',
  modality: 'rl',
  playground: 'pg',
  seed: 0,
  initialConfig: start,
  stars: [
    [{ metric: 'mean_reward', op: '>=', value: 100 }],
    [{ metric: 'mean_reward', op: '>=', value: 150 }],
    [{ metric: 'mean_reward', op: '>=', value: 195 }],
  ],
  solution: { learningRate: 0.05, gamma: 0.99, baseline: true, normalize: true, episodes: 800 },
  naive: [start, { ...start, learningRate: 0.05, baseline: true, episodes: 1000 }],
};
