import type { LabDefinition } from '../schema';

const start = { strategy: 'greedy', epsilon: 0.1, ucbC: 1, initialValue: 0, steps: 500 } as const;

/** Lab 12.1 Multi-armed bandit: balance exploring unknown arms against exploiting the best one found so far. */
export const banditLab: LabDefinition = {
  id: 'ch12.bandit',
  slug: 'bandit',
  chapter: 'ch12',
  modality: 'rl',
  playground: 'bandit',
  seed: 0,
  initialConfig: start,
  locked: ['steps'],
  stars: [
    [{ metric: 'best_arm_pct', op: '>=', value: 0.7 }],
    [{ metric: 'best_arm_pct', op: '>=', value: 0.8 }],
    [{ metric: 'avg_reward', op: '>=', value: 1.3 }],
  ],
  solution: { strategy: 'ucb', epsilon: 0.1, ucbC: 1, initialValue: 0, steps: 500 },
  naive: [start, { ...start, strategy: 'epsilon', epsilon: 0.5 }],
};
