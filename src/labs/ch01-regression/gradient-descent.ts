import { gradientDescentCode } from '../code/exercises';
import type { LabDefinition } from '../schema';

/** Lab 1.2 Gradient descent: pick a learning rate that converges fast without overshooting. */
export const gradientDescentLab: LabDefinition = {
  id: 'ch01.gradient-descent',
  slug: 'gradient-descent',
  chapter: 'ch01',
  modality: 'tabular',
  playground: 'descent',
  seed: 7,
  code: gradientDescentCode,
  initialConfig: {
    surface: 'bowl',
    optimizer: 'gd',
    learningRate: 0.01,
    steps: 200,
  },
  locked: ['surface', 'optimizer', 'steps'],
  stars: [
    [{ metric: 'converge_steps', op: '<=', value: 100 }],
    [{ metric: 'converge_steps', op: '<=', value: 30 }],
    [{ metric: 'converge_steps', op: '<=', value: 10 }],
  ],
  solution: {
    surface: 'bowl',
    optimizer: 'gd',
    learningRate: 0.3,
    steps: 200,
  },
  naive: [{
    surface: 'bowl',
    optimizer: 'gd',
    learningRate: 0.01,
    steps: 200,
  }, {
    surface: 'bowl',
    optimizer: 'gd',
    learningRate: 1.1,
    steps: 200,
  }, {
    surface: 'bowl',
    optimizer: 'gd',
    learningRate: 1,
    steps: 200,
  }],
};
