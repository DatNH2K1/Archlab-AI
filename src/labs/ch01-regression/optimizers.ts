import { optimizersCode } from '../code/exercises';
import type { LabDefinition } from '../schema';

/** Lab 1.3 SGD, Momentum, Adam: get through a curved valley where plain gradient descent struggles. */
export const optimizersLab: LabDefinition = {
  id: 'ch01.optimizers',
  slug: 'sgd-momentum-adam',
  chapter: 'ch01',
  modality: 'tabular',
  playground: 'descent',
  seed: 7,
  code: optimizersCode,
  initialConfig: {
    surface: 'rosenbrock',
    optimizer: 'gd',
    learningRate: 0.001,
    steps: 500,
  },
  locked: ['surface', 'steps'],
  stars: [
    [{ metric: 'converge_steps', op: '<=', value: 500 }],
    [{ metric: 'converge_steps', op: '<=', value: 150 }],
    [{ metric: 'converge_steps', op: '<=', value: 60 }],
  ],
  solution: {
    surface: 'rosenbrock',
    optimizer: 'momentum',
    learningRate: 0.01,
    steps: 500,
  },
  naive: [{
    surface: 'rosenbrock',
    optimizer: 'gd',
    learningRate: 0.01,
    steps: 500,
  }, {
    surface: 'rosenbrock',
    optimizer: 'gd',
    learningRate: 0.003,
    steps: 500,
  }, {
    surface: 'rosenbrock',
    optimizer: 'gd',
    learningRate: 0.03,
    steps: 500,
  }],
};
