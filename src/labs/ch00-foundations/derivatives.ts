import type { LabDefinition } from '../schema';

/** Lab 0.2 Derivatives & gradient: the slope says which way is down. */
export const derivativesLab: LabDefinition = {
  id: 'ch00.derivatives',
  slug: 'derivatives-gradient',
  chapter: 'ch00',
  modality: 'tabular',
  playground: 'derivative',
  seed: 7,
  initialConfig: {
    x0: 2,
    learningRate: 0.01,
    steps: 50,
  },
  locked: ['steps'],
  stars: [
    [{ metric: 'converge_steps', op: '<=', value: 50 }],
    [{ metric: 'gap', op: '<=', value: 0.01 }],
    [{ metric: 'gap', op: '<=', value: 0.01 }, { metric: 'converge_steps', op: '<=', value: 5 }],
  ],
  solution: {
    x0: -1,
    learningRate: 0.2,
    steps: 50,
  },
  naive: [{
    x0: 2,
    learningRate: 0.01,
    steps: 50,
  }, {
    x0: 2,
    learningRate: 0.5,
    steps: 50,
  }],
};
