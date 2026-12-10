import type { LabDefinition } from '../schema';

const start = { instructions: false, shots: 0, chainOfThought: false, temperature: 0 };

/** Lab 10.6 Prompting: zero-shot, few-shot and chain-of-thought on SmolLM2-360M running in the browser. */
export const promptingLab: LabDefinition = {
  id: 'ch10.prompting',
  slug: 'prompting',
  chapter: 'ch10',
  modality: 'text',
  playground: 'prompting',
  seed: 0,
  initialConfig: start,
  locked: [],
  // Measured with q4 weights: plain 0/5, instructions 1/5, + 2 examples 3/5, + chain of thought 4/5.
  stars: [
    [{ metric: 'tasks_correct', op: '>=', value: 2 }],
    [{ metric: 'tasks_correct', op: '>=', value: 3 }],
    [{ metric: 'tasks_correct', op: '>=', value: 4 }],
  ],
  solution: { ...start, instructions: true, shots: 2, chainOfThought: true },
  naive: [start],
};
