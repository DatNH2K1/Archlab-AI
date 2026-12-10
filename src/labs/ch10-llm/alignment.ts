import type { LabDefinition } from '../schema';

const start = { answers: [-1, -1, -1, -1, -1, -1], beta: 0.5 };

/** Lab 10.11 Alignment: SFT, reward models, RLHF and DPO, with a toy preference example and a quiz. */
export const alignmentLab: LabDefinition = {
  id: 'ch10.alignment',
  slug: 'alignment',
  chapter: 'ch10',
  modality: 'text',
  playground: 'alignment',
  seed: 0,
  initialConfig: start,
  locked: [],
  stars: [
    [{ metric: 'quiz_correct', op: '>=', value: 4 }],
    [{ metric: 'quiz_correct', op: '>=', value: 5 }],
    [{ metric: 'quiz_correct', op: '>=', value: 6 }],
  ],
  solution: { ...start, answers: [1, 0, 2, 0, 1, 2] },
  naive: [start, { ...start, answers: [0, 0, 0, 0, 0, 0] }],
};
