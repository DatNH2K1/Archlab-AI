import type { LabDefinition } from '../schema';

const start = { method: 'greedy', temperature: 1, topK: 5, topP: 0.9, beamWidth: 3 } as const;

/** Lab 10.4 Sampling: greedy, temperature, top-k, top-p and beam search on the pretrained mini GPT. */
export const textSamplingLab: LabDefinition = {
  id: 'ch10.sampling',
  slug: 'sampling',
  chapter: 'ch10',
  modality: 'text',
  playground: 'textsampling',
  seed: 0,
  initialConfig: start,
  // Measured: greedy 1.00 / 0.75, beam 1.00 / 0.57, temperature 2 0.28 / 1.00, top-k 5 at 0.8 0.96 / 0.86,
  // top-p 0.8 at temperature 0.8 0.99 / 0.89.
  stars: [
    [{ metric: 'valid_words', op: '>=', value: 0.9 }, { metric: 'distinct', op: '>=', value: 0.8 }],
    [{ metric: 'valid_words', op: '>=', value: 0.95 }, { metric: 'distinct', op: '>=', value: 0.85 }],
    [{ metric: 'valid_words', op: '>=', value: 0.97 }, { metric: 'distinct', op: '>=', value: 0.88 }],
  ],
  solution: { ...start, method: 'topp', temperature: 0.8, topP: 0.8 },
  naive: [start, { ...start, method: 'temperature', temperature: 2 }],
};
