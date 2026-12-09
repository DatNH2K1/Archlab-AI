import type { LabDefinition } from '../schema';

const base = { answers: ['', '', ''] };

/** Lab 9.3 Word embeddings: nearest neighbours and vector arithmetic (king − man + woman). */
export const wordEmbeddingsLab: LabDefinition = {
  id: 'ch09.word-embeddings',
  slug: 'word-embeddings',
  chapter: 'ch09',
  modality: 'text',
  playground: 'wordvec',
  seed: 0,
  initialConfig: base,
  stars: [
    [{ metric: 'analogies_correct', op: '>=', value: 1 }],
    [{ metric: 'analogies_correct', op: '>=', value: 2 }],
    [{ metric: 'analogies_correct', op: '>=', value: 3 }],
  ],
  solution: { answers: ['queen', 'hanoi', 'swam'] },
  naive: [base, { answers: ['king', 'paris', 'walked'] }],
};
