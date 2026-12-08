import type { LabDefinition } from '../schema';

const base = { text: 'en', method: 'word', merges: 300, guess: 0 } as const;

/** Lab 9.1 Tokenization: characters, words, bytes and BPE; predict how many tokens Vietnamese costs. */
export const tokenizationLab: LabDefinition = {
  id: 'ch09.tokenization',
  slug: 'tokenization',
  chapter: 'ch09',
  modality: 'text',
  playground: 'tokenize',
  seed: 0,
  initialConfig: base,
  locked: ['merges'],
  stars: [
    [{ metric: 'guess_error', op: '<=', value: 0.3 }],
    [{ metric: 'guess_error', op: '<=', value: 0.15 }],
    [{ metric: 'guess_error', op: '<=', value: 0.05 }],
  ],
  // The hidden count is 60 BPE tokens (checked by the balance tests through `solution`).
  solution: { ...base, guess: 60 },
  naive: [base, { ...base, guess: 32 }],
};
