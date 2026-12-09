import type { LabDefinition } from '../schema';

const base = { model: 'ngram', order: 1, hidden: 16, seqLen: 16, epochs: 10, learningRate: 0.01, temperature: 0.8 } as const;

/**
 * Lab 9.4 Character-level text models: how much context helps. On this small corpus an order-4/5 n-gram generalizes
 * best; longer contexts and the RNN memorize the training text (the brief explains why an RNN needs far more data).
 */
export const textRnnLab: LabDefinition = {
  id: 'ch09.text-rnn',
  slug: 'text-rnn',
  chapter: 'ch09',
  modality: 'text',
  playground: 'charlm',
  seed: 0,
  initialConfig: base,
  stars: [
    [{ metric: 'val_bpc', op: '<=', value: 3 }],
    [{ metric: 'val_bpc', op: '<=', value: 2.5 }],
    [{ metric: 'val_bpc', op: '<=', value: 2.25 }],
  ],
  solution: { ...base, order: 4 },
  naive: [base, { ...base, model: 'rnn', hidden: 4, seqLen: 4, epochs: 1, learningRate: 0.001 }],
};
