import type { LabDefinition } from '../schema';

/**
 * Lab 9.5 Sentiment with a small Transformer: a word-count model trained from scratch on 50 reviews versus a
 * pretrained DistilBERT, on reviews full of negation and contrast. The from-scratch score is checked in
 * engine/transformers.test.ts; DistilBERT scores 0.85 (checked once with the same q8 weights in Node).
 */
export const sentimentLab: LabDefinition = {
  id: 'ch09.sentiment',
  slug: 'sentiment-transformer',
  chapter: 'ch09',
  modality: 'text',
  playground: 'sentiment',
  seed: 0,
  initialConfig: { model: 'bow' },
  stars: [
    [{ metric: 'test_accuracy', op: '>=', value: 0.6 }],
    [{ metric: 'test_accuracy', op: '>=', value: 0.75 }],
    [{ metric: 'test_accuracy', op: '>=', value: 0.85 }],
  ],
  solution: { model: 'distilbert' },
  naive: [{ model: 'bow' }],
};
