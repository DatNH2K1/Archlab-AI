import type { LabDefinition } from '../schema';

const base = { scale: true, temperature: 1, causal: false, predictions: [-1, -1, -1] };

/** Lab 10.1 Attention: queries, keys, values and softmax; predict which word each query attends to. */
export const attentionLab: LabDefinition = {
  id: 'ch10.attention',
  slug: 'attention',
  chapter: 'ch10',
  modality: 'text',
  playground: 'attention',
  seed: 0,
  initialConfig: base,
  locked: [],
  stars: [
    [{ metric: 'attention_correct', op: '>=', value: 1 }],
    [{ metric: 'attention_correct', op: '>=', value: 2 }],
    [{ metric: 'attention_correct', op: '>=', value: 3 }],
  ],
  // "it" -> "animal", "cross" -> "street", "tired" -> "it".
  solution: { ...base, predictions: [1, 5, 7] },
  naive: [base, { ...base, predictions: [0, 0, 0] }],
};
