import type { LabDefinition } from '../schema';

const start = { features: 'waveform', epochs: 60, learningRate: 0.01 } as const;

/**
 * Lab 7.3 Keyword spotting: the learner records three words; a softmax head on spectrogram features tells them apart.
 * Microphone data, so the balance tests check only the schema.
 */
export const keywordLab: LabDefinition = {
  id: 'ch07.keyword-spotting',
  slug: 'keyword-spotting',
  chapter: 'ch07',
  modality: 'audio',
  playground: 'keyword',
  seed: 3,
  initialConfig: start,
  stars: [
    [{ metric: 'test_accuracy', op: '>=', value: 0.7 }],
    [{ metric: 'test_accuracy', op: '>=', value: 0.85 }],
    [{ metric: 'test_accuracy', op: '>=', value: 0.85 }, { metric: 'examples_per_class', op: '<=', value: 12 }],
  ],
  solution: { ...start, features: 'spectrogram' },
  naive: [start],
};
