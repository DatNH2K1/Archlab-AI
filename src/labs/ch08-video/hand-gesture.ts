import type { LabDefinition } from '../schema';

const start = { normalize: false, k: 1 };

/**
 * Lab 8.4 Hand gestures: MediaPipe hand landmarks plus k-NN on the learner's own examples, then a slider controlled
 * by hand. Camera data, so the balance tests check only the schema.
 */
export const handGestureLab: LabDefinition = {
  id: 'ch08.hand-gesture',
  slug: 'hand-gesture',
  chapter: 'ch08',
  modality: 'video',
  playground: 'gesture',
  seed: 0,
  initialConfig: start,
  stars: [
    [{ metric: 'test_accuracy', op: '>=', value: 0.8 }],
    [{ metric: 'test_accuracy', op: '>=', value: 0.9 }],
    [{ metric: 'test_accuracy', op: '>=', value: 0.9 }, { metric: 'examples_per_class', op: '<=', value: 12 }],
  ],
  solution: { normalize: true, k: 3 },
  naive: [start],
};
