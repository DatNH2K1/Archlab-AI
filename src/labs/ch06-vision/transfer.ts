import type { LabDefinition } from '../schema';

const start = { features: 'pixels', epochs: 30, learningRate: 0.01 } as const;

/**
 * Lab 6.6 Transfer learning with the webcam: 3 classes from the learner's own images, a new softmax head on
 * MobileNet features. Data comes from the camera, so the balance tests check only the schema.
 */
export const transferLab: LabDefinition = {
  id: 'ch06.transfer',
  slug: 'transfer-learning-webcam',
  chapter: 'ch06',
  modality: 'image',
  playground: 'transfer',
  seed: 4,
  initialConfig: start,
  stars: [
    [{ metric: 'test_accuracy', op: '>=', value: 0.8 }],
    [{ metric: 'test_accuracy', op: '>=', value: 0.9 }],
    [{ metric: 'test_accuracy', op: '>=', value: 0.9 }, { metric: 'images_per_class', op: '<=', value: 30 }],
  ],
  solution: { ...start, features: 'mobilenet' },
  naive: [start],
};
