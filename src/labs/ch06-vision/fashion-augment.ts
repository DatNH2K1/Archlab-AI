import type { LabDefinition } from '../schema';

const start = { dataset: 'fashion', trainSize: 5000, filters1: 16, filters2: 32, dense: 64, dropout: 0, augment: false, epochs: 6, learningRate: 0.002 } as const;

/** Lab 6.4 Fashion-MNIST: a harder dataset; small data overfits, augmentation and dropout help. Browser-trained: the start config reached 82.8% and the solution 87.4% when checked in the browser. */
export const fashionLab: LabDefinition = {
  id: 'ch06.fashion-augment',
  slug: 'fashion-augmentation',
  chapter: 'ch06',
  modality: 'image',
  playground: 'cnn',
  seed: 2,
  initialConfig: start,
  locked: ['dataset'],
  stars: [
    [{ metric: 'test_accuracy', op: '>=', value: 0.84 }],
    [{ metric: 'test_accuracy', op: '>=', value: 0.855 }],
    [{ metric: 'test_accuracy', op: '>=', value: 0.87 }],
  ],
  solution: { ...start, trainSize: 20000, dropout: 0.3, augment: true, epochs: 8 },
  naive: [start],
};
