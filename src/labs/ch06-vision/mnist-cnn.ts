import type { LabDefinition } from '../schema';

const mlp = { dataset: 'mnist', trainSize: 5000, filters1: 0, filters2: 0, dense: 128, dropout: 0, augment: false, epochs: 3, learningRate: 0.001 } as const;

/**
 * Lab 6.3 CNN on MNIST. Accuracy comes from training in the browser, so the balance tests only check the static
 * parts (the parameter budget); the solution was checked by hand in the browser.
 */
export const mnistCnnLab: LabDefinition = {
  id: 'ch06.mnist-cnn',
  slug: 'cnn-mnist',
  chapter: 'ch06',
  modality: 'image',
  playground: 'cnn',
  seed: 1,
  initialConfig: mlp,
  locked: ['dataset', 'augment'],
  stars: [
    [{ metric: 'test_accuracy', op: '>=', value: 0.95 }],
    [{ metric: 'test_accuracy', op: '>=', value: 0.97 }],
    [{ metric: 'test_accuracy', op: '>=', value: 0.98 }, { metric: 'params', op: '<=', value: 20000 }],
  ],
  solution: { ...mlp, trainSize: 20000, filters1: 8, filters2: 16, dense: 32, epochs: 5 },
  naive: [mlp],
};
