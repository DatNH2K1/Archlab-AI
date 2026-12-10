import type { LabDefinition } from '../schema';

const start = { width: 2, precision: 'float32' } as const;

/** Lab 13.3 Model export: pick the smallest model and storage precision that still predicts the same as in training. */
export const exportLab: LabDefinition = {
  id: 'ch13.export',
  slug: 'model-export',
  chapter: 'ch13',
  modality: 'tabular',
  playground: 'export',
  seed: 5,
  initialConfig: start,
  locked: [],
  stars: [
    [{ metric: 'test_accuracy', op: '>=', value: 0.95 }],
    [{ metric: 'size_bytes', op: '<=', value: 100 }],
    [{ metric: 'size_bytes', op: '<=', value: 60 }, { metric: 'export_error', op: '<=', value: 0.02 }],
  ],
  solution: { width: 3, precision: 'float16' },
  naive: [start, { width: 2, precision: 'int8' }],
};
