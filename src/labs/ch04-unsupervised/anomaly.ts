import type { LabDefinition } from '../schema';

const base = { numPoints: 400, anomalyRatio: 0.05, nTrees: 3, sampleSize: 16, threshold: 0.75 };

/** Lab 4.5 Anomaly detection: an isolation forest flags points that are easy to isolate. */
export const anomalyLab: LabDefinition = {
  id: 'ch04.anomaly',
  slug: 'anomaly-detection',
  chapter: 'ch04',
  modality: 'tabular',
  playground: 'anomaly',
  seed: 8,
  initialConfig: base,
  locked: ['numPoints', 'anomalyRatio'],
  stars: [
    [{ metric: 'recall', op: '>=', value: 0.8 }],
    [{ metric: 'recall', op: '>=', value: 0.8 }, { metric: 'precision', op: '>=', value: 0.7 }],
    [{ metric: 'recall', op: '>=', value: 0.95 }, { metric: 'precision', op: '>=', value: 0.95 }],
  ],
  solution: { ...base, nTrees: 100, sampleSize: 128, threshold: 0.6 },
  naive: [base, { ...base, threshold: 0.6 }, { ...base, nTrees: 100, sampleSize: 128, threshold: 0.7 }],
};
