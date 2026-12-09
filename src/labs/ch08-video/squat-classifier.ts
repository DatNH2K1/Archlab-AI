import type { SquatConfig } from '@/engine/pose';
import type { LabDefinition } from '../schema';

const start: SquatConfig = { features: ['firstKnee', 'duration'], trainReps: 40, epochs: 100 };

/** Lab 8.3 Movement classification: features from keypoints over time tell a good squat from a bad one. */
export const squatLab: LabDefinition = {
  id: 'ch08.squat-classifier',
  slug: 'movement-classification',
  chapter: 'ch08',
  modality: 'video',
  playground: 'squat',
  seed: 0,
  initialConfig: start,
  stars: [
    [{ metric: 'test_accuracy', op: '>=', value: 0.7 }],
    [{ metric: 'test_accuracy', op: '>=', value: 0.85 }],
    [{ metric: 'test_accuracy', op: '>=', value: 0.95 }, { metric: 'n_features', op: '<=', value: 2 }],
  ],
  // A squat fails by being too shallow or leaning too far: one feature for each.
  solution: { ...start, features: ['minKnee', 'maxLean'] },
  naive: [start, { ...start, features: ['duration'] }],
};
