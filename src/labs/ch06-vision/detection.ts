import type { LabDefinition } from '../schema';

/** Lab 6.7 Object detection: tune the score threshold and the NMS IoU threshold of a detector's raw boxes. */
export const detectionLab: LabDefinition = {
  id: 'ch06.detection',
  slug: 'object-detection',
  chapter: 'ch06',
  modality: 'image',
  playground: 'detect',
  seed: 7,
  initialConfig: { scoreThreshold: 0.1, nmsIou: 1 },
  stars: [
    [{ metric: 'f1', op: '>=', value: 0.8 }],
    [{ metric: 'f1', op: '>=', value: 0.9 }],
    [{ metric: 'f1', op: '>=', value: 0.95 }],
  ],
  solution: { scoreThreshold: 0.4, nmsIou: 0.3 },
  naive: [{ scoreThreshold: 0.5, nmsIou: 0.7 }, { scoreThreshold: 0.7, nmsIou: 0.1 }, { scoreThreshold: 0.1, nmsIou: 0.5 }],
};
