import type { LabDefinition } from '../schema';

const start = { joint: 'elbow', side: 'left', smoothing: 0, minVisibility: 0, target: 90 } as const;

/**
 * Lab 8.2 Pose estimation: MediaPipe keypoints from the webcam and joint angles. The learner holds an elbow at 90°;
 * smoothing and a visibility cut-off make the reading steady. Camera data, so the balance tests check only the schema.
 */
export const poseEstimationLab: LabDefinition = {
  id: 'ch08.pose-estimation',
  slug: 'pose-estimation',
  chapter: 'ch08',
  modality: 'video',
  playground: 'posecam',
  seed: 0,
  initialConfig: start,
  locked: ['target'],
  stars: [
    [{ metric: 'angle_error', op: '<=', value: 20 }],
    [{ metric: 'angle_error', op: '<=', value: 10 }],
    [{ metric: 'angle_error', op: '<=', value: 5 }, { metric: 'angle_jitter', op: '<=', value: 2 }],
  ],
  solution: { ...start, smoothing: 0.7, minVisibility: 0.5 },
  naive: [start],
};
