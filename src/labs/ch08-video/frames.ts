import type { LabDefinition } from '../schema';

/** Lab 8.1 Video as frames: frame rate, frame differencing and background subtraction to find a moving ball. */
export const framesLab: LabDefinition = {
  id: 'ch08.frames',
  slug: 'video-as-frames',
  chapter: 'ch08',
  modality: 'video',
  playground: 'motion',
  seed: 0,
  initialConfig: { fps: 30, method: 'diff', threshold: 20, blur: false },
  stars: [
    [{ metric: 'motion_iou', op: '>=', value: 0.4 }],
    [{ metric: 'motion_iou', op: '>=', value: 0.7 }],
    [{ metric: 'motion_iou', op: '>=', value: 0.95 }],
  ],
  solution: { fps: 10, method: 'background', threshold: 50, blur: false },
  naive: [
    { fps: 30, method: 'diff', threshold: 50, blur: false },
    { fps: 30, method: 'background', threshold: 10, blur: false },
  ],
};
