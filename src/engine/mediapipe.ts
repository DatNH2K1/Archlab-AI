import { z } from 'zod';
import type { HandLandmarker, NormalizedLandmark, PoseLandmarker } from '@mediapipe/tasks-vision';

/**
 * MediaPipe Tasks loaders for the pose and hand labs. The WASM runtime comes from the jsDelivr copy of the installed
 * package version and the models from Google's model bucket; both are fetched only when a lab asks for them.
 */
const VERSION = '1.3.0';
const WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSION}/wasm`;
const POSE_MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const HAND_MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

let pose: Promise<PoseLandmarker> | null = null;
let hand: Promise<HandLandmarker> | null = null;

async function fileset() {
  const { FilesetResolver } = await import('@mediapipe/tasks-vision');
  return FilesetResolver.forVisionTasks(WASM);
}

export function loadPose() {
  pose ??= (async () => {
    const { PoseLandmarker } = await import('@mediapipe/tasks-vision');
    return PoseLandmarker.createFromOptions(await fileset(), { baseOptions: { modelAssetPath: POSE_MODEL, delegate: 'GPU' }, runningMode: 'VIDEO', numPoses: 1 });
  })();
  pose.catch(() => { pose = null; });
  return pose;
}

export function loadHand() {
  hand ??= (async () => {
    const { HandLandmarker } = await import('@mediapipe/tasks-vision');
    return HandLandmarker.createFromOptions(await fileset(), { baseOptions: { modelAssetPath: HAND_MODEL, delegate: 'GPU' }, runningMode: 'VIDEO', numHands: 1 });
  })();
  hand.catch(() => { hand = null; });
  return hand;
}

// ---------------------------------------------------------------- 8.2 pose estimation

/** BlazePose landmark indices (left side; the right side is +1). */
export const JOINTS = {
  elbow: [11, 13, 15],
  knee: [23, 25, 27],
} as const;
/** Skeleton edges for drawing. */
export const POSE_EDGES: [number, number][] = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28]];

export const poseConfigSchema = z.object({
  joint: z.enum(['elbow', 'knee']),
  side: z.enum(['left', 'right']),
  /** Exponential smoothing of the angle between frames: 0 = raw, 0.9 = very smooth. */
  smoothing: z.number().min(0).max(0.95),
  /** Landmarks the model is less sure about than this are ignored. */
  minVisibility: z.number().min(0).max(1),
  target: z.number().min(30).max(180),
});
export type PoseConfig = z.infer<typeof poseConfigSchema>;
export type PoseMetrics = { angle_error: number; angle_jitter: number };

export const jointIndices = (cfg: Pick<PoseConfig, 'joint' | 'side'>) => JOINTS[cfg.joint].map((i) => i + (cfg.side === 'right' ? 1 : 0)) as [number, number, number];

// ---------------------------------------------------------------- 8.4 hand gestures

export const gestureConfigSchema = z.object({
  /** Move the wrist to the origin and scale by hand size, so position and distance to the camera do not matter. */
  normalize: z.boolean(),
  k: z.number().int().min(1).max(15),
});
export type GestureConfig = z.infer<typeof gestureConfigSchema>;
export type GestureMetrics = { test_accuracy: number; examples_per_class: number };

export const HAND_EDGES: [number, number][] = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];

/** 21 hand landmarks as a 63-number feature vector. */
export function handFeatures(lm: NormalizedLandmark[], normalize: boolean) {
  if (!normalize) return lm.flatMap((p) => [p.x, p.y, p.z]);
  const w = lm[0]!, m = lm[9]!;
  const size = Math.hypot(m.x - w.x, m.y - w.y, m.z - w.z) || 1;
  return lm.flatMap((p) => [(p.x - w.x) / size, (p.y - w.y) / size, (p.z - w.z) / size]);
}

/** k-nearest-neighbour vote by Euclidean distance. */
export function knnPredict(train: { f: number[]; cls: number }[], f: number[], k: number, classes: number) {
  const d = train.map((s) => ({ cls: s.cls, d: s.f.reduce((a, v, i) => a + (v - f[i]!) ** 2, 0) })).sort((a, b) => a.d - b.d).slice(0, k);
  const votes = new Array(classes).fill(0);
  for (const n of d) votes[n.cls]++;
  return votes.indexOf(Math.max(...votes));
}

/** Holds out every 4th example per class and scores k-NN on them. */
export function gestureAccuracy(samples: { lm: NormalizedLandmark[]; cls: number }[], cfg: GestureConfig, classes: number) {
  const seen = new Array(classes).fill(0);
  const train: { f: number[]; cls: number }[] = [], test: { f: number[]; cls: number }[] = [];
  for (const s of samples) (seen[s.cls]++ % 4 === 3 ? test : train).push({ f: handFeatures(s.lm, cfg.normalize), cls: s.cls });
  const ok = test.filter((s) => knnPredict(train, s.f, cfg.k, classes) === s.cls).length;
  return { accuracy: test.length ? ok / test.length : 0, testSize: test.length };
}
