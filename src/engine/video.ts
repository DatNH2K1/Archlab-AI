import { z } from 'zod';
import { createRng } from '@/core/random';
import { absDiff, ballClip, boxBlur, maskIou, medianFrame, threshold } from '@/core/video';

// ---------------------------------------------------------------- 8.1 video as frames

export const SOURCE_FPS = 30;

export const motionConfigSchema = z.object({
  /** Frames kept per second (the clip is recorded at 30). */
  fps: z.union([z.literal(5), z.literal(10), z.literal(15), z.literal(30)]),
  method: z.enum(['diff', 'background']),
  threshold: z.number().min(0).max(150),
  blur: z.boolean(),
});
export type MotionConfig = z.infer<typeof motionConfigSchema>;
export type MotionMetrics = { motion_iou: number; fps: number };

const clips = new Map<number, ReturnType<typeof ballClip>>();

export function runMotion(cfg: MotionConfig, seed: number) {
  if (!clips.has(seed)) clips.set(seed, ballClip(createRng(seed)));
  const clip = clips.get(seed)!;
  const step = SOURCE_FPS / cfg.fps;
  const idx = clip.frames.map((_, i) => i).filter((i) => i % step === 0);
  const prep = (f: Float32Array) => (cfg.blur ? boxBlur(f, clip.w, clip.h) : f);
  const kept = idx.map((i) => prep(clip.frames[i]!));
  const background = medianFrame(kept);
  const masks: Uint8Array[] = [], diffs: Float32Array[] = [];
  const ious: number[] = [];
  kept.forEach((f, k) => {
    if (cfg.method === 'diff' && k === 0) return;
    const d = absDiff(f, cfg.method === 'diff' ? kept[k - 1]! : background);
    const m = threshold(d, cfg.threshold);
    diffs.push(d); masks.push(m);
    ious.push(maskIou(m, clip.masks[idx[k]!]!));
  });
  const metrics: MotionMetrics = { motion_iou: ious.reduce((a, b) => a + b, 0) / ious.length, fps: cfg.fps };
  return { clip, idx: cfg.method === 'diff' ? idx.slice(1) : idx, kept, background, diffs, masks, ious, metrics };
}
