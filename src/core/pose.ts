import type { Rng } from './random';

/** 2D keypoint helpers and a synthetic side-view squat generator for the pose labs. */

export type Point = { x: number; y: number };

/** Angle ABC in degrees (at joint B). */
export function jointAngle(a: Point, b: Point, c: Point) {
  const v1 = { x: a.x - b.x, y: a.y - b.y }, v2 = { x: c.x - b.x, y: c.y - b.y };
  const cos = (v1.x * v2.x + v1.y * v2.y) / ((Math.hypot(v1.x, v1.y) * Math.hypot(v2.x, v2.y)) || 1);
  return (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;
}

/** Side view, y grows downwards, units roughly in body heights. */
export type SquatFrame = { shoulder: Point; hip: Point; knee: Point; ankle: Point };
export type SquatRep = { frames: SquatFrame[]; good: boolean; depth: number; lean: number };

const SHIN = 0.25, THIGH = 0.25, TORSO = 0.3;

/**
 * One repetition: down and back up over `frames` frames. A good rep goes deep (knee angle under ~100°) with the
 * torso fairly upright; a bad one is too shallow or leans too far forward. Keypoints get detector-like noise.
 */
export function squatRep(rng: Rng, good: boolean): SquatRep {
  const fault = rng.next() < 0.5 ? 'shallow' : 'lean';
  const minKnee = good || fault === 'lean' ? 70 + 25 * rng.next() : 115 + 25 * rng.next();
  const maxLean = good || fault === 'shallow' ? 15 + 22 * rng.next() : 50 + 20 * rng.next();
  const n = 24 + Math.floor(rng.next() * 16);
  const frames: SquatFrame[] = [];
  const noise = () => 0.012 * rng.normal();
  for (let i = 0; i < n; i++) {
    const s = Math.sin((Math.PI * i) / (n - 1)); // 0 → 1 → 0
    const knee = 178 - (178 - minKnee) * s;
    const lean = 5 + (maxLean - 5) * s;
    // Shin tilts forward by half of the knee bend; thigh follows the knee angle.
    const shinTilt = ((180 - knee) / 2) * (Math.PI / 180);
    const ankle = { x: 0, y: 1 };
    const kneeP = { x: ankle.x + SHIN * Math.sin(shinTilt), y: ankle.y - SHIN * Math.cos(shinTilt) };
    const thighDir = shinTilt - ((180 - knee) * Math.PI) / 180;
    const hip = { x: kneeP.x + THIGH * Math.sin(thighDir), y: kneeP.y - THIGH * Math.cos(thighDir) };
    const leanR = (lean * Math.PI) / 180;
    const shoulder = { x: hip.x + TORSO * Math.sin(leanR), y: hip.y - TORSO * Math.cos(leanR) };
    const jitter = (p: Point) => ({ x: p.x + noise(), y: p.y + noise() });
    frames.push({ shoulder: jitter(shoulder), hip: jitter(hip), knee: jitter(kneeP), ankle: jitter(ankle) });
  }
  return { frames, good, depth: minKnee, lean: maxLean };
}

export const kneeAngle = (f: SquatFrame) => jointAngle(f.hip, f.knee, f.ankle);
/** Torso lean from vertical, in degrees. */
export const torsoLean = (f: SquatFrame) => (Math.atan2(Math.abs(f.shoulder.x - f.hip.x), f.hip.y - f.shoulder.y) * 180) / Math.PI;
