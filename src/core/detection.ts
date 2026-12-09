/** Bounding boxes, IoU, non-maximum suppression and detection scoring for lab 6.7. */
import { createRng } from './random';

export type Box = { x: number; y: number; w: number; h: number };
export type Scored = Box & { score: number; cls: number };
export type Truth = Box & { cls: number };

export function iou(a: Box, b: Box) {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const inter = ix * iy;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

/** Greedy NMS per class: keep the best box, drop same-class boxes overlapping it by more than `threshold`. */
export function nms(boxes: Scored[], threshold: number): Scored[] {
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const kept: Scored[] = [];
  for (const b of sorted) if (kept.every((k) => k.cls !== b.cls || iou(k, b) <= threshold)) kept.push(b);
  return kept;
}

/** Matches detections (best score first) to unmatched truths of the same class with IoU ≥ 0.5. */
export function matchDetections(dets: Scored[], truths: Truth[], minIou = 0.5) {
  const used = new Set<number>();
  const tp: boolean[] = [];
  for (const d of [...dets].sort((a, b) => b.score - a.score)) {
    let best = -1, bestIou = minIou;
    truths.forEach((t, i) => {
      if (used.has(i) || t.cls !== d.cls) return;
      const v = iou(d, t);
      if (v >= bestIou) { best = i; bestIou = v; }
    });
    if (best >= 0) used.add(best);
    tp.push(best >= 0);
  }
  const hits = tp.filter(Boolean).length;
  return { tp: hits, fp: dets.length - hits, fn: truths.length - hits, matched: used };
}

/**
 * A street scene (200×120) with people (class 0) and cars (class 1), plus the raw output of an imaginary detector:
 * several jittered boxes per object, some weak true objects (far away / occluded) and some confident false alarms.
 * Two crowds of overlapping people make the NMS threshold matter: too low merges neighbours, too high keeps duplicates.
 */
export function streetScene(seed: number) {
  const rng = createRng(seed);
  const truths: Truth[] = [
    // a crowd of four people standing close together
    { x: 20, y: 40, w: 16, h: 40, cls: 0 }, { x: 30, y: 42, w: 16, h: 40, cls: 0 }, { x: 41, y: 38, w: 16, h: 42, cls: 0 }, { x: 52, y: 41, w: 16, h: 40, cls: 0 },
    // a pair further right
    { x: 120, y: 44, w: 14, h: 36, cls: 0 }, { x: 129, y: 45, w: 14, h: 36, cls: 0 },
    // a distant, small person
    { x: 170, y: 52, w: 8, h: 18, cls: 0 },
    // cars: two parked bumper to bumper, one alone
    { x: 70, y: 80, w: 40, h: 24, cls: 1 }, { x: 102, y: 82, w: 40, h: 24, cls: 1 }, { x: 150, y: 86, w: 38, h: 22, cls: 1 },
  ];
  // Detector confidence for each truth: the distant person and the hidden car are weak.
  const strength = [0.92, 0.85, 0.88, 0.8, 0.9, 0.78, 0.42, 0.93, 0.55, 0.9];
  const raw: Scored[] = [];
  const jit = (v: number, s: number) => v + rng.normal() * s;
  truths.forEach((t, i) => {
    const k = 3 + Math.floor(rng.next() * 3);
    for (let j = 0; j < k; j++) {
      const s = j === 0 ? 0.04 : 0.12;
      raw.push({
        x: jit(t.x, t.w * s), y: jit(t.y, t.h * s), w: t.w * (1 + rng.normal() * s), h: t.h * (1 + rng.normal() * s), cls: t.cls,
        score: Math.max(0.05, Math.min(0.99, strength[i]! - (j === 0 ? 0 : 0.1 + rng.next() * 0.25))),
      });
    }
  });
  // False alarms: a lamp post read as a person, a shadow read as a car, and low-score clutter.
  raw.push({ x: 92, y: 20, w: 6, h: 50, cls: 0, score: 0.5 }, { x: 0, y: 95, w: 30, h: 20, cls: 1, score: 0.38 });
  for (let i = 0; i < 12; i++) raw.push({ x: rng.next() * 180, y: rng.next() * 90, w: 10 + rng.next() * 25, h: 10 + rng.next() * 25, cls: rng.next() < 0.5 ? 0 : 1, score: 0.05 + rng.next() * 0.3 });
  return { width: 200, height: 120, truths, raw };
}
