import type { Rng } from './random';

/** A tiny synthetic clip: a ball moving over a textured, noisy background, with its true mask per frame. */
export type Clip = { w: number; h: number; frames: Float32Array[]; masks: Uint8Array[]; background: Float32Array };

export function ballClip(rng: Rng, { w = 48, h = 32, n = 30, radius = 4, noise = 10 } = {}): Clip {
  const background = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    // Soft gradient plus fixed texture (a "wall" the camera sees every frame).
    background[y * w + x] = 60 + 50 * (x / w) + 25 * Math.sin(x * 0.9) * Math.cos(y * 0.7);
  }
  const frames: Float32Array[] = [], masks: Uint8Array[] = [];
  for (let t = 0; t < n; t++) {
    const cx = 6 + t * 1.2, cy = 8 + 16 * Math.abs(Math.sin(t / 6));
    const f = new Float32Array(w * h), m = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) {
      const x = i % w, y = Math.floor(i / w);
      const inside = (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius;
      m[i] = inside ? 1 : 0;
      f[i] = (inside ? 230 : background[i]!) + noise * rng.normal();
    }
    frames.push(f); masks.push(m);
  }
  return { w, h, frames, masks, background };
}

/** 3×3 box blur with edge clamping. */
export function boxBlur(img: Float32Array, w: number, h: number) {
  const out = new Float32Array(img.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      s += img[Math.min(h - 1, Math.max(0, y + dy)) * w + Math.min(w - 1, Math.max(0, x + dx))]!;
    }
    out[y * w + x] = s / 9;
  }
  return out;
}

/** Per-pixel median over frames: an estimate of the static background. */
export function medianFrame(frames: Float32Array[]) {
  const out = new Float32Array(frames[0]!.length);
  const col = new Float32Array(frames.length);
  for (let i = 0; i < out.length; i++) {
    frames.forEach((f, t) => { col[t] = f[i]!; });
    col.sort();
    out[i] = col[Math.floor(col.length / 2)]!;
  }
  return out;
}

export const absDiff = (a: Float32Array, b: Float32Array) => Float32Array.from(a, (v, i) => Math.abs(v - b[i]!));

export const threshold = (img: Float32Array, t: number) => Uint8Array.from(img, (v) => (v > t ? 1 : 0));

/** Intersection over union of two binary masks (1 when both are empty). */
export function maskIou(a: Uint8Array, b: Uint8Array) {
  let inter = 0, union = 0;
  a.forEach((v, i) => { if (v && b[i]) inter++; if (v || b[i]) union++; });
  return union ? inter / union : 1;
}
