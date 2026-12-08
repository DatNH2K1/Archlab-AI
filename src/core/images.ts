/** Grayscale images as row-major arrays, and the convolution / pooling used in chapter 6. */
export type Gray = { w: number; h: number; data: Float32Array };

const make = (w: number, h: number, f: (x: number, y: number) => number): Gray => {
  const data = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = f(x, y);
  return { w, h, data };
};

/** A 16×16 hand-drawn "7" with soft anti-aliased strokes, values 0..255 like a real image file. */
export function sampleDigit(): Gray {
  const segs: [number, number, number, number][] = [[3, 3, 12, 3], [12, 3, 6, 13]];
  return make(16, 16, (x, y) => {
    const d = Math.min(...segs.map(([x1, y1, x2, y2]) => {
      const vx = x2 - x1, vy = y2 - y1;
      const t = Math.max(0, Math.min(1, ((x - x1) * vx + (y - y1) * vy) / (vx * vx + vy * vy)));
      return Math.hypot(x - (x1 + t * vx), y - (y1 + t * vy));
    }));
    return Math.round(255 * Math.max(0, Math.min(1, 1.6 - d)));
  });
}

/**
 * 32×32 test scene for edge detection: a bright square (vertical and horizontal edges) on a dark background.
 * Returns masks of the pixels next to vertical and horizontal edges, used to score a kernel.
 */
export function edgeScene() {
  const inside = (x: number, y: number) => x >= 8 && x < 24 && y >= 8 && y < 24;
  const img = make(32, 32, (x, y) => (inside(x, y) ? 1 : 0));
  const vertical = make(32, 32, (x, y) => ((x === 7 || x === 8 || x === 23 || x === 24) && y >= 10 && y < 22 ? 1 : 0));
  const horizontal = make(32, 32, (x, y) => ((y === 7 || y === 8 || y === 23 || y === 24) && x >= 10 && x < 22 ? 1 : 0));
  return { img, vertical, horizontal };
}

/** 2D cross-correlation (what deep-learning libraries call convolution) with zero padding, same output size. */
export function convolve(img: Gray, kernel: number[], k = 3): Gray {
  const r = Math.floor(k / 2);
  return make(img.w, img.h, (x, y) => {
    let s = 0;
    for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) {
      const xx = x + i - r, yy = y + j - r;
      if (xx >= 0 && yy >= 0 && xx < img.w && yy < img.h) s += kernel[j * k + i]! * img.data[yy * img.w + xx]!;
    }
    return s;
  });
}

/** 2×2 max pooling with stride 2. */
export function maxPool(img: Gray): Gray {
  return make(Math.floor(img.w / 2), Math.floor(img.h / 2), (x, y) =>
    Math.max(img.data[2 * y * img.w + 2 * x]!, img.data[2 * y * img.w + 2 * x + 1]!, img.data[(2 * y + 1) * img.w + 2 * x]!, img.data[(2 * y + 1) * img.w + 2 * x + 1]!));
}

/** Mean |response| on the masked pixels. */
export const meanAbsOn = (img: Gray, mask: Gray) => {
  let s = 0, n = 0;
  mask.data.forEach((m, i) => { if (m) { s += Math.abs(img.data[i]!); n++; } });
  return n ? s / n : 0;
};

export const stats = (data: Float32Array) => {
  let s = 0, mx = -Infinity, mn = Infinity;
  for (const v of data) { s += v; mx = Math.max(mx, v); mn = Math.min(mn, v); }
  const mean = s / data.length;
  let v2 = 0;
  for (const v of data) v2 += (v - mean) ** 2;
  return { mean, std: Math.sqrt(v2 / data.length), min: mn, max: mx };
};
