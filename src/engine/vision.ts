import { z } from 'zod';
import { convolve, edgeScene, type Gray, maxPool, meanAbsOn, sampleDigit, stats } from '@/core/images';

// ---------------------------------------------------------------- 6.1 pixels

export const pixelsConfigSchema = z.object({
  invert: z.boolean(),
  normalization: z.enum(['none', 'divide255', 'standardize']),
});
export type PixelsConfig = z.infer<typeof pixelsConfigSchema>;
export type PixelsMetrics = { max_value: number; abs_mean: number; std_dev: number };

export function runPixels(cfg: PixelsConfig) {
  const raw = sampleDigit();
  const data = Float32Array.from(raw.data, (v) => (cfg.invert ? 255 - v : v));
  const s = stats(data);
  const out = Float32Array.from(data, (v) => (cfg.normalization === 'divide255' ? v / 255 : cfg.normalization === 'standardize' ? (v - s.mean) / (s.std || 1) : v));
  const o = stats(out);
  const metrics: PixelsMetrics = { max_value: o.max, abs_mean: Math.abs(o.mean), std_dev: o.std };
  return { img: { ...raw, data: out } as Gray, metrics };
}

// ---------------------------------------------------------------- 6.2 convolution

export const convolveConfigSchema = z.object({
  kernel: z.array(z.number().min(-4).max(4)).length(9),
  pool: z.boolean(),
});
export type ConvolveConfig = z.infer<typeof convolveConfigSchema>;
export type ConvolveMetrics = { selectivity: number; kernel_sum: number };

export function runConvolve(cfg: ConvolveConfig) {
  const scene = edgeScene();
  const out = convolve(scene.img, cfg.kernel);
  const v = meanAbsOn(out, scene.vertical);
  const h = meanAbsOn(out, scene.horizontal);
  const metrics: ConvolveMetrics = {
    // Vertical-edge response over horizontal-edge response; capped so a perfect filter shows a finite number.
    selectivity: Math.min(100, v / Math.max(h, 0.01)),
    kernel_sum: Math.abs(cfg.kernel.reduce((a, b) => a + b, 0)),
  };
  return { img: scene.img, out, pooled: cfg.pool ? maxPool(out.data.some((x) => x < 0) ? { ...out, data: out.data.map(Math.abs) } : out) : null, metrics, v, h };
}

// ---------------------------------------------------------------- 6.3–6.5 CNN (trained in the browser with TF.js)

export const cnnConfigSchema = z.object({
  dataset: z.enum(['mnist', 'fashion']),
  trainSize: z.number().int().min(500).max(20000),
  /** Filters in the two conv blocks (conv 3×3 + max-pool); 0 skips the block. Both 0 = a plain dense network. */
  filters1: z.number().int().min(0).max(64),
  filters2: z.number().int().min(0).max(64),
  dense: z.number().int().min(0).max(256),
  dropout: z.number().min(0).max(0.7),
  augment: z.boolean(),
  epochs: z.number().int().min(1).max(20),
  learningRate: z.number().positive(),
});
export type CnnConfig = z.infer<typeof cnnConfigSchema>;
export type CnnMetrics = { test_accuracy: number; params: number; mistakes_found: number };

/** Layer shapes and parameter count of the network a config builds (valid 3×3 convs, 2×2 pools). */
export function cnnShape(cfg: Pick<CnnConfig, 'filters1' | 'filters2' | 'dense'>) {
  let side = 28, ch = 1, params = 0;
  const layers: { name: string; shape: string; params: number }[] = [];
  for (const f of [cfg.filters1, cfg.filters2]) {
    if (!f) continue;
    const p = 9 * ch * f + f;
    side -= 2;
    layers.push({ name: 'conv 3×3', shape: `${side}×${side}×${f}`, params: p });
    side = Math.floor(side / 2);
    layers.push({ name: 'max-pool 2×2', shape: `${side}×${side}×${f}`, params: 0 });
    params += p;
    ch = f;
  }
  let flat = side * side * ch;
  if (cfg.dense) {
    const p = flat * cfg.dense + cfg.dense;
    layers.push({ name: 'dense', shape: String(cfg.dense), params: p });
    params += p;
    flat = cfg.dense;
  }
  const out = flat * 10 + 10;
  layers.push({ name: 'softmax', shape: '10', params: out });
  return { layers, params: params + out };
}

/**
 * Metrics known without training. Accuracy needs a real TF.js run in the browser, so the balance tests check
 * only the static parts of CNN labs (see labs.test.ts).
 */
export const cnnStaticMetrics = (cfg: CnnConfig) => ({ params: cnnShape(cfg).params });
