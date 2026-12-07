import { z } from 'zod';
import { createRng } from '@/core/random';
import { fitPoly, generate1D, mse, r2, split1D, type XY } from '@/core/regression';

/** 1D regression playground: fit a line by hand (manual) or a ridge polynomial by least squares (fit). */
export const regressionConfigSchema = z.object({
  dataset: z.enum(['linear', 'quadratic', 'sine']),
  numPoints: z.number().int().min(6).max(200),
  noise: z.number().min(0).max(1),
  trainRatio: z.number().min(0.1).max(0.9),
  mode: z.enum(['manual', 'fit']),
  w: z.number().min(-3).max(3),
  b: z.number().min(-3).max(3),
  degree: z.number().int().min(1).max(15),
  lambda: z.number().min(0),
});
export type RegressionConfig = z.infer<typeof regressionConfigSchema>;
export type RegressionMetrics = { train_mse: number; test_mse: number; test_r2: number; degree: number };

export function regressionData(cfg: RegressionConfig, seed: number): { train: XY[]; test: XY[] } {
  const rng = createRng(seed);
  return split1D(generate1D(cfg.dataset, cfg.numPoints, cfg.noise, rng), cfg.trainRatio, rng);
}

export function runRegression(cfg: RegressionConfig, seed: number) {
  const { train, test } = regressionData(cfg, seed);
  const coef = cfg.mode === 'manual' ? [cfg.b, cfg.w] : fitPoly(train, cfg.degree, cfg.lambda);
  const degree = cfg.mode === 'manual' ? 1 : cfg.degree;
  const metrics: RegressionMetrics = { train_mse: mse(coef, train), test_mse: mse(coef, test), test_r2: r2(coef, test), degree };
  return { train, test, coef, metrics };
}

/** Train and test MSE for every degree 1..maxDegree at the current λ: the bias–variance picture. */
export function complexityCurve(cfg: RegressionConfig, seed: number, maxDegree = 15) {
  const { train, test } = regressionData(cfg, seed);
  return Array.from({ length: maxDegree }, (_, i) => {
    const c = fitPoly(train, i + 1, cfg.lambda);
    return { degree: i + 1, train: mse(c, train), test: mse(c, test) };
  });
}
