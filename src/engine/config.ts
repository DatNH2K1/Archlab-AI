import { z } from 'zod';

/** Neural Net 2D playground config (FR-P-NN-01..05). */
export const nn2dConfigSchema = z.object({
  dataset: z.enum(['circle', 'xor', 'gauss', 'spiral']),
  numPoints: z.number().int().min(20).max(1000),
  noise: z.number().min(0).max(1),
  trainRatio: z.number().min(0.1).max(0.9),
  features: z.array(z.enum(['x1', 'x2', 'x1sq', 'x2sq', 'x1x2', 'sinx1', 'sinx2'])).min(1),
  hiddenLayers: z.array(z.number().int().min(1).max(8)).max(6),
  activation: z.enum(['relu', 'tanh', 'sigmoid', 'linear']),
  optimizer: z.enum(['sgd', 'momentum', 'adam']),
  learningRate: z.number().positive(),
  regularization: z.enum(['none', 'l1', 'l2']),
  regRate: z.number().min(0),
  batchSize: z.number().int().min(1).max(100),
  epochs: z.number().int().min(1).max(2000),
  /** Weight init: auto = He for ReLU, Xavier otherwise; small/large are deliberately bad choices for lab 3.6. */
  init: z.enum(['auto', 'small', 'large']).default('auto'),
});

export type NN2DConfig = z.infer<typeof nn2dConfigSchema>;
