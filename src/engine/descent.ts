import { z } from 'zod';
import { runDescent } from '@/core/descent';

export const descentConfigSchema = z.object({
  surface: z.enum(['bowl', 'ravine', 'rosenbrock']),
  optimizer: z.enum(['gd', 'momentum', 'adam']),
  learningRate: z.number().positive(),
  steps: z.number().int().min(1).max(2000),
});
export type DescentLabConfig = z.infer<typeof descentConfigSchema>;
/** converge_steps is Infinity when the loss never reached the tolerance. */
export type DescentMetrics = { final_loss: number; converge_steps: number };

export function descentMetrics(cfg: DescentLabConfig): DescentMetrics {
  const r = runDescent(cfg);
  return { final_loss: r.diverged ? Infinity : r.losses.at(-1)!, converge_steps: r.converged ?? Infinity };
}
