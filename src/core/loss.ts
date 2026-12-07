export type LossName = 'bce' | 'mse';

/** Returns [loss, ∂loss/∂ŷ] for a single sample. */
export function lossAndGrad(name: LossName, yHat: number, y: number): [number, number] {
  if (name === 'mse') {
    const d = yHat - y;
    return [0.5 * d * d, d];
  }
  const p = Math.min(1 - 1e-12, Math.max(1e-12, yHat));
  return [-(y * Math.log(p) + (1 - y) * Math.log(1 - p)), (p - y) / (p * (1 - p))];
}
