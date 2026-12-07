/** 2D loss surfaces and optimizers for the gradient-descent labs (no model, just a function of two weights). */
export type SurfaceName = 'bowl' | 'ravine' | 'rosenbrock';
export type DescentOptimizer = 'gd' | 'momentum' | 'adam';

type Surface = { f: (x: number, y: number) => number; grad: (x: number, y: number) => [number, number]; start: [number, number]; min: [number, number]; range: [number, number, number, number] };

export const surfaces: Record<SurfaceName, Surface> = {
  // Round bowl: the simple case for learning-rate intuition.
  bowl: { f: (x, y) => x * x + y * y, grad: (x, y) => [2 * x, 2 * y], start: [-3.5, 2.5], min: [0, 0], range: [-4, 4, -4, 4] },
  // Stretched bowl: steep in y, flat in x; plain GD zig-zags.
  ravine: { f: (x, y) => 0.1 * x * x + 2 * y * y, grad: (x, y) => [0.2 * x, 4 * y], start: [-3.5, 1.5], min: [0, 0], range: [-4, 4, -2, 2] },
  // Rosenbrock: a curved banana-shaped valley, minimum at (1, 1).
  rosenbrock: {
    f: (x, y) => (1 - x) ** 2 + 10 * (y - x * x) ** 2,
    grad: (x, y) => [-2 * (1 - x) - 40 * x * (y - x * x), 20 * (y - x * x)],
    start: [-1.5, 2],
    min: [1, 1],
    range: [-2, 2, -1, 3],
  },
};

export type DescentConfig = { surface: SurfaceName; optimizer: DescentOptimizer; learningRate: number; steps: number };
export type DescentRun = { path: [number, number][]; losses: number[]; converged: number | null; diverged: boolean };

/** Loss below this counts as converged. */
export const TOLERANCE = 1e-3;

export function runDescent(cfg: DescentConfig): DescentRun {
  const s = surfaces[cfg.surface];
  let [x, y] = s.start;
  const path: [number, number][] = [[x, y]];
  const losses = [s.f(x, y)];
  let vx = 0, vy = 0, mx = 0, my = 0, ux = 0, uy = 0;
  let converged: number | null = null;
  let diverged = false;
  for (let t = 1; t <= cfg.steps; t++) {
    const [gx, gy] = s.grad(x, y);
    if (cfg.optimizer === 'gd') {
      x -= cfg.learningRate * gx;
      y -= cfg.learningRate * gy;
    } else if (cfg.optimizer === 'momentum') {
      vx = 0.9 * vx + gx;
      vy = 0.9 * vy + gy;
      x -= cfg.learningRate * vx;
      y -= cfg.learningRate * vy;
    } else {
      mx = 0.9 * mx + 0.1 * gx;
      my = 0.9 * my + 0.1 * gy;
      ux = 0.999 * ux + 0.001 * gx * gx;
      uy = 0.999 * uy + 0.001 * gy * gy;
      const c1 = 1 - 0.9 ** t, c2 = 1 - 0.999 ** t;
      x -= (cfg.learningRate * (mx / c1)) / (Math.sqrt(ux / c2) + 1e-8);
      y -= (cfg.learningRate * (my / c1)) / (Math.sqrt(uy / c2) + 1e-8);
    }
    const l = s.f(x, y);
    if (!Number.isFinite(l) || l > 1e6) {
      diverged = true;
      break;
    }
    path.push([x, y]);
    losses.push(l);
    if (converged === null && l <= TOLERANCE) converged = t;
  }
  return { path, losses, converged, diverged };
}
