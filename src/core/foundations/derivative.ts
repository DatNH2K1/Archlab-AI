/**
 * A 1D function with a shallow local minimum on the right and the global minimum on the left, so the starting point
 * decides where gradient descent ends up: f(x) = x⁴/4 − 1.2x² + 0.4x.
 */
export const f = (x: number) => x ** 4 / 4 - 1.2 * x * x + 0.4 * x;
export const df = (x: number) => x ** 3 - 2.4 * x + 0.4;
export const DOMAIN: [number, number] = [-2.5, 2.5];
/** |f'(x)| below this counts as having reached a flat point. */
export const GRAD_TOL = 0.01;

/** Global minimum value, found once on a fine grid plus a few Newton steps. */
export const F_MIN = (() => {
  let best = DOMAIN[0];
  for (let x = DOMAIN[0]; x <= DOMAIN[1]; x += 0.001) if (f(x) < f(best)) best = x;
  for (let i = 0; i < 20; i++) best -= df(best) / (3 * best * best - 2.4);
  return f(best);
})();

export type Descent1D = { xs: number[]; converged: number | null; diverged: boolean };

/** Gradient descent x ← x − η·f'(x) from x0, stopping early once |f'(x)| < GRAD_TOL. */
export function descend1D(x0: number, lr: number, steps: number): Descent1D {
  const xs = [x0];
  let x = x0;
  for (let t = 1; t <= steps; t++) {
    if (Math.abs(df(x)) < GRAD_TOL) return { xs, converged: t - 1, diverged: false };
    x -= lr * df(x);
    if (!Number.isFinite(x) || Math.abs(x) > 50) return { xs, converged: null, diverged: true };
    xs.push(x);
  }
  return { xs, converged: Math.abs(df(x)) < GRAD_TOL ? steps : null, diverged: false };
}
