import type { Challenge } from './schema';

type RunLike = { id: string; config: Record<string, unknown>; metrics: Record<string, number>; stars: number };

/** Config keys whose value differs between the runs: the columns worth showing when comparing them. */
export function varyingKeys(configs: Record<string, unknown>[]): string[] {
  const keys = new Set(configs.flatMap((c) => Object.keys(c)));
  return [...keys].filter((k) => new Set(configs.map((c) => JSON.stringify(c[k]))).size > 1);
}

/**
 * The lab's deciding metric: the first condition of its hardest star. Runs are ranked by stars, then by that metric
 * in the direction the challenge wants (≥ → higher is better).
 */
export const keyChallenge = (lab: { stars: Challenge[][] }) => lab.stars.at(-1)![0]!;

/**
 * Best run: most stars, then the challenge metrics from the hardest star down, each in the direction the challenge
 * wants. Undefined when no run is strictly better than the others (e.g. all tied), so a tie is never called "best".
 */
/** Loss and error metrics outside the challenge still break ties: lower is better. */
const lowerIsBetter = ['final_loss', 'test_loss', 'train_loss', 'test_mse', 'mae', 'mase', 'matrix_error', 'guess_error'] as const;

export function bestRun<R extends RunLike>(lab: { stars: Challenge[][] }, runs: R[]): R | undefined {
  const fromLab = lab.stars.flat().reverse();
  const extra = lowerIsBetter.filter((m) => !fromLab.some((c) => c.metric === m)).map((metric) => ({ metric, op: '<=' as const }));
  const order = [...new Map([...fromLab, ...extra].map((c) => [c.metric, c])).values()];
  const key = (r: R) => [r.stars, ...order.map((c) => {
    const v = r.metrics[c.metric];
    return v === undefined || Number.isNaN(v) ? -Infinity : c.op === '>=' ? v : -v;
  })];
  const cmp = (a: R, b: R) => {
    const ka = key(a), kb = key(b);
    for (let i = 0; i < ka.length; i++) if (ka[i] !== kb[i]) return ka[i]! > kb[i]! ? 1 : -1;
    return 0;
  };
  const sorted = [...runs].sort((a, b) => cmp(b, a));
  return sorted.length && (sorted.length === 1 || cmp(sorted[0]!, sorted[1]!) > 0) ? sorted[0] : undefined;
}
