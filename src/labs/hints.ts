import type { MetricLab } from './schema';

/** Config keys that hold the learner's own answers (quiz picks, predictions): hints never reveal them. */
const ANSWER_KEYS = ['answers', 'predictions', 'picks', 'guess'];

export type Move = { key: string; kind: 'up' | 'down' | 'on' | 'off' | 'change' };

/**
 * Tiered hints (FR-L-05), derived from how the model solution differs from the starting config:
 * hint 1 names the settings to look at, hint 2 says which way to move each, then the solution itself.
 */
export function labHints(lab: Pick<MetricLab, 'initialConfig' | 'solution' | 'locked'>) {
  const start = lab.initialConfig as Record<string, unknown>, sol = lab.solution as Record<string, unknown>;
  const changed = Object.keys(sol).filter((k) => !lab.locked.includes(k as never) && JSON.stringify(sol[k]) !== JSON.stringify(start[k]));
  const moves: Move[] = changed.filter((k) => !ANSWER_KEYS.includes(k)).map((key) => {
    const a = start[key], b = sol[key];
    if (typeof a === 'number' && typeof b === 'number') return { key, kind: b > a ? 'up' : 'down' };
    if (typeof a === 'boolean') return { key, kind: b ? 'on' : 'off' };
    return { key, kind: 'change' };
  });
  return { moves, hasAnswers: changed.some((k) => ANSWER_KEYS.includes(k)) };
}
