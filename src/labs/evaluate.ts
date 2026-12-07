import type { Challenge } from './schema';

export type Metrics = Partial<Record<Challenge['metric'], number>>;

export function passes(c: Challenge, m: Metrics): boolean {
  const v = m[c.metric];
  if (v === undefined || Number.isNaN(v)) return false;
  return c.op === '>=' ? v >= c.value : v <= c.value;
}

/** Stars earned: star n only counts once stars 1..n-1 are earned. */
export function scoreStars(lab: { stars: Challenge[][] }, m: Metrics): number {
  let stars = 0;
  for (const tier of lab.stars) {
    if (!tier.every((c) => passes(c, m))) break;
    stars++;
  }
  return stars;
}
