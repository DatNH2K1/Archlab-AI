import type { FinalMetrics } from '@/engine/train';
import type { Challenge, LabDefinition } from './schema';

export function passes(c: Challenge, m: FinalMetrics): boolean {
  const v = m[c.metric];
  return c.op === '>=' ? v >= c.value : v <= c.value;
}

/** Stars earned: star n only counts once stars 1..n-1 are earned. */
export function scoreStars(lab: Pick<LabDefinition, 'stars'>, m: FinalMetrics): number {
  let stars = 0;
  for (const tier of lab.stars) {
    if (!tier.every((c) => passes(c, m))) break;
    stars++;
  }
  return stars;
}
