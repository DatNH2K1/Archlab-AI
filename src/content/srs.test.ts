import { describe, expect, it } from 'vitest';
import { BOX_DAYS, boxCounts, dueCards, MAX_BOX, review } from './srs';

const DAY = 24 * 60 * 60 * 1000;

describe('spaced repetition', () => {
  it('moves a known card up one box and schedules it by that box', () => {
    const s1 = review(undefined, true, 0);
    expect(s1).toEqual({ box: 1, due: BOX_DAYS[1] * DAY });
    const s2 = review(s1, true, s1.due);
    expect(s2.box).toBe(2);
    expect(s2.due).toBe(s1.due + BOX_DAYS[2] * DAY);
  });

  it('caps at the last box and resets a forgotten card to box 0, due within minutes', () => {
    expect(review({ box: MAX_BOX, due: 0 }, true, 0).box).toBe(MAX_BOX);
    const s = review({ box: 4, due: 0 }, false, 1000);
    expect(s.box).toBe(0);
    expect(s.due - 1000).toBeLessThan(DAY);
  });

  it('lists due cards oldest first, then a limited number of new cards', () => {
    const deck = { a: { box: 1, due: 50 }, b: { box: 2, due: 10 }, c: { box: 3, due: 500 } };
    expect(dueCards(['a', 'b', 'c', 'd', 'e', 'f'], deck, 100, 2)).toEqual(['b', 'a', 'd', 'e']);
    expect(boxCounts(deck)).toEqual([0, 1, 1, 1, 0, 0]);
  });
});
