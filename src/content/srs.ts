/**
 * Spaced repetition for flashcards (FR-R-03), Leitner style: a card moves up one box when recalled and back to
 * box 0 when forgotten; each box waits longer before the card is due again.
 */

/** Days to wait before a card in box i is due. */
export const BOX_DAYS = [0, 1, 3, 7, 14, 30] as const;
export const MAX_BOX = BOX_DAYS.length - 1;
const DAY = 24 * 60 * 60 * 1000;

export type CardState = { box: number; due: number };
export type Deck = Record<string, CardState>;

/** New state of a card after a review at time `now`. */
export function review(state: CardState | undefined, knew: boolean, now: number): CardState {
  const box = knew ? Math.min(MAX_BOX, (state?.box ?? 0) + 1) : 0;
  // A forgotten card comes back in the same session, a few minutes later.
  return { box, due: knew ? now + BOX_DAYS[box]! * DAY : now + 5 * 60 * 1000 };
}

/** Cards due at `now`: those seen before and due, then up to `newLimit` never-seen cards, in the given order. */
export function dueCards(keys: readonly string[], deck: Deck, now: number, newLimit = 20) {
  const seen = keys.filter((k) => deck[k] && deck[k].due <= now).sort((a, b) => deck[a]!.due - deck[b]!.due);
  const fresh = keys.filter((k) => !deck[k]).slice(0, newLimit);
  return [...seen, ...fresh];
}

/** Count of cards per box; never-seen cards are not counted. */
export function boxCounts(deck: Deck) {
  const counts = new Array(BOX_DAYS.length).fill(0) as number[];
  for (const s of Object.values(deck)) counts[s.box]!++;
  return counts;
}
