import { describe, expect, it } from 'vitest';
import { runBowSentiment, wordErrorRate } from './transformers';

describe('word error rate', () => {
  it('counts substitutions, deletions and insertions per reference word', () => {
    expect(wordErrorRate('the cat sat', 'the cat sat', true)).toBe(0);
    expect(wordErrorRate('the cat sat', 'the bat sat', true)).toBeCloseTo(1 / 3);
    expect(wordErrorRate('the cat sat', 'the sat', true)).toBeCloseTo(1 / 3);
    expect(wordErrorRate('the cat sat', 'oh the cat sat down', true)).toBeCloseTo(2 / 3);
  });

  it('normalization ignores case and punctuation', () => {
    expect(wordErrorRate('The dog.', 'the dog', false)).toBe(1);
    expect(wordErrorRate('The dog.', 'the dog', true)).toBe(0);
  });
});

describe('bag-of-words sentiment baseline', () => {
  // Lab 9.5 relies on the from-scratch model missing the 2nd star, so the pretrained Transformer is needed.
  it('stays below 0.85 on the tricky test reviews', () => {
    const acc = runBowSentiment().metrics.test_accuracy;
    expect(acc).toBeLessThan(0.85);
    expect(acc).toBeGreaterThan(0.4);
  });
});
