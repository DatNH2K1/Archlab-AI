import { describe, expect, it } from 'vitest';
import { attention, entropy, softmax } from './attention';
import { bpeTokens, byteTokens, charTokens, showBytes, trainBPE, wordTokens } from './text';

describe('tokenizers', () => {
  it('char, word and byte tokens', () => {
    expect(charTokens('ăn')).toEqual(['ă', 'n']);
    expect(wordTokens('Hi, you!')).toEqual(['Hi', ',', ' ', 'you', '!']);
    expect(byteTokens('ế').length).toBe(3);
    expect(showBytes([0xe1])).toBe('⟨e1⟩');
  });

  it('BPE merges the most frequent pair first and round-trips the text', () => {
    const bpe = trainBPE('aaab aaab aaab', 1);
    expect(bpe.vocab.get(256)).toEqual([97, 97]);
    const text = 'the cat sat on the mat, ếch';
    const big = trainBPE('the cat sat on the mat the cat', 30);
    // Tokens may split a UTF-8 character (shown as hex), but their bytes always rebuild the text.
    const bytes = bpeTokens(text, big).flatMap((t) => big.vocab.get(t.id)!);
    expect(new TextDecoder().decode(new Uint8Array(bytes))).toBe(text);
    expect(bpeTokens(text, big).length).toBeLessThan(byteTokens(text).length);
  });
});

describe('attention', () => {
  it('softmax sums to 1 and rows of attention are distributions', () => {
    expect(softmax([1, 2, 3]).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    const X = [[1, 0], [0, 1], [1, 1]];
    const I = [[1, 0], [0, 1]];
    const { weights } = attention(X, I, I, I, { scale: true, temperature: 1, causal: true });
    for (const w of weights) expect(w.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(weights[0]).toEqual([1, 0, 0]);
  });

  it('lower temperature lowers entropy', () => {
    const X = [[1, 0], [0, 1], [1, 1]];
    const I = [[1, 0], [0, 1]];
    const e = (temperature: number) => entropy(attention(X, I, I, I, { scale: false, temperature, causal: false }).weights[2]!);
    expect(e(0.2)).toBeLessThan(e(5));
  });
});
