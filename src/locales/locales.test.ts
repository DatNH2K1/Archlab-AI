import { describe, expect, it } from 'vitest';
import en from './en.json';
import vi from './vi.json';

type Tree = { [k: string]: string | Tree };

function flatten(tree: Tree, prefix = ''): Map<string, string> {
  const out = new Map<string, string>();
  for (const [k, v] of Object.entries(tree)) {
    const key = prefix ? `${prefix}.${k}` : k;
    if (typeof v === 'string') out.set(key, v);
    else for (const [kk, vv] of flatten(v, key)) out.set(kk, vv);
  }
  return out;
}

/** Top-level ICU argument names, e.g. "{count, plural, ...}" -> count. */
const placeholders = (s: string) => new Set([...s.replace(/\$[^$]+\$/g, '').matchAll(/\{(\w+)/g)].map((m) => m[1]).filter((n) => !['one', 'other'].includes(n!)));

const viMap = flatten(vi as Tree);
const enMap = flatten(en as Tree);

describe('locales', () => {
  it('vi and en have the same keys', () => {
    expect([...viMap.keys()].sort()).toEqual([...enMap.keys()].sort());
  });

  it('no empty strings', () => {
    for (const [k, v] of [...viMap, ...enMap]) expect(v.trim(), k).not.toBe('');
  });

  it('placeholders match between vi and en', () => {
    for (const [k, v] of viMap) expect(placeholders(v), k).toEqual(placeholders(enMap.get(k) ?? ''));
  });

  // English UI words that have a Vietnamese translation. Proper names (ReLU, Adam, XOR, LSTM...)
  // and the English-term tooltips under `*.terms.*` are allowed.
  const untranslated = /^(train|pause|reset|epoch|epochs|accuracy|test loss|train loss|learning rate|activation|optimizer|regularization|batch size|playground|generative|reinforcement|linear|none|dataset|output|features?|explanation|challenge)$/i;

  // English words that should not appear inside Vietnamese sentences.
  const englishWords = /\b(playground|lab|explanation|challenge)\b/i;

  it('vi sentences do not embed common English UI words', () => {
    for (const [k, v] of viMap) {
      if (k.includes('.terms.') || k.startsWith('Spike.')) continue;
      expect(englishWords.test(v), `${k} = "${v}"`).toBe(false);
    }
  });

  it('vi does not reuse common English UI labels', () => {
    for (const [k, v] of viMap) {
      if (k.includes('.terms.')) continue;
      expect(untranslated.test(v.trim()), `${k} = "${v}"`).toBe(false);
    }
  });
});

describe('formulas', () => {
  it('every $…$ formula in vi and en parses with KaTeX and dollars are balanced', async () => {
    const katex = (await import('katex')).default;
    for (const [k, v] of [...viMap, ...enMap]) {
      expect((v.match(/\$/g) ?? []).length % 2, k).toBe(0);
      for (const m of v.matchAll(/\$\$?([^$]+)\$\$?/g)) expect(() => katex.renderToString(m[1]!, { throwOnError: true }), `${k}: ${m[1]}`).not.toThrow();
    }
  });
});
