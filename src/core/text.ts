/** Tokenizers for the tokenization lab: characters, words, UTF-8 bytes and byte-level BPE. */

export type Token = { text: string; id: number };

const enc = new TextEncoder();
const dec = new TextDecoder('utf-8', { fatal: false });

/** Splits on Unicode letters/digits runs and keeps each punctuation mark and space run as its own token. */
export const wordTokens = (s: string) => s.match(/[\p{L}\p{N}]+|\s+|[^\p{L}\p{N}\s]/gu) ?? [];

export const charTokens = (s: string) => [...s];

/** Shows a byte sequence: valid UTF-8 as text, a partial character as hex, e.g. ⟨e1⟩. */
export function showBytes(bytes: number[]) {
  const s = dec.decode(new Uint8Array(bytes));
  return s.includes('�') ? bytes.map((b) => (b < 128 ? String.fromCharCode(b) : `⟨${b.toString(16)}⟩`)).join('') : s;
}

/**
 * Byte-level BPE (as in GPT-2): start from UTF-8 bytes, then repeatedly merge the most frequent adjacent pair in the
 * training corpus. Merges never cross a word boundary (the corpus is pre-split into words, each keeping its leading space).
 */
export function trainBPE(corpus: string, merges: number) {
  const words = new Map<string, number>();
  for (const w of corpus.match(/ ?[\p{L}\p{N}]+| ?[^\p{L}\p{N}\s]+|\s+/gu) ?? []) words.set(w, (words.get(w) ?? 0) + 1);
  let seqs = [...words].map(([w, count]) => ({ ids: [...enc.encode(w)], count }));
  const vocab = new Map<number, number[]>(Array.from({ length: 256 }, (_, i) => [i, [i]]));
  const rules: [number, number, number][] = [];
  for (let m = 0; m < merges; m++) {
    const pairs = new Map<string, number>();
    for (const { ids, count } of seqs) for (let i = 0; i + 1 < ids.length; i++) {
      const k = `${ids[i]},${ids[i + 1]}`;
      pairs.set(k, (pairs.get(k) ?? 0) + count);
    }
    let best = '', bestCount = 1;
    // Ties broken by key so training is deterministic.
    for (const [k, c] of pairs) if (c > bestCount || (c === bestCount && best && k < best)) { best = k; bestCount = c; }
    if (!best) break;
    const [a, b] = best.split(',').map(Number) as [number, number];
    const id = 256 + m;
    vocab.set(id, [...vocab.get(a)!, ...vocab.get(b)!]);
    rules.push([a, b, id]);
    seqs = seqs.map(({ ids, count }) => ({ ids: mergePair(ids, a, b, id), count }));
  }
  return { rules, vocab };
}

function mergePair(ids: number[], a: number, b: number, id: number) {
  const out: number[] = [];
  for (let i = 0; i < ids.length; i++) {
    if (ids[i] === a && ids[i + 1] === b) { out.push(id); i++; } else out.push(ids[i]!);
  }
  return out;
}

/** Encodes text with trained BPE rules, applied in training order within each word. */
export function bpeTokens(text: string, bpe: ReturnType<typeof trainBPE>): Token[] {
  const out: Token[] = [];
  for (const w of text.match(/ ?[\p{L}\p{N}]+| ?[^\p{L}\p{N}\s]+|\s+/gu) ?? []) {
    let ids = [...enc.encode(w)];
    for (const [a, b, id] of bpe.rules) ids = mergePair(ids, a, b, id);
    for (const id of ids) out.push({ id, text: showBytes(bpe.vocab.get(id)!) });
  }
  return out;
}

export const byteTokens = (s: string): Token[] => [...enc.encode(s)].map((b) => ({ id: b, text: showBytes([b]) }));
