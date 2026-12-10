import { z } from 'zod';

/**
 * Lab 10.9: retrieval for retrieval-augmented generation. A short handbook is split into chunks; each question
 * retrieves the top chunks by keyword (BM25) or embedding similarity. A question counts as answered when the retrieved
 * context contains the fact and fits the context budget a small LLM can read.
 */

export const EMBED_MODEL = 'Xenova/all-MiniLM-L6-v2';
export const CONTEXT_BUDGET = 450;

/** An original, fictional handbook. */
export const handbook = [
  'Welcome to the Riverside Community Library, a volunteer-run library on Mill Street.',
  'The library opens at 9 am and closes at 6 pm from Tuesday to Saturday.',
  'On Sundays the doors open at noon and close at 4 pm, and on Mondays the library is closed.',
  'Anyone who lives in the district can get a membership card for free.',
  'Bring a document that shows your home address when you sign up at the front desk.',
  'Members can borrow up to six items at the same time.',
  'Books are lent for three weeks, while films and music are lent for one week.',
  'You can extend a loan twice online, unless another member has reserved the item.',
  'Items returned late cost twenty cents per day, up to a maximum of five euros per item.',
  'If you lose a book, you pay the cost of a new copy plus a two euro handling fee.',
  'The reading room on the first floor is a quiet zone, so phone calls are not allowed there.',
  'Group study rooms can be booked for up to two hours a day at the front desk.',
  'Wi-Fi is free for everyone; the network is called Riverside-Guest and needs no password.',
  'Printing costs ten cents per black and white page and fifty cents per colour page.',
  'Children under eight must be accompanied by an adult at all times.',
  'Story time for young children takes place every Wednesday at 10 am in the children\'s corner.',
  'The repair café meets on the last Saturday of each month, when volunteers fix lamps, toasters and bicycles.',
  'Visitors may bring water bottles, but food is only allowed in the garden café.',
  'Dogs are not allowed inside, except for assistance dogs.',
  'Lost property is kept at the front desk for one month and then donated to charity.',
  'Volunteers who help at least four hours a week receive a free printing allowance of fifty pages per month.',
  'The library is fully accessible, with a lift next to the main entrance.',
  'Bicycle parking is behind the building, next to the garden café.',
  'To donate books, bring them on Thursday afternoons; we do not accept textbooks older than ten years.',
];

export type RagQuestion = { q: string; fact: string };
/** Questions use different words from the handbook on purpose: keyword search alone struggles with some of them. */
export const ragQuestions: RagQuestion[] = [
  { q: 'Can I bring my puppy along when I visit?', fact: 'Dogs are not allowed inside' },
  { q: 'What time does the building shut on the weekend day of rest?', fact: 'close at 4 pm' },
  { q: 'How much is the penalty if I keep a novel past its due date?', fact: 'twenty cents per day' },
  { q: 'Where can I eat my sandwich?', fact: 'food is only allowed in the garden café' },
  { q: 'Who repairs broken toasters, and when?', fact: 'last Saturday of each month' },
];

export const ragConfigSchema = z.object({
  /** Sentences per chunk. */
  chunkSize: z.number().int().min(1).max(8),
  /** Sentences shared between neighbouring chunks. */
  overlap: z.number().int().min(0).max(3),
  method: z.enum(['keyword', 'embedding', 'hybrid']),
  topK: z.number().int().min(1).max(5),
});
export type RagConfig = z.infer<typeof ragConfigSchema>;
export type RagMetrics = { answers_correct: number; context_chars: number };

export function chunkText(sentences: string[], size: number, overlap: number) {
  const step = Math.max(1, size - Math.min(overlap, size - 1));
  const chunks: string[] = [];
  for (let i = 0; i < sentences.length; i += step) {
    chunks.push(sentences.slice(i, i + size).join(' '));
    if (i + size >= sentences.length) break;
  }
  return chunks;
}

const STOP = new Set('a an the and or of to in on at for is are be can i my me you your do does what when where who how much if it its with by from as this that there their we our when'.split(' '));
const tokens = (s: string) => s.toLowerCase().split(/[^a-z0-9]+/).filter((w) => w && !STOP.has(w));

/** BM25 scores of every chunk for a query (k1 = 1.2, b = 0.75). */
export function bm25(chunks: string[], query: string) {
  const docs = chunks.map(tokens);
  const avg = docs.reduce((s, d) => s + d.length, 0) / docs.length;
  const df = new Map<string, number>();
  docs.forEach((d) => new Set(d).forEach((w) => df.set(w, (df.get(w) ?? 0) + 1)));
  return docs.map((d) => tokens(query).reduce((s, w) => {
    const f = d.filter((x) => x === w).length;
    if (!f) return s;
    const idf = Math.log(1 + (docs.length - df.get(w)! + 0.5) / (df.get(w)! + 0.5));
    return s + (idf * f * 2.2) / (f + 1.2 * (0.25 + 0.75 * (d.length / avg)));
  }, 0));
}

export const cosine = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let d = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { d += a[i]! * b[i]!; na += a[i]! ** 2; nb += b[i]! ** 2; }
  return d / Math.sqrt(na * nb || 1);
};

/** Min-max scaling so keyword and embedding scores can be averaged (hybrid). */
const scale = (v: number[]) => { const lo = Math.min(...v), hi = Math.max(...v); return v.map((x) => (hi > lo ? (x - lo) / (hi - lo) : 0)); };

export type Embed = (texts: string[]) => Promise<number[][]>;

/** Scores and grades every question; vectors are null for keyword search. */
export function rankAndGrade(cfg: RagConfig, chunkVecs: number[][] | null, qVecs: number[][] | null) {
  const chunks = chunkText(handbook, cfg.chunkSize, cfg.overlap);
  const results = ragQuestions.map((q, qi) => {
    const kw = bm25(chunks, q.q);
    const em = chunkVecs && qVecs ? chunkVecs.map((v) => cosine(v, qVecs[qi]!)) : kw;
    const score = cfg.method === 'keyword' ? kw : cfg.method === 'embedding' ? em : scale(kw).map((v, i) => (v + scale(em)[i]!) / 2);
    const top = score.map((s, i) => ({ s, i })).sort((a, b) => b.s - a.s).slice(0, cfg.topK).map((r) => r.i);
    const context = top.map((i) => chunks[i]!).join('\n');
    return { question: q.q, top, context, found: context.includes(q.fact), fits: context.length <= CONTEXT_BUDGET };
  });
  const metrics: RagMetrics = {
    answers_correct: results.filter((r) => r.found && r.fits).length,
    context_chars: Math.round(results.reduce((s, r) => s + r.context.length, 0) / results.length),
  };
  return { chunks, results, metrics };
}

export async function retrieve(cfg: RagConfig, embed: Embed | null) {
  if (cfg.method === 'keyword' || !embed) return rankAndGrade({ ...cfg, method: 'keyword' }, null, null);
  const chunks = chunkText(handbook, cfg.chunkSize, cfg.overlap);
  return rankAndGrade(cfg, await embed(chunks), await embed(ragQuestions.map((q) => q.q)));
}
