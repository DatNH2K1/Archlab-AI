/** Bag-of-words features and two small text classifiers for the spam lab. */

export const STOPWORDS = new Set(('a an and are as at be but by for from has have i if in is it its me my of on or our so that the this to was we were will with you your ' +
  'just can do not no up all am been get got out about what when there their they them he she his her').split(' '));

export const words = (s: string, lowercase: boolean) => (lowercase ? s.toLowerCase() : s).match(/[\p{L}\p{N}£$%']+/gu) ?? [];

export type Weighting = 'binary' | 'count' | 'tfidf';

/** Learns a vocabulary (and IDF) from training documents, then turns any document into a sparse vector. */
export function fitVectorizer(docs: string[][], weighting: Weighting, removeStopwords: boolean) {
  const keep = (w: string) => !removeStopwords || !STOPWORDS.has(w.toLowerCase());
  const df = new Map<string, number>();
  for (const d of docs) for (const w of new Set(d.filter(keep))) df.set(w, (df.get(w) ?? 0) + 1);
  const vocab = [...df.keys()].sort();
  const index = new Map(vocab.map((w, i) => [w, i]));
  // Smoothed IDF as in scikit-learn: ln((1 + n) / (1 + df)) + 1.
  const idf = vocab.map((w) => Math.log((1 + docs.length) / (1 + df.get(w)!)) + 1);
  const transform = (d: string[]) => {
    const v = new Map<number, number>();
    for (const w of d) {
      const i = index.get(w);
      if (i === undefined || !keep(w)) continue;
      v.set(i, weighting === 'binary' ? 1 : (v.get(i) ?? 0) + 1);
    }
    if (weighting === 'tfidf') for (const [i, c] of v) v.set(i, c * idf[i]!);
    return v;
  };
  return { vocab, idf, transform };
}

type Sparse = Map<number, number>;
const norm = (v: Sparse) => Math.sqrt([...v.values()].reduce((s, x) => s + x * x, 0)) || 1;

/** Nearest centroid by cosine similarity. Returns a score: positive means class 1. */
export function fitCentroid(X: Sparse[], y: number[]) {
  const sums = [new Map<number, number>(), new Map<number, number>()];
  X.forEach((x, k) => {
    const n = norm(x);
    for (const [i, v] of x) sums[y[k]!]!.set(i, (sums[y[k]!]!.get(i) ?? 0) + v / n);
  });
  const cos = (x: Sparse, c: Sparse) => { let s = 0; for (const [i, v] of x) s += v * (c.get(i) ?? 0); return s / (norm(x) * norm(c)); };
  return (x: Sparse) => cos(x, sums[1]!) - cos(x, sums[0]!);
}

/** Multinomial naive Bayes with Laplace smoothing. Returns the log-odds of class 1. */
export function fitNaiveBayes(X: Sparse[], y: number[], vocabSize: number) {
  const totals = [0, 0], prior = [0, 0];
  const counts = [new Float64Array(vocabSize), new Float64Array(vocabSize)];
  X.forEach((x, k) => {
    prior[y[k]!]!++;
    for (const [i, v] of x) { counts[y[k]!]![i]! += v; totals[y[k]!]! += v; }
  });
  const logp = counts.map((c, cl) => Float64Array.from(c, (v) => Math.log((v + 1) / (totals[cl]! + vocabSize))));
  const logPrior = Math.log(prior[1]! / prior[0]!);
  return (x: Sparse) => { let s = logPrior; for (const [i, v] of x) s += v * (logp[1]![i]! - logp[0]![i]!); return s; };
}

export function f1Score(truth: number[], pred: number[]) {
  let tp = 0, fp = 0, fn = 0;
  truth.forEach((t, i) => { if (pred[i] && t) tp++; else if (pred[i]) fp++; else if (t) fn++; });
  const precision = tp + fp ? tp / (tp + fp) : 0;
  const recall = tp + fn ? tp / (tp + fn) : 0;
  return { precision, recall, f1: precision + recall ? (2 * precision * recall) / (precision + recall) : 0 };
}

export const cosine = (a: number[], b: number[]) => {
  let s = 0, na = 0, nb = 0;
  a.forEach((v, i) => { s += v * b[i]!; na += v * v; nb += b[i]! * b[i]!; });
  return s / (Math.sqrt(na * nb) || 1);
};
