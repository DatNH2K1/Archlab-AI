/** Scaled dot-product attention on small hand-made vectors. */

export const softmax = (v: number[]) => {
  const m = Math.max(...v);
  const e = v.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
};

const matVec = (W: number[][], x: number[]) => W.map((row) => row.reduce((s, w, i) => s + w * x[i]!, 0));
const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i]!, 0);

/**
 * Attention weights for every query position: softmax(q·k / (scale ? √d : 1) / temperature), optionally causal
 * (a token only sees itself and earlier tokens). Returns weights[query][key] and the output vectors.
 */
export function attention(X: number[][], Wq: number[][], Wk: number[][], Wv: number[][], opts: { scale: boolean; temperature: number; causal: boolean }) {
  const Q = X.map((x) => matVec(Wq, x));
  const K = X.map((x) => matVec(Wk, x));
  const V = X.map((x) => matVec(Wv, x));
  const d = K[0]!.length;
  const weights = Q.map((q, i) => {
    const scores = K.map((k, j) => (opts.causal && j > i ? -Infinity : dot(q, k) / (opts.scale ? Math.sqrt(d) : 1) / opts.temperature));
    return softmax(scores);
  });
  const out = weights.map((w) => V[0]!.map((_, c) => w.reduce((s, wj, j) => s + wj * V[j]![c]!, 0)));
  return { Q, K, V, weights, out };
}

/** Entropy (nats) of one attention row: 0 = all weight on one token, ln n = spread evenly. */
export const entropy = (w: number[]) => -w.reduce((s, p) => s + (p > 0 ? p * Math.log(p) : 0), 0);
