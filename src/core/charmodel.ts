import type { Rng } from './random';

/** Character-level language models for lab 9.4: an n-gram counter and a small Elman RNN. */

export type CharModel = {
  /** Probability of each vocabulary character after `context` (the text so far). */
  next: (context: number[]) => Float64Array;
};

/** Average negative log2-probability of each character of `ids` given everything before it. */
export function bitsPerChar(model: { score: (ids: number[]) => number[] }, ids: number[]) {
  const p = model.score(ids);
  return p.reduce((s, v) => s - Math.log2(Math.max(v, 1e-12)), 0) / p.length;
}

/**
 * n-gram model: the next character depends only on the previous `order − 1` characters. Counts are smoothed with
 * add-k, and unseen contexts back off to shorter ones (simple interpolation with the shorter model).
 */
export function trainNgram(ids: number[], vocab: number, order: number, k = 0.1) {
  const tables: Map<string, Float64Array>[] = [];
  for (let n = 0; n < order; n++) {
    const t = new Map<string, Float64Array>();
    for (let i = n; i < ids.length; i++) {
      const key = ids.slice(i - n, i).join(',');
      if (!t.has(key)) t.set(key, new Float64Array(vocab));
      t.get(key)![ids[i]!]!++;
    }
    tables.push(t);
  }
  const dist = (ctx: number[]): Float64Array => {
    let p = new Float64Array(vocab).fill(1 / vocab);
    for (let n = 0; n < order; n++) {
      if (ctx.length < n) break;
      const c = tables[n]!.get(ctx.slice(ctx.length - n).join(','));
      if (!c) break;
      const total = c.reduce((a, b) => a + b, 0);
      // A context seen often trusts its own counts; a rare one leans on the shorter model.
      const lambda = total / (total + 2);
      p = Float64Array.from(p, (v, j) => lambda * ((c[j]! + k) / (total + k * vocab)) + (1 - lambda) * v);
    }
    return p;
  };
  return {
    next: (ctx: number[]) => dist(ctx),
    score: (seq: number[]) => seq.map((c, i) => dist(seq.slice(Math.max(0, i - order + 1), i))[c]!),
    params: tables.reduce((s, t) => s + t.size * vocab, 0),
  };
}

const softmax = (z: Float64Array) => {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
};

/**
 * Elman RNN: h_t = tanh(Wxh·x_t + Whh·h_{t−1} + bh), y_t = softmax(Why·h_t + by). Trained with truncated
 * backpropagation through time over windows of `seqLen` characters, Adam and gradient clipping. The hidden state is
 * carried across windows, but gradients stop at the window edge: that is the model's learning horizon.
 */
export function createRnn(vocab: number, hidden: number, rng: Rng) {
  const init = (n: number, scale: number) => Float64Array.from({ length: n }, () => rng.normal() * scale);
  const P = {
    Wxh: init(hidden * vocab, 0.1), Whh: init(hidden * hidden, 1 / Math.sqrt(hidden)), bh: new Float64Array(hidden),
    Why: init(vocab * hidden, 0.1), by: new Float64Array(vocab),
  };
  const names = Object.keys(P) as (keyof typeof P)[];
  const m = Object.fromEntries(names.map((k) => [k, new Float64Array(P[k].length)])) as typeof P;
  const v = Object.fromEntries(names.map((k) => [k, new Float64Array(P[k].length)])) as typeof P;
  let t = 0;

  const step = (h: Float64Array, x: number) => {
    const out = new Float64Array(hidden);
    for (let i = 0; i < hidden; i++) {
      let s = P.bh[i]! + P.Wxh[i * vocab + x]!;
      for (let j = 0; j < hidden; j++) s += P.Whh[i * hidden + j]! * h[j]!;
      out[i] = Math.tanh(s);
    }
    return out;
  };
  const readout = (h: Float64Array) => {
    const z = new Float64Array(vocab);
    for (let o = 0; o < vocab; o++) { let s = P.by[o]!; for (let i = 0; i < hidden; i++) s += P.Why[o * hidden + i]! * h[i]!; z[o] = s; }
    return softmax(z);
  };

  /** One pass over `ids`; returns the mean training loss in bits per character. */
  const epoch = (ids: number[], seqLen: number, lr: number) => {
    let h: Float64Array = new Float64Array(hidden), loss = 0, count = 0;
    for (let start = 0; start + 1 < ids.length; start += seqLen) {
      const end = Math.min(start + seqLen, ids.length - 1);
      const hs: Float64Array[] = [h], ps: Float64Array[] = [];
      for (let i = start; i < end; i++) {
        const hn = step(hs.at(-1)!, ids[i]!);
        hs.push(hn);
        const p = readout(hn);
        ps.push(p);
        loss -= Math.log2(Math.max(p[ids[i + 1]!]!, 1e-12)); count++;
      }
      const g = Object.fromEntries(names.map((k) => [k, new Float64Array(P[k].length)])) as typeof P;
      let dhNext = new Float64Array(hidden);
      for (let s = ps.length - 1; s >= 0; s--) {
        const dy = Float64Array.from(ps[s]!);
        dy[ids[start + s + 1]!]! -= 1;
        const hcur = hs[s + 1]!, hprev = hs[s]!;
        const dh = Float64Array.from(dhNext);
        for (let o = 0; o < vocab; o++) {
          g.by[o]! += dy[o]!;
          for (let i = 0; i < hidden; i++) { g.Why[o * hidden + i]! += dy[o]! * hcur[i]!; dh[i]! += P.Why[o * hidden + i]! * dy[o]!; }
        }
        const draw = Float64Array.from(dh, (d, i) => d * (1 - hcur[i]! ** 2));
        dhNext = new Float64Array(hidden);
        const x = ids[start + s]!;
        for (let i = 0; i < hidden; i++) {
          g.bh[i]! += draw[i]!;
          g.Wxh[i * vocab + x]! += draw[i]!;
          for (let j = 0; j < hidden; j++) { g.Whh[i * hidden + j]! += draw[i]! * hprev[j]!; dhNext[j]! += P.Whh[i * hidden + j]! * draw[i]!; }
        }
      }
      // Adam with element-wise clipping keeps exploding gradients in check.
      t++;
      for (const k of names) {
        const p = P[k], gk = g[k], mk = m[k], vk = v[k];
        for (let i = 0; i < p.length; i++) {
          const gi = Math.max(-5, Math.min(5, gk[i]! / ps.length));
          mk[i] = 0.9 * mk[i]! + 0.1 * gi;
          vk[i] = 0.999 * vk[i]! + 0.001 * gi * gi;
          p[i]! -= (lr * (mk[i]! / (1 - 0.9 ** t))) / (Math.sqrt(vk[i]! / (1 - 0.999 ** t)) + 1e-8);
        }
      }
      h = hs.at(-1)!;
    }
    return loss / count;
  };

  const score = (seq: number[]) => {
    let h: Float64Array = new Float64Array(hidden);
    const out: number[] = [];
    let p = new Float64Array(vocab).fill(1 / vocab);
    for (const c of seq) { out.push(p[c]!); h = step(h, c); p = readout(h); }
    return out;
  };
  const next = (ctx: number[]) => {
    let h: Float64Array = new Float64Array(hidden);
    let p = new Float64Array(vocab).fill(1 / vocab);
    for (const c of ctx) { h = step(h, c); p = readout(h); }
    return p;
  };
  const params = names.reduce((s, k) => s + P[k].length, 0);
  return { epoch, score, next, params };
}

/** Samples `n` characters after `prompt`, with probabilities sharpened (temperature < 1) or flattened (> 1). */
export function sample(model: CharModel, prompt: number[], n: number, temperature: number, rng: Rng) {
  const out = [...prompt];
  for (let i = 0; i < n; i++) {
    const p = model.next(out.slice(-64));
    const w = Array.from(p, (v) => v ** (1 / temperature));
    const total = w.reduce((a, b) => a + b, 0);
    let r = rng.next() * total, j = 0;
    while (j < w.length - 1 && (r -= w[j]!) > 0) j++;
    out.push(j);
  }
  return out.slice(prompt.length);
}
