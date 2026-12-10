/**
 * Plain TypeScript inference for the chapter 10 mini GPT: the same architecture as the TF.js trainer in
 * src/engine/gpt.ts, but runnable anywhere (tests, sampling, quantization) without TF.js.
 *
 * Architecture: token embedding + optional learned position embedding, then `layers` pre-norm blocks of causal
 * multi-head attention and a ReLU feed-forward, each wrapped in an optional residual connection; a final layer norm
 * and a linear head to the vocabulary. Layer norms have no learned gain and no biases anywhere, to keep it small.
 */

export type GptShape = {
  vocab: number;
  dModel: number;
  layers: number;
  heads: number;
  context: number;
  positional: boolean;
  residual: boolean;
  layerNorm: boolean;
};

/** Weight matrices by name, row-major [rows, cols] as in `weightShapes`. */
export type GptWeights = Record<string, Float32Array>;

export function weightShapes(s: GptShape): Record<string, [number, number]> {
  const D = s.dModel;
  const out: Record<string, [number, number]> = { emb: [s.vocab, D], head: [D, s.vocab] };
  if (s.positional) out.pos = [s.context, D];
  for (let l = 0; l < s.layers; l++) {
    out[`l${l}.qkv`] = [D, 3 * D];
    out[`l${l}.o`] = [D, D];
    out[`l${l}.f1`] = [D, 4 * D];
    out[`l${l}.f2`] = [4 * D, D];
  }
  return out;
}

export const countParams = (s: GptShape) => Object.values(weightShapes(s)).reduce((n, [r, c]) => n + r * c, 0);

/** y[T, cols] = x[T, rows] · W[rows, cols]. */
function matmul(x: Float32Array, T: number, W: Float32Array, rows: number, cols: number) {
  const y = new Float32Array(T * cols);
  for (let t = 0; t < T; t++) {
    const yo = t * cols;
    for (let i = 0; i < rows; i++) {
      const v = x[t * rows + i]!;
      if (v === 0) continue;
      const wo = i * cols;
      for (let j = 0; j < cols; j++) y[yo + j]! += v * W[wo + j]!;
    }
  }
  return y;
}

function layerNorm(x: Float32Array, T: number, D: number) {
  const y = new Float32Array(x.length);
  for (let t = 0; t < T; t++) {
    let m = 0, v = 0;
    for (let i = 0; i < D; i++) m += x[t * D + i]!;
    m /= D;
    for (let i = 0; i < D; i++) v += (x[t * D + i]! - m) ** 2;
    const s = 1 / Math.sqrt(v / D + 1e-5);
    for (let i = 0; i < D; i++) y[t * D + i] = (x[t * D + i]! - m) * s;
  }
  return y;
}

/**
 * Logits [T, vocab] for a sequence of at most `context` token ids. `attention` receives each layer's attention
 * weights [heads][T][T] when given (for the architecture view).
 */
export function gptForward(s: GptShape, w: GptWeights, ids: number[], attention?: (layer: number, a: number[][][]) => void) {
  const T = ids.length, D = s.dModel, H = s.heads, dh = D / H;
  let x = new Float32Array(T * D);
  ids.forEach((id, t) => {
    for (let i = 0; i < D; i++) x[t * D + i] = w.emb![id * D + i]! + (s.positional ? w.pos![t * D + i]! : 0);
  });
  const norm = (v: Float32Array) => (s.layerNorm ? layerNorm(v, T, D) : v);
  for (let l = 0; l < s.layers; l++) {
    const qkv = matmul(norm(x), T, w[`l${l}.qkv`]!, D, 3 * D);
    const att = new Float32Array(T * D);
    const maps: number[][][] = [];
    for (let h = 0; h < H; h++) {
      const map: number[][] = [];
      for (let i = 0; i < T; i++) {
        const sc = new Array<number>(i + 1);
        let mx = -Infinity;
        for (let j = 0; j <= i; j++) {
          let d = 0;
          for (let k = 0; k < dh; k++) d += qkv[i * 3 * D + h * dh + k]! * qkv[j * 3 * D + D + h * dh + k]!;
          sc[j] = d / Math.sqrt(dh);
          if (sc[j]! > mx) mx = sc[j]!;
        }
        let z = 0;
        for (let j = 0; j <= i; j++) { sc[j] = Math.exp(sc[j]! - mx); z += sc[j]!; }
        for (let j = 0; j <= i; j++) {
          const p = sc[j]! / z;
          sc[j] = p;
          for (let k = 0; k < dh; k++) att[i * D + h * dh + k]! += p * qkv[j * 3 * D + 2 * D + h * dh + k]!;
        }
        if (attention) map.push([...sc, ...new Array(T - i - 1).fill(0)]);
      }
      maps.push(map);
    }
    attention?.(l, maps);
    const o = matmul(att, T, w[`l${l}.o`]!, D, D);
    x = s.residual ? x.map((v, i) => v + o[i]!) : o;
    const f = matmul(norm(x), T, w[`l${l}.f1`]!, D, 4 * D).map((v) => (v > 0 ? v : 0));
    const f2 = matmul(f, T, w[`l${l}.f2`]!, 4 * D, D);
    x = s.residual ? x.map((v, i) => v + f2[i]!) : f2;
  }
  return matmul(norm(x), T, w.head!, D, s.vocab);
}

export const softmax = (logits: ArrayLike<number>, temperature = 1) => {
  let mx = -Infinity;
  for (let i = 0; i < logits.length; i++) mx = Math.max(mx, logits[i]! / temperature);
  const e = Array.from(logits, (v) => Math.exp(v / temperature - mx));
  const z = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / z);
};

/** Mean cross-entropy (nats per token) over non-overlapping windows of `context` tokens, predicting each next token. */
export function gptLoss(s: GptShape, w: GptWeights, ids: number[]) {
  let total = 0, n = 0;
  for (let start = 0; start + 1 < ids.length; start += s.context) {
    const win = ids.slice(start, start + s.context + 1);
    if (win.length < 2) break;
    const inp = win.slice(0, -1);
    const logits = gptForward(s, w, inp);
    for (let t = 0; t < inp.length; t++) {
      const row = logits.subarray(t * s.vocab, (t + 1) * s.vocab);
      let mx = -Infinity;
      for (let i = 0; i < row.length; i++) mx = Math.max(mx, row[i]!);
      let z = 0;
      for (let i = 0; i < row.length; i++) z += Math.exp(row[i]! - mx);
      total += Math.log(z) + mx - row[win[t + 1]!]!;
      n++;
    }
  }
  return total / n;
}

/** Next-token logits after `ids` (only the last `context` tokens are seen). */
export function nextLogits(s: GptShape, w: GptWeights, ids: number[]) {
  const win = ids.slice(-s.context);
  return gptForward(s, w, win).subarray((win.length - 1) * s.vocab);
}

const B64 = typeof Buffer !== 'undefined';
export function encodeWeights(w: GptWeights): Record<string, string> {
  return Object.fromEntries(Object.entries(w).map(([k, v]) => {
    const bytes = new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
    return [k, B64 ? Buffer.from(bytes).toString('base64') : btoa(String.fromCharCode(...bytes))];
  }));
}
export function decodeWeights(e: Record<string, string>): GptWeights {
  return Object.fromEntries(Object.entries(e).map(([k, v]) => {
    const bytes = B64 ? Uint8Array.from(Buffer.from(v, 'base64')) : Uint8Array.from(atob(v), (c) => c.charCodeAt(0));
    return [k, new Float32Array(bytes.buffer)];
  }));
}
