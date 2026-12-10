import type { Rng } from './random';

/**
 * A small fully connected network with manual backprop and Adam, for the 2D generative labs (GAN, diffusion).
 * Hidden layers use leaky ReLU; the output is linear. `backward` also returns the gradient with respect to the input,
 * which the GAN needs to train the generator through the discriminator.
 */
export type Mlp = ReturnType<typeof createMlp>;

export function createMlp(sizes: number[], rng: Rng) {
  const layers = sizes.slice(1).map((out, l) => {
    const inp = sizes[l]!;
    const scale = Math.sqrt(2 / inp);
    return {
      inp, out,
      W: Float64Array.from({ length: out * inp }, () => rng.normal() * scale),
      b: new Float64Array(out),
      mW: new Float64Array(out * inp), vW: new Float64Array(out * inp),
      mb: new Float64Array(out), vb: new Float64Array(out),
      gW: new Float64Array(out * inp), gb: new Float64Array(out),
    };
  });
  const SLOPE = 0.1;
  let t = 0;

  /** Forward pass for a batch; keeps the activations needed by `backward`. */
  const forward = (X: number[][]) => {
    const acts: number[][][] = [X];
    const pre: number[][][] = [];
    let h = X;
    layers.forEach((L, li) => {
      const z = h.map((x) => Array.from({ length: L.out }, (_, o) => {
        let s = L.b[o]!;
        for (let i = 0; i < L.inp; i++) s += L.W[o * L.inp + i]! * x[i]!;
        return s;
      }));
      pre.push(z);
      h = li < layers.length - 1 ? z.map((r) => r.map((v) => (v > 0 ? v : SLOPE * v))) : z;
      acts.push(h);
    });
    return { out: h, cache: { acts, pre } };
  };

  /** Accumulates parameter gradients for dL/dout (one row per sample); returns dL/dinput. */
  const backward = (cache: { acts: number[][][]; pre: number[][][] }, dOut: number[][]) => {
    let d = dOut;
    for (let li = layers.length - 1; li >= 0; li--) {
      const L = layers[li]!;
      if (li < layers.length - 1) d = d.map((r, n) => r.map((v, o) => (cache.pre[li]![n]![o]! > 0 ? v : SLOPE * v)));
      const x = cache.acts[li]!;
      const dx = x.map(() => new Array<number>(L.inp).fill(0));
      d.forEach((r, n) => r.forEach((g, o) => {
        L.gb[o]! += g;
        for (let i = 0; i < L.inp; i++) { L.gW[o * L.inp + i]! += g * x[n]![i]!; dx[n]![i]! += g * L.W[o * L.inp + i]!; }
      }));
      d = dx;
    }
    return d;
  };

  const zeroGrad = () => { for (const L of layers) { L.gW.fill(0); L.gb.fill(0); } };

  /** Adam step on the accumulated gradients (already averaged by the caller's dOut scaling). */
  const step = (lr: number, beta1 = 0.9) => {
    t++;
    const c1 = 1 - beta1 ** t, c2 = 1 - 0.999 ** t;
    for (const L of layers) for (const [p, g, m, v] of [[L.W, L.gW, L.mW, L.vW], [L.b, L.gb, L.mb, L.vb]] as const) {
      for (let i = 0; i < p.length; i++) {
        m[i] = beta1 * m[i]! + (1 - beta1) * g[i]!;
        v[i] = 0.999 * v[i]! + 0.001 * g[i]! * g[i]!;
        p[i]! -= (lr * (m[i]! / c1)) / (Math.sqrt(v[i]! / c2) + 1e-8);
      }
    }
    zeroGrad();
  };

  const predict = (X: number[][]) => forward(X).out;
  const params = layers.reduce((s, L) => s + L.W.length + L.b.length, 0);
  return { forward, backward, step, zeroGrad, predict, params };
}
