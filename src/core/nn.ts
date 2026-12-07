import { type ActivationName, activations } from './activations';
import type { Rng } from './random';

/**
 * Hand-written multilayer perceptron with no dependencies, meant to be readable by learners.
 * The last layer always has one output: sigmoid (binary classification) or linear (regression).
 */
export type Layer = { nIn: number; nOut: number; W: Float64Array; b: Float64Array };

export type MLP = {
  layers: Layer[];
  hiddenActivation: ActivationName;
  outputActivation: ActivationName;
};

/** Intermediate state of a forward pass, needed by backward and for neuron visualization. */
export type ForwardCache = { inputs: Float64Array[]; pre: Float64Array[]; post: Float64Array[] };

export type WeightInit = 'auto' | 'small' | 'large';

/** Std-dev of initial weights. auto: He for ReLU, Xavier otherwise; small/large show vanishing and saturating signals. */
export function initScale(init: WeightInit, act: ActivationName, nIn: number): number {
  if (init === 'small') return 0.01;
  if (init === 'large') return 3;
  return act === 'relu' ? Math.sqrt(2 / nIn) : Math.sqrt(1 / nIn);
}

export function createMLP(
  sizes: number[],
  hiddenActivation: ActivationName,
  outputActivation: ActivationName,
  rng: Rng,
  init: WeightInit = 'auto',
): MLP {
  const layers: Layer[] = [];
  for (let l = 0; l < sizes.length - 1; l++) {
    const nIn = sizes[l]!;
    const nOut = sizes[l + 1]!;
    const scale = initScale(init, hiddenActivation, nIn);
    const W = new Float64Array(nIn * nOut);
    for (let i = 0; i < W.length; i++) W[i] = rng.normal() * scale;
    layers.push({ nIn, nOut, W, b: new Float64Array(nOut) });
  }
  return { layers, hiddenActivation, outputActivation };
}

export function countParams(net: MLP): number {
  return net.layers.reduce((s, l) => s + l.W.length + l.b.length, 0);
}

export function forward(net: MLP, x: ArrayLike<number>): ForwardCache {
  const cache: ForwardCache = { inputs: [], pre: [], post: [] };
  let a = Float64Array.from(x);
  net.layers.forEach((layer, l) => {
    const act = activations[l === net.layers.length - 1 ? net.outputActivation : net.hiddenActivation];
    const z = new Float64Array(layer.nOut);
    const out = new Float64Array(layer.nOut);
    for (let j = 0; j < layer.nOut; j++) {
      let s = layer.b[j]!;
      for (let i = 0; i < layer.nIn; i++) s += layer.W[j * layer.nIn + i]! * a[i]!;
      z[j] = s;
      out[j] = act.f(s);
    }
    cache.inputs.push(a);
    cache.pre.push(z);
    cache.post.push(out);
    a = out;
  });
  return cache;
}

export function predict(net: MLP, x: ArrayLike<number>): number {
  const c = forward(net, x);
  return c.post[c.post.length - 1]![0]!;
}

export type Gradients = { dW: Float64Array[]; db: Float64Array[] };

export function zeroGrads(net: MLP): Gradients {
  return {
    dW: net.layers.map((l) => new Float64Array(l.W.length)),
    db: net.layers.map((l) => new Float64Array(l.b.length)),
  };
}

/**
 * Backpropagates one sample, ACCUMULATING gradients into `grads`.
 * `dOut` = ∂Loss/∂(post-activation output).
 */
export function backward(net: MLP, cache: ForwardCache, dOut: number, grads: Gradients): void {
  let delta = new Float64Array([dOut]);
  for (let l = net.layers.length - 1; l >= 0; l--) {
    const layer = net.layers[l]!;
    const act = activations[l === net.layers.length - 1 ? net.outputActivation : net.hiddenActivation];
    const pre = cache.pre[l]!;
    const post = cache.post[l]!;
    const input = cache.inputs[l]!;
    const dz = new Float64Array(layer.nOut);
    for (let j = 0; j < layer.nOut; j++) dz[j] = delta[j]! * act.df(post[j]!, pre[j]!);
    const dInput = new Float64Array(layer.nIn);
    for (let j = 0; j < layer.nOut; j++) {
      grads.db[l]![j]! += dz[j]!;
      for (let i = 0; i < layer.nIn; i++) {
        grads.dW[l]![j * layer.nIn + i]! += dz[j]! * input[i]!;
        dInput[i]! += layer.W[j * layer.nIn + i]! * dz[j]!;
      }
    }
    delta = dInput;
  }
}
