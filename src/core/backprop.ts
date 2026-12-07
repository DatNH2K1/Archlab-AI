import { createRng } from './random';

/**
 * A 2-2-1 network small enough to follow by hand, for the step-by-step backpropagation lab.
 * Hidden layer: tanh. Output: sigmoid. Loss: binary cross-entropy.
 */
export type TinyNet = {
  /** W1[j][i]: weight from input i to hidden neuron j. */
  W1: [[number, number], [number, number]];
  b1: [number, number];
  /** w2[j]: weight from hidden neuron j to the output. */
  w2: [number, number];
  b2: number;
};

export type TinyExample = { net: TinyNet; x: [number, number]; y: 0 | 1; lr: number };

export type TinyTrace = {
  z1: [number, number];
  h: [number, number];
  z2: number;
  yHat: number;
  loss: number;
  dz2: number;
  dw2: [number, number];
  db2: number;
  dh: [number, number];
  dz1: [number, number];
  dW1: [[number, number], [number, number]];
  db1: [number, number];
  /** Weights after one gradient step, and the loss they give on the same sample. */
  next: TinyNet;
  nextLoss: number;
};

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
const bce = (p: number, y: number) => -(y * Math.log(p) + (1 - y) * Math.log(1 - p));

export function tinyForward(net: TinyNet, x: [number, number]) {
  const z1 = [0, 1].map((j) => net.W1[j]![0] * x[0] + net.W1[j]![1] * x[1] + net.b1[j]!) as [number, number];
  const h = z1.map(Math.tanh) as [number, number];
  const z2 = net.w2[0] * h[0] + net.w2[1] * h[1] + net.b2;
  return { z1, h, z2, yHat: sigmoid(z2) };
}

export const tinyLoss = (net: TinyNet, x: [number, number], y: number) => bce(tinyForward(net, x).yHat, y);

export function traceTiny({ net, x, y, lr }: TinyExample): TinyTrace {
  const { z1, h, z2, yHat } = tinyForward(net, x);
  // For sigmoid + BCE, dL/dz2 simplifies to yHat - y.
  const dz2 = yHat - y;
  const dw2: [number, number] = [dz2 * h[0], dz2 * h[1]];
  const dh: [number, number] = [dz2 * net.w2[0], dz2 * net.w2[1]];
  // tanh'(z) = 1 - tanh(z)^2
  const dz1: [number, number] = [dh[0] * (1 - h[0] ** 2), dh[1] * (1 - h[1] ** 2)];
  const dW1: [[number, number], [number, number]] = [
    [dz1[0] * x[0], dz1[0] * x[1]],
    [dz1[1] * x[0], dz1[1] * x[1]],
  ];
  const next: TinyNet = {
    W1: [
      [net.W1[0][0] - lr * dW1[0][0], net.W1[0][1] - lr * dW1[0][1]],
      [net.W1[1][0] - lr * dW1[1][0], net.W1[1][1] - lr * dW1[1][1]],
    ],
    b1: [net.b1[0] - lr * dz1[0], net.b1[1] - lr * dz1[1]],
    w2: [net.w2[0] - lr * dw2[0], net.w2[1] - lr * dw2[1]],
    b2: net.b2 - lr * dz2,
  };
  return { z1, h, z2, yHat, loss: bce(yHat, y), dz2, dw2, db2: dz2, dh, dz1, dW1, db1: dz1, next, nextLoss: tinyLoss(next, x, y) };
}

/** Random but readable example: values rounded to 1 decimal so learners can follow the arithmetic. */
export function randomTinyExample(seed: number): TinyExample {
  const rng = createRng(seed);
  const r = (lo: number, hi: number) => Math.round((lo + (hi - lo) * rng.next()) * 10) / 10;
  const w = () => {
    const v = r(-1.5, 1.5);
    return Math.abs(v) < 0.2 ? (v < 0 ? -0.5 : 0.5) : v;
  };
  const xv = () => {
    const v = r(-1, 1);
    return Math.abs(v) < 0.2 ? (v < 0 ? -0.6 : 0.6) : v;
  };
  return {
    net: { W1: [[w(), w()], [w(), w()]], b1: [0, 0], w2: [w(), w()], b2: 0 },
    x: [xv(), xv()],
    y: rng.next() < 0.5 ? 0 : 1,
    lr: 0.5,
  };
}
