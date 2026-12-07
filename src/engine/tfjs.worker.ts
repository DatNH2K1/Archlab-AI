/// <reference lib="webworker" />
import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-webgpu';
import { createSession } from './train';

/** Spike: TF.js in a Web Worker: which backends work, and MLP/CNN training speed vs. hand-written core/. */
/** `task` and `note` are i18n keys (Spike.tasks.* / Spike.notes.*) except free-form `detail`. */
export type BenchRow = { backend: string; task: 'mlp' | 'cnn' | 'gpu' | 'init'; ms: number; note?: string; detail?: string };

function xorData(n: number) {
  const xs: number[][] = [];
  const ys: number[] = [];
  for (let i = 0; i < n; i++) {
    const a = Math.random() * 10 - 5;
    const b = Math.random() * 10 - 5;
    xs.push([a, b]);
    ys.push(a * b >= 0 ? 1 : 0);
  }
  return { xs: tf.tensor2d(xs), ys: tf.tensor2d(ys, [n, 1]) };
}

async function benchMLP(): Promise<{ ms: number; acc: number }> {
  const { xs, ys } = xorData(1000);
  const model = tf.sequential({
    layers: [
      tf.layers.dense({ inputShape: [2], units: 8, activation: 'relu' }),
      tf.layers.dense({ units: 8, activation: 'relu' }),
      tf.layers.dense({ units: 1, activation: 'sigmoid' }),
    ],
  });
  model.compile({ optimizer: tf.train.adam(0.03), loss: 'binaryCrossentropy', metrics: ['accuracy'] });
  const t0 = performance.now();
  const h = await model.fit(xs, ys, { epochs: 20, batchSize: 32, shuffle: true, verbose: 0 });
  const ms = performance.now() - t0;
  tf.dispose([xs, ys]);
  model.dispose();
  return { ms, acc: Number(h.history.acc?.at(-1) ?? 0) };
}

async function benchCNN(): Promise<number> {
  const xs = tf.randomNormal([512, 28, 28, 1]);
  const ys = tf.oneHot(tf.randomUniform([512], 0, 10, 'int32') as tf.Tensor1D, 10);
  const model = tf.sequential({
    layers: [
      tf.layers.conv2d({ inputShape: [28, 28, 1], filters: 8, kernelSize: 3, activation: 'relu' }),
      tf.layers.maxPooling2d({ poolSize: 2 }),
      tf.layers.conv2d({ filters: 16, kernelSize: 3, activation: 'relu' }),
      tf.layers.maxPooling2d({ poolSize: 2 }),
      tf.layers.flatten(),
      tf.layers.dense({ units: 10, activation: 'softmax' }),
    ],
  });
  model.compile({ optimizer: 'adam', loss: 'categoricalCrossentropy' });
  await model.fit(xs, ys, { epochs: 1, batchSize: 64, verbose: 0 }); // warm-up: compiles shaders
  const t0 = performance.now();
  await model.fit(xs, ys, { epochs: 2, batchSize: 64, verbose: 0 });
  const ms = performance.now() - t0;
  tf.dispose([xs, ys]);
  model.dispose();
  return ms;
}

self.onmessage = async () => {
  const rows: BenchRow[] = [];
  const t0 = performance.now();
  const s = createSession(
    { dataset: 'xor', numPoints: 2000, noise: 0, trainRatio: 0.5, features: ['x1', 'x2'], hiddenLayers: [8, 8], activation: 'relu', optimizer: 'adam', learningRate: 0.03, regularization: 'none', regRate: 0, batchSize: 32, epochs: 20, init: 'auto' },
    1,
  );
  for (let e = 0; e < 20; e++) s.trainEpoch();
  rows.push({ backend: 'core', task: 'mlp', ms: performance.now() - t0, detail: `acc ${s.final().test_accuracy.toFixed(2)}` });

  rows.push({ backend: '-', task: 'gpu', ms: 0, note: 'gpu' in navigator ? 'yes' : 'no' });

  for (const backend of ['webgpu', 'webgl', 'cpu']) {
    let ok = false;
    try {
      ok = await tf.setBackend(backend);
      await tf.ready();
    } catch (err) {
      rows.push({ backend, task: 'init', ms: 0, note: 'error', detail: String(err).slice(0, 120) });
      continue;
    }
    if (!ok || tf.getBackend() !== backend) {
      rows.push({ backend, task: 'init', ms: 0, note: 'unavailable' });
      continue;
    }
    const mlp = await benchMLP();
    rows.push({ backend, task: 'mlp', ms: mlp.ms, detail: `acc ${mlp.acc.toFixed(2)}` });
    rows.push({ backend, task: 'cnn', ms: await benchCNN() });
    postMessage({ rows, done: false });
  }
  postMessage({ rows, done: true });
};
