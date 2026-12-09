/**
 * Browser-only CNN training for chapter 6 with TF.js on the real MNIST / Fashion-MNIST sprites from the TF.js CDN.
 * Each sprite is a PNG with one 28×28 grayscale image per row; labels are one-hot bytes, 10 per image.
 */
import type * as TF from '@tensorflow/tfjs';
import { createRng } from '@/core/random';
import type { CnnConfig } from './vision';

const BASE = 'https://storage.googleapis.com/learnjs-data/model-builder/';
const SOURCES = {
  mnist: { images: `${BASE}mnist_images.png`, labels: `${BASE}mnist_labels_uint8`, total: 65000 },
  fashion: { images: `${BASE}fashion_mnist_images.png`, labels: `${BASE}fashion_mnist_labels_uint8`, total: 70000 },
} as const;
export const TEST_SIZE = 2000;
const PIX = 784;

type Raw = { pixels: Float32Array; labels: Uint8Array; total: number };
const cache = new Map<string, Promise<Raw>>();

let tfp: Promise<typeof TF> | null = null;
export const loadTf = () => (tfp ??= import('@tensorflow/tfjs').then(async (tf) => { await tf.ready(); return tf; }));

function loadImage(url: string) {
  return new Promise<HTMLImageElement>((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`failed to load ${url}`));
    img.src = url;
  });
}

/** Decodes the whole sprite once (in 5000-row chunks, browsers cap canvas size) and caches it per dataset. */
function loadRaw(name: CnnConfig['dataset']): Promise<Raw> {
  let p = cache.get(name);
  if (!p) {
    const src = SOURCES[name];
    p = (async () => {
      const [img, labelBuf] = await Promise.all([loadImage(src.images), fetch(src.labels).then((r) => r.arrayBuffer())]);
      const pixels = new Float32Array(src.total * PIX);
      const canvas = document.createElement('canvas');
      const chunk = 5000;
      canvas.width = PIX;
      canvas.height = chunk;
      const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
      for (let y = 0; y < src.total; y += chunk) {
        const h = Math.min(chunk, src.total - y);
        ctx.clearRect(0, 0, PIX, chunk);
        ctx.drawImage(img, 0, y, PIX, h, 0, 0, PIX, h);
        const rgba = ctx.getImageData(0, 0, PIX, h).data;
        for (let i = 0; i < h * PIX; i++) pixels[y * PIX + i] = rgba[i * 4]! / 255;
      }
      const onehot = new Uint8Array(labelBuf);
      const labels = new Uint8Array(src.total);
      for (let i = 0; i < src.total; i++) labels[i] = onehot.subarray(i * 10, i * 10 + 10).indexOf(1);
      return { pixels, labels, total: src.total };
    })();
    p.catch(() => cache.delete(name));
    cache.set(name, p);
  }
  return p;
}

export type Split = { x: Float32Array; y: Uint8Array; n: number };

/** First `trainSize` images for training, the last TEST_SIZE (from the official test part) for testing. */
export async function loadDataset(name: CnnConfig['dataset'], trainSize: number) {
  const raw = await loadRaw(name);
  const t0 = raw.total - TEST_SIZE;
  return {
    train: { x: raw.pixels.subarray(0, trainSize * PIX), y: raw.labels.subarray(0, trainSize), n: trainSize } as Split,
    test: { x: raw.pixels.subarray(t0 * PIX), y: raw.labels.subarray(t0), n: TEST_SIZE } as Split,
  };
}

export function buildModel(tf: typeof TF, cfg: CnnConfig, seed: number) {
  const model = tf.sequential();
  let first = true;
  let s = seed;
  const init = () => tf.initializers.glorotUniform({ seed: s++ });
  const input = { inputShape: [28, 28, 1] };
  for (const f of [cfg.filters1, cfg.filters2]) {
    if (!f) continue;
    model.add(tf.layers.conv2d({ ...(first ? input : {}), filters: f, kernelSize: 3, activation: 'relu', kernelInitializer: init() }));
    model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
    first = false;
  }
  model.add(tf.layers.flatten(first ? input : {}));
  if (cfg.dense) model.add(tf.layers.dense({ units: cfg.dense, activation: 'relu', kernelInitializer: init() }));
  if (cfg.dropout > 0) model.add(tf.layers.dropout({ rate: cfg.dropout, seed: s++ }));
  model.add(tf.layers.dense({ units: 10, activation: 'softmax', kernelInitializer: init() }));
  model.compile({ optimizer: tf.train.adam(cfg.learningRate), loss: 'sparseCategoricalCrossentropy', metrics: ['accuracy'] });
  return model;
}

/** Random shift of up to 2 px (same shift for the whole batch) and, for clothes, a random horizontal flip. */
function augment(tf: typeof TF, xs: TF.Tensor4D, flip: boolean, rnd: () => number) {
  return tf.tidy(() => {
    const dx = Math.floor(rnd() * 5), dy = Math.floor(rnd() * 5);
    let out = xs.pad([[0, 0], [2, 2], [2, 2], [0, 0]]).slice([0, dy, dx, 0], [-1, 28, 28, 1]) as TF.Tensor4D;
    if (flip && rnd() < 0.5) out = out.reverse(2);
    return out;
  });
}

export type EpochLog = { epoch: number; loss: number; test_accuracy: number };

/** Predicted class and class probabilities for every test image. */
export function predictAll(tf: typeof TF, model: TF.LayersModel, test: Split) {
  return tf.tidy(() => {
    const p = model.predict(tf.tensor4d(test.x, [test.n, 28, 28, 1])) as TF.Tensor2D;
    return { pred: p.argMax(1).dataSync() as Int32Array, probs: p.dataSync() as Float32Array };
  });
}

const accuracy = (pred: Int32Array, y: Uint8Array) => pred.reduce((s, p, i) => s + (p === y[i] ? 1 : 0), 0) / y.length;

export async function train(
  tf: typeof TF, cfg: CnnConfig, seed: number, data: { train: Split; test: Split },
  onEpoch: (log: EpochLog, progress: number) => void, onBatch: (progress: number) => void, stopped: () => boolean,
) {
  const model = buildModel(tf, cfg, seed);
  const r0 = createRng(seed);
  const rnd = () => r0.next();
  const { train: tr, test } = data;
  const batch = 64;
  const steps = Math.ceil(tr.n / batch);
  const order = Array.from({ length: tr.n }, (_, i) => i);
  const xb = new Float32Array(batch * PIX);
  const yb = new Float32Array(batch);
  for (let e = 0; e < cfg.epochs && !stopped(); e++) {
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [order[i], order[j]] = [order[j]!, order[i]!];
    }
    let loss = 0;
    for (let s = 0; s < steps && !stopped(); s++) {
      const idx = order.slice(s * batch, (s + 1) * batch);
      idx.forEach((k, r) => { xb.set(tr.x.subarray(k * PIX, (k + 1) * PIX), r * PIX); yb[r] = tr.y[k]!; });
      const xs = tf.tensor4d(xb.subarray(0, idx.length * PIX), [idx.length, 28, 28, 1]);
      const xa = cfg.augment ? augment(tf, xs, cfg.dataset === 'fashion', rnd) : xs;
      const ys = tf.tensor1d(yb.subarray(0, idx.length));
      const r = await model.trainOnBatch(xa, ys);
      loss += Array.isArray(r) ? r[0]! : r;
      tf.dispose([xs, xa, ys]);
      if (s % 8 === 0) {
        onBatch((e + s / steps) / cfg.epochs);
        await tf.nextFrame();
      }
    }
    const { pred } = predictAll(tf, model, test);
    onEpoch({ epoch: e + 1, loss: loss / steps, test_accuracy: accuracy(pred, test.y) }, (e + 1) / cfg.epochs);
  }
  return model;
}

/** |d score / d pixel| of the predicted class, normalized to 0..1: which pixels change the decision most. */
export function saliency(tf: typeof TF, model: TF.LayersModel, img: Float32Array, cls: number) {
  return tf.tidy(() => {
    const x = tf.tensor4d(img, [1, 28, 28, 1]);
    const g = tf.grad((inp: TF.Tensor) => (model.predict(inp) as TF.Tensor2D).slice([0, cls], [1, 1]).sum())(x).abs();
    const max = g.max().dataSync()[0] || 1;
    return Float32Array.from(g.dataSync(), (v) => v / max);
  });
}

/** First conv layer kernels as 3×3 arrays, or [] if the model has no conv layer. */
export function firstFilters(model: TF.LayersModel): Float32Array[] {
  const conv = model.layers.find((l) => l.getClassName() === 'Conv2D');
  if (!conv) return [];
  const w = conv.getWeights()[0]!;
  const [, , , f] = w.shape as number[];
  const d = w.dataSync() as Float32Array;
  return Array.from({ length: f! }, (_, k) => Float32Array.from({ length: 9 }, (_, i) => d[i * f! + k]!));
}

// ---------------------------------------------------------------- 6.6 transfer learning

const MOBILENET = 'https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_0.25_224/model.json';
let mobilenet: Promise<TF.LayersModel> | null = null;

/** MobileNet v1 (α 0.25, ~2 MB) cut at the global average pool: a 256-number description of any image. */
export function loadMobilenet(tf: typeof TF) {
  if (!mobilenet) {
    mobilenet = tf.loadLayersModel(MOBILENET).then((m) => tf.model({ inputs: m.inputs, outputs: m.getLayer('global_average_pooling2d_1').output as TF.SymbolicTensor }));
    mobilenet.catch(() => { mobilenet = null; });
  }
  return mobilenet;
}

/** Features of one frame: MobileNet embedding, or downscaled gray pixels. */
export function featuresOf(tf: typeof TF, net: TF.LayersModel | null, src: HTMLVideoElement | HTMLCanvasElement | HTMLImageElement, kind: 'mobilenet' | 'pixels') {
  return tf.tidy(() => {
    const img = tf.browser.fromPixels(src).toFloat();
    if (kind === 'pixels') {
      const g = tf.image.resizeBilinear(img.mean(2).expandDims(2) as TF.Tensor3D, [32, 32]).div(255);
      return Float32Array.from(g.dataSync());
    }
    const x = tf.image.resizeBilinear(img as TF.Tensor3D, [224, 224]).div(127.5).sub(1).expandDims(0);
    return Float32Array.from((net!.predict(x) as TF.Tensor).dataSync());
  });
}

/**
 * Trains a softmax head on the samples. Every 4th sample of each class is held out for testing (at least one per
 * class), so accuracy measures new images, not memorized ones.
 */
export async function trainHead(tf: typeof TF, samples: { f: Float32Array; cls: number }[], classes: number, cfg: { epochs: number; learningRate: number }, seed: number) {
  const seen = new Array(classes).fill(0);
  const train: typeof samples = [], test: typeof samples = [];
  for (const s of samples) (seen[s.cls]++ % 4 === 3 ? test : train).push(s);
  for (let c = 0; c < classes; c++) if (!test.some((s) => s.cls === c)) { const i = train.findIndex((s) => s.cls === c); if (i >= 0) test.push(...train.splice(i, 1)); }
  const dim = samples[0]!.f.length;
  const head = tf.sequential({ layers: [tf.layers.dense({ inputShape: [dim], units: classes, activation: 'softmax', kernelInitializer: tf.initializers.glorotUniform({ seed }) })] });
  head.compile({ optimizer: tf.train.adam(cfg.learningRate), loss: 'sparseCategoricalCrossentropy' });
  const stack = (s: typeof samples) => tf.tensor2d(s.flatMap((x) => Array.from(x.f)), [s.length, dim]);
  const xs = stack(train), ys = tf.tensor1d(train.map((s) => s.cls));
  await head.fit(xs, ys, { epochs: cfg.epochs, batchSize: 16, shuffle: false, verbose: 0 });
  const pred = tf.tidy(() => (head.predict(stack(test)) as TF.Tensor2D).argMax(1).dataSync());
  tf.dispose([xs, ys]);
  const acc = test.length ? test.reduce((a, s, i) => a + (pred[i] === s.cls ? 1 : 0), 0) / test.length : 0;
  return { head, accuracy: acc, testSize: test.length };
}

// ---------------------------------------------------------------- 6.8 adversarial

/** A quick MNIST classifier to attack: a small CNN, 2 epochs on 10k images. */
export async function attackTarget(tf: typeof TF, onProgress: (p: number) => void) {
  const data = await loadDataset('mnist', 10000);
  const cfg = { dataset: 'mnist', trainSize: 10000, filters1: 8, filters2: 16, dense: 32, dropout: 0, augment: false, epochs: 2, learningRate: 0.003 } as const;
  const model = await train(tf, cfg, 11, data, () => {}, onProgress, () => false);
  return { model, test: data.test };
}

/**
 * Perturbs each image by ε·sign(∂loss/∂pixel) (FGSM), or by random ±ε noise of the same size for comparison,
 * clipped to 0..1. Returns the adversarial images and the new predictions.
 */
export function perturb(tf: typeof TF, model: TF.LayersModel, x: Float32Array, y: Uint8Array, n: number, attack: 'fgsm' | 'random', eps: number, seed: number) {
  return tf.tidy(() => {
    const xs = tf.tensor4d(x, [n, 28, 28, 1]);
    let dir: TF.Tensor;
    if (attack === 'fgsm') {
      const ys = tf.oneHot(tf.tensor1d(y, 'int32'), 10);
      dir = tf.grad((inp: TF.Tensor) => tf.losses.softmaxCrossEntropy(ys, (model.predict(inp) as TF.Tensor).add(1e-7).log()))(xs).sign();
    } else {
      dir = tf.randomUniform([n, 28, 28, 1], 0, 1, 'float32', seed).greater(0.5).toFloat().mul(2).sub(1);
    }
    const adv = xs.add(dir.mul(eps)).clipByValue(0, 1);
    return { adv: Float32Array.from(adv.dataSync()), pred: Int32Array.from((model.predict(adv) as TF.Tensor).argMax(1).dataSync()) };
  });
}
