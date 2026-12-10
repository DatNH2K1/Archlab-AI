import type * as TF from '@tensorflow/tfjs';
import { z } from 'zod';
import { countParams, type GptShape, type GptWeights, weightShapes } from '@/core/gpt';
import corpus from '@/content/vi-corpus.json';

/**
 * Chapter 10 mini GPT: the character vocabulary and splits of the Vietnamese corpus, and a TF.js trainer
 * (browser) with the same architecture as the plain inference in src/core/gpt.ts.
 */

export const gptChars = [...new Set(corpus.prose + corpus.verse)].sort();
const index = new Map(gptChars.map((c, i) => [c, i]));
export const gptEncode = (s: string) => [...s].filter((c) => index.has(c)).map((c) => index.get(c)!);
export const gptDecode = (ids: number[]) => ids.map((i) => gptChars[i]).join('');

function split(text: string) {
  const ids = gptEncode(text);
  const cut = Math.floor(ids.length * 0.85);
  return { train: ids.slice(0, cut), val: ids.slice(cut) };
}
export const proseIds = split(corpus.prose);
export const verseIds = split(corpus.verse);

export const gptConfigSchema = z.object({
  dModel: z.number().int().min(8).max(96),
  layers: z.number().int().min(1).max(4),
  heads: z.number().int().min(1).max(8),
  context: z.number().int().min(4).max(64),
  positional: z.boolean(),
  residual: z.boolean(),
  layerNorm: z.boolean(),
  steps: z.number().int().min(50).max(3000),
  learningRate: z.number().positive().max(0.03),
  /** Share of the prose training text used (10.5 scaling). */
  dataFraction: z.number().min(0.1).max(1),
});
export type GptConfig = z.infer<typeof gptConfigSchema>;
export type GptMetrics = { val_loss: number; perplexity: number; params: number; train_loss: number; compute: number };

/** Training compute in billions of operations (GFLOP): about 6 per parameter per training token (forward + backward). */
export const gptCompute = (c: GptConfig) => (6 * gptParams(c) * c.steps * BATCH * c.context) / 1e9;

export const shapeOf = (c: Pick<GptConfig, 'dModel' | 'layers' | 'heads' | 'context' | 'positional' | 'residual' | 'layerNorm'>): GptShape => ({
  vocab: gptChars.length, dModel: c.dModel, layers: c.layers, heads: c.heads, context: c.context,
  positional: c.positional, residual: c.residual, layerNorm: c.layerNorm,
});
export const gptParams = (c: GptConfig) => countParams(shapeOf(c));

/** Heads must divide the model width; the playground snaps to the nearest valid count. */
export const validHeads = (dModel: number) => [1, 2, 4, 8].filter((h) => dModel % h === 0);

export const BATCH = 16;

/** Low-rank adapters on the attention matrices (lab 10.8): W' = W + A·B · (alpha / r). */
export type Lora = { rank: number; A: Record<string, TF.Variable>; B: Record<string, TF.Variable> };

export type TfGpt = { shape: GptShape; vars: Record<string, TF.Variable>; lora?: Lora };

export function createTfGpt(tf: typeof TF, shape: GptShape, seed: number, init?: GptWeights): TfGpt {
  const vars: Record<string, TF.Variable> = {};
  let k = 0;
  for (const [name, [r, c]] of Object.entries(weightShapes(shape))) {
    const std = name === 'emb' || name === 'pos' ? 0.1 : Math.sqrt(1 / r) * (name.endsWith('.o') || name.endsWith('.f2') ? 0.5 : 1);
    vars[name] = tf.variable(init?.[name] ? tf.tensor2d(init[name], [r, c]) : tf.randomNormal([r, c], 0, std, 'float32', seed * 100 + k++), true, name);
  }
  return { shape, vars };
}

export function addLora(tf: typeof TF, m: TfGpt, rank: number, seed: number) {
  const D = m.shape.dModel;
  const A: Record<string, TF.Variable> = {}, B: Record<string, TF.Variable> = {};
  for (let l = 0; l < m.shape.layers; l++) for (const [name, cols] of [[`l${l}.qkv`, 3 * D], [`l${l}.o`, D]] as const) {
    A[name] = tf.variable(tf.randomNormal([D, rank], 0, 1 / Math.sqrt(D), 'float32', seed + l), true);
    B[name] = tf.variable(tf.zeros([rank, cols]), true);
  }
  m.lora = { rank, A, B };
}

const W = (tf: typeof TF, m: TfGpt, name: string): TF.Tensor2D => {
  const base = m.vars[name]!;
  const a = m.lora?.A[name];
  return a ? tf.add(base, tf.mul(tf.matMul(a, m.lora!.B[name]!), 2 / m.lora!.rank)) as TF.Tensor2D : base as TF.Tensor2D;
};

/** Logits [B·T, vocab] for ids [B, T]. Mirrors gptForward in src/core/gpt.ts. */
export function tfForward(tf: typeof TF, m: TfGpt, ids: TF.Tensor2D) {
  const s = m.shape, [Bn, T] = ids.shape as [number, number], D = s.dModel, H = s.heads;
  const ln = (x: TF.Tensor) => {
    if (!s.layerNorm) return x;
    const { mean, variance } = tf.moments(x, -1, true);
    return tf.div(tf.sub(x, mean), tf.sqrt(tf.add(variance, 1e-5)));
  };
  const proj = (x: TF.Tensor, name: string, cols: number) => tf.reshape(tf.matMul(tf.reshape(x, [Bn * T, -1]), W(tf, m, name)), [Bn, T, cols]);
  let x: TF.Tensor = tf.gather(m.vars.emb!, ids);
  if (s.positional) x = tf.add(x, tf.slice(m.vars.pos!, [0, 0], [T, D]));
  const mask = tf.mul(tf.sub(1, tf.linalg.bandPart(tf.ones([T, T]), -1, 0)), -1e9);
  for (let l = 0; l < s.layers; l++) {
    const qkv = tf.transpose(tf.reshape(proj(ln(x), `l${l}.qkv`, 3 * D), [Bn, T, 3, H, D / H]), [2, 0, 3, 1, 4]);
    const [q, k, v] = tf.unstack(qkv) as [TF.Tensor4D, TF.Tensor4D, TF.Tensor4D];
    const a = tf.softmax(tf.add(tf.div(tf.matMul(q, k, false, true), Math.sqrt(D / H)), mask));
    const att = tf.reshape(tf.transpose(tf.matMul(a, v), [0, 2, 1, 3]), [Bn, T, D]);
    const o = proj(att, `l${l}.o`, D);
    x = s.residual ? tf.add(x, o) : o;
    const f = proj(tf.relu(proj(ln(x), `l${l}.f1`, 4 * D)), `l${l}.f2`, D);
    x = s.residual ? tf.add(x, f) : f;
  }
  return tf.matMul(tf.reshape(ln(x), [Bn * T, D]), m.vars.head! as TF.Tensor2D);
}

function batch(ids: number[], T: number, rng: () => number) {
  const xs: number[][] = [], ys: number[] = [];
  for (let b = 0; b < BATCH; b++) {
    const s = Math.floor(rng() * (ids.length - T - 1));
    xs.push(ids.slice(s, s + T));
    ys.push(...ids.slice(s + 1, s + T + 1));
  }
  return { xs, ys };
}

/**
 * Trains `steps` Adam steps on `ids`, calling `onStep` every `every` steps with the mean training loss so far in that
 * window. `trainable` picks which variables move (fine-tuning, LoRA); all of them by default.
 */
export async function tfTrain(
  tf: typeof TF, m: TfGpt, ids: number[], opts: { steps: number; learningRate: number; seed: number; trainable?: TF.Variable[]; every?: number },
  onStep: (step: number, loss: number) => void, stopped: () => boolean = () => false,
) {
  const opt = tf.train.adam(opts.learningRate);
  let seed = opts.seed * 7919 + 1;
  const rng = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
  const T = m.shape.context, every = opts.every ?? 25;
  const vars = opts.trainable ?? [...Object.values(m.vars), ...(m.lora ? [...Object.values(m.lora.A), ...Object.values(m.lora.B)] : [])];
  let acc = 0;
  for (let step = 1; step <= opts.steps && !stopped(); step++) {
    const { xs, ys } = batch(ids, T, rng);
    const loss = tf.tidy(() => {
      const x = tf.tensor2d(xs, [BATCH, T], 'int32');
      const y = tf.oneHot(tf.tensor1d(ys, 'int32'), m.shape.vocab);
      return opt.minimize(() => tf.losses.softmaxCrossEntropy(y, tfForward(tf, m, x)) as TF.Scalar, true, vars)!;
    });
    acc += (await loss.data())[0]!;
    loss.dispose();
    if (step % every === 0) { onStep(step, acc / every); acc = 0; await tf.nextFrame(); }
  }
  opt.dispose();
}

/** Copies the variables (with LoRA merged in) to plain arrays for the TypeScript inference. */
export function exportWeights(tf: typeof TF, m: TfGpt): GptWeights {
  return tf.tidy(() => Object.fromEntries(Object.keys(m.vars).map((k) => [k, Float32Array.from(W(tf, m, k).dataSync())])));
}

export const disposeGpt = (m: TfGpt) => {
  Object.values(m.vars).forEach((v) => v.dispose());
  if (m.lora) [...Object.values(m.lora.A), ...Object.values(m.lora.B)].forEach((v) => v.dispose());
};

// ---------------------------------------------------------------- 10.7 fine-tuning, 10.8 LoRA

export const finetuneConfigSchema = z.object({
  /** full: every weight moves; freeze: only the last block and the output head; lora: low-rank adapters only. */
  mode: z.enum(['none', 'full', 'freeze', 'lora']),
  rank: z.number().int().min(1).max(16),
  steps: z.number().int().min(0).max(1000),
  learningRate: z.number().positive().max(0.03),
});
export type FinetuneConfig = z.infer<typeof finetuneConfigSchema>;
export type FinetuneMetrics = { style_loss: number; forgetting: number; trainable_pct: number };

/** Variables that a fine-tuning mode trains, and their share of all model weights. */
export function trainableVars(m: TfGpt, mode: FinetuneConfig['mode']) {
  const all = Object.values(m.vars);
  const total = all.reduce((s, v) => s + v.size, 0);
  let vars: TF.Variable[] = [];
  if (mode === 'full') vars = all;
  if (mode === 'freeze') vars = Object.entries(m.vars).filter(([k]) => k === 'head' || k.startsWith(`l${m.shape.layers - 1}.`)).map(([, v]) => v);
  if (mode === 'lora' && m.lora) vars = [...Object.values(m.lora.A), ...Object.values(m.lora.B)];
  return { vars, pct: (100 * vars.reduce((s, v) => s + v.size, 0)) / total };
}
