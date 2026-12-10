import { z } from 'zod';
import { countParams, decodeWeights, weightShapes, type GptShape, type GptWeights, gptLoss, nextLogits, softmax } from '@/core/gpt';
import { createRng, type Rng } from '@/core/random';
import corpus from '@/content/vi-corpus.json';
import { gptDecode, gptEncode, proseIds, shapeOf } from './gpt';

/** Labs 10.4 (sampling) and 10.10 (quantization) on the pretrained mini GPT, in plain TypeScript. */

export type Pretrained = { shape: GptShape; weights: GptWeights };
type PretrainedFile = { config: Parameters<typeof shapeOf>[0]; weights: Record<string, string> };
export const pretrainedFrom = (j: PretrainedFile): Pretrained => ({ shape: shapeOf(j.config), weights: decodeWeights(j.weights) });

/** The weights ship as a JSON chunk loaded on demand, so pages without these labs do not download them. */
let cached: Promise<Pretrained> | null = null;
export const loadPretrained = () => (cached ??= import('@/content/mini-gpt.json').then((m) => pretrainedFrom((m.default ?? m) as unknown as PretrainedFile)));

// ---------------------------------------------------------------- 10.4 sampling

export const textSamplingConfigSchema = z.object({
  method: z.enum(['greedy', 'temperature', 'topk', 'topp', 'beam']),
  temperature: z.number().min(0.1).max(2),
  topK: z.number().int().min(1).max(40),
  topP: z.number().min(0.05).max(1),
  beamWidth: z.number().int().min(2).max(8),
});
export type TextSamplingConfig = z.infer<typeof textSamplingConfigSchema>;
export type TextSamplingMetrics = { valid_words: number; distinct: number };

export const SAMPLE_PROMPTS = ['sáng nay ', 'con mèo ', 'mẹ em ', 'buổi tối ', 'ngoài vườn ', 'em thích '];
export const SAMPLE_LENGTH = 60;
const vocabulary = new Set((corpus.prose + ' ' + corpus.verse).split(/[^\p{L}]+/u).filter(Boolean));

/** Picks the next token with the configured rule; `probs` are already softmaxed at the configured temperature. */
export function pickToken(probs: number[], cfg: TextSamplingConfig, rng: Rng) {
  if (cfg.method === 'greedy') return probs.indexOf(Math.max(...probs));
  let cand = probs.map((p, i) => ({ p, i })).sort((a, b) => b.p - a.p);
  if (cfg.method === 'topk') cand = cand.slice(0, cfg.topK);
  if (cfg.method === 'topp') {
    let acc = 0;
    cand = cand.filter((c) => { const keep = acc < cfg.topP; acc += c.p; return keep; });
  }
  const z = cand.reduce((s, c) => s + c.p, 0);
  let r = rng.next() * z;
  for (const c of cand) { r -= c.p; if (r <= 0) return c.i; }
  return cand[cand.length - 1]!.i;
}

/** Beam search: keeps the `width` most likely continuations, scored by total log-probability. */
function beam(m: Pretrained, prompt: number[], n: number, width: number) {
  let beams = [{ ids: prompt, lp: 0 }];
  for (let k = 0; k < n; k++) {
    const next: typeof beams = [];
    for (const b of beams) {
      const p = softmax(nextLogits(m.shape, m.weights, b.ids));
      p.map((v, i) => ({ v, i })).sort((a, c) => c.v - a.v).slice(0, width).forEach(({ v, i }) => next.push({ ids: [...b.ids, i], lp: b.lp + Math.log(v) }));
    }
    beams = next.sort((a, b) => b.lp - a.lp).slice(0, width);
  }
  return beams[0]!.ids;
}

export function generate(m: Pretrained, cfg: TextSamplingConfig, prompt: string, n: number, rng: Rng) {
  const start = gptEncode(prompt);
  if (cfg.method === 'beam') return gptDecode(beam(m, start, n, cfg.beamWidth));
  const ids = [...start];
  const t = cfg.method === 'greedy' ? 1 : cfg.temperature;
  for (let k = 0; k < n; k++) ids.push(pickToken(softmax(nextLogits(m.shape, m.weights, ids), t), cfg, rng));
  return gptDecode(ids);
}

/**
 * valid_words: share of generated words (prompt excluded, last partial word dropped) that exist in the corpus.
 * distinct: share of generated word pairs that are unique across all samples; loops and copies score low.
 */
export function samplingMetrics(texts: string[]): TextSamplingMetrics {
  let words = 0, valid = 0;
  const pairs: string[] = [];
  texts.forEach((t, i) => {
    const gen = t.slice(SAMPLE_PROMPTS[i]!.length).split(/[^\p{L}]+/u).filter(Boolean).slice(0, -1);
    words += gen.length;
    valid += gen.filter((w) => vocabulary.has(w)).length;
    for (let k = 1; k < gen.length; k++) pairs.push(`${gen[k - 1]} ${gen[k]}`);
  });
  return { valid_words: words ? valid / words : 0, distinct: pairs.length ? new Set(pairs).size / pairs.length : 0 };
}

export function runSampling(m: Pretrained, cfg: TextSamplingConfig, seed: number) {
  const rng = createRng(seed);
  const texts = SAMPLE_PROMPTS.map((p) => generate(m, cfg, p, SAMPLE_LENGTH, rng));
  return { texts, metrics: samplingMetrics(texts) };
}

// ---------------------------------------------------------------- 10.10 quantization

export const quantConfigSchema = z.object({
  bits: z.union([z.literal(32), z.literal(16), z.literal(8), z.literal(4), z.literal(3), z.literal(2)]),
  /** One scale per weight matrix, or one per row (finer, a little more storage). */
  granularity: z.enum(['tensor', 'row']),
});
export type QuantConfig = z.infer<typeof quantConfigSchema>;
export type QuantMetrics = { size_pct: number; loss_increase: number; size_kb: number };

/** Rounds to the nearest float16 value (10 mantissa bits). */
function toHalf(v: number) {
  if (v === 0 || !Number.isFinite(v)) return v;
  const e = Math.floor(Math.log2(Math.abs(v)));
  const step = 2 ** (Math.max(e, -14) - 10);
  return Math.round(v / step) * step;
}

/** Symmetric integer quantization: q = round(w / scale) in [−(2^(b−1) − 1), 2^(b−1) − 1], then back to floats. */
export function quantize(w: GptWeights, shape: GptShape, cfg: QuantConfig): GptWeights {
  if (cfg.bits === 32) return w;
  const out: GptWeights = {};
  for (const [name, arr] of Object.entries(w)) {
    if (cfg.bits === 16) { out[name] = arr.map(toHalf); continue; }
    const cols = weightShapes(shape)[name]![1];
    const qmax = 2 ** (cfg.bits - 1) - 1;
    const q = new Float32Array(arr.length);
    const groups = cfg.granularity === 'row' ? arr.length / cols : 1, size = arr.length / groups;
    for (let g = 0; g < groups; g++) {
      let mx = 0;
      for (let i = g * size; i < (g + 1) * size; i++) mx = Math.max(mx, Math.abs(arr[i]!));
      const scale = mx / qmax || 1;
      for (let i = g * size; i < (g + 1) * size; i++) q[i] = Math.round(arr[i]! / scale) * scale;
    }
    out[name] = q;
  }
  return out;
}

/** Storage: bits per weight, plus one 32-bit scale per group for integer formats. */
export function quantSizeKb(shape: GptShape, cfg: QuantConfig) {
  const n = countParams(shape);
  const shapes = Object.values(weightShapes(shape));
  const scales = cfg.bits >= 16 ? 0 : cfg.granularity === 'row' ? shapes.reduce((a, [r]) => a + r, 0) : shapes.length;
  return (n * cfg.bits + scales * 32) / 8 / 1024;
}

export function runQuant(m: Pretrained, cfg: QuantConfig) {
  const base = gptLoss(m.shape, m.weights, proseIds.val);
  const q = quantize(m.weights, m.shape, cfg);
  const loss = gptLoss(m.shape, q, proseIds.val);
  const kb = quantSizeKb(m.shape, cfg);
  return { metrics: { size_pct: (100 * kb) / quantSizeKb(m.shape, { bits: 32, granularity: 'tensor' }), loss_increase: loss - base, size_kb: kb } as QuantMetrics, weights: q };
}
