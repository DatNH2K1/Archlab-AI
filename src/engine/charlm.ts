import { z } from 'zod';
import { bitsPerChar, createRnn, trainNgram } from '@/core/charmodel';
import { createRng } from '@/core/random';
import corpus from '@/content/char-corpus.json';

// ---------------------------------------------------------------- 9.4 character-level text models

export const charLmConfigSchema = z.object({
  model: z.enum(['ngram', 'rnn']),
  /** n-gram order: the next character depends on the previous order − 1 characters. */
  order: z.number().int().min(1).max(8),
  hidden: z.number().int().min(4).max(64),
  /** Truncated BPTT length: how many steps back the gradient reaches. */
  seqLen: z.number().int().min(2).max(48),
  epochs: z.number().int().min(1).max(30),
  learningRate: z.number().positive().max(0.1),
  /** Sampling temperature; changes the generated text, not the score. */
  temperature: z.number().min(0.1).max(2),
});
export type CharLmConfig = z.infer<typeof charLmConfigSchema>;
export type CharLmMetrics = { val_bpc: number; train_bpc: number; params: number };

export const chars = [...new Set(corpus.text)].sort();
const index = new Map(chars.map((c, i) => [c, i]));
export const encode = (s: string) => [...s].filter((c) => index.has(c)).map((c) => index.get(c)!);
export const decode = (ids: number[]) => ids.map((i) => chars[i]).join('');

const all = encode(corpus.text);
const cut = Math.floor(all.length * 0.85);
export const trainIds = all.slice(0, cut);
export const valIds = all.slice(cut);

/** Builds the configured model; an RNN trains one epoch per `step()` call so the UI can show progress. */
export function charTrainer(cfg: CharLmConfig, seed: number) {
  if (cfg.model === 'ngram') {
    const m = trainNgram(trainIds, chars.length, cfg.order);
    const metrics: CharLmMetrics = { val_bpc: bitsPerChar(m, valIds), train_bpc: bitsPerChar(m, trainIds), params: m.params };
    return { model: m, done: () => true, step: () => metrics, metrics: () => metrics, curve: [] as number[] };
  }
  const rnn = createRnn(chars.length, cfg.hidden, createRng(seed));
  const curve: number[] = [];
  let epochs = 0, trainBpc = Math.log2(chars.length);
  const metrics = (): CharLmMetrics => ({ val_bpc: bitsPerChar(rnn, valIds), train_bpc: trainBpc, params: rnn.params });
  return {
    model: rnn,
    done: () => epochs >= cfg.epochs,
    step: () => {
      trainBpc = rnn.epoch(trainIds, cfg.seqLen, cfg.learningRate);
      epochs++;
      const m = metrics();
      curve.push(m.val_bpc);
      return m;
    },
    metrics,
    curve,
  };
}

/** Headless run to the end (balance tests). */
export function runCharLm(cfg: CharLmConfig, seed: number) {
  const tr = charTrainer(cfg, seed);
  let m = tr.metrics();
  while (!tr.done()) m = tr.step();
  return { ...tr, metrics: m };
}
