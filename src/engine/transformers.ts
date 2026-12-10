import { z } from 'zod';
import { fitNaiveBayes, fitVectorizer, words } from '@/core/bow';
import reviews from '@/content/reviews.json';

/**
 * transformers.js loaders for the Whisper and sentiment labs. Weights come from the Hugging Face Hub on first use and
 * the browser caches them (Cache API); nothing is bundled.
 */
type Pipe = (input: unknown, opts?: Record<string, unknown>) => Promise<unknown>;
const pipes = new Map<string, Promise<Pipe>>();

export function loadPipeline(
  task: 'automatic-speech-recognition' | 'sentiment-analysis' | 'text-generation' | 'feature-extraction', model: string,
  onProgress?: (p: number) => void, opts: { dtype?: 'q8' | 'q4'; device?: 'webgpu' | 'wasm' } = {},
) {
  const key = `${task}:${model}:${opts.dtype ?? 'q8'}:${opts.device ?? ''}`;
  if (!pipes.has(key)) {
    const p = (async () => {
      const { env, pipeline } = await import('@huggingface/transformers');
      env.allowLocalModels = false;
      return (await pipeline(task, model, {
        dtype: opts.dtype ?? 'q8',
        ...(opts.device ? { device: opts.device } : {}),
        progress_callback: (e: { status?: string; progress?: number }) => { if (e.status === 'progress' && e.progress !== undefined) onProgress?.(e.progress / 100); },
      })) as unknown as Pipe;
    })();
    p.catch(() => pipes.delete(key));
    pipes.set(key, p);
  }
  return pipes.get(key)!;
}

// ---------------------------------------------------------------- 7.4 speech-to-text

export const WHISPER_MODELS = { tiny: 'Xenova/whisper-tiny.en', base: 'Xenova/whisper-base.en' } as const;
export const WHISPER_RATE = 16000;

/** Sentences the learner reads aloud; WER is measured against the chosen one. */
export const readingSentences = [
  'The quick brown fox jumps over the lazy dog.',
  'Machine learning models learn patterns from data.',
  'Please turn off the lights before you leave the room.',
];

export const whisperConfigSchema = z.object({
  model: z.enum(['tiny', 'base']),
  sentence: z.number().int().min(0).max(readingSentences.length - 1),
  /** Lowercase and strip punctuation before comparing: "Data." and "data" count as the same word. */
  normalize: z.boolean(),
});
export type WhisperConfig = z.infer<typeof whisperConfigSchema>;
export type WhisperMetrics = { wer: number };

const norm = (s: string) => s.toLowerCase().replace(/[^\p{L}\p{N}\s']/gu, ' ');
export const werWords = (s: string, normalize: boolean) => (normalize ? norm(s) : s).split(/\s+/).filter(Boolean);

/** Word error rate: (substitutions + deletions + insertions) / reference words, by edit distance on words. */
export function wordErrorRate(reference: string, hypothesis: string, normalize: boolean) {
  const r = werWords(reference, normalize), h = werWords(hypothesis, normalize);
  let prev = Array.from({ length: h.length + 1 }, (_, j) => j);
  for (let i = 1; i <= r.length; i++) {
    const cur = [i];
    for (let j = 1; j <= h.length; j++) cur[j] = Math.min(prev[j]! + 1, cur[j - 1]! + 1, prev[j - 1]! + (r[i - 1] === h[j - 1] ? 0 : 1));
    prev = cur;
  }
  return r.length ? prev[h.length]! / r.length : 0;
}

// ---------------------------------------------------------------- 9.5 sentiment

export const SENTIMENT_MODEL = 'Xenova/distilbert-base-uncased-finetuned-sst-2-english';

export const sentimentConfigSchema = z.object({
  model: z.enum(['bow', 'distilbert']),
});
export type SentimentConfig = z.infer<typeof sentimentConfigSchema>;
export type SentimentMetrics = { test_accuracy: number };

export const reviewTrain = reviews.train as [string, number][];
export const reviewTest = reviews.test as [string, number][];

/** The from-scratch baseline: naive Bayes on word counts, trained on the 50 training reviews. */
export function bowSentiment() {
  const tok = (s: string) => words(s, true);
  const vec = fitVectorizer(reviewTrain.map(([s]) => tok(s)), 'count', false);
  const score = fitNaiveBayes(reviewTrain.map(([s]) => vec.transform(tok(s))), reviewTrain.map(([, y]) => y), vec.vocab.length);
  // Log-odds to a probability of "positive".
  return (s: string) => 1 / (1 + Math.exp(-score(vec.transform(tok(s)))));
}

export function runBowSentiment() {
  const p = bowSentiment();
  const probs = reviewTest.map(([s]) => p(s));
  const metrics: SentimentMetrics = { test_accuracy: probs.filter((v, i) => (v > 0.5 ? 1 : 0) === reviewTest[i]![1]).length / reviewTest.length };
  return { probs, metrics };
}
