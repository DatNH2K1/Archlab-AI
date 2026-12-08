import { z } from 'zod';
import { attention, entropy } from '@/core/attention';
import { bpeTokens, byteTokens, charTokens, trainBPE, wordTokens } from '@/core/text';
import data from '@/content/tokenizer-corpus.json';

// ---------------------------------------------------------------- 9.1 tokenization

export const tokenizeConfigSchema = z.object({
  text: z.enum(['en', 'vi']),
  method: z.enum(['char', 'word', 'byte', 'bpe']),
  merges: z.number().int().min(0).max(600),
  /** The learner's guess for the hidden count: Vietnamese sample, BPE at `merges`. */
  guess: z.number().int().min(0).max(300),
});
export type TokenizeConfig = z.infer<typeof tokenizeConfigSchema>;
export type TokenizeMetrics = { guess_error: number };

const bpeCache = new Map<number, ReturnType<typeof trainBPE>>();
const bpe = (merges: number) => {
  if (!bpeCache.has(merges)) bpeCache.set(merges, trainBPE(data.corpus, merges));
  return bpeCache.get(merges)!;
};

export const samples = data.samples as Record<TokenizeConfig['text'], string>;

export function tokenize(text: string, method: TokenizeConfig['method'], merges: number): string[] {
  switch (method) {
    case 'char': return charTokens(text);
    case 'word': return wordTokens(text);
    case 'byte': return byteTokens(text).map((t) => t.text);
    case 'bpe': return bpeTokens(text, bpe(merges)).map((t) => t.text);
  }
}

export function runTokenize(cfg: TokenizeConfig) {
  const tokens = tokenize(samples[cfg.text], cfg.method, cfg.merges);
  const target = tokenize(samples.vi, 'bpe', cfg.merges).length;
  const metrics: TokenizeMetrics = { guess_error: Math.abs(cfg.guess - target) / target };
  return { tokens, target, metrics };
}

// ---------------------------------------------------------------- 10.1 attention

/** Example sentence; each token has hand-made features so the attention pattern is explainable. */
export const sentence = ['The', 'animal', "didn't", 'cross', 'the', 'street', 'because', 'it', 'was', 'too', 'tired'];
// Features: animate noun, place noun, pronoun, verb, state adjective, function word.
const F = { animal: 0, place: 1, pronoun: 2, verb: 3, state: 4, func: 5 } as const;
const kinds: (keyof typeof F)[] = ['func', 'animal', 'verb', 'verb', 'func', 'place', 'func', 'pronoun', 'verb', 'func', 'state'];
const X = kinds.map((k) => Array.from({ length: 6 }, (_, i) => (i === F[k] ? 1 : 0) + 0.1));
/** What each kind of token looks for: a pronoun seeks an animate noun, a verb its place object, a state its subject. */
const Wq = Array.from({ length: 6 }, (_, r) => Array.from({ length: 6 }, (_, c) => {
  const looks: Record<number, number> = { [F.pronoun]: F.animal, [F.verb]: F.place, [F.state]: F.pronoun, [F.func]: F.func, [F.animal]: F.animal, [F.place]: F.place };
  return looks[c] === r ? 6 : 0;
}));
const eye = Array.from({ length: 6 }, (_, r) => Array.from({ length: 6 }, (_, c) => (r === c ? 1 : 0)));
/** Query positions in the challenge, with the key the learner should predict. */
export const attentionQuestions = [7, 3, 10];

export const attentionConfigSchema = z.object({
  scale: z.boolean(),
  temperature: z.number().min(0.1).max(5),
  causal: z.boolean(),
  /** Predicted most-attended key for each challenge query (-1 = not answered). */
  predictions: z.array(z.number().int().min(-1).max(sentence.length - 1)).length(attentionQuestions.length),
});
export type AttentionConfig = z.infer<typeof attentionConfigSchema>;
export type AttentionMetrics = { attention_correct: number; mean_entropy: number };

export function runAttention(cfg: AttentionConfig) {
  const a = attention(X, Wq, eye, eye, cfg);
  const argmax = (w: number[]) => w.indexOf(Math.max(...w));
  // Answers come from the reference setting, so a learner cannot score by changing the temperature.
  const ref = attention(X, Wq, eye, eye, { scale: true, temperature: 1, causal: false });
  const answers = attentionQuestions.map((q) => argmax(ref.weights[q]!));
  const metrics: AttentionMetrics = {
    attention_correct: cfg.predictions.filter((p, i) => p === answers[i]).length,
    mean_entropy: a.weights.reduce((s, w) => s + entropy(w), 0) / a.weights.length,
  };
  return { ...a, answers, metrics };
}
