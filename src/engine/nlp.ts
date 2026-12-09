import { z } from 'zod';
import { cosine, f1Score, fitCentroid, fitNaiveBayes, fitVectorizer, words } from '@/core/bow';
import { createRng, shuffle } from '@/core/random';
import { pca } from '@/core/unsupervised';
import sms from '@/content/sms-fragments.json';

// ---------------------------------------------------------------- 9.2 bag-of-words & TF-IDF

export const spamConfigSchema = z.object({
  lowercase: z.boolean(),
  stopwords: z.boolean(),
  weighting: z.enum(['binary', 'count', 'tfidf']),
  model: z.enum(['centroid', 'nb']),
  /** Decision threshold on the model's score (centroid: cosine gap; naive Bayes: log-odds). */
  threshold: z.number().min(-5).max(5),
});
export type SpamConfig = z.infer<typeof spamConfigSchema>;
export type SpamMetrics = { f1: number; precision: number; recall: number; vocab_size: number };

export type Message = { text: string; spam: number };

/**
 * Messages join two fragments of the same class. A third of the fragments are held out and every test message
 * contains one of them, so the test set checks that the model learned words that generalize.
 */
export function smsData(seed: number) {
  const rng = createRng(seed);
  const pick = (frags: readonly string[]) => frags[Math.floor(rng.next() * frags.length)]!;
  const build = (first: readonly string[], second: readonly string[], spam: number, n: number) => Array.from({ length: n }, () => {
    const a = pick(first);
    let b = a;
    while (b === a) b = pick(second);
    return { text: `${a} ${b}`, spam };
  });
  const split = (frags: string[]) => { const s = shuffle(frags, rng); return [s.slice(0, 20), s.slice(20)] as const; };
  const [hamTrain, hamTest] = split(sms.ham);
  const [spamTrain, spamTest] = split(sms.spam);
  // Spam is the minority, as in real inboxes.
  const train = shuffle([...build(hamTrain, hamTrain, 0, 120), ...build(spamTrain, spamTrain, 1, 40)], rng);
  // Each test message has one fragment the model never saw.
  const test = shuffle([...build(hamTest, hamTrain, 0, 60), ...build(spamTest, spamTrain, 1, 20)], rng);
  return { train, test };
}

export function runSpam(cfg: SpamConfig, seed: number) {
  const { train, test } = smsData(seed);
  const tok = (m: Message) => words(m.text, cfg.lowercase);
  const vec = fitVectorizer(train.map(tok), cfg.weighting, cfg.stopwords);
  const Xtr = train.map((m) => vec.transform(tok(m)));
  const ytr = train.map((m) => m.spam);
  const score = cfg.model === 'nb' ? fitNaiveBayes(Xtr, ytr, vec.vocab.length) : fitCentroid(Xtr, ytr);
  const scores = test.map((m) => score(vec.transform(tok(m))));
  // The centroid score lives in -1..1, so the slider is scaled down for it.
  const cut = cfg.model === 'nb' ? cfg.threshold : cfg.threshold / 10;
  const pred = scores.map((s) => (s > cut ? 1 : 0));
  const { f1, precision, recall } = f1Score(test.map((m) => m.spam), pred);
  const metrics: SpamMetrics = { f1, precision, recall, vocab_size: vec.vocab.length };
  // Words that push hardest towards spam, for the "what the model learned" list.
  const weights = vec.vocab.map((w, i) => {
    const x = new Map([[i, 1]]);
    return { word: w, weight: score(x) - score(new Map()), idf: vec.idf[i]! };
  });
  return { test, scores, pred, metrics, weights, cut };
}

// ---------------------------------------------------------------- 9.3 word embeddings

// Hand-made features, so every direction means something a learner can name.
const dims = ['royal', 'male', 'female', 'young', 'country', 'capital', 'asia', 'europe', 'verb', 'past', 'animal', 'plural', 'food'] as const;
type Dim = (typeof dims)[number];
const raw: Record<string, Partial<Record<Dim, number>>> = {
  king: { royal: 1, male: 1 }, queen: { royal: 1, female: 1 }, prince: { royal: 1, male: 1, young: 1 }, princess: { royal: 1, female: 1, young: 1 },
  man: { male: 1 }, woman: { female: 1 }, boy: { male: 1, young: 1 }, girl: { female: 1, young: 1 },
  france: { country: 1, europe: 1 }, paris: { capital: 1, europe: 1 }, italy: { country: 1, europe: 1, food: 0.3 }, rome: { capital: 1, europe: 1 },
  japan: { country: 1, asia: 1 }, tokyo: { capital: 1, asia: 1 }, vietnam: { country: 1, asia: 1, food: 0.2 }, hanoi: { capital: 1, asia: 1 },
  walk: { verb: 1 }, walked: { verb: 1, past: 1 }, swim: { verb: 1, animal: 0.6 }, swam: { verb: 1, past: 1, animal: 0.6 },
  eat: { verb: 1, food: 0.6 }, ate: { verb: 1, past: 1, food: 0.6 }, run: { verb: 1 }, ran: { verb: 1, past: 1 },
  cat: { animal: 1 }, cats: { animal: 1, plural: 1 }, dog: { animal: 1, male: 0.1 }, dogs: { animal: 1, plural: 1, male: 0.1 },
  fish: { animal: 1, food: 0.6 }, apple: { food: 1 }, apples: { food: 1, plural: 1 }, rice: { food: 1, asia: 0.4 }, pho: { food: 1, asia: 0.6 },
};
export const vocabulary = Object.keys(raw);

/** Deterministic embedding table: the hand-made features plus small noise so the space is not perfectly clean. */
export function embeddings(seed = 9) {
  const rng = createRng(seed);
  return Object.fromEntries(vocabulary.map((w) => [w, dims.map((d) => (raw[w]![d] ?? 0) + 0.08 * rng.normal())]));
}

/** Words nearest to b − a + c (the "a is to b as c is to ?" query), excluding the three inputs. */
export function analogy(E: Record<string, number[]>, a: string, b: string, c: string, k = 5) {
  const target = E[b]!.map((v, i) => v - E[a]![i]! + E[c]![i]!);
  return vocabulary.filter((w) => w !== a && w !== b && w !== c)
    .map((w) => ({ word: w, sim: cosine(target, E[w]!) }))
    .sort((x, y) => y.sim - x.sim).slice(0, k);
}

export const nearest = (E: Record<string, number[]>, word: string, k = 5) => vocabulary.filter((w) => w !== word)
  .map((w) => ({ word: w, sim: cosine(E[word]!, E[w]!) })).sort((x, y) => y.sim - x.sim).slice(0, k);

/** Challenge analogies [a, b, c]: the learner names the word that completes each. */
export const analogyQuestions = [['man', 'king', 'woman'], ['france', 'paris', 'vietnam'], ['walk', 'walked', 'swim']] as const;

export const embedLabConfigSchema = z.object({
  /** Answer for each challenge analogy ('' = not answered). */
  answers: z.array(z.string()).length(analogyQuestions.length),
});
export type EmbedLabConfig = z.infer<typeof embedLabConfigSchema>;
export type EmbedLabMetrics = { analogies_correct: number };

export function runWordVectors(cfg: EmbedLabConfig) {
  const E = embeddings();
  const truth = analogyQuestions.map(([a, b, c]) => analogy(E, a, b, c, 1)[0]!.word);
  const metrics: EmbedLabMetrics = { analogies_correct: cfg.answers.filter((w, i) => w === truth[i]).length };
  const p = pca(vocabulary.map((w) => E[w]!));
  const map = p.project(2);
  return { E, truth, metrics, map };
}
