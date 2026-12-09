import type { LabDefinition } from '../schema';

/** Lab 9.2 Bag-of-words and TF-IDF: a spam filter from word counts. */
export const tfidfLab: LabDefinition = {
  id: 'ch09.tfidf',
  slug: 'bag-of-words-tfidf',
  chapter: 'ch09',
  modality: 'text',
  playground: 'spam',
  seed: 0,
  initialConfig: { lowercase: false, stopwords: false, weighting: 'count', model: 'centroid', threshold: -3 },
  stars: [
    [{ metric: 'f1', op: '>=', value: 0.8 }],
    [{ metric: 'f1', op: '>=', value: 0.9 }],
    // A smaller vocabulary (lowercase, no stop words) that keeps the score.
    [{ metric: 'f1', op: '>=', value: 0.95 }, { metric: 'vocab_size', op: '<=', value: 170 }],
  ],
  solution: { lowercase: true, stopwords: true, weighting: 'count', model: 'nb', threshold: 1 },
  naive: [
    { lowercase: false, stopwords: false, weighting: 'count', model: 'centroid', threshold: -3 },
    { lowercase: false, stopwords: true, weighting: 'binary', model: 'centroid', threshold: 3 },
  ],
};
