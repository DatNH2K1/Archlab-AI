import type { LabDefinition } from '../schema';

const start = { chunkSize: 6, overlap: 0, method: 'keyword', topK: 3 } as const;

/** Lab 10.9 Embeddings and RAG: chunk a handbook and retrieve the right passage for each question. */
export const ragLab: LabDefinition = {
  id: 'ch10.rag',
  slug: 'rag',
  chapter: 'ch10',
  modality: 'text',
  playground: 'rag',
  seed: 0,
  initialConfig: start,
  locked: [],
  // Keyword search answers at most 1 of 5 (the questions are paraphrased); embeddings with 2-sentence chunks answer 5.
  stars: [
    [{ metric: 'answers_correct', op: '>=', value: 3 }],
    [{ metric: 'answers_correct', op: '>=', value: 4 }],
    [{ metric: 'answers_correct', op: '>=', value: 5 }],
  ],
  solution: { chunkSize: 2, overlap: 1, method: 'embedding', topK: 2 },
  naive: [start, { ...start, chunkSize: 2, topK: 2 }],
};
