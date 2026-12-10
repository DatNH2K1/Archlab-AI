import { describe, expect, it } from 'vitest';
import { countParams, decodeWeights, encodeWeights, gptLoss, type GptShape, weightShapes } from '@/core/gpt';
import { createRng } from '@/core/random';
import { alignmentMetrics, alignmentQuiz, toyDpo } from './alignment';
import { gptChars } from './gpt';
import { finalAnswer, gradeReply, promptTasks } from './prompting';
import { bm25, chunkText, handbook, rankAndGrade } from './rag';

const shape: GptShape = { vocab: gptChars.length, dModel: 8, layers: 1, heads: 2, context: 8, positional: true, residual: true, layerNorm: true };
const randomWeights = () => {
  const rng = createRng(1);
  return Object.fromEntries(Object.entries(weightShapes(shape)).map(([k, [r, c]]) => [k, Float32Array.from({ length: r * c }, () => rng.normal() * 0.1)]));
};

describe('mini GPT inference', () => {
  it('counts parameters from the weight shapes', () => {
    expect(countParams(shape)).toBe(Object.values(randomWeights()).reduce((s, w) => s + w.length, 0));
  });
  it('a random model scores close to a uniform guess', () => {
    const loss = gptLoss(shape, randomWeights(), Array.from({ length: 40 }, (_, i) => i % shape.vocab));
    expect(Math.abs(loss - Math.log(shape.vocab))).toBeLessThan(0.5);
  });
  it('weights survive base64 encoding', () => {
    const w = randomWeights();
    expect(decodeWeights(encodeWeights(w)).emb).toEqual(w.emb);
  });
});

describe('prompting grader', () => {
  it('reads the final answer after "Answer:"', () => {
    expect(finalAnswer('3 × 7 = 21. 21 − 5 = 16.\nAnswer: 16')).toBe('16');
    expect(finalAnswer('positive')).toBe('positive');
  });
  it('accepts only the expected answers', () => {
    const json = promptTasks.find((t) => t.id === 'json')!;
    expect(gradeReply(json, 'Answer: {"name": "Minh", "age": 23}')).toBe(true);
    expect(gradeReply(json, 'Answer: {"name": "Minh", "age": "23"}')).toBe(false);
  });
});

describe('RAG retrieval', () => {
  it('chunks with overlap cover every sentence', () => {
    const chunks = chunkText(handbook, 3, 1);
    expect(handbook.every((s) => chunks.some((c) => c.includes(s)))).toBe(true);
  });
  it('BM25 ranks a chunk with the query words first', () => {
    const scores = bm25(handbook, 'wi-fi network password');
    expect(handbook[scores.indexOf(Math.max(...scores))]).toMatch(/Wi-Fi/);
  });
  it('keyword search alone misses most paraphrased questions', () => {
    expect(rankAndGrade({ chunkSize: 2, overlap: 1, method: 'keyword', topK: 2 }, null, null).metrics.answers_correct).toBeLessThanOrEqual(2);
  });
});

describe('alignment', () => {
  it('scores the quiz', () => {
    expect(alignmentMetrics({ answers: alignmentQuiz.map((q) => q.correct), beta: 1 }).quiz_correct).toBe(alignmentQuiz.length);
  });
  it('DPO moves probability towards the preferred reply', () => {
    const before = toyDpo([0.2, 0.6, 0.1], [], 0.5, 0);
    const after = toyDpo([0.2, 0.6, 0.1], [[0, 1], [0, 2]], 0.5, 40);
    expect(after[0]!).toBeGreaterThan(before[0]!);
    expect(after[1]!).toBeLessThan(before[1]!);
  });
});
