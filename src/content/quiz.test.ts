import { describe, expect, it } from 'vitest';
import { labs } from '@/labs/registry';
import { pickQuestions, questions } from './quiz';

describe('quiz bank', () => {
  it('has at least 150 questions (FR-R-02) with unique ids', () => {
    expect(questions.length).toBeGreaterThanOrEqual(150);
    expect(new Set(questions.map((q) => q.id)).size).toBe(questions.length);
  });

  it('every question links to a lab of its chapter and is complete in both languages', () => {
    for (const q of questions) {
      const lab = labs.find((l) => l.id === q.lab);
      expect(lab?.chapter, q.id).toBe(q.chapter);
      for (const text of [q.en, q.vi]) {
        expect(text.q.trim(), q.id).not.toBe('');
        expect(text.explain.trim(), q.id).not.toBe('');
        expect(text.options, q.id).toHaveLength(4);
        expect(new Set(text.options).size, q.id).toBe(4);
      }
      expect(Number.isInteger(q.answer) && q.answer >= 0 && q.answer < 4, q.id).toBe(true);
    }
  });

  it('covers every lab', () => {
    for (const l of labs) expect(questions.some((q) => q.lab === l.id), l.id).toBe(true);
  });

  it('correct answers are not concentrated in one position', () => {
    const counts = [0, 1, 2, 3].map((k) => questions.filter((q) => q.answer === k).length);
    for (const c of counts) expect(c / questions.length).toBeLessThan(0.4);
  });

  it('picks a seeded random subset', () => {
    expect(pickQuestions(questions, 20, 7)).toEqual(pickQuestions(questions, 20, 7));
    expect(pickQuestions(questions, 20, 7)).toHaveLength(20);
  });
});
