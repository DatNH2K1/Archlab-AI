import ch00 from '@/locales/quiz/ch00.json';
import ch01 from '@/locales/quiz/ch01.json';
import ch02 from '@/locales/quiz/ch02.json';
import ch03 from '@/locales/quiz/ch03.json';
import ch04 from '@/locales/quiz/ch04.json';
import ch05 from '@/locales/quiz/ch05.json';
import ch06 from '@/locales/quiz/ch06.json';
import ch07 from '@/locales/quiz/ch07.json';
import ch08 from '@/locales/quiz/ch08.json';
import ch09 from '@/locales/quiz/ch09.json';
import ch10 from '@/locales/quiz/ch10.json';
import ch11 from '@/locales/quiz/ch11.json';
import ch12 from '@/locales/quiz/ch12.json';
import ch13 from '@/locales/quiz/ch13.json';
import { createRng, shuffle } from '@/core/random';
import type { ChapterId } from '@/labs/chapters';

/** Scenario question bank (FR-R-02). Text lives under src/locales/quiz, one file per chapter, both languages. */
export type QuizText = { q: string; options: string[]; explain: string };
export type Question = { id: string; lab: string; answer: number; en: QuizText; vi: QuizText; chapter: ChapterId };

const files: Record<ChapterId, Omit<Question, 'chapter'>[]> = { ch00, ch01, ch02, ch03, ch04, ch05, ch06, ch07, ch08, ch09, ch10, ch11, ch12, ch13 };

export const questions: Question[] = (Object.entries(files) as [ChapterId, Omit<Question, 'chapter'>[]][])
  .flatMap(([chapter, qs]) => qs.map((q) => ({ ...q, chapter })));

export const quizChapters = Object.keys(files) as ChapterId[];

/** `n` questions from `pool` in a random order fixed by `seed`. */
export const pickQuestions = (pool: readonly Question[], n: number, seed: number) => shuffle(pool.slice(), createRng(seed)).slice(0, n);
