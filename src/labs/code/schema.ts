import { z } from 'zod';

/** One check: Python that raises AssertionError (with a message) when the learner's code is wrong. */
export const codeTestSchema = z.object({
  name: z.string().regex(/^[a-z0-9_]+$/),
  code: z.string().min(1),
});

/**
 * "Fill in the function" exercise a lab exports as a Jupyter notebook (FR-C-09). The learner edits `starter`; the
 * notebook's test cell runs `tests` and `hiddenTests` against the functions it defines. The task text and hints live
 * in the locale files under `Labs.<lab key>.code`, numbered hint1..hint<hints>.
 */
export const codeExerciseSchema = z.object({
  starter: z.string().min(1),
  solution: z.string().min(1),
  tests: z.array(codeTestSchema).min(1),
  hiddenTests: z.array(codeTestSchema).default([]),
  hints: z.number().int().min(1).max(3),
});

export type CodeExercise = z.output<typeof codeExerciseSchema>;
