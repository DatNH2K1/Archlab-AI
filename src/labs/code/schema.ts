import { z } from 'zod';

/** One graded check: Python that raises AssertionError (with a message) when the learner's code is wrong. */
export const codeTestSchema = z.object({
  name: z.string().regex(/^[a-z0-9_]+$/),
  code: z.string().min(1),
});

/**
 * "Fill in the function" exercise of a lab's Code mode (FR-C-04). The learner edits `starter`; tests run against
 * the functions it defines. `hiddenTests` are graded but their code is not shown. Hints and the task text live in
 * the locale files under `Labs.<lab key>.code`, numbered hint1..hint<hints>.
 */
export const codeExerciseSchema = z.object({
  language: z.literal('python'),
  packages: z.array(z.string()).default(['numpy']),
  starter: z.string().min(1),
  solution: z.string().min(1),
  tests: z.array(codeTestSchema).min(1),
  hiddenTests: z.array(codeTestSchema).default([]),
  hints: z.number().int().min(1).max(3),
});

export type CodeExercise = z.output<typeof codeExerciseSchema>;
export type CodeTestResult = { name: string; ok: boolean; hidden: boolean; message: string };

/** Failed runs before the reference solution unlocks (FR-C-07). */
export const SOLUTION_AFTER_FAILS = 3;

const pyStr = (s: string) => JSON.stringify(s);

/**
 * Python program that runs the learner's code in a fresh namespace, then each test in its own copy of it, and
 * leaves a JSON list of results in `__result`. A load error fails every test with that error.
 */
export function buildProgram(ex: Pick<CodeExercise, 'tests' | 'hiddenTests'>, userCode: string) {
  const tests = [...ex.tests.map((t) => ({ ...t, hidden: false })), ...ex.hiddenTests.map((t) => ({ ...t, hidden: true }))];
  return `
import json, math, traceback
import numpy as np

def close(a, b, tol=1e-6):
    return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol, rtol=tol))

def __short(e):
    msg = str(e) or type(e).__name__
    return msg if isinstance(e, AssertionError) else f"{type(e).__name__}: {msg}"

__tests = json.loads(${pyStr(JSON.stringify(tests))})
__out = []
__ns = {'np': np}
__load_error = None
try:
    exec(compile(${pyStr(userCode)}, '<your code>', 'exec'), __ns)
except Exception as e:
    __load_error = ''.join(traceback.format_exception_only(type(e), e)).strip()

for __t in __tests:
    if __load_error:
        __out.append({'name': __t['name'], 'ok': False, 'hidden': __t['hidden'], 'message': __load_error})
        continue
    __env = dict(__ns)
    __env['close'] = close
    try:
        exec(__t['code'], __env)
        __out.append({'name': __t['name'], 'ok': True, 'hidden': __t['hidden'], 'message': ''})
    except Exception as e:
        __out.append({'name': __t['name'], 'ok': False, 'hidden': __t['hidden'], 'message': __short(e)})

__result = json.dumps(__out)
`;
}
