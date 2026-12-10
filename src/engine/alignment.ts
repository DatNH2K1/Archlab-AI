import { z } from 'zod';

/**
 * Lab 10.11 alignment: SFT, reward models, RLHF and DPO explained with a toy preference example and a quiz.
 * Question and option text live in the locales (Alignment.quiz.<id>); only the answer keys are here.
 */
export const alignmentQuiz = [
  { id: 'sft', options: 3, correct: 1 },
  { id: 'rewardModel', options: 3, correct: 0 },
  { id: 'kl', options: 3, correct: 2 },
  { id: 'dpo', options: 3, correct: 0 },
  { id: 'hacking', options: 3, correct: 1 },
  { id: 'order', options: 3, correct: 2 },
] as const;

export const alignmentConfigSchema = z.object({
  /** Chosen option per question, −1 when unanswered. */
  answers: z.array(z.number().int().min(-1).max(2)).length(alignmentQuiz.length),
  /** DPO strength β in the toy example (does not affect the score). */
  beta: z.number().min(0.05).max(2),
});
export type AlignmentConfig = z.infer<typeof alignmentConfigSchema>;
export type AlignmentMetrics = { quiz_correct: number };

export const alignmentMetrics = (cfg: AlignmentConfig): AlignmentMetrics => ({
  quiz_correct: alignmentQuiz.filter((q, i) => cfg.answers[i] === q.correct).length,
});

/**
 * Toy DPO on three candidate replies with reference log-probabilities. Each preference pair (winner, loser) pushes the
 * policy so that β·(log π/π_ref)(winner) − β·(…)(loser) grows; returns the policy probabilities after `steps` of
 * gradient ascent on log σ of that margin.
 */
export function toyDpo(refLogits: number[], pairs: [number, number][], beta: number, steps: number) {
  const logits = [...refLogits];
  const logp = (l: number[]) => { const m = Math.max(...l); const z = Math.log(l.reduce((s, v) => s + Math.exp(v - m), 0)) + m; return l.map((v) => v - z); };
  const ref = logp(refLogits);
  for (let s = 0; s < steps; s++) {
    const lp = logp(logits);
    const p = lp.map(Math.exp);
    const grad = new Array(logits.length).fill(0);
    for (const [w, l] of pairs) {
      const margin = beta * ((lp[w]! - ref[w]!) - (lp[l]! - ref[l]!));
      const g = beta * (1 - 1 / (1 + Math.exp(-margin)));
      // d(log p_w − log p_l)/d logit_k = [k = w] − [k = l] (the softmax terms cancel).
      grad[w] += g; grad[l] -= g;
    }
    for (let k = 0; k < logits.length; k++) logits[k]! += 0.5 * grad[k];
  }
  return logp(logits).map(Math.exp);
}
