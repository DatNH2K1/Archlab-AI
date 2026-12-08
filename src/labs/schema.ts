import { z } from 'zod';
import { classicConfigSchema } from '@/engine/classic';
import { nn2dConfigSchema } from '@/engine/config';
import { descentConfigSchema } from '@/engine/descent';
import { derivativeConfigSchema, exploreConfigSchema, matrixConfigSchema, samplingConfigSchema } from '@/engine/foundations';
import { regressionConfigSchema } from '@/engine/regression';
import { codeExerciseSchema } from './code/schema';
import { type ChapterId, chapterSlugs } from './chapters';

/** Metrics each playground reports; a challenge may only use its playground's metrics. */
export const playgroundMetrics = {
  nn2d: ['test_accuracy', 'test_loss', 'train_loss', 'params', 'epochs'],
  regression: ['train_mse', 'test_mse', 'test_r2', 'degree'],
  descent: ['final_loss', 'converge_steps'],
  classic: ['test_accuracy', 'train_accuracy', 'precision', 'recall', 'f1', 'support_vectors', 'depth'],
  matrix: ['matrix_error', 'determinant'],
  derivative: ['converge_steps', 'gap', 'slope'],
  sampling: ['abs_skew', 'std_error'],
  explore: ['correct_picks'],
} as const;
export type MetricName = (typeof playgroundMetrics)[keyof typeof playgroundMetrics][number];

export const challengeSchema = z.object({
  metric: z.string() as z.ZodType<MetricName>,
  op: z.enum(['>=', '<=']),
  value: z.number(),
});

const labBase = {
  id: z.string().regex(/^ch\d{2}\.[a-z0-9-]+$/),
  /** URL segment, unique within its chapter: /learn/<chapter slug>/<slug>/ */
  slug: z.string().regex(/^[a-z0-9]+(-[a-z0-9]+)*$/),
  chapter: z.enum(Object.keys(chapterSlugs) as [ChapterId, ...ChapterId[]]),
  modality: z.enum(['tabular', 'timeseries', 'image', 'audio', 'video', 'text', 'generative', 'rl']),
  seed: z.number().int(),
  /** Optional Code mode: the learner implements the lab's core function in Python (FR-C-04). */
  code: codeExerciseSchema.optional(),
};

/**
 * A lab scored on the final metrics of one playground run. Entry i of `stars` is star i+1; a star requires all of
 * its conditions plus those of every earlier star. `solution` must earn every star and each `naive` config none
 * (checked by the balance tests).
 */
function metricLab<K extends keyof typeof playgroundMetrics, S extends z.ZodObject>(kind: K, config: S) {
  return z.object({
    ...labBase,
    playground: z.literal(kind),
    initialConfig: config,
    locked: z.array(config.keyof()).default([]),
    stars: z.array(z.array(challengeSchema).min(1)).min(1).max(3),
    solution: config,
    naive: z.array(config).min(1),
  }).refine((l) => l.stars.flat().every((c) => (playgroundMetrics[kind] as readonly string[]).includes(c.metric)), { message: `challenge metric not reported by ${kind}` });
}

export const nn2dLabSchema = metricLab('nn2d', nn2dConfigSchema);
export const regressionLabSchema = metricLab('regression', regressionConfigSchema);
export const descentLabSchema = metricLab('descent', descentConfigSchema);
export const matrixLabSchema = metricLab('matrix', matrixConfigSchema);
export const derivativeLabSchema = metricLab('derivative', derivativeConfigSchema);
export const samplingLabSchema = metricLab('sampling', samplingConfigSchema);
export const exploreLabSchema = metricLab('explore', exploreConfigSchema);

/** Classic labs also list which models the learner may pick (the lesson is about those, not any model that scores). */
export const classicLabSchema = metricLab('classic', classicConfigSchema).and(z.object({ models: z.array(classicConfigSchema.shape.model).min(1) }));

/**
 * Step-through backpropagation lab on a 2-2-1 network. The learner predicts the sign of each weight gradient
 * before it is revealed. Stars: finish the walkthrough, then reach `goodPredictions`, then all predictions right.
 */
export const backpropLabSchema = z.object({
  ...labBase,
  playground: z.literal('backprop'),
  goodPredictions: z.number().int().min(1),
});

export const labSchema = z.union([
  nn2dLabSchema, regressionLabSchema, descentLabSchema, classicLabSchema,
  matrixLabSchema, derivativeLabSchema, samplingLabSchema, exploreLabSchema, backpropLabSchema,
]);

export type LabDefinition = z.input<typeof labSchema>;
export type Lab = z.output<typeof labSchema>;
export type Nn2dLab = z.output<typeof nn2dLabSchema>;
export type RegressionLab = z.output<typeof regressionLabSchema>;
export type DescentLab = z.output<typeof descentLabSchema>;
export type ClassicLab = z.output<typeof classicLabSchema>;
export type MetricLab = Exclude<Lab, BackpropLab>;
export type BackpropLab = z.output<typeof backpropLabSchema>;
export type Challenge = z.infer<typeof challengeSchema>;
/** Number of star tiers a lab offers. */
export const starCount = (lab: Lab) => (lab.playground === 'backprop' ? 3 : lab.stars.length);
