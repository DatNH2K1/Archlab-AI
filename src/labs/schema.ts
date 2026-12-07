import { z } from 'zod';
import { nn2dConfigSchema } from '@/engine/config';
import { type ChapterId, chapterSlugs } from './chapters';

export const metricSchema = z.enum(['test_accuracy', 'test_loss', 'train_loss', 'params', 'epochs']);

export const challengeSchema = z.object({
  metric: metricSchema,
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
};

/** Training lab on the Neural Net 2D playground, scored on final metrics. */
export const nn2dLabSchema = z.object({
  ...labBase,
  playground: z.literal('nn2d'),
  initialConfig: nn2dConfigSchema,
  locked: z.array(nn2dConfigSchema.keyof()).default([]),
  /** Entry i is star i+1; a star requires all of its conditions plus those of every earlier star. */
  stars: z.array(z.array(challengeSchema).min(1)).min(1).max(3),
  solution: nn2dConfigSchema,
  naive: z.array(nn2dConfigSchema).min(1),
});

/**
 * Step-through backpropagation lab on a 2-2-1 network. The learner predicts the sign of each weight gradient
 * before it is revealed. Stars: finish the walkthrough, then reach `goodPredictions`, then all predictions right.
 */
export const backpropLabSchema = z.object({
  ...labBase,
  playground: z.literal('backprop'),
  goodPredictions: z.number().int().min(1),
});

export const labSchema = z.discriminatedUnion('playground', [nn2dLabSchema, backpropLabSchema]);

export type LabDefinition = z.input<typeof labSchema>;
export type Nn2dLab = z.output<typeof nn2dLabSchema>;
export type BackpropLab = z.output<typeof backpropLabSchema>;
/** Number of star tiers a lab offers. */
export const starCount = (lab: z.output<typeof labSchema>) => (lab.playground === 'nn2d' ? lab.stars.length : 3);
export type Challenge = z.infer<typeof challengeSchema>;
