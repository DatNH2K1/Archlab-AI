import { z } from 'zod';
import { nn2dConfigSchema } from '@/engine/config';
import { type ChapterId, chapterSlugs } from './chapters';

export const metricSchema = z.enum(['test_accuracy', 'test_loss', 'train_loss', 'params', 'epochs']);

export const challengeSchema = z.object({
  metric: metricSchema,
  op: z.enum(['>=', '<=']),
  value: z.number(),
});

export const labSchema = z.object({
  id: z.string().regex(/^ch\d{2}\.[a-z0-9-]+$/),
  /** URL segment, unique within its chapter: /learn/<chapter slug>/<slug>/ */
  slug: z.string().regex(/^[a-z0-9]+(-[a-z0-9]+)*$/),
  chapter: z.enum(Object.keys(chapterSlugs) as [ChapterId, ...ChapterId[]]),
  modality: z.enum(['tabular', 'timeseries', 'image', 'audio', 'video', 'text', 'generative', 'rl']),
  playground: z.literal('nn2d'),
  seed: z.number().int(),
  initialConfig: nn2dConfigSchema,
  locked: z.array(nn2dConfigSchema.keyof()).default([]),
  /** Entry i is star i+1; a star requires all of its conditions plus those of every earlier star. */
  stars: z.array(z.array(challengeSchema).min(1)).min(1).max(3),
  solution: nn2dConfigSchema,
  naive: z.array(nn2dConfigSchema).min(1),
});

export type LabDefinition = z.input<typeof labSchema>;
export type Challenge = z.infer<typeof challengeSchema>;
