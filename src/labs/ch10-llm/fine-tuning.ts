import type { LabDefinition } from '../schema';

const start = { mode: 'none', rank: 4, steps: 100, learningRate: 0.003 } as const;

/** Lab 10.7 Fine-tuning: teach the prose-trained mini GPT to write verse, without forgetting prose. */
export const fineTuningLab: LabDefinition = {
  id: 'ch10.fine-tuning',
  slug: 'fine-tuning',
  chapter: 'ch10',
  modality: 'text',
  playground: 'finetune',
  seed: 0,
  initialConfig: start,
  locked: ['rank'],
  // Measured in the browser: original 3.26 / 0; full fine-tuning 100 steps 2.52 / 1.24; freeze 100 steps 2.38 / 0.66.
  stars: [
    [{ metric: 'style_loss', op: '<=', value: 2.8 }],
    [{ metric: 'style_loss', op: '<=', value: 2.5 }],
    [{ metric: 'style_loss', op: '<=', value: 2.5 }, { metric: 'forgetting', op: '<=', value: 0.8 }],
  ],
  solution: { ...start, mode: 'freeze' },
  naive: [start],
};
