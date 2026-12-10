import type { LabDefinition } from '../schema';

const start = { mode: 'full', rank: 4, steps: 300, learningRate: 0.003 } as const;

/** Lab 10.8 LoRA: low-rank adapters reach close to full fine-tuning while training a few percent of the weights. */
export const loraLab: LabDefinition = {
  id: 'ch10.lora',
  slug: 'lora',
  chapter: 'ch10',
  modality: 'text',
  playground: 'lora',
  seed: 0,
  initialConfig: start,
  locked: [],
  // Measured in the browser: full 100 steps 2.52 (100%); freeze 100 steps 2.38 (48.8%); LoRA r=4, 100 steps at 0.01 2.38 (3.6%).
  stars: [
    [{ metric: 'style_loss', op: '<=', value: 2.6 }, { metric: 'trainable_pct', op: '<=', value: 50 }],
    [{ metric: 'style_loss', op: '<=', value: 2.5 }, { metric: 'trainable_pct', op: '<=', value: 10 }],
    [{ metric: 'style_loss', op: '<=', value: 2.45 }, { metric: 'trainable_pct', op: '<=', value: 5 }],
  ],
  solution: { ...start, mode: 'lora', rank: 4, steps: 100, learningRate: 0.01 },
  naive: [start],
};
