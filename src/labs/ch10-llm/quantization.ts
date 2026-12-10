import type { LabDefinition } from '../schema';

const start = { bits: 32, granularity: 'tensor' } as const;

/** Lab 10.10 Quantization: store the mini GPT in fewer bits and measure what it costs. */
export const quantizationLab: LabDefinition = {
  id: 'ch10.quantization',
  slug: 'quantization',
  chapter: 'ch10',
  modality: 'text',
  playground: 'quant',
  seed: 0,
  initialConfig: start,
  locked: [],
  // Measured loss increase: fp16 0.00002, int8 0.0001, int4 per matrix 0.20, int4 per row 0.063, int3 per row 0.59.
  stars: [
    [{ metric: 'size_pct', op: '<=', value: 50 }, { metric: 'loss_increase', op: '<=', value: 0.1 }],
    [{ metric: 'size_pct', op: '<=', value: 26 }, { metric: 'loss_increase', op: '<=', value: 0.1 }],
    [{ metric: 'size_pct', op: '<=', value: 15 }, { metric: 'loss_increase', op: '<=', value: 0.1 }],
  ],
  solution: { bits: 4, granularity: 'row' },
  naive: [start, { bits: 2, granularity: 'tensor' }],
};
