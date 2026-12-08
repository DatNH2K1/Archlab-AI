import { backpropCode } from '../code/exercises';
import type { LabDefinition } from '../schema';

/** Lab 3.3 Backpropagation step by step: forward pass, loss, then gradients layer by layer on a 2-2-1 network. */
export const backpropLab: LabDefinition = {
  id: 'ch03.backprop',
  slug: 'backpropagation-step-by-step',
  chapter: 'ch03',
  modality: 'tabular',
  playground: 'backprop',
  seed: 3,
  code: backpropCode,
  goodPredictions: 4,
};
