import type { LabDefinition } from '../schema';

/**
 * Lab 6.8 Adversarial examples: fool an MNIST CNN with the smallest FGSM perturbation. Browser-trained; checked in the
 * browser: FGSM fooled 44% at ε 0.15, 64% at 0.2 and 93% at 0.3, random noise at most 2% up to ε 0.25.
 */
export const adversarialLab: LabDefinition = {
  id: 'ch06.adversarial',
  slug: 'adversarial-examples',
  chapter: 'ch06',
  modality: 'image',
  playground: 'adversarial',
  seed: 8,
  initialConfig: { attack: 'random', epsilon: 0.1 },
  stars: [
    [{ metric: 'fooled_ratio', op: '>=', value: 0.5 }],
    [{ metric: 'fooled_ratio', op: '>=', value: 0.75 }, { metric: 'epsilon', op: '<=', value: 0.3 }],
    [{ metric: 'fooled_ratio', op: '>=', value: 0.9 }, { metric: 'epsilon', op: '<=', value: 0.3 }],
  ],
  solution: { attack: 'fgsm', epsilon: 0.3 },
  naive: [{ attack: 'random', epsilon: 0.3 }],
};
