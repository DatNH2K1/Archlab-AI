import type { LabDefinition } from '../schema';

const start = { variational: false, latent: 32, hidden: 64, beta: 1, trainSize: 2000, epochs: 2 };

/** Lab 11.1 Autoencoder: squeeze MNIST through a small latent code and rebuild it. Trained in the browser with TF.js. */
export const autoencoderLab: LabDefinition = {
  id: 'ch11.autoencoder',
  slug: 'autoencoder',
  chapter: 'ch11',
  modality: 'generative',
  playground: 'autoencoder',
  seed: 0,
  initialConfig: start,
  locked: ['variational', 'beta'],
  stars: [
    [{ metric: 'recon_mse', op: '<=', value: 0.05 }],
    [{ metric: 'recon_mse', op: '<=', value: 0.035 }],
    [{ metric: 'recon_mse', op: '<=', value: 0.035 }, { metric: 'latent_dim', op: '<=', value: 8 }],
  ],
  solution: { ...start, latent: 8, hidden: 256, trainSize: 10000, epochs: 10 },
  naive: [start],
};
