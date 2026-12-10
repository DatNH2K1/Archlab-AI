import type { LabDefinition } from '../schema';

const start = { variational: false, latent: 2, hidden: 256, beta: 1, trainSize: 10000, epochs: 5 };

/** Lab 11.2 VAE: a 2D latent space you can walk through; the KL term makes it match a standard normal. */
export const vaeLab: LabDefinition = {
  id: 'ch11.vae',
  slug: 'vae',
  chapter: 'ch11',
  modality: 'generative',
  playground: 'autoencoder',
  seed: 0,
  initialConfig: start,
  locked: ['latent'],
  stars: [
    // Measured in the browser: AE 2.95 / 0.058, VAE β=1 1.92 / 0.057, β=4 0.74 / 0.060, β=3 with 10 epochs 0.40 / 0.054.
    [{ metric: 'latent_mismatch', op: '<=', value: 2.5 }],
    [{ metric: 'latent_mismatch', op: '<=', value: 1 }],
    [{ metric: 'latent_mismatch', op: '<=', value: 0.6 }, { metric: 'recon_mse', op: '<=', value: 0.056 }],
  ],
  solution: { ...start, variational: true, beta: 3, epochs: 10 },
  naive: [start],
};
