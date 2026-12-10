import type * as TF from '@tensorflow/tfjs';
import { z } from 'zod';
import { loadDataset, type Split } from './cnn';

/** Browser-only autoencoder and VAE on MNIST (labs 11.1 and 11.2), trained with a custom TF.js loop. */

export const aeConfigSchema = z.object({
  variational: z.boolean(),
  latent: z.number().int().min(1).max(32),
  hidden: z.number().int().min(16).max(512),
  /** Weight of the KL term (β-VAE); ignored by the plain autoencoder. */
  beta: z.number().min(0).max(4),
  trainSize: z.number().int().min(1000).max(20000),
  epochs: z.number().int().min(1).max(20),
});
export type AeConfig = z.infer<typeof aeConfigSchema>;
export type AeMetrics = { recon_mse: number; latent_dim: number; latent_mismatch: number };

const PIX = 784;

export type AeModel = {
  encode: (x: TF.Tensor2D) => { mu: TF.Tensor2D; logvar: TF.Tensor2D | null };
  decode: (z: TF.Tensor2D) => TF.Tensor2D;
  vars: TF.Variable[];
};

function dense(tf: typeof TF, inp: number, out: number, seed: number) {
  const W = tf.variable(tf.randomNormal([inp, out], 0, Math.sqrt(2 / inp), 'float32', seed));
  const b = tf.variable(tf.zeros([out]));
  return { apply: (x: TF.Tensor2D) => tf.add(tf.matMul(x, W), b) as TF.Tensor2D, vars: [W, b] };
}

export function buildAe(tf: typeof TF, cfg: AeConfig, seed: number): AeModel {
  const e1 = dense(tf, PIX, cfg.hidden, seed), eMu = dense(tf, cfg.hidden, cfg.latent, seed + 1);
  const eLv = cfg.variational ? dense(tf, cfg.hidden, cfg.latent, seed + 2) : null;
  const d1 = dense(tf, cfg.latent, cfg.hidden, seed + 3), d2 = dense(tf, cfg.hidden, PIX, seed + 4);
  return {
    encode: (x) => { const h = tf.relu(e1.apply(x)) as TF.Tensor2D; return { mu: eMu.apply(h), logvar: eLv ? eLv.apply(h) : null }; },
    decode: (z) => tf.sigmoid(d2.apply(tf.relu(d1.apply(z)) as TF.Tensor2D)) as TF.Tensor2D,
    vars: [...e1.vars, ...eMu.vars, ...(eLv?.vars ?? []), ...d1.vars, ...d2.vars],
  };
}

/**
 * Per-image loss: binary cross-entropy summed over pixels, plus β × KL(q(z|x) ‖ N(0, I)) for the VAE. The VAE samples
 * z = μ + σ·ε (the reparameterization trick) so gradients flow through μ and σ.
 */
function loss(tf: typeof TF, m: AeModel, x: TF.Tensor2D, cfg: AeConfig) {
  return tf.tidy(() => {
    const { mu, logvar } = m.encode(x);
    const z = logvar ? tf.add(mu, tf.mul(tf.exp(tf.mul(logvar, 0.5)), tf.randomNormal(mu.shape))) as TF.Tensor2D : mu;
    const y = tf.clipByValue(m.decode(z), 1e-6, 1 - 1e-6);
    const bce = tf.neg(tf.sum(tf.add(tf.mul(x, tf.log(y)), tf.mul(tf.sub(1, x), tf.log(tf.sub(1, y)))), 1));
    if (!logvar) return tf.mean(bce) as TF.Scalar;
    const kl = tf.mul(-0.5, tf.sum(tf.sub(tf.sub(tf.add(1, logvar), tf.square(mu)), tf.exp(logvar)), 1));
    return tf.mean(tf.add(bce, tf.mul(kl, cfg.beta))) as TF.Scalar;
  });
}

/** Test metrics: pixel MSE of reconstructions from μ, and how far the codes are from a standard normal. */
export function aeMetrics(tf: typeof TF, m: AeModel, test: Split, cfg: AeConfig): AeMetrics {
  return tf.tidy(() => {
    const x = tf.tensor2d(test.x, [test.n, PIX]);
    const { mu, logvar } = m.encode(x);
    const mse = tf.mean(tf.square(tf.sub(m.decode(mu), x))).dataSync()[0]!;
    // Mismatch of the sampled codes z = μ + σ·ε with N(0, I): squared mean plus |variance − 1|, averaged over dimensions.
    const z = logvar ? tf.add(mu, tf.mul(tf.exp(tf.mul(logvar, 0.5)), tf.randomNormal(mu.shape, 0, 1, 'float32', 1))) : mu;
    const { mean, variance } = tf.moments(z, 0);
    const mismatch = tf.mean(tf.add(tf.square(mean), tf.abs(tf.sub(variance, 1)))).dataSync()[0]!;
    return { recon_mse: mse, latent_dim: cfg.latent, latent_mismatch: mismatch };
  });
}

export async function trainAe(
  tf: typeof TF, cfg: AeConfig, seed: number,
  onEpoch: (epoch: number, m: AeMetrics) => void, onProgress: (p: number) => void, stopped: () => boolean,
) {
  const data = await loadDataset('mnist', cfg.trainSize);
  const m = buildAe(tf, cfg, seed);
  const opt = tf.train.adam(0.001);
  const BATCH = 128;
  const n = data.train.n;
  for (let e = 0; e < cfg.epochs && !stopped(); e++) {
    for (let s = 0; s < n && !stopped(); s += BATCH) {
      const k = Math.min(BATCH, n - s);
      const x = tf.tensor2d(data.train.x.subarray(s * PIX, (s + k) * PIX), [k, PIX]);
      opt.minimize(() => loss(tf, m, x, cfg), false, m.vars);
      x.dispose();
      onProgress((e + (s + k) / n) / cfg.epochs);
      // Yield so the page can repaint between batches.
      if ((s / BATCH) % 8 === 0) await tf.nextFrame();
    }
    onEpoch(e + 1, aeMetrics(tf, m, data.test, cfg));
  }
  opt.dispose();
  return { model: m, test: data.test, metrics: aeMetrics(tf, m, data.test, cfg) };
}

/** Static metrics a headless run can report (the rest needs the browser). */
export const aeStaticMetrics = (cfg: AeConfig): Partial<AeMetrics> => ({ latent_dim: cfg.latent });
