import { z } from 'zod';
import { createMlp } from '@/core/mlp';
import { createRng, type Rng } from '@/core/random';

/** 2D generative models for chapter 11: a GAN and a diffusion model, small enough to train live in the browser. */

export type P2 = [number, number];

/** Target data: 8 Gaussian blobs on a ring (the classic mode-collapse test) or two interleaved half-moons. */
export function targetSample(kind: 'ring' | 'moons', rng: Rng): P2 {
  if (kind === 'ring') {
    const k = Math.floor(rng.next() * 8), a = (k / 8) * 2 * Math.PI;
    return [2 * Math.cos(a) + 0.1 * rng.normal(), 2 * Math.sin(a) + 0.1 * rng.normal()];
  }
  const t = rng.next() * Math.PI, upper = rng.next() < 0.5;
  const [x, y] = upper ? [Math.cos(t), Math.sin(t)] : [1 - Math.cos(t), 0.5 - Math.sin(t)];
  return [1.6 * (x - 0.5) + 0.06 * rng.normal(), 1.6 * (y - 0.25) + 0.06 * rng.normal()];
}

export const ringCentres: P2[] = Array.from({ length: 8 }, (_, k) => [2 * Math.cos((k / 8) * 2 * Math.PI), 2 * Math.sin((k / 8) * 2 * Math.PI)]);

/** Ring metrics: how many of the 8 modes get at least 2% of the samples, and the share of samples near any mode. */
export function ringCoverage(samples: P2[]) {
  const counts = new Array(8).fill(0);
  let good = 0;
  for (const s of samples) {
    let best = 0, bd = Infinity;
    ringCentres.forEach((c, k) => { const d = Math.hypot(s[0] - c[0], s[1] - c[1]); if (d < bd) { bd = d; best = k; } });
    if (bd < 0.5) { good++; counts[best]++; }
  }
  return { modes: counts.filter((c) => c >= 0.02 * samples.length).length, quality: good / samples.length, counts };
}

/** Mean distance from each generated point to its nearest real point, plus the reverse (symmetric Chamfer). */
export function chamfer(a: P2[], b: P2[]) {
  const nn = (p: P2, set: P2[]) => set.reduce((m, q) => Math.min(m, Math.hypot(p[0] - q[0], p[1] - q[1])), Infinity);
  return (a.reduce((s, p) => s + nn(p, b), 0) / a.length + b.reduce((s, p) => s + nn(p, a), 0) / b.length) / 2;
}

// ---------------------------------------------------------------- 11.3 GAN

export const ganConfigSchema = z.object({
  hidden: z.number().int().min(4).max(64),
  /** Discriminator updates per generator update. */
  dSteps: z.number().int().min(1).max(5),
  learningRate: z.number().positive().max(0.01),
  /** Adam momentum β1; GAN practice uses 0.5 instead of 0.9. */
  beta1: z.number().min(0).max(0.95),
  steps: z.number().int().min(100).max(3000),
});
export type GanConfig = z.infer<typeof ganConfigSchema>;
export type GanMetrics = { modes_covered: number; sample_quality: number };

const BATCH = 64;
const sig = (v: number) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, v))));

/** A GAN trainer that advances `n` steps per call, so the playground can animate training. */
export function ganTrainer(cfg: GanConfig, seed: number) {
  const rng = createRng(seed);
  const G = createMlp([2, cfg.hidden, cfg.hidden, 2], rng);
  const D = createMlp([2, cfg.hidden, cfg.hidden, 1], rng);
  const noise = (n: number) => Array.from({ length: n }, () => [rng.normal(), rng.normal()]);
  let done = 0;
  const fixedZ = noise(400);
  const history: { step: number; dLoss: number; gLoss: number }[] = [];

  const trainStep = () => {
    let dLoss = 0;
    for (let k = 0; k < cfg.dSteps; k++) {
      const real = Array.from({ length: BATCH }, () => targetSample('ring', rng) as number[]);
      const fake = G.predict(noise(BATCH));
      // D maximizes log D(real) + log(1 − D(fake)): gradient of the BCE loss is σ(logit) − label.
      for (const [X, label] of [[real, 1], [fake, 0]] as const) {
        const { out, cache } = D.forward(X);
        D.backward(cache, out.map(([v]) => [(sig(v!) - label) / BATCH]));
        dLoss += out.reduce((s, [v]) => s - Math.log(Math.max(1e-7, label ? sig(v!) : 1 - sig(v!))), 0) / BATCH;
      }
      D.step(cfg.learningRate, cfg.beta1);
    }
    // Non-saturating generator loss: maximize log D(G(z)).
    const z = noise(BATCH);
    const g = G.forward(z);
    const d = D.forward(g.out);
    const dIn = D.backward(d.cache, d.out.map(([v]) => [(sig(v!) - 1) / BATCH]));
    D.zeroGrad();
    G.backward(g.cache, dIn);
    G.step(cfg.learningRate, cfg.beta1);
    const gLoss = d.out.reduce((s, [v]) => s - Math.log(Math.max(1e-7, sig(v!))), 0) / BATCH;
    history.push({ step: done, dLoss: dLoss / cfg.dSteps, gLoss });
  };

  const samples = () => G.predict(fixedZ) as P2[];
  const metrics = (): GanMetrics => { const c = ringCoverage(samples()); return { modes_covered: c.modes, sample_quality: c.quality }; };
  /** Discriminator output (probability "real") on a grid, for the background heatmap. */
  const field = (n: number, range: number) => {
    const pts = Array.from({ length: n * n }, (_, i) => [((i % n) / (n - 1) - 0.5) * 2 * range, (0.5 - Math.floor(i / n) / (n - 1)) * 2 * range]);
    return D.predict(pts).map(([v]) => sig(v!));
  };
  return {
    advance: (n: number) => { for (let i = 0; i < n && done < cfg.steps; i++, done++) trainStep(); return done; },
    done: () => done >= cfg.steps,
    samples, metrics, field, history,
  };
}

export function runGan(cfg: GanConfig, seed: number) {
  const tr = ganTrainer(cfg, seed);
  tr.advance(cfg.steps);
  return { metrics: tr.metrics(), samples: tr.samples() };
}

// ---------------------------------------------------------------- 11.4 diffusion

export const diffusionConfigSchema = z.object({
  /** Number of noise steps T. */
  T: z.number().int().min(5).max(200),
  schedule: z.enum(['linear', 'cosine']),
  hidden: z.number().int().min(8).max(128),
  steps: z.number().int().min(100).max(5000),
  learningRate: z.number().positive().max(0.01),
});
export type DiffusionConfig = z.infer<typeof diffusionConfigSchema>;
export type DiffusionMetrics = { chamfer: number; T: number };

/** Cumulative signal fraction ᾱ_t for t = 1..T, and the per-step β_t. */
export function noiseSchedule(T: number, kind: DiffusionConfig['schedule']) {
  let alphaBar: number[];
  if (kind === 'linear') {
    let a = 1;
    alphaBar = Array.from({ length: T }, (_, i) => { const beta = 1e-4 + ((0.02 - 1e-4) * i) / Math.max(1, T - 1); a *= 1 - Math.min(0.999, beta * (1000 / T)); return a; });
  } else {
    const f = (t: number) => Math.cos(((t / T + 0.008) / 1.008) * (Math.PI / 2)) ** 2;
    alphaBar = Array.from({ length: T }, (_, i) => f(i + 1) / f(0));
  }
  const beta = alphaBar.map((a, i) => Math.min(0.999, 1 - a / (i ? alphaBar[i - 1]! : 1)));
  return { alphaBar, beta };
}

/** Time embedding: t/T plus a few sinusoids, so the network knows how noisy its input is. */
const timeFeatures = (t: number, T: number) => { const s = t / T; return [s, Math.sin(Math.PI * s), Math.cos(Math.PI * s), Math.sin(2 * Math.PI * s), Math.cos(2 * Math.PI * s)]; };

/** 300 real two-moons points, the reference the diffusion samples are compared with. */
export function moonsReference(seed: number) {
  const r = createRng(seed + 99);
  return Array.from({ length: 300 }, () => targetSample('moons', r));
}

/** DDPM on 2D points: the network predicts the noise ε added to x_0, sampling runs the reverse chain. */
export function diffusionTrainer(cfg: DiffusionConfig, seed: number) {
  const rng = createRng(seed);
  const net = createMlp([7, cfg.hidden, cfg.hidden, 2], rng);
  const { alphaBar, beta } = noiseSchedule(cfg.T, cfg.schedule);
  let done = 0;
  const losses: number[] = [];

  const trainStep = () => {
    const X: number[][] = [], eps: number[][] = [];
    for (let n = 0; n < BATCH; n++) {
      const x0 = targetSample('moons', rng);
      const t = Math.floor(rng.next() * cfg.T);
      const e = [rng.normal(), rng.normal()];
      const a = alphaBar[t]!;
      X.push([Math.sqrt(a) * x0[0] + Math.sqrt(1 - a) * e[0]!, Math.sqrt(a) * x0[1] + Math.sqrt(1 - a) * e[1]!, ...timeFeatures(t, cfg.T)]);
      eps.push(e);
    }
    const { out, cache } = net.forward(X);
    let loss = 0;
    net.backward(cache, out.map((o, n) => o.map((v, k) => { const d = v - eps[n]![k]!; loss += d * d; return (2 * d) / BATCH; })));
    net.step(cfg.learningRate);
    losses.push(loss / BATCH);
  };

  /** Runs the reverse chain from pure noise; returns the points at every `every` steps for the animation. */
  const sample = (n: number, sampleSeed: number, every = 0) => {
    const r = createRng(sampleSeed);
    let x = Array.from({ length: n }, () => [r.normal(), r.normal()]);
    const frames: P2[][] = [];
    for (let t = cfg.T - 1; t >= 0; t--) {
      const e = net.predict(x.map((p) => [p[0]!, p[1]!, ...timeFeatures(t, cfg.T)]));
      const a = 1 - beta[t]!, ab = alphaBar[t]!;
      x = x.map((p, i) => p.map((v, k) => (v - ((1 - a) / Math.sqrt(1 - ab)) * e[i]![k]!) / Math.sqrt(a) + (t > 0 ? Math.sqrt(beta[t]!) * r.normal() : 0)));
      if (every && (t % every === 0)) frames.push(x.map((p) => [p[0]!, p[1]!] as P2));
    }
    return { points: x.map((p) => [p[0]!, p[1]!] as P2), frames };
  };

  const reference = moonsReference(seed);
  const metrics = (): DiffusionMetrics => ({ chamfer: chamfer(sample(300, seed + 7).points, reference), T: cfg.T });
  return {
    advance: (k: number) => { for (let i = 0; i < k && done < cfg.steps; i++, done++) trainStep(); return done; },
    done: () => done >= cfg.steps,
    sample, metrics, losses, alphaBar, reference,
  };
}

export function runDiffusion(cfg: DiffusionConfig, seed: number) {
  const tr = diffusionTrainer(cfg, seed);
  tr.advance(cfg.steps);
  return { metrics: tr.metrics() };
}
