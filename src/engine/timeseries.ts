import { z } from 'zod';
import { createRng } from '@/core/random';
import {
  coverage, decompose, holtWinters, mae, movingAverage, naive, recursive, salesSeries, seasonalNaive, trainMLP, trainRNN, windows,
} from '@/core/timeseries';

const PERIOD = 7;

// ---------------------------------------------------------------- 5.1 decomposition

export const decomposeConfigSchema = z.object({
  days: z.number().int().min(60).max(730),
  noise: z.number().min(0).max(3),
  period: z.number().int().min(2).max(30),
  trendWidth: z.number().int().min(2).max(90),
});
export type DecomposeConfig = z.infer<typeof decomposeConfigSchema>;
export type DecomposeMetrics = { season_error: number; resid_std: number };

export function runDecompose(cfg: DecomposeConfig, seed: number) {
  const s = salesSeries(cfg.days, cfg.noise, createRng(seed));
  const d = decompose(s.y, cfg.period, cfg.trendWidth);
  const err = Math.sqrt(s.y.reduce((acc, _, t) => acc + (d.season[t]! - s.season[t]!) ** 2, 0) / s.y.length);
  const r = d.resid.filter((v): v is number => v !== null);
  const m = r.reduce((a, b) => a + b, 0) / r.length;
  const metrics: DecomposeMetrics = { season_error: err, resid_std: Math.sqrt(r.reduce((a, v) => a + (v - m) ** 2, 0) / r.length) };
  return { series: s, parts: d, metrics };
}

// ---------------------------------------------------------------- 5.2–5.5 forecasting

export const forecastConfigSchema = z.object({
  days: z.number().int().min(120).max(730),
  noise: z.number().min(0).max(3),
  horizon: z.number().int().min(7).max(60),
  model: z.enum(['naive', 'seasonalNaive', 'movingAverage', 'expSmoothing', 'holtWinters', 'mlp', 'rnn']),
  /** multi: forecast the whole horizon from the end of training; rolling: one step ahead each day, using the actual past. */
  evaluation: z.enum(['multi', 'rolling']).default('multi'),
  window: z.number().int().min(1).max(60).default(7),
  alpha: z.number().min(0.01).max(1).default(0.3),
  beta: z.number().min(0).max(1).default(0),
  gamma: z.number().min(0).max(1).default(0),
  lags: z.number().int().min(1).max(60).default(7),
  hidden: z.number().int().min(1).max(32).default(8),
  epochs: z.number().int().min(1).max(200).default(30),
  learningRate: z.number().positive().default(0.01),
  /** How windows are split into train and test: by time (correct) or shuffled (leaks the future into training). */
  split: z.enum(['time', 'shuffle']).default('time'),
  /** Prediction interval: none, ± k·σ of the training residuals, or quantile networks at `level`. */
  interval: z.enum(['none', 'residual', 'quantile']).default('none'),
  k: z.number().min(0).max(4).default(1),
  level: z.number().min(0.5).max(0.98).default(0.8),
});
export type ForecastConfig = z.infer<typeof forecastConfigSchema>;
export type ForecastMetrics = { mae: number; mase: number; leak: number; coverage: number; width: number };

export function runForecast(cfg: ForecastConfig, seed: number) {
  const s = salesSeries(cfg.days, cfg.noise, createRng(seed));
  const y = s.y;
  const n = y.length;
  const cut = n - cfg.horizon;
  const train = y.slice(0, cut);
  const actual = y.slice(cut);
  const rng = createRng(seed + 1);
  // Neural models see standardized values; the statistics come from the training part only.
  const mu = train.reduce((a, b) => a + b, 0) / train.length;
  const sd = Math.sqrt(train.reduce((a, v) => a + (v - mu) ** 2, 0) / train.length) || 1;
  const norm = (v: number) => (v - mu) / sd;
  const denorm = (v: number) => v * sd + mu;

  /** Forecast for day `cut + i`, given everything before it (rolling) or only the training part (multi). */
  let forecast: number[];
  let lo: number[] | null = null, hi: number[] | null = null;
  let leak = 0;
  let trainResiduals: number[] = [];

  const stat = (history: number[], h: number) => {
    switch (cfg.model) {
      case 'naive': return naive(history, h);
      case 'seasonalNaive': return seasonalNaive(history, h, PERIOD);
      case 'movingAverage': return movingAverage(history, h, cfg.window);
      case 'expSmoothing': return holtWinters(history, h, PERIOD, cfg.alpha, 0, 0);
      default: return holtWinters(history, h, PERIOD, cfg.alpha, cfg.beta, cfg.gamma);
    }
  };

  if (cfg.model === 'mlp') {
    const z = y.map(norm);
    const w = windows(z, cfg.lags);
    let trainIdx = w.at.map((t, i) => [t, i] as const).filter(([t]) => t < cut).map(([, i]) => i);
    let testIdx = w.at.map((t, i) => [t, i] as const).filter(([t]) => t >= cut).map(([, i]) => i);
    if (cfg.split === 'shuffle') {
      // Random split over all windows: training windows now come from after the test days.
      const all = w.at.map((_, i) => i);
      for (let i = all.length - 1; i > 0; i--) { const j = Math.floor(rng.next() * (i + 1)); [all[i], all[j]] = [all[j]!, all[i]!]; }
      testIdx = all.slice(0, cfg.horizon);
      trainIdx = all.slice(cfg.horizon);
      leak = trainIdx.some((i) => w.at[i]! >= Math.min(...testIdx.map((j) => w.at[j]!))) ? 1 : 0;
    }
    const f = trainMLP(trainIdx.map((i) => w.X[i]!), trainIdx.map((i) => w.t[i]!), cfg.hidden, cfg.epochs, cfg.learningRate, rng);
    trainResiduals = trainIdx.map((i) => denorm(f(w.X[i]!)) - denorm(w.t[i]!));
    if (cfg.split === 'shuffle') {
      forecast = testIdx.map((i) => denorm(f(w.X[i]!)));
      const shuffledActual = testIdx.map((i) => denorm(w.t[i]!));
      actual.splice(0, actual.length, ...shuffledActual);
    } else if (cfg.evaluation === 'rolling') {
      forecast = testIdx.map((i) => denorm(f(w.X[i]!)));
      if (cfg.interval === 'quantile') {
        const q = (1 - cfg.level) / 2;
        const X = trainIdx.map((i) => w.X[i]!), t = trainIdx.map((i) => w.t[i]!);
        const fLo = trainMLP(X, t, cfg.hidden, cfg.epochs, cfg.learningRate, createRng(seed + 2), q);
        const fHi = trainMLP(X, t, cfg.hidden, cfg.epochs, cfg.learningRate, createRng(seed + 3), 1 - q);
        lo = testIdx.map((i) => denorm(fLo(w.X[i]!)));
        hi = testIdx.map((i) => denorm(fHi(w.X[i]!)));
      }
    } else {
      forecast = recursive(f, z.slice(0, cut), cfg.lags, cfg.horizon).map(denorm);
    }
  } else if (cfg.model === 'rnn') {
    const z = train.map(norm);
    const f = trainRNN(z, cfg.hidden, Math.max(cfg.lags, 7), cfg.epochs, cfg.learningRate, rng);
    forecast = cfg.evaluation === 'rolling'
      ? actual.map((_, i) => denorm(f(y.slice(0, cut + i).map(norm), 1)[0]!))
      : f(z, cfg.horizon).map(denorm);
  } else {
    forecast = cfg.evaluation === 'rolling' ? actual.map((_, i) => stat(y.slice(0, cut + i), 1)[0]!) : stat(train, cfg.horizon);
    // One-step residuals on the last part of training, for residual intervals.
    trainResiduals = Array.from({ length: Math.min(60, cut - 2 * PERIOD) }, (_, i) => {
      const t = cut - 1 - i;
      return stat(y.slice(0, t), 1)[0]! - y[t]!;
    });
  }

  if (cfg.interval === 'residual' && trainResiduals.length) {
    const m = trainResiduals.reduce((a, b) => a + b, 0) / trainResiduals.length;
    const sigma = Math.sqrt(trainResiduals.reduce((a, v) => a + (v - m) ** 2, 0) / trainResiduals.length);
    lo = forecast.map((v) => v - cfg.k * sigma);
    hi = forecast.map((v) => v + cfg.k * sigma);
  }

  // MASE scale: the naive forecast's error under the same evaluation.
  const naiveForecast = cfg.evaluation === 'rolling' ? actual.map((_, i) => y[cut + i - 1]!) : naive(train, cfg.horizon);
  const err = mae(actual, forecast);
  const metrics: ForecastMetrics = {
    mae: err,
    mase: err / (mae(y.slice(cut), naiveForecast) || 1),
    leak,
    coverage: lo && hi ? coverage(actual, lo, hi) : 0,
    width: lo && hi ? lo.reduce((a, v, i) => a + hi![i]! - v, 0) / lo.length : 0,
  };
  return { y, cut, actual, forecast, lo, hi, metrics };
}
