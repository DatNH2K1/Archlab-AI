import type { Rng } from './random';

/**
 * Synthetic daily sales: linear trend + weekly pattern + slow yearly wave + noise. `components` keeps the parts so
 * the decomposition lab can compare its estimates with the truth.
 */
export function salesSeries(n: number, noise: number, rng: Rng) {
  // Weekly shape with zero mean, so the level lives in the trend and the seasonal part averages to 0.
  const raw = [0.6, -0.2, -0.5, -0.4, 0.1, 1.4, 1.9];
  const weekly = raw.map((v) => v - raw.reduce((a, b) => a + b, 0) / raw.length);
  const trend: number[] = [], season: number[] = [], resid: number[] = [], y: number[] = [];
  for (let t = 0; t < n; t++) {
    trend.push(10 + 0.02 * t + 1.5 * Math.sin((2 * Math.PI * t) / 365));
    season.push(weekly[t % 7]! * 2);
    resid.push(rng.normal() * noise);
    y.push(trend[t]! + season[t]! + resid[t]!);
  }
  return { y, trend, season, resid };
}

const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;

/** Centred moving average of odd or even width (a 2×width MA for even width, as in classical decomposition). */
export function centredMA(y: number[], width: number): (number | null)[] {
  const half = Math.floor(width / 2);
  return y.map((_, t) => {
    if (t < half || t + half >= y.length) return null;
    if (width % 2) return mean(y.slice(t - half, t + half + 1));
    let s = 0.5 * (y[t - half]! + y[t + half]!);
    for (let i = t - half + 1; i < t + half; i++) s += y[i]!;
    return s / width;
  });
}

/** Classical additive decomposition: trend by moving average, seasonal pattern by averaging detrended values per phase. */
export function decompose(y: number[], period: number, trendWidth: number) {
  const trend = centredMA(y, trendWidth);
  const byPhase: number[][] = Array.from({ length: period }, () => []);
  y.forEach((v, t) => { if (trend[t] !== null) byPhase[t % period]!.push(v - trend[t]!); });
  const raw = byPhase.map((a) => (a.length ? mean(a) : 0));
  const offset = mean(raw);
  const pattern = raw.map((v) => v - offset);
  const season = y.map((_, t) => pattern[t % period]!);
  const resid = y.map((v, t) => (trend[t] === null ? null : v - trend[t]! - season[t]!));
  return { trend, season, resid, pattern };
}

// ---------------------------------------------------------------- baselines (forecast h steps after `history`)

export const naive = (history: number[], h: number) => Array(h).fill(history.at(-1)!) as number[];
export const seasonalNaive = (history: number[], h: number, period: number) =>
  Array.from({ length: h }, (_, i) => history[history.length - period + (i % period)]!);
export const movingAverage = (history: number[], h: number, window: number) => Array(h).fill(mean(history.slice(-window))) as number[];

/** Holt-Winters additive (level, trend, season) with fixed smoothing; alpha alone (beta = gamma = 0, no season) is simple exponential smoothing. */
export function holtWinters(history: number[], h: number, period: number, alpha: number, beta: number, gamma: number) {
  const first = history.slice(0, period);
  let level = mean(first);
  let trend = (mean(history.slice(period, 2 * period)) - level) / period;
  const season = first.map((v) => (gamma > 0 ? v - level : 0));
  for (let t = period; t < history.length; t++) {
    const s = season[t % period]!;
    const prev = level;
    level = alpha * (history[t]! - s) + (1 - alpha) * (level + trend);
    trend = beta * (level - prev) + (1 - beta) * trend;
    if (gamma > 0) season[t % period] = gamma * (history[t]! - level) + (1 - gamma) * s;
  }
  const n = history.length;
  return Array.from({ length: h }, (_, i) => level + (beta > 0 ? (i + 1) * trend : 0) + season[(n + i) % period]!);
}

// ---------------------------------------------------------------- supervised framing

/** Sliding windows: each row is `lags` past values, the target is the value `horizon` steps after the window. */
export function windows(y: number[], lags: number, horizon = 1) {
  const X: number[][] = [], t: number[] = [], at: number[] = [];
  for (let i = lags; i + horizon - 1 < y.length; i++) {
    X.push(y.slice(i - lags, i));
    t.push(y[i + horizon - 1]!);
    at.push(i + horizon - 1);
  }
  return { X, t, at };
}

/** One-hidden-layer tanh network with linear output, trained by Adam on squared or quantile (pinball) loss. */
export function trainMLP(X: number[][], t: number[], hidden: number, epochs: number, lr: number, rng: Rng, quantile?: number) {
  const d = X[0]!.length;
  const W1 = Array.from({ length: hidden }, () => Array.from({ length: d }, () => rng.normal() * Math.sqrt(1 / d)));
  const b1 = Array(hidden).fill(0) as number[];
  const W2 = Array.from({ length: hidden }, () => rng.normal() * Math.sqrt(1 / hidden));
  let b2 = 0;
  const params = [...W1.flat(), ...b1, ...W2, b2];
  const m = params.map(() => 0), v = params.map(() => 0);
  let step = 0;
  const predict = (x: number[]) => {
    const h = W1.map((w, j) => Math.tanh(w.reduce((s, wi, i) => s + wi * x[i]!, b1[j]!)));
    return { h, out: h.reduce((s, hj, j) => s + hj * W2[j]!, b2) };
  };
  const order = X.map((_, i) => i);
  for (let e = 0; e < epochs; e++) {
    for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rng.next() * (i + 1)); [order[i], order[j]] = [order[j]!, order[i]!]; }
    for (let start = 0; start < order.length; start += 16) {
      const g = params.map(() => 0);
      const batch = order.slice(start, start + 16);
      for (const i of batch) {
        const x = X[i]!;
        const { h, out } = predict(x);
        const err = out - t[i]!;
        const dOut = (quantile === undefined ? 2 * err : err > 0 ? 1 - quantile : -quantile) / batch.length;
        h.forEach((hj, j) => {
          g[d * hidden + hidden + j]! += dOut * hj;
          const dz = dOut * W2[j]! * (1 - hj * hj);
          for (let k = 0; k < d; k++) g[j * d + k]! += dz * x[k]!;
          g[d * hidden + j]! += dz;
        });
        g[params.length - 1]! += dOut;
      }
      step++;
      params.forEach((_, k) => {
        m[k] = 0.9 * m[k]! + 0.1 * g[k]!;
        v[k] = 0.999 * v[k]! + 0.001 * g[k]! ** 2;
        params[k]! -= (lr * (m[k]! / (1 - 0.9 ** step))) / (Math.sqrt(v[k]! / (1 - 0.999 ** step)) + 1e-8);
      });
      // Write the flat parameter vector back into the layers.
      let k = 0;
      for (const w of W1) for (let i = 0; i < d; i++) w[i] = params[k++]!;
      for (let j = 0; j < hidden; j++) b1[j] = params[k++]!;
      for (let j = 0; j < hidden; j++) W2[j] = params[k++]!;
      b2 = params[k]!;
    }
  }
  return (x: number[]) => predict(x).out;
}

/** Recursive multi-step forecast: feed each prediction back in as the newest lag. */
export function recursive(f: (x: number[]) => number, history: number[], lags: number, h: number) {
  const buf = history.slice(-lags);
  const out: number[] = [];
  for (let i = 0; i < h; i++) {
    const p = f(buf.slice(-lags));
    out.push(p);
    buf.push(p);
  }
  return out;
}

// ---------------------------------------------------------------- recurrent network

/**
 * Elman RNN (tanh hidden state, linear readout) trained by truncated backpropagation through time on sequences of
 * length `seqLen`, predicting the next value at every step.
 */
export function trainRNN(y: number[], hidden: number, seqLen: number, epochs: number, lr: number, rng: Rng) {
  const H = hidden;
  const Wx = Array.from({ length: H }, () => rng.normal() * 0.5);
  const Wh = Array.from({ length: H }, () => Array.from({ length: H }, () => rng.normal() * (0.5 / Math.sqrt(H))));
  const bh = Array(H).fill(0) as number[];
  const Wy = Array.from({ length: H }, () => rng.normal() * (1 / Math.sqrt(H)));
  let by = 0;
  const cell = (x: number, h: number[]) => Wx.map((wx, i) => Math.tanh(wx * x + bh[i]! + Wh[i]!.reduce((s, w, j) => s + w * h[j]!, 0)));
  const read = (h: number[]) => h.reduce((s, v, i) => s + v * Wy[i]!, by);
  const starts = Array.from({ length: Math.max(1, y.length - seqLen - 1) }, (_, i) => i);
  for (let e = 0; e < epochs; e++) {
    for (let n = 0; n < 40; n++) {
      const s0 = starts[Math.floor(rng.next() * starts.length)]!;
      const hs: number[][] = [Array(H).fill(0)];
      for (let k = 0; k < seqLen; k++) hs.push(cell(y[s0 + k]!, hs[k]!));
      const gWx = Wx.map(() => 0), gbh = bh.map(() => 0), gWy = Wy.map(() => 0);
      const gWh = Wh.map((r) => r.map(() => 0));
      let gby = 0;
      let dhNext = Array(H).fill(0) as number[];
      for (let k = seqLen; k >= 1; k--) {
        const h = hs[k]!;
        const err = (read(h) - y[s0 + k]!) / seqLen;
        gby += err;
        const dh = h.map((hi, i) => err * Wy[i]! + dhNext[i]!);
        h.forEach((hi, i) => { gWy[i]! += err * hi; });
        const dz = dh.map((g, i) => g * (1 - h[i]! ** 2));
        const hp = hs[k - 1]!;
        dz.forEach((g, i) => {
          gWx[i]! += g * y[s0 + k - 1]!;
          gbh[i]! += g;
          for (let j = 0; j < H; j++) gWh[i]![j]! += g * hp[j]!;
        });
        dhNext = hp.map((_, j) => dz.reduce((s, g, i) => s + g * Wh[i]![j]!, 0));
      }
      // Clip to keep BPTT stable.
      const clip = (g: number) => Math.max(-1, Math.min(1, g));
      for (let i = 0; i < H; i++) {
        Wx[i]! -= lr * clip(gWx[i]!); bh[i]! -= lr * clip(gbh[i]!); Wy[i]! -= lr * clip(gWy[i]!);
        for (let j = 0; j < H; j++) Wh[i]![j]! -= lr * clip(gWh[i]![j]!);
      }
      by -= lr * clip(gby);
    }
  }
  /** Runs the network over the history, then forecasts h steps by feeding predictions back. */
  return (history: number[], h: number) => {
    let state = Array(H).fill(0) as number[];
    for (const v of history) state = cell(v, state);
    const out: number[] = [];
    for (let i = 0; i < h; i++) {
      const p = read(state);
      out.push(p);
      state = cell(p, state);
    }
    return out;
  };
}

// ---------------------------------------------------------------- metrics

export const mae = (a: number[], b: number[]) => mean(a.map((v, i) => Math.abs(v - b[i]!)));
/** Share of actual values inside [lo, hi]. */
export const coverage = (y: number[], lo: number[], hi: number[]) => mean(y.map((v, i) => (v >= lo[i]! && v <= hi[i]! ? 1 : 0)));
