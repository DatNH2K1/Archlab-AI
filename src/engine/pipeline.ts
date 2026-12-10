import { z } from 'zod';
import { createRng, type Rng } from '@/core/random';

/**
 * Pipeline Builder (FR-P-PB): a tabular dataset goes through preprocessing steps the learner orders, then a model.
 * Every step is fitted on the training rows only and then applied to the test rows, as an sklearn Pipeline does.
 */

export type Row = Record<string, number | string | null>;
export type Dataset = { name: DatasetName; rows: Row[]; numeric: string[]; categorical: string[]; target: string };

export const datasetNames = ['customers', 'students'] as const;
export type DatasetName = (typeof datasetNames)[number];

const r3 = (v: number) => Math.round(v * 1000) / 1000;

/** Telecom customers: will they cancel? Missing values, very different scales, a category and a useless column. */
function customers(rng: Rng): Dataset {
  const plans = ['basic', 'pro', 'family'];
  const rows: Row[] = Array.from({ length: 400 }, () => {
    const tenure = Math.floor(rng.next() * 72);
    const monthly = 20 + rng.next() * 100;
    const calls = Math.floor(rng.next() ** 2 * 10);
    const income = 15000 + rng.next() * 85000;
    const plan = plans[Math.floor(rng.next() * 3)]!;
    const age = 18 + rng.next() * 60;
    const z = -0.05 * tenure + 0.03 * monthly + 0.45 * calls + (plan === 'basic' ? 0.9 : plan === 'family' ? -0.9 : 0) - 0.5 + rng.normal() * 0.8;
    return {
      tenure, monthly: r3(monthly), calls,
      income: rng.next() < 0.15 ? null : Math.round(income),
      age: rng.next() < 0.1 ? null : r3(age),
      plan, churn: z > 0 ? 1 : 0,
    };
  });
  return { name: 'customers', rows, numeric: ['tenure', 'monthly', 'calls', 'income', 'age'], categorical: ['plan'], target: 'churn' };
}

/** Students: will they pass (score ≥ 60)? A few missing values and two noise columns. */
function students(rng: Rng): Dataset {
  const rows: Row[] = Array.from({ length: 300 }, () => {
    const study = rng.next() * 10, sleep = 7 + rng.normal(), absences = Math.floor(rng.next() ** 2 * 15), phone = rng.next() * 6;
    const commute = 5 + rng.next() * 55, shoe = 40 + rng.normal() * 2;
    const score = 45 + 4 * study - 1.6 * absences - 2.5 * phone + 1.2 * (sleep - 7) + rng.normal() * 6;
    return { study: r3(study), sleep: rng.next() < 0.1 ? null : r3(sleep), absences, phone: r3(phone), commute: r3(commute), shoe: r3(shoe), pass: score >= 60 ? 1 : 0 };
  });
  return { name: 'students', rows, numeric: ['study', 'sleep', 'absences', 'phone', 'commute', 'shoe'], categorical: [], target: 'pass' };
}

export const loadDataset = (name: DatasetName, seed = 7) => (name === 'customers' ? customers : students)(createRng(seed));

export const stepSchema = z.discriminatedUnion('kind', [
  z.object({ kind: z.literal('impute'), strategy: z.enum(['mean', 'median']) }),
  z.object({ kind: z.literal('onehot') }),
  z.object({ kind: z.literal('scale'), method: z.enum(['standard', 'minmax']) }),
  z.object({ kind: z.literal('select'), k: z.number().int().min(1).max(10) }),
]);
export type Step = z.infer<typeof stepSchema>;
export type StepKind = Step['kind'];

export const modelSchema = z.discriminatedUnion('kind', [
  z.object({ kind: z.literal('logistic') }),
  z.object({ kind: z.literal('knn'), k: z.number().int().min(1).max(25) }),
  z.object({ kind: z.literal('tree'), depth: z.number().int().min(1).max(8) }),
]);
export type ModelSpec = z.infer<typeof modelSchema>;

export const pipelineSchema = z.object({ dataset: z.enum(datasetNames), steps: z.array(stepSchema).max(6), model: modelSchema });
export type Pipeline = z.infer<typeof pipelineSchema>;

export const defaultStep = (kind: StepKind): Step =>
  kind === 'impute' ? { kind, strategy: 'median' } : kind === 'scale' ? { kind, method: 'standard' } : kind === 'select' ? { kind, k: 4 } : { kind };

/** Columns as they enter the model; categorical columns are still strings until one-hot encoded. */
type Frame = { cols: string[]; X: (number | string | null)[][]; y: number[] };

const column = (f: Frame, j: number) => f.X.map((r) => r[j] ?? null);
const nums = (v: (number | string | null)[]) => v.filter((x): x is number => typeof x === 'number');
const mean = (v: number[]) => v.reduce((s, x) => s + x, 0) / (v.length || 1);
const median = (v: number[]) => { const s = v.slice().sort((a, b) => a - b); const m = s.length >> 1; return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2; };

/** One fitted step: learns its parameters from the training frame, then transforms any frame the same way. */
function fitStep(step: Step, train: Frame): (f: Frame) => Frame {
  switch (step.kind) {
    case 'impute': {
      const fill = train.cols.map((_, j) => { const v = nums(column(train, j)); return v.length === 0 ? null : step.strategy === 'mean' ? mean(v) : median(v); });
      return (f) => ({ ...f, X: f.X.map((r) => r.map((x, j) => (x === null && fill[j] !== null ? fill[j]! : x))) });
    }
    case 'onehot': {
      const cats = train.cols.map((_, j) => { const v = column(train, j); return v.some((x) => typeof x === 'string') ? [...new Set(v.filter((x): x is string => typeof x === 'string'))].sort() : null; });
      const cols = train.cols.flatMap((c, j) => (cats[j] ? cats[j]!.map((v) => `${c}_${v}`) : [c]));
      return (f) => ({ ...f, cols, X: f.X.map((r) => r.flatMap((x, j) => (cats[j] ? cats[j]!.map((v) => (x === v ? 1 : 0)) : [x]))) });
    }
    case 'scale': {
      const stats = train.cols.map((_, j) => {
        const v = nums(column(train, j));
        if (step.method === 'minmax') { const lo = Math.min(...v), hi = Math.max(...v); return { a: lo, b: hi - lo || 1 }; }
        const m = mean(v);
        return { a: m, b: Math.sqrt(mean(v.map((x) => (x - m) ** 2))) || 1 };
      });
      return (f) => ({ ...f, X: f.X.map((r) => r.map((x, j) => (typeof x === 'number' ? (x - stats[j]!.a) / stats[j]!.b : x))) });
    }
    case 'select': {
      // Rank numeric columns by |correlation| with the label on the training rows, like SelectKBest.
      const score = train.cols.map((_, j) => {
        const v = column(train, j);
        if (v.some((x) => typeof x !== 'number')) return -1;
        const xs = v as number[], mx = mean(xs), my = mean(train.y);
        let sxy = 0, sxx = 0, syy = 0;
        xs.forEach((x, i) => { sxy += (x - mx) * (train.y[i]! - my); sxx += (x - mx) ** 2; syy += (train.y[i]! - my) ** 2; });
        return Math.abs(sxy / Math.sqrt(sxx * syy || 1));
      });
      const keep = score.map((s, j) => [s, j] as const).sort((a, b) => b[0] - a[0]).slice(0, step.k).map(([, j]) => j).sort((a, b) => a - b);
      return (f) => ({ ...f, cols: keep.map((j) => f.cols[j]!), X: f.X.map((r) => keep.map((j) => r[j]!)) });
    }
  }
}

type Model = (x: number[]) => number;

function fitModel(spec: ModelSpec, X: number[][], y: number[]): Model {
  if (spec.kind === 'logistic') {
    const d = X[0]?.length ?? 0, w = new Array(d).fill(0);
    let b = 0;
    const sig = (z: number) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
    for (let e = 0; e < 300; e++) {
      const gw = new Array(d).fill(0);
      let gb = 0;
      X.forEach((x, i) => { const err = sig(x.reduce((s, v, j) => s + v * w[j], b)) - y[i]!; x.forEach((v, j) => (gw[j] += err * v)); gb += err; });
      w.forEach((_, j) => (w[j] -= (0.5 * gw[j]) / X.length));
      b -= (0.5 * gb) / X.length;
    }
    return (x) => sig(x.reduce((s, v, j) => s + v * w[j], b));
  }
  if (spec.kind === 'knn') {
    return (x) => {
      const near = X.map((t, i) => [t.reduce((s, v, j) => s + (v - x[j]!) ** 2, 0), y[i]!] as const).sort((a, b) => a[0] - b[0]).slice(0, spec.k);
      return near.reduce((s, [, l]) => s + l, 0) / near.length;
    };
  }
  type Node = { p: number } | { j: number; t: number; l: Node; r: Node };
  const build = (idx: number[], depth: number): Node => {
    const p = mean(idx.map((i) => y[i]!));
    if (depth === 0 || p === 0 || p === 1 || idx.length < 4) return { p };
    let best = { g: Infinity, j: -1, t: 0 };
    const gini = (s: number[]) => { const q = mean(s.map((i) => y[i]!)); return s.length * 2 * q * (1 - q); };
    for (let j = 0; j < X[0]!.length; j++) {
      const vals = [...new Set(idx.map((i) => X[i]![j]!))].sort((a, b) => a - b);
      const step = Math.max(1, Math.floor(vals.length / 20));
      for (let k = step; k < vals.length; k += step) {
        const t = (vals[k - 1]! + vals[k]!) / 2;
        const l = idx.filter((i) => X[i]![j]! <= t), r = idx.filter((i) => X[i]![j]! > t);
        const g = gini(l) + gini(r);
        if (g < best.g) best = { g, j, t };
      }
    }
    if (best.j < 0) return { p };
    return { j: best.j, t: best.t, l: build(idx.filter((i) => X[i]![best.j]! <= best.t), depth - 1), r: build(idx.filter((i) => X[i]![best.j]! > best.t), depth - 1) };
  };
  const root = build(X.map((_, i) => i), spec.depth);
  const walk = (n: Node, x: number[]): number => ('p' in n ? n.p : walk(x[n.j]! <= n.t ? n.l : n.r, x));
  return (x) => walk(root, x);
}

export type StageInfo = { label: string; cols: string[]; trainRows: number };
export type PipelineMetrics = { test_accuracy: number; f1: number; features: number; rows_dropped: number };

/** Splits 70/30 with a fixed seed, fits every step and the model on the training rows, scores the test rows. */
export function runPipeline(p: Pipeline, seed = 7) {
  const ds = loadDataset(p.dataset, seed);
  const cols = [...ds.numeric, ...ds.categorical];
  const all: Frame = { cols, X: ds.rows.map((r) => cols.map((c) => r[c] ?? null)), y: ds.rows.map((r) => Number(r[ds.target])) };
  const order = ds.rows.map((_, i) => i);
  const rng = createRng(seed + 1);
  for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rng.next() * (i + 1)); [order[i], order[j]] = [order[j]!, order[i]!]; }
  const cut = Math.round(order.length * 0.7);
  const pick = (ix: number[]): Frame => ({ cols, X: ix.map((i) => all.X[i]!), y: ix.map((i) => all.y[i]!) });
  let train = pick(order.slice(0, cut)), test = pick(order.slice(cut));
  const stages: StageInfo[] = [{ label: 'input', cols: train.cols, trainRows: train.X.length }];
  for (const step of p.steps) {
    const f = fitStep(step, train);
    train = f(train);
    test = f(test);
    stages.push({ label: step.kind, cols: train.cols, trainRows: train.X.length });
  }
  // What reaches the model: text columns that were never encoded are dropped, rows with a missing value too.
  const keep = train.cols.map((_, j) => train.X.every((r) => typeof r[j] !== 'string'));
  const finalCols = train.cols.filter((_, j) => keep[j]);
  const clean = (f: Frame) => {
    const X: number[][] = [], y: number[] = [];
    f.X.forEach((r, i) => { const v = r.filter((_, j) => keep[j]); if (v.every((x) => typeof x === 'number' && Number.isFinite(x))) { X.push(v as number[]); y.push(f.y[i]!); } });
    return { X, y };
  };
  const tr = clean(train), te = clean(test);
  const dropped = train.X.length - tr.X.length + test.X.length - te.X.length;
  // Test rows dropped for a missing value get no prediction: they count as wrong, and positives among them as missed.
  let tp = 0, fp = 0, correct = 0;
  let fn = test.y.reduce((s, v) => s + v, 0) - te.y.reduce((s, v) => s + v, 0);
  if (tr.X.length > 0 && finalCols.length > 0) {
    const model = fitModel(p.model, tr.X, tr.y);
    te.X.forEach((x, i) => { const yhat = model(x) >= 0.5 ? 1 : 0; const yy = te.y[i]!; if (yhat === yy) correct++; if (yhat && yy) tp++; if (yhat && !yy) fp++; if (!yhat && yy) fn++; });
  }
  const total = test.X.length;
  const metrics: PipelineMetrics = { test_accuracy: correct / total, f1: tp ? (2 * tp) / (2 * tp + fp + fn) : 0, features: finalCols.length, rows_dropped: dropped };
  return { metrics, stages, finalCols, dataset: ds };
}
