'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useRef, useState } from 'react';
import { type GptWeights, gptForward, gptLoss, nextLogits, softmax } from '@/core/gpt';
import { createRng } from '@/core/random';
import { type AlignmentConfig, type AlignmentMetrics, alignmentMetrics, alignmentQuiz, toyDpo } from '@/engine/alignment';
import { loadTf } from '@/engine/cnn';
import {
  addLora, createTfGpt, disposeGpt, exportWeights, type FinetuneConfig, type FinetuneMetrics, type GptConfig, type GptMetrics, gptCompute, gptDecode,
  gptEncode, gptParams, proseIds, shapeOf, tfTrain, trainableVars, validHeads, verseIds,
} from '@/engine/gpt';
import {
  loadPretrained, type Pretrained, type QuantConfig, type QuantMetrics, runQuant, runSampling, SAMPLE_PROMPTS, type TextSamplingConfig, type TextSamplingMetrics,
} from '@/engine/llm';
import { buildPrompt, finalAnswer, gradeReply, PROMPT_MODEL, type PromptConfig, type PromptMetrics, promptTasks } from '@/engine/prompting';
import { EMBED_MODEL, handbook, type RagConfig, type RagMetrics, ragQuestions, retrieve, chunkText, CONTEXT_BUDGET } from '@/engine/rag';
import { loadPipeline } from '@/engine/transformers';
import corpus from '@/content/vi-corpus.json';
import { Card } from '../ui/Card';
import { Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { Switch } from '../ui/Switch';
import { useHelp } from '../ui/useHelp';

type Curve = { metric: string; values: number[] };
type Base<C, M> = { initialConfig: C; seed: number; locked?: (keyof C)[]; onFinish?: (m: M, curve?: Curve) => void; onConfigChange?: (cfg: C) => void };

function usePlayground<C extends object, M>({ initialConfig, onConfigChange, locked = [] }: Base<C, M>) {
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const set = <K extends keyof C>(k: K, v: C[K]) => setCfg((c) => ({ ...c, [k]: v }));
  return { cfg, set, isLocked: (k: keyof C) => locked.includes(k) };
}

const btn = 'rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-40';
const ghostBtn = 'rounded-lg border border-line bg-surface px-3 py-1.5 text-xs font-medium text-ink transition hover:bg-canvas disabled:opacity-40';
const Bar = ({ p }: { p: number }) => <div className="h-1.5 rounded bg-line"><div className="h-full rounded bg-accent" style={{ width: `${Math.round(p * 100)}%` }} /></div>;

/** Temperature-0.8 continuation of a prompt with plain TypeScript inference. */
function sampleText(shape: Pretrained['shape'], w: GptWeights, prompt: string, n: number, seed: number) {
  const rng = createRng(seed);
  const ids = gptEncode(prompt);
  for (let k = 0; k < n; k++) {
    const p = softmax(nextLogits(shape, w, ids), 0.8);
    let r = rng.next(), i = 0;
    while (i < p.length - 1 && (r -= p[i]!) > 0) i++;
    ids.push(i);
  }
  return gptDecode(ids);
}

/** Loss curve as a small SVG line (train in accent, validation in the test colour). */
function LossChart({ series, label }: { series: { values: number[]; color: string }[]; label: string }) {
  const all = series.flatMap((s) => s.values);
  if (all.length < 2) return null;
  const lo = Math.min(...all), hi = Math.max(...all), W = 300, H = 90;
  const n = Math.max(...series.map((s) => s.values.length));
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={label}>
      {series.map((s, k) => (
        <polyline key={k} fill="none" stroke={s.color} strokeWidth={1.5}
          points={s.values.map((v, i) => `${(i / Math.max(1, n - 1)) * W},${H - 4 - ((v - lo) / (hi - lo || 1)) * (H - 8)}`).join(' ')} />
      ))}
      <text x={2} y={10} fontSize={9} fill="var(--color-muted)">{hi.toFixed(2)}</text>
      <text x={2} y={H - 2} fontSize={9} fill="var(--color-muted)">{lo.toFixed(2)}</text>
    </svg>
  );
}

function AttentionMaps({ maps, tokens }: { maps: number[][][]; tokens: string[] }) {
  return (
    <div className="grid grid-cols-2 gap-2">
      {maps.map((m, h) => (
        <svg key={h} viewBox={`0 0 ${m.length} ${m.length}`} className="w-full rounded border border-line" role="img" aria-label={`head ${h + 1}`}>
          {m.map((row, i) => row.map((v, j) => j <= i && <rect key={`${i}-${j}`} x={j} y={i} width={1} height={1} fill={`color-mix(in oklab, var(--color-accent) ${Math.round(Math.sqrt(v) * 100)}%, transparent)`} />))}
        </svg>
      ))}
      <p className="col-span-2 font-mono text-[10px] text-muted">{tokens.join('·')}</p>
    </div>
  );
}

// ---------------------------------------------------------------- 10.2 / 10.3 / 10.5

type Run = { params: number; compute: number; val: number; dataFraction: number };

export function GptPlayground(props: Base<GptConfig, GptMetrics> & { mode: 'architecture' | 'train' | 'scaling' }) {
  const t = useTranslations('Llm');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [state, setState] = useState<'idle' | 'training' | 'error'>('idle');
  const [progress, setProgress] = useState(0);
  const [curve, setCurve] = useState<number[]>([]);
  const [metrics, setMetrics] = useState<GptMetrics | null>(null);
  const [sample, setSample] = useState('');
  const [maps, setMaps] = useState<{ maps: number[][][]; tokens: string[] } | null>(null);
  const [runs, setRuns] = useState<Run[]>([]);
  const stop = useRef(false);
  useEffect(() => () => { stop.current = true; }, []);
  const heads = validHeads(cfg.dModel);
  useEffect(() => { if (!heads.includes(cfg.heads)) set('heads', heads.filter((h) => h <= cfg.heads).pop() ?? 1); }, [cfg.dModel]); // eslint-disable-line react-hooks/exhaustive-deps
  const params = gptParams(cfg), compute = gptCompute(cfg);

  const train = async () => {
    stop.current = false;
    setState('training'); setCurve([]); setMetrics(null); setSample(''); setMaps(null); setProgress(0);
    try {
      const tf = await loadTf();
      const m = createTfGpt(tf, shapeOf(cfg), props.seed);
      const data = proseIds.train.slice(0, Math.max(cfg.context + 2, Math.round(proseIds.train.length * cfg.dataFraction)));
      const values: number[] = [];
      let last = NaN;
      await tfTrain(tf, m, data, { steps: cfg.steps, learningRate: cfg.learningRate, seed: props.seed }, (s, l) => {
        values.push(l); last = l; setCurve([...values]); setProgress(s / cfg.steps);
      }, () => stop.current);
      const w = exportWeights(tf, m);
      disposeGpt(m);
      const val = gptLoss(m.shape, w, proseIds.val);
      const res: GptMetrics = { val_loss: val, perplexity: Math.exp(val), params, train_loss: last, compute };
      setMetrics(res);
      setSample(sampleText(m.shape, w, 'sáng nay ', 80, props.seed));
      if (props.mode === 'architecture') {
        const ids = gptEncode('mẹ em đi chợ mua cá'.slice(0, cfg.context));
        gptForward(m.shape, w, ids, (l, a) => { if (l === 0) setMaps({ maps: a.slice(0, 4), tokens: ids.map((i) => gptDecode([i])) }); });
      }
      setRuns((r) => [...r, { params, compute, val, dataFraction: cfg.dataFraction }]);
      setState('idle');
      props.onFinish?.(res, { metric: 'loss', values });
    } catch { setState('error'); }
  };
  const busy = state === 'training';

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-3">
          <Slider label={t('dModel')} value={cfg.dModel} min={8} max={96} step={8} onChange={(v) => set('dModel', v)} locked={isLocked('dModel')} help={help('fields', 'dModel')} />
          <Slider label={t('layers')} value={cfg.layers} min={1} max={4} step={1} onChange={(v) => set('layers', v)} locked={isLocked('layers')} />
          <Select label={t('heads')} value={String(cfg.heads) as `${number}`} options={heads.map(String) as `${number}`[]} onChange={(v) => set('heads', Number(v))} locked={isLocked('heads')} help={help('fields', 'heads')} />
          <Slider label={t('context')} value={cfg.context} min={4} max={64} step={4} onChange={(v) => set('context', v)} locked={isLocked('context')} help={help('fields', 'context')} />
          {props.mode === 'architecture' && <>
            <Switch checked={cfg.positional} onChange={(v) => set('positional', v)} label={t('positional')} />
            <Switch checked={cfg.residual} onChange={(v) => set('residual', v)} label={t('residual')} />
            <Switch checked={cfg.layerNorm} onChange={(v) => set('layerNorm', v)} label={t('layerNorm')} />
          </>}
          <Slider label={t('steps')} value={cfg.steps} min={50} max={3000} step={50} onChange={(v) => set('steps', v)} locked={isLocked('steps')} />
          <Slider label={t('learningRate')} value={cfg.learningRate} min={0.0005} max={0.03} step={0.0005} format={(v) => v.toFixed(4)} onChange={(v) => set('learningRate', v)} locked={isLocked('learningRate')} />
          {props.mode === 'scaling' && <Slider label={t('dataFraction')} value={cfg.dataFraction} min={0.1} max={1} step={0.1} format={(v) => `${Math.round(v * 100)}%`} onChange={(v) => set('dataFraction', v)} locked={isLocked('dataFraction')} help={help('fields', 'dataFraction')} />}
          <p className="font-mono text-[11px] text-muted">{t('paramsCount', { n: params.toLocaleString() })} · {t('computeCount', { n: compute.toFixed(0) })}</p>
          <button type="button" className={btn} onClick={busy ? () => { stop.current = true; } : train}>{busy ? t('stop') : t('train')}</button>
          {busy && <Bar p={progress} />}
          {state === 'error' && <p className="text-xs text-test">{t('error')}</p>}
        </div>
      </Card>
      <Card title={props.mode === 'scaling' ? t('scalingPlot') : t('training')}>
        <div className="flex flex-col gap-3">
          <LossChart label={t('lossCurve')} series={[{ values: curve, color: 'var(--color-accent)' }]} />
          {props.mode === 'architecture' && <ArchitectureDiagram cfg={cfg} />}
          {maps && <div><p className="mb-1 text-xs font-medium text-muted">{t('attentionMaps')}</p><AttentionMaps {...maps} /></div>}
          {props.mode === 'scaling' && <ScalingPlot runs={runs} label={t('scalingPlot')} />}
          {sample && <div><p className="mb-1 text-xs font-medium text-muted">{t('sample')}</p><p className="rounded-lg bg-canvas p-3 font-mono text-sm whitespace-pre-wrap">{sample}</p></div>}
          {!curve.length && <p className="text-sm text-muted">{t('trainHint')}</p>}
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-2">
          <MetricTile label={t('valLoss')} value={fmtMetric(metrics?.val_loss)} help={help('metrics', 'val_loss')} />
          <MetricTile label={t('perplexity')} value={fmtMetric(metrics?.perplexity)} help={help('metrics', 'perplexity')} />
          <MetricTile label={t('trainLoss')} value={fmtMetric(metrics?.train_loss)} />
          {props.mode === 'scaling' && <MetricTile label={t('compute')} value={compute.toFixed(0)} help={help('metrics', 'compute')} />}
        </div>
      </Card>
    </div>
  );
}

function ArchitectureDiagram({ cfg }: { cfg: GptConfig }) {
  const t = useTranslations('Llm');
  const box = 'rounded border px-2 py-1 text-center text-[11px]';
  const on = 'border-accent bg-accent/10 text-ink', off = 'border-dashed border-line text-muted line-through';
  return (
    <div className="flex flex-col items-center gap-1">
      <div className={`${box} border-line`}>{t('diag.tokens')}</div>
      <div className="flex gap-1"><div className={`${box} ${on}`}>{t('diag.embedding')}</div><div className={`${box} ${cfg.positional ? on : off}`}>+ {t('diag.position')}</div></div>
      <div className="flex w-full flex-col gap-1 rounded-lg border border-line p-2">
        <p className="text-[10px] text-muted">{t('diag.block', { n: cfg.layers })}</p>
        <div className="flex flex-wrap justify-center gap-1">
          <div className={`${box} ${cfg.layerNorm ? on : off}`}>{t('diag.norm')}</div>
          <div className={`${box} ${on}`}>{t('diag.attention', { h: cfg.heads })}</div>
          <div className={`${box} ${cfg.residual ? on : off}`}>+ {t('diag.residual')}</div>
          <div className={`${box} ${cfg.layerNorm ? on : off}`}>{t('diag.norm')}</div>
          <div className={`${box} ${on}`}>{t('diag.mlp')}</div>
          <div className={`${box} ${cfg.residual ? on : off}`}>+ {t('diag.residual')}</div>
        </div>
      </div>
      <div className={`${box} ${on}`}>{t('diag.head')}</div>
    </div>
  );
}

function ScalingPlot({ runs, label }: { runs: Run[]; label: string }) {
  if (!runs.length) return null;
  const W = 300, H = 160, xs = runs.map((r) => Math.log10(r.compute)), ys = runs.map((r) => r.val);
  const [x0, x1] = [Math.min(...xs) - 0.2, Math.max(...xs) + 0.2], [y0, y1] = [Math.min(...ys) - 0.05, Math.max(...ys) + 0.05];
  const X = (v: number) => 30 + ((v - x0) / (x1 - x0)) * (W - 40), Y = (v: number) => H - 20 - ((v - y0) / (y1 - y0)) * (H - 30);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded border border-line" role="img" aria-label={label}>
      {runs.map((r, i) => <g key={i}>
        <circle cx={X(xs[i]!)} cy={Y(r.val)} r={3 + 6 * r.dataFraction} fill="var(--color-accent)" opacity={0.6} />
        <text x={X(xs[i]!) + 6} y={Y(r.val) - 4} fontSize={8} fill="var(--color-muted)">{(r.params / 1000).toFixed(0)}k</text>
      </g>)}
      <text x={W / 2} y={H - 4} fontSize={9} textAnchor="middle" fill="var(--color-muted)">log₁₀ GFLOP</text>
      <text x={4} y={12} fontSize={9} fill="var(--color-muted)">val loss</text>
    </svg>
  );
}

// ---------------------------------------------------------------- 10.4 sampling

export function SamplingPlayground(props: Base<TextSamplingConfig, TextSamplingMetrics>) {
  const t = useTranslations('Llm');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [model, setModel] = useState<Pretrained | null>(null);
  const [out, setOut] = useState<ReturnType<typeof runSampling> | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { loadPretrained().then(setModel); }, []);
  const vocab = useMemo(() => new Set((corpus.prose + ' ' + corpus.verse).split(/[^\p{L}]+/u).filter(Boolean)), []);
  const run = () => {
    if (!model) return;
    setBusy(true);
    setTimeout(() => { const r = runSampling(model, cfg, props.seed); setOut(r); setBusy(false); props.onFinish?.(r.metrics); }, 20);
  };
  // Next-token distribution after the first prompt, to show what each rule keeps.
  const dist = useMemo(() => {
    if (!model) return [];
    const p = softmax(nextLogits(model.shape, model.weights, gptEncode('con mèo nằm ng')), cfg.method === 'greedy' ? 1 : cfg.temperature);
    const sorted = p.map((v, i) => ({ v, c: gptDecode([i]) })).sort((a, b) => b.v - a.v).slice(0, 12);
    let acc = 0;
    return sorted.map((s, k) => {
      const kept = cfg.method === 'greedy' || cfg.method === 'beam' ? k === 0 : cfg.method === 'topk' ? k < cfg.topK : cfg.method === 'topp' ? acc < cfg.topP : true;
      acc += s.v;
      return { ...s, kept };
    });
  }, [model, cfg]);

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_240px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-3">
          <Select label={t('method')} value={cfg.method} options={['greedy', 'temperature', 'topk', 'topp', 'beam'] as const} format={(v) => t(`methods.${v}`)} onChange={(v) => set('method', v)} locked={isLocked('method')} help={help('fields', 'samplingMethod')} />
          {cfg.method !== 'greedy' && cfg.method !== 'beam' && <Slider label={t('temperature')} value={cfg.temperature} min={0.1} max={2} step={0.1} format={(v) => v.toFixed(1)} onChange={(v) => set('temperature', v)} locked={isLocked('temperature')} help={help('fields', 'samplingTemperature')} />}
          {cfg.method === 'topk' && <Slider label={t('topK')} value={cfg.topK} min={1} max={40} step={1} onChange={(v) => set('topK', v)} locked={isLocked('topK')} />}
          {cfg.method === 'topp' && <Slider label={t('topP')} value={cfg.topP} min={0.05} max={1} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => set('topP', v)} locked={isLocked('topP')} help={help('fields', 'topP')} />}
          {cfg.method === 'beam' && <Slider label={t('beamWidth')} value={cfg.beamWidth} min={2} max={8} step={1} onChange={(v) => set('beamWidth', v)} locked={isLocked('beamWidth')} />}
          <button type="button" className={btn} disabled={!model || busy} onClick={run}>{model ? t('generate') : t('loadingModel')}</button>
          {dist.length > 0 && <div className="flex flex-col gap-0.5">
            <p className="text-xs text-muted">{t('nextChar', { prompt: 'con mèo nằm ng' })}</p>
            {dist.map((d) => <div key={d.c} className={`flex items-center gap-2 font-mono text-[11px] ${d.kept ? '' : 'opacity-30'}`}>
              <span className="w-4">{d.c === ' ' ? '␣' : d.c}</span>
              <div className="h-2 rounded bg-accent" style={{ width: `${Math.round(d.v * 140)}px` }} />
              <span>{(d.v * 100).toFixed(0)}%</span>
            </div>)}
          </div>}
        </div>
      </Card>
      <Card title={t('samples')}>
        {out ? <ul className="flex flex-col gap-2">{out.texts.map((txt, i) => {
          const p = SAMPLE_PROMPTS[i]!;
          return <li key={i} className="rounded-lg bg-canvas p-2 font-mono text-sm">
            <span className="text-muted">{p}</span>
            {txt.slice(p.length).split(/(\p{L}+)/u).map((w, k) => <span key={k} className={/\p{L}/u.test(w) && !vocab.has(w) ? 'text-test underline decoration-dotted' : ''}>{w}</span>)}
          </li>;
        })}</ul> : <p className="text-sm text-muted">{t('samplingHint')}</p>}
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-2">
          <MetricTile label={t('validWords')} value={fmtMetric(out?.metrics.valid_words)} help={help('metrics', 'valid_words')} />
          <MetricTile label={t('distinct')} value={fmtMetric(out?.metrics.distinct)} help={help('metrics', 'distinct')} />
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 10.7 / 10.8 fine-tuning

export function FinetunePlayground(props: Base<FinetuneConfig, FinetuneMetrics> & { lora: boolean }) {
  const t = useTranslations('Llm');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [base, setBase] = useState<{ m: Pretrained; style: number; prose: number } | null>(null);
  const [state, setState] = useState<'idle' | 'training' | 'error'>('idle');
  const [progress, setProgress] = useState(0);
  const [curve, setCurve] = useState<number[]>([]);
  const [metrics, setMetrics] = useState<FinetuneMetrics | null>(null);
  const [samples, setSamples] = useState<{ verse: string; prose: string } | null>(null);
  const stop = useRef(false);
  useEffect(() => () => { stop.current = true; }, []);
  useEffect(() => {
    loadPretrained().then((m) => setTimeout(() => {
      setBase({ m, style: gptLoss(m.shape, m.weights, verseIds.val), prose: gptLoss(m.shape, m.weights, proseIds.val) });
      setSamples({ verse: sampleText(m.shape, m.weights, 'trên đồng ', 60, 1), prose: sampleText(m.shape, m.weights, 'mẹ em ', 60, 1) });
    }, 10));
  }, []);
  const modes = props.lora ? (['none', 'full', 'lora'] as const) : (['none', 'full', 'freeze'] as const);

  const train = async () => {
    if (!base) return;
    stop.current = false;
    setState('training'); setCurve([]); setMetrics(null); setProgress(0);
    try {
      const tf = await loadTf();
      const m = createTfGpt(tf, base.m.shape, props.seed, base.m.weights);
      if (cfg.mode === 'lora') addLora(tf, m, cfg.rank, props.seed);
      const { vars, pct } = trainableVars(m, cfg.mode);
      const values: number[] = [];
      if (cfg.mode !== 'none' && cfg.steps > 0) {
        await tfTrain(tf, m, verseIds.train, { steps: cfg.steps, learningRate: cfg.learningRate, seed: props.seed, trainable: vars, every: 10 }, (s, l) => {
          values.push(l); setCurve([...values]); setProgress(s / cfg.steps);
        }, () => stop.current);
      }
      const w = exportWeights(tf, m);
      disposeGpt(m);
      const res: FinetuneMetrics = {
        style_loss: gptLoss(m.shape, w, verseIds.val),
        forgetting: gptLoss(m.shape, w, proseIds.val) - base.prose,
        trainable_pct: cfg.mode === 'none' ? 0 : pct,
      };
      setMetrics(res);
      setSamples({ verse: sampleText(m.shape, w, 'trên đồng ', 60, 1), prose: sampleText(m.shape, w, 'mẹ em ', 60, 1) });
      setState('idle');
      props.onFinish?.(res, { metric: 'loss', values });
    } catch { setState('error'); }
  };
  const busy = state === 'training';

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-3">
          <Select label={t('ftMode')} value={cfg.mode} options={modes} format={(v) => t(`ftModes.${v}`)} onChange={(v) => set('mode', v)} locked={isLocked('mode')} help={help('fields', 'ftMode')} />
          {cfg.mode === 'lora' && <Slider label={t('rank')} value={cfg.rank} min={1} max={16} step={1} onChange={(v) => set('rank', v)} locked={isLocked('rank')} help={help('fields', 'rank')} />}
          <Slider label={t('steps')} value={cfg.steps} min={0} max={1000} step={10} onChange={(v) => set('steps', v)} locked={isLocked('steps')} />
          <Slider label={t('learningRate')} value={cfg.learningRate} min={0.0005} max={0.03} step={0.0005} format={(v) => v.toFixed(4)} onChange={(v) => set('learningRate', v)} locked={isLocked('learningRate')} />
          <button type="button" className={btn} disabled={!base} onClick={busy ? () => { stop.current = true; } : train}>{!base ? t('loadingModel') : busy ? t('stop') : t('finetune')}</button>
          {busy && <Bar p={progress} />}
          {state === 'error' && <p className="text-xs text-test">{t('error')}</p>}
          <p className="text-xs leading-relaxed text-muted">{t('ftHint')}</p>
        </div>
      </Card>
      <Card title={t('training')}>
        <div className="flex flex-col gap-3">
          <LossChart label={t('lossCurve')} series={[{ values: curve, color: 'var(--color-accent)' }]} />
          {samples && <>
            <div><p className="mb-1 text-xs font-medium text-muted">{t('verseSample')}</p><p className="rounded-lg bg-canvas p-3 font-mono text-sm whitespace-pre-wrap">{samples.verse}</p></div>
            <div><p className="mb-1 text-xs font-medium text-muted">{t('proseSample')}</p><p className="rounded-lg bg-canvas p-3 font-mono text-sm whitespace-pre-wrap">{samples.prose}</p></div>
          </>}
          <details className="text-xs text-muted"><summary className="cursor-pointer">{t('verseData')}</summary><pre className="mt-1 whitespace-pre-wrap">{corpus.verse.slice(0, 400)}…</pre></details>
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-2">
          <MetricTile label={t('styleLoss')} value={fmtMetric(metrics?.style_loss ?? base?.style)} help={help('metrics', 'style_loss')} />
          <MetricTile label={t('forgetting')} value={fmtMetric(metrics?.forgetting ?? (base ? 0 : undefined))} help={help('metrics', 'forgetting')} />
          <MetricTile label={t('trainablePct')} value={metrics ? `${metrics.trainable_pct.toFixed(1)}%` : undefined} help={help('metrics', 'trainable_pct')} />
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 10.10 quantization

export function QuantPlayground(props: Base<QuantConfig, QuantMetrics>) {
  const t = useTranslations('Llm');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [model, setModel] = useState<Pretrained | null>(null);
  const [res, setRes] = useState<(ReturnType<typeof runQuant> & { sample: string }) | null>(null);
  useEffect(() => { loadPretrained().then(setModel); }, []);
  const { onFinish } = props;
  useEffect(() => {
    if (!model) return;
    const id = setTimeout(() => {
      const r = runQuant(model, cfg);
      setRes({ ...r, sample: sampleText(model.shape, r.weights, 'buổi tối ', 70, 3) });
      onFinish?.(r.metrics);
    }, 30);
    return () => clearTimeout(id);
  }, [model, cfg, onFinish]);
  // Histogram of one weight matrix, before (outline) and after (fill) quantization.
  const hist = useMemo(() => {
    if (!model || !res) return null;
    const a = model.weights['l0.qkv']!, b = res.weights['l0.qkv']!;
    const mx = Math.max(...Array.from(a, Math.abs)), N = 60;
    const bin = (arr: Float32Array) => { const h = new Array(N).fill(0); arr.forEach((v) => { h[Math.min(N - 1, Math.floor(((v / mx) * 0.5 + 0.5) * N))]++; }); return h; };
    return { before: bin(a), after: bin(b) };
  }, [model, res]);

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-3">
          <Select label={t('bits')} value={String(cfg.bits) as '32'} options={['32', '16', '8', '4', '3', '2'] as const} format={(v) => t(`bitsName.${v}`)} onChange={(v) => set('bits', Number(v) as QuantConfig['bits'])} locked={isLocked('bits')} help={help('fields', 'bits')} />
          <Select label={t('granularity')} value={cfg.granularity} options={['tensor', 'row'] as const} format={(v) => t(`granularities.${v}`)} onChange={(v) => set('granularity', v)} locked={isLocked('granularity')} help={help('fields', 'granularity')} />
          {!model && <p className="text-xs text-muted">{t('loadingModel')}</p>}
        </div>
      </Card>
      <Card title={t('weights')}>
        <div className="flex flex-col gap-3">
          {hist && <svg viewBox="0 0 300 100" className="w-full" role="img" aria-label={t('weights')}>
            {hist.after.map((v, i) => { const m = Math.max(...hist.after, ...hist.before); return <rect key={i} x={i * 5} y={100 - (v / m) * 95} width={4.5} height={(v / m) * 95} fill="var(--color-accent)" opacity={0.7} />; })}
            <polyline fill="none" stroke="var(--color-muted)" strokeWidth={1} points={hist.before.map((v, i) => `${i * 5 + 2},${100 - (v / Math.max(...hist.after, ...hist.before)) * 95}`).join(' ')} />
          </svg>}
          <p className="text-xs text-muted">{t('histHint')}</p>
          {res && <div><p className="mb-1 text-xs font-medium text-muted">{t('sample')}</p><p className="rounded-lg bg-canvas p-3 font-mono text-sm whitespace-pre-wrap">{res.sample}</p></div>}
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-2">
          <MetricTile label={t('sizePct')} value={res ? `${res.metrics.size_pct.toFixed(1)}%` : undefined} help={help('metrics', 'size_pct')} />
          <MetricTile label={t('sizeKb')} value={res ? `${res.metrics.size_kb.toFixed(0)} KB` : undefined} />
          <MetricTile label={t('lossIncrease')} value={fmtMetric(res?.metrics.loss_increase)} help={help('metrics', 'loss_increase')} />
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 10.6 prompting

const hasWebGpu = () => typeof navigator !== 'undefined' && 'gpu' in navigator;

export function PromptPlayground(props: Base<PromptConfig, PromptMetrics>) {
  const t = useTranslations('Llm');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [state, setState] = useState<'idle' | 'loading' | 'running' | 'error'>('idle');
  const [progress, setProgress] = useState(0);
  const [replies, setReplies] = useState<(string | null)[]>(promptTasks.map(() => null));
  const [shown, setShown] = useState(0);
  const [own, setOwn] = useState('');
  const [ownReply, setOwnReply] = useState('');
  type Gen = (msgs: unknown, o: Record<string, unknown>) => Promise<{ generated_text: { content: string }[] }[]>;
  const getModel = async () => {
    setState('loading');
    return (await loadPipeline('text-generation', PROMPT_MODEL, setProgress, { dtype: 'q4', device: hasWebGpu() ? 'webgpu' : 'wasm' })) as unknown as Gen;
  };
  const opts = (n: number) => ({ max_new_tokens: n, do_sample: cfg.temperature > 0, temperature: Math.max(0.01, cfg.temperature) });

  const runAll = async () => {
    try {
      const gen = await getModel();
      setState('running');
      const out: (string | null)[] = promptTasks.map(() => null);
      setReplies([...out]);
      for (let i = 0; i < promptTasks.length; i++) {
        const r = await gen(buildPrompt(promptTasks[i]!, cfg), opts(cfg.chainOfThought ? 120 : 40));
        out[i] = r[0]!.generated_text.at(-1)!.content;
        setReplies([...out]);
        setShown(i);
      }
      setState('idle');
      props.onFinish?.({ tasks_correct: promptTasks.filter((tk, i) => gradeReply(tk, out[i]!)).length });
    } catch { setState('error'); }
  };
  const askOwn = async () => {
    if (!own.trim()) return;
    try {
      const gen = await getModel();
      setState('running');
      const r = await gen([{ role: 'user', content: own }], opts(150));
      setOwnReply(r[0]!.generated_text.at(-1)!.content);
      setState('idle');
    } catch { setState('error'); }
  };
  const busy = state === 'loading' || state === 'running';
  const task = promptTasks[shown]!;
  const correct = replies.filter((r, i) => r !== null && gradeReply(promptTasks[i]!, r)).length;

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-3">
          <Switch checked={cfg.instructions} onChange={(v) => set('instructions', v)} label={t('instructions')} />
          <Slider label={t('shots')} value={cfg.shots} min={0} max={3} step={1} onChange={(v) => set('shots', v)} locked={isLocked('shots')} help={help('fields', 'shots')} />
          <Switch checked={cfg.chainOfThought} onChange={(v) => set('chainOfThought', v)} label={t('chainOfThought')} />
          <Slider label={t('temperature')} value={cfg.temperature} min={0} max={1.5} step={0.1} format={(v) => v.toFixed(1)} onChange={(v) => set('temperature', v)} locked={isLocked('temperature')} />
          <button type="button" className={btn} disabled={busy} onClick={runAll}>{t('runTasks')}</button>
          {state === 'loading' && <><p className="text-xs text-muted">{t('downloadingLlm')}</p><Bar p={progress} /></>}
          {state === 'error' && <p className="text-xs text-test">{t('error')}</p>}
          <p className="text-[11px] text-muted">{hasWebGpu() ? t('webgpuOn') : t('webgpuOff')}</p>
        </div>
      </Card>
      <Card title={t('promptView')}>
        <div className="flex flex-col gap-3">
          <div className="flex flex-wrap gap-1">{promptTasks.map((tk, i) => {
            const r = replies[i] ?? null;
            const mark = r === null ? '' : gradeReply(tk, r) ? ' ✓' : ' ✗';
            return <button key={tk.id} type="button" className={`${ghostBtn} ${shown === i ? 'border-accent' : ''}`} onClick={() => setShown(i)}>{t(`tasks.${tk.id}`)}{mark}</button>;
          })}</div>
          <div className="flex flex-col gap-1">{buildPrompt(task, cfg).map((m, i) => (
            <div key={i} className={`rounded-lg p-2 text-xs whitespace-pre-wrap ${m.role === 'user' ? 'bg-canvas' : 'ml-6 bg-accent/10'}`}><span className="font-semibold text-muted">{m.role}: </span>{m.content}</div>
          ))}</div>
          {replies[shown] !== null && <div className="ml-6 rounded-lg border border-accent p-2 text-xs whitespace-pre-wrap">
            <span className="font-semibold text-muted">model: </span>{replies[shown]}
            <p className="mt-1 text-muted">{t('parsedAnswer')}: <span className="font-mono">{finalAnswer(replies[shown]!)}</span> · {t('expected')}: <span className="font-mono">{task.test.answer}</span></p>
          </div>}
          <div className="flex flex-col gap-1 border-t border-line pt-3">
            <textarea className="min-h-16 rounded-lg border border-line bg-surface p-2 text-sm" value={own} onChange={(e) => setOwn(e.target.value)} placeholder={t('ownPrompt')} />
            <button type="button" className={`${ghostBtn} self-start`} disabled={busy || !own.trim()} onClick={askOwn}>{t('ask')}</button>
            {ownReply && <p className="rounded-lg bg-canvas p-2 text-sm whitespace-pre-wrap">{ownReply}</p>}
          </div>
        </div>
      </Card>
      <Card title={t('results')}>
        <MetricTile label={t('tasksCorrect')} value={replies.some((r) => r !== null) ? `${correct} / ${promptTasks.length}` : undefined} help={help('metrics', 'tasks_correct')} />
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 10.9 RAG

export function RagPlayground(props: Base<RagConfig, RagMetrics>) {
  const t = useTranslations('Llm');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [state, setState] = useState<'idle' | 'loading' | 'error'>('idle');
  const [progress, setProgress] = useState(0);
  const [out, setOut] = useState<Awaited<ReturnType<typeof retrieve>> | null>(null);
  const [shown, setShown] = useState(0);
  const chunks = useMemo(() => chunkText(handbook, cfg.chunkSize, cfg.overlap), [cfg.chunkSize, cfg.overlap]);
  const run = async () => {
    try {
      let embed = null;
      if (cfg.method !== 'keyword') {
        setState('loading');
        type Fe = (t: string[], o: Record<string, unknown>) => Promise<{ tolist: () => number[][] }>;
        const fe = (await loadPipeline('feature-extraction', EMBED_MODEL, setProgress)) as unknown as Fe;
        embed = async (texts: string[]) => (await fe(texts, { pooling: 'mean', normalize: true })).tolist();
      }
      const r = await retrieve(cfg, embed);
      setOut(r); setState('idle');
      props.onFinish?.(r.metrics);
    } catch { setState('error'); }
  };
  const res = out?.results[shown];

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-3">
          <Slider label={t('chunkSize')} value={cfg.chunkSize} min={1} max={8} step={1} onChange={(v) => set('chunkSize', v)} locked={isLocked('chunkSize')} help={help('fields', 'chunkSize')} />
          <Slider label={t('overlap')} value={cfg.overlap} min={0} max={3} step={1} onChange={(v) => set('overlap', v)} locked={isLocked('overlap')} />
          <Select label={t('retrieval')} value={cfg.method} options={['keyword', 'embedding', 'hybrid'] as const} format={(v) => t(`retrievals.${v}`)} onChange={(v) => set('method', v)} locked={isLocked('method')} help={help('fields', 'retrieval')} />
          <Slider label={t('topK')} value={cfg.topK} min={1} max={5} step={1} onChange={(v) => set('topK', v)} locked={isLocked('topK')} />
          <p className="font-mono text-[11px] text-muted">{t('chunkCount', { n: chunks.length })} · {t('budget', { n: CONTEXT_BUDGET })}</p>
          <button type="button" className={btn} disabled={state === 'loading'} onClick={run}>{t('answerQuestions')}</button>
          {state === 'loading' && <><p className="text-xs text-muted">{t('downloadingEmbed')}</p><Bar p={progress} /></>}
          {state === 'error' && <p className="text-xs text-test">{t('error')}</p>}
        </div>
      </Card>
      <Card title={t('retrievalView')}>
        <div className="flex flex-col gap-3">
          <div className="flex flex-col gap-1">{ragQuestions.map((q, i) => {
            const r = out?.results[i];
            const mark = !r ? '' : r.found && r.fits ? '✓' : r.found ? t('tooLong') : '✗';
            return <button key={i} type="button" onClick={() => setShown(i)} className={`flex justify-between gap-2 rounded-lg border px-2 py-1 text-left text-xs ${shown === i ? 'border-accent' : 'border-line'}`}><span>{q.q}</span><span className="shrink-0 font-medium">{mark}</span></button>;
          })}</div>
          {res && <div>
            <p className="mb-1 text-xs font-medium text-muted">{t('retrievedContext', { n: res.context.length })}</p>
            <p className="rounded-lg bg-canvas p-3 text-xs leading-relaxed whitespace-pre-wrap">{res.context.split(ragQuestions[shown]!.fact).flatMap((part, i) => (i ? [<mark key={i} className="bg-accent/20">{ragQuestions[shown]!.fact}</mark>, part] : [part]))}</p>
          </div>}
          <details className="text-xs text-muted"><summary className="cursor-pointer">{t('handbook')}</summary><p className="mt-1 leading-relaxed">{handbook.join(' ')}</p></details>
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-2">
          <MetricTile label={t('answersCorrect')} value={out ? `${out.metrics.answers_correct} / ${ragQuestions.length}` : undefined} help={help('metrics', 'answers_correct')} />
          <MetricTile label={t('contextChars')} value={out ? String(out.metrics.context_chars) : undefined} help={help('metrics', 'context_chars')} />
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 10.11 alignment

const DPO_REPLIES = 3;

export function AlignmentPlayground(props: Base<AlignmentConfig, AlignmentMetrics>) {
  const t = useTranslations('Llm');
  const { cfg, set } = usePlayground(props);
  const [pairs, setPairs] = useState<[number, number][]>([]);
  const [checked, setChecked] = useState(false);
  const ref = [0.2, 0.6, 0.1];
  const probs = useMemo(() => toyDpo(ref, pairs, cfg.beta, 40), [pairs, cfg.beta]); // eslint-disable-line react-hooks/exhaustive-deps
  const refProbs = useMemo(() => toyDpo(ref, [], 1, 0), []); // eslint-disable-line react-hooks/exhaustive-deps
  const m = alignmentMetrics(cfg);

  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
      <Card title={t('pipeline')}>
        <div className="flex flex-col gap-3">
          <ol className="flex flex-col gap-2">
            {(['pretrain', 'sft', 'reward', 'rl'] as const).map((s, i) => <li key={s} className="rounded-lg border border-line p-2 text-xs">
              <p className="font-semibold">{i + 1}. {t(`stages.${s}.name`)}</p>
              <p className="text-muted">{t(`stages.${s}.text`)}</p>
            </li>)}
          </ol>
          <div className="flex flex-col gap-2 border-t border-line pt-3">
            <p className="text-xs font-medium">{t('dpoTitle')}</p>
            <p className="text-xs text-muted">{t('dpoPrompt')}</p>
            {Array.from({ length: DPO_REPLIES }, (_, i) => <div key={i} className="flex items-center gap-2 text-xs">
              <span className="w-48 shrink-0">{t(`dpoReplies.${i}`)}</span>
              <div className="h-2 rounded bg-line" style={{ width: `${Math.round(refProbs[i]! * 120)}px` }} title="reference" />
              <div className="h-2 rounded bg-accent" style={{ width: `${Math.round(probs[i]! * 120)}px` }} />
              <span className="font-mono">{(probs[i]! * 100).toFixed(0)}%</span>
            </div>)}
            <div className="flex flex-wrap gap-1">
              {([[0, 1], [0, 2], [1, 2]] as const).map(([a, b]) => <button key={`${a}${b}`} type="button" className={ghostBtn} onClick={() => setPairs((p) => [...p, [a, b]])}>{t('prefer', { a: a + 1, b: b + 1 })}</button>)}
              <button type="button" className={ghostBtn} onClick={() => setPairs([])}>{t('resetPairs')}</button>
            </div>
            <Slider label={t('dpoBeta')} value={cfg.beta} min={0.05} max={2} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => set('beta', v)} />
            <p className="text-[11px] text-muted">{t('dpoHint', { n: pairs.length })}</p>
          </div>
        </div>
      </Card>
      <Card title={t('quiz')}>
        <div className="flex flex-col gap-3">
          {alignmentQuiz.map((q, qi) => <fieldset key={q.id} className="flex flex-col gap-1">
            <legend className="mb-1 text-sm font-medium">{qi + 1}. {t(`quizQ.${q.id}.q`)}</legend>
            {Array.from({ length: q.options }, (_, oi) => {
              const picked = cfg.answers[qi] === oi;
              const tone = checked && picked ? (oi === q.correct ? 'border-accent bg-accent/10' : 'border-test bg-test/10') : picked ? 'border-accent' : 'border-line';
              return <label key={oi} className={`flex cursor-pointer gap-2 rounded-lg border px-2 py-1 text-xs ${tone}`}>
                <input type="radio" name={q.id} checked={picked} onChange={() => { setChecked(false); set('answers', cfg.answers.map((a, i) => (i === qi ? oi : a))); }} />
                {t(`quizQ.${q.id}.o${oi}`)}
              </label>;
            })}
          </fieldset>)}
          <button type="button" className={btn} disabled={cfg.answers.some((a) => a < 0)} onClick={() => { setChecked(true); props.onFinish?.(m); }}>{t('checkAnswers')}</button>
          {checked && <p className="text-sm font-medium">{t('quizScore', { n: m.quiz_correct, total: alignmentQuiz.length })}</p>}
        </div>
      </Card>
    </div>
  );
}
