'use client';
import type * as TF from '@tensorflow/tfjs';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useRef, useState } from 'react';
import { type AeConfig, type AeMetrics, type AeModel, trainAe } from '@/engine/autoencoder';
import { loadTf, type Split } from '@/engine/cnn';
import {
  type DiffusionConfig, type DiffusionMetrics, diffusionTrainer, type GanConfig, type GanMetrics, ganTrainer, moonsReference, noiseSchedule, type P2, ringCentres,
} from '@/engine/generative2d';
import { createRng } from '@/core/random';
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
const digitColors = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#42d4f4', '#f032e6', '#9a6324', '#808000', '#000075'];

/** A 28×28 grayscale image (0..1). */
function Digit({ px, size = 48 }: { px: Float32Array | number[]; size?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) { const v = 255 * (1 - Math.max(0, Math.min(1, px[i]!))); img.data.set([v, v, v, 255], i * 4); }
    ctx.putImageData(img, 0, 0);
  }, [px]);
  return <canvas ref={ref} width={28} height={28} style={{ width: size, height: size }} className="rounded border border-line [image-rendering:pixelated]" />;
}

/** Scatter of 2D points in a square view of ±range, with an optional background image (heatmap). */
function Plane({ layers, range, background, onPick, label }: {
  layers: { pts: P2[]; color: string; r?: number; opacity?: number }[]; range: number; background?: React.ReactNode; onPick?: (p: P2) => void; label: string;
}) {
  const S = 320;
  const x = (v: number) => ((v + range) / (2 * range)) * S, y = (v: number) => ((range - v) / (2 * range)) * S;
  return (
    <svg viewBox={`0 0 ${S} ${S}`} className={`w-full rounded border border-line ${onPick ? 'cursor-crosshair' : ''}`} role="img" aria-label={label}
      onPointerMove={(e) => {
        if (!onPick || e.buttons !== 1) return;
        const r = e.currentTarget.getBoundingClientRect();
        onPick([((e.clientX - r.left) / r.width) * 2 * range - range, range - ((e.clientY - r.top) / r.height) * 2 * range]);
      }}
      onPointerDown={(e) => {
        if (!onPick) return;
        const r = e.currentTarget.getBoundingClientRect();
        onPick([((e.clientX - r.left) / r.width) * 2 * range - range, range - ((e.clientY - r.top) / r.height) * 2 * range]);
      }}>
      {background}
      {layers.map((l, k) => l.pts.map((p, i) => <circle key={`${k}-${i}`} cx={x(p[0])} cy={y(p[1])} r={l.r ?? 2} fill={l.color} opacity={l.opacity ?? 0.7} />))}
    </svg>
  );
}

// ---------------------------------------------------------------- 11.1 / 11.2

export function AePlayground(props: Base<AeConfig, AeMetrics>) {
  const t = useTranslations('Generative');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [state, setState] = useState<'idle' | 'loading' | 'training' | 'error'>('idle');
  const [progress, setProgress] = useState(0);
  const [metrics, setMetrics] = useState<AeMetrics | null>(null);
  const [curve, setCurve] = useState<number[]>([]);
  const trained = useRef<{ tf: typeof TF; model: AeModel; test: Split; cfg: AeConfig } | null>(null);
  const [view, setView] = useState<{ recon: Float32Array[]; codes: P2[] } | null>(null);
  const [picked, setPicked] = useState<{ z: P2; px: Float32Array } | null>(null);
  const [interp, setInterp] = useState<Float32Array[] | null>(null);
  const stop = useRef(false);
  useEffect(() => () => { stop.current = true; }, []);

  const SHOW = 8;
  const train = async () => {
    stop.current = false;
    setState('loading');
    setMetrics(null); setCurve([]); setView(null); setPicked(null); setInterp(null);
    try {
      const tf = await loadTf();
      setState('training');
      const values: number[] = [];
      const r = await trainAe(tf, cfg, props.seed, (_, m) => { values.push(m.recon_mse); setCurve([...values]); setMetrics(m); }, setProgress, () => stop.current);
      trained.current = { tf, model: r.model, test: r.test, cfg };
      // Reconstructions of the first test digits, and 2D codes for the latent map.
      tf.tidy(() => {
        const x = tf.tensor2d(r.test.x.subarray(0, 600 * 784), [600, 784]);
        const { mu } = r.model.encode(x);
        const rec = r.model.decode(mu.slice([0, 0], [SHOW, -1]) as TF.Tensor2D).dataSync();
        const mus = mu.dataSync();
        setView({
          recon: Array.from({ length: SHOW }, (_, i) => Float32Array.from(rec.subarray(i * 784, (i + 1) * 784))),
          codes: cfg.latent === 2 ? Array.from({ length: 600 }, (_, i) => [mus[i * 2]!, mus[i * 2 + 1]!] as P2) : [],
        });
      });
      setMetrics(r.metrics);
      setState('idle');
      props.onFinish?.(r.metrics, { metric: 'recon_mse', values });
    } catch { setState('error'); }
  };

  const decodeAt = (z: P2) => {
    const tr = trained.current;
    if (!tr || tr.cfg.latent !== 2) return;
    const px = tr.tf.tidy(() => tr.model.decode(tr.tf.tensor2d([z], [1, 2])).dataSync());
    setPicked({ z, px: Float32Array.from(px) });
  };
  const interpolate = () => {
    const tr = trained.current;
    if (!tr) return;
    const rng = createRng(Date.now() % 100000);
    const [a, b] = [Math.floor(rng.next() * 600), Math.floor(rng.next() * 600)];
    const out = tr.tf.tidy(() => {
      const { mu } = tr.model.encode(tr.tf.tensor2d(tr.test.x.subarray(0, 600 * 784), [600, 784]));
      const za = mu.slice([a, 0], [1, -1]), zb = mu.slice([b, 0], [1, -1]);
      const steps = tr.tf.linspace(0, 1, 9).reshape([9, 1]);
      const zs = tr.tf.add(za, tr.tf.mul(steps, tr.tf.sub(zb, za))) as TF.Tensor2D;
      return tr.model.decode(zs).dataSync();
    });
    setInterp(Array.from({ length: 9 }, (_, i) => Float32Array.from(out.subarray(i * 784, (i + 1) * 784))));
  };
  const range = view?.codes.length ? Math.max(3, ...view.codes.map((p) => Math.max(Math.abs(p[0]), Math.abs(p[1])))) : 3;
  const busy = state === 'loading' || state === 'training';

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_280px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          {!isLocked('variational') && <Switch checked={cfg.variational} onChange={(v) => set('variational', v)} label={t('variational')} />}
          <Slider label={t('latent')} value={cfg.latent} min={1} max={32} step={1} onChange={(v) => set('latent', v)} locked={isLocked('latent')} help={help('fields', 'latent')} />
          <Slider label={t('hidden')} value={cfg.hidden} min={16} max={512} step={16} onChange={(v) => set('hidden', v)} locked={isLocked('hidden')} />
          {cfg.variational && <Slider label={t('beta')} value={cfg.beta} min={0} max={4} step={0.1} format={(v) => v.toFixed(1)} onChange={(v) => set('beta', v)} locked={isLocked('beta')} help={help('fields', 'beta')} />}
          <Slider label={t('trainSize')} value={cfg.trainSize} min={1000} max={20000} step={1000} onChange={(v) => set('trainSize', v)} locked={isLocked('trainSize')} />
          <Slider label={t('epochs')} value={cfg.epochs} min={1} max={20} step={1} onChange={(v) => set('epochs', v)} locked={isLocked('epochs')} />
          <button type="button" className={btn} onClick={busy ? () => { stop.current = true; } : train}>{busy ? t('stop') : t('train')}</button>
          {busy && <div className="h-1.5 rounded bg-line"><div className="h-full rounded bg-accent" style={{ width: `${Math.round(progress * 100)}%` }} /></div>}
          {state === 'loading' && <p className="text-xs text-muted">{t('loadingData')}</p>}
          {state === 'error' && <p className="text-xs text-test">{t('error')}</p>}
        </div>
      </Card>
      <Card title={cfg.latent === 2 ? t('latentMap') : t('reconstructions')}>
        <div className="flex flex-col gap-3">
          {view && <div className="flex flex-col gap-1">
            <p className="text-xs text-muted">{t('reconHint')}</p>
            <div className="flex flex-wrap gap-1">{view.recon.map((_, i) => <Digit key={`o${i}`} px={trained.current!.test.x.subarray(i * 784, (i + 1) * 784)} size={36} />)}</div>
            <div className="flex flex-wrap gap-1">{view.recon.map((r, i) => <Digit key={`r${i}`} px={r} size={36} />)}</div>
          </div>}
          {view && view.codes.length > 0 && <div className="grid gap-3 md:grid-cols-[minmax(0,1fr)_auto]">
            <Plane range={range} label={t('latentMap')} onPick={decodeAt}
              layers={[...Array.from({ length: 10 }, (_, d) => ({ pts: view.codes.filter((_, i) => trained.current!.test.y[i] === d), color: digitColors[d]!, r: 2 })), ...(picked ? [{ pts: [picked.z], color: '#000', r: 5, opacity: 1 }] : [])]} />
            <div className="flex flex-col items-center gap-2">
              {picked ? <Digit px={picked.px} size={96} /> : <p className="w-24 text-xs text-muted">{t('pickHint')}</p>}
              <div className="grid grid-cols-5 gap-x-2 text-[10px]">{digitColors.map((c, d) => <span key={d} style={{ color: c }}>● {d}</span>)}</div>
            </div>
          </div>}
          {view && <div className="flex flex-col gap-1">
            <button type="button" className={`${ghostBtn} self-start`} onClick={interpolate}>{t('interpolate')}</button>
            {interp && <div className="flex flex-wrap gap-1">{interp.map((p, i) => <Digit key={i} px={p} size={36} />)}</div>}
          </div>}
          {!view && <p className="text-sm text-muted">{t('aeEmpty')}</p>}
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-2">
          <MetricTile label={t('reconMse')} value={fmtMetric(metrics?.recon_mse)} help={help('metrics', 'recon_mse')} />
          <MetricTile label={t('latentMismatch')} value={fmtMetric(metrics?.latent_mismatch)} help={help('metrics', 'latent_mismatch')} />
          <MetricTile label={t('latentDim')} value={String(cfg.latent)} />
          {curve.length > 1 && <p className="font-mono text-[10px] text-muted">{curve.map((v) => v.toFixed(3)).join(' → ')}</p>}
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 11.3

export function GanPlayground(props: Base<GanConfig, GanMetrics>) {
  const t = useTranslations('Generative');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const trainer = useRef<ReturnType<typeof ganTrainer> | null>(null);
  const [frame, setFrame] = useState<{ step: number; samples: P2[]; field: number[]; metrics: GanMetrics } | null>(null);
  const [running, setRunning] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);
  const real = useMemo(() => { const r = createRng(5); return Array.from({ length: 300 }, () => { const k = Math.floor(r.next() * 8); const c = ringCentres[k]!; return [c[0] + 0.1 * r.normal(), c[1] + 0.1 * r.normal()] as P2; }); }, []);
  const N = 24;

  const snapshot = (tr: ReturnType<typeof ganTrainer>, step: number) => setFrame({ step, samples: tr.samples(), field: tr.field(N, 3), metrics: tr.metrics() });
  const train = () => {
    if (timer.current) clearTimeout(timer.current);
    const tr = ganTrainer(cfg, props.seed);
    trainer.current = tr;
    setRunning(true);
    const tick = () => {
      const step = tr.advance(25);
      snapshot(tr, step);
      if (tr.done()) {
        setRunning(false);
        props.onFinish?.(tr.metrics(), { metric: 'g_loss', values: tr.history.filter((_, i) => i % 10 === 0).map((h) => h.gLoss) });
      } else timer.current = setTimeout(tick, 0);
    };
    timer.current = setTimeout(tick, 0);
  };
  const stopNow = () => { if (timer.current) clearTimeout(timer.current); setRunning(false); };
  const S = 320, cell = S / N;

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Slider label={t('hidden')} value={cfg.hidden} min={4} max={64} step={4} onChange={(v) => set('hidden', v)} locked={isLocked('hidden')} />
          <Slider label={t('dSteps')} value={cfg.dSteps} min={1} max={5} step={1} onChange={(v) => set('dSteps', v)} locked={isLocked('dSteps')} help={help('fields', 'dSteps')} />
          <Slider label={t('learningRate')} value={cfg.learningRate} min={0.0005} max={0.01} step={0.0005} format={(v) => v.toFixed(4)} onChange={(v) => set('learningRate', v)} locked={isLocked('learningRate')} />
          <Slider label={t('beta1')} value={cfg.beta1} min={0} max={0.95} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => set('beta1', v)} locked={isLocked('beta1')} help={help('fields', 'beta1')} />
          <Slider label={t('steps')} value={cfg.steps} min={100} max={3000} step={100} onChange={(v) => set('steps', v)} locked={isLocked('steps')} />
          <button type="button" className={btn} onClick={running ? stopNow : train}>{running ? t('stop') : t('train')}</button>
          <p className="text-xs leading-relaxed text-muted">{t('ganHint')}</p>
        </div>
      </Card>
      <Card title={frame ? t('stepOf', { step: frame.step, total: cfg.steps }) : t('ganPlane')}>
        <Plane range={3} label={t('ganPlane')}
          background={frame && frame.field.map((v, i) => <rect key={i} x={(i % N) * cell} y={Math.floor(i / N) * cell} width={cell + 0.5} height={cell + 0.5} fill={`color-mix(in oklab, var(--color-accent) ${Math.round(v * 35)}%, transparent)`} />)}
          layers={[{ pts: real, color: 'var(--color-muted)', r: 1.5, opacity: 0.4 }, { pts: frame?.samples ?? [], color: 'var(--color-test)', r: 2, opacity: 0.8 }]} />
        <p className="mt-2 text-xs text-muted">{t('ganLegend')}</p>
      </Card>
      <Card title={t('results')}>
        <div className="grid grid-cols-1 gap-2">
          <MetricTile label={t('modes')} value={frame ? `${frame.metrics.modes_covered} / 8` : undefined} help={help('metrics', 'modes_covered')} />
          <MetricTile label={t('quality')} value={fmtMetric(frame?.metrics.sample_quality)} help={help('metrics', 'sample_quality')} />
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 11.4

export function DiffusionPlayground(props: Base<DiffusionConfig, DiffusionMetrics>) {
  const t = useTranslations('Generative');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [noiseT, setNoiseT] = useState(0);
  const [running, setRunning] = useState(false);
  const [step, setStep] = useState(0);
  const [loss, setLoss] = useState<number | null>(null);
  const [metrics, setMetrics] = useState<DiffusionMetrics | null>(null);
  const [frames, setFrames] = useState<P2[][] | null>(null);
  const [shown, setShown] = useState(0);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);

  // Forward process preview: the clean data noised to step t with the current schedule.
  const { alphaBar } = useMemo(() => noiseSchedule(cfg.T, cfg.schedule), [cfg.T, cfg.schedule]);
  const preview = useMemo(() => {
    const r = createRng(3);
    const a = noiseT === 0 ? 1 : alphaBar[Math.min(cfg.T, noiseT) - 1]!;
    return moonsReference(props.seed).map((p) => [Math.sqrt(a) * p[0] + Math.sqrt(1 - a) * r.normal(), Math.sqrt(a) * p[1] + Math.sqrt(1 - a) * r.normal()] as P2);
  }, [cfg.T, noiseT, alphaBar, props.seed]);

  const train = () => {
    if (timer.current) clearTimeout(timer.current);
    const tr = diffusionTrainer(cfg, props.seed);
    setRunning(true); setFrames(null); setMetrics(null);
    const tick = () => {
      const s = tr.advance(50);
      setStep(s);
      setLoss(tr.losses.slice(-50).reduce((a, b) => a + b, 0) / Math.min(50, tr.losses.length));
      if (tr.done()) {
        const m = tr.metrics();
        const { frames: f } = tr.sample(300, props.seed + 7, Math.max(1, Math.round(cfg.T / 20)));
        setFrames(f); setShown(f.length - 1); setMetrics(m); setRunning(false);
        const curve = tr.losses.filter((_, i) => i % 50 === 0);
        props.onFinish?.(m, { metric: 'loss', values: curve });
      } else timer.current = setTimeout(tick, 0);
    };
    timer.current = setTimeout(tick, 0);
  };
  const stopNow = () => { if (timer.current) clearTimeout(timer.current); setRunning(false); };

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Slider label={t('T')} value={cfg.T} min={5} max={200} step={5} onChange={(v) => set('T', v)} locked={isLocked('T')} help={help('fields', 'diffusionT')} />
          <Select label={t('schedule')} value={cfg.schedule} options={['linear', 'cosine'] as const} format={(v) => t(`schedules.${v}`)} onChange={(v) => set('schedule', v)} locked={isLocked('schedule')} help={help('fields', 'schedule')} />
          <Slider label={t('hidden')} value={cfg.hidden} min={8} max={128} step={8} onChange={(v) => set('hidden', v)} locked={isLocked('hidden')} />
          <Slider label={t('steps')} value={cfg.steps} min={100} max={5000} step={100} onChange={(v) => set('steps', v)} locked={isLocked('steps')} />
          <button type="button" className={btn} onClick={running ? stopNow : train}>{running ? t('stop') : t('train')}</button>
          {running && <p className="font-mono text-xs text-muted">{t('stepOf', { step, total: cfg.steps })} · loss {loss?.toFixed(3)}</p>}
        </div>
      </Card>
      <Card title={t('process')}>
        <div className="grid gap-4 md:grid-cols-2">
          <div className="flex flex-col gap-2">
            <p className="text-xs font-medium text-muted">{t('forward')}</p>
            <Plane range={3} label={t('forward')} layers={[{ pts: preview, color: 'var(--color-accent)', r: 1.8 }]} />
            <Slider label={t('noiseStep', { t: noiseT, T: cfg.T })} value={noiseT} min={0} max={cfg.T} step={1} onChange={setNoiseT} />
            <p className="font-mono text-[10px] text-muted">{t('signalLeft', { pct: Math.round(100 * Math.sqrt(noiseT === 0 ? 1 : alphaBar[noiseT - 1]!)) })}</p>
          </div>
          <div className="flex flex-col gap-2">
            <p className="text-xs font-medium text-muted">{t('reverse')}</p>
            <Plane range={3} label={t('reverse')} layers={[{ pts: frames ? frames[shown]! : [], color: 'var(--color-test)', r: 1.8 }]} />
            {frames ? <Slider label={t('reverseStep')} value={shown} min={0} max={frames.length - 1} step={1} onChange={setShown} /> : <p className="text-xs text-muted">{t('reverseHint')}</p>}
          </div>
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-2">
          <MetricTile label={t('chamfer')} value={fmtMetric(metrics?.chamfer)} help={help('metrics', 'chamfer')} />
          <p className="text-xs leading-relaxed text-muted">{t('diffusionHint')}</p>
        </div>
      </Card>
    </div>
  );
}
