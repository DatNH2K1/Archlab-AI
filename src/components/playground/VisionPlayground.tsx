'use client';
import type * as TF from '@tensorflow/tfjs';
import { useTranslations } from 'next-intl';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Gray } from '@/core/images';
import {
  attackTarget, type EpochLog, featuresOf, firstFilters, loadDataset, loadMobilenet, loadTf, perturb, predictAll, saliency, type Split, train, trainHead,
} from '@/engine/cnn';
import {
  type AdversarialConfig, type AdversarialMetrics, type CnnConfig, type CnnMetrics, cnnShape, type DetectConfig, type DetectMetrics, runDetect,
  type TransferConfig, type TransferMetrics, type ConvolveConfig, type ConvolveMetrics, type PixelsConfig, type PixelsMetrics, runConvolve, runPixels,
} from '@/engine/vision';
import { Card } from '../ui/Card';
import { Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { Switch } from '../ui/Switch';
import { useHelp } from '../ui/useHelp';

type Base<C, M> = { initialConfig: C; seed: number; locked?: (keyof C)[]; onFinish?: (m: M, curve?: { metric: string; values: number[] }) => void; onConfigChange?: (cfg: C) => void };

function usePlayground<C extends object, M>({ initialConfig, onConfigChange, locked = [] }: Base<C, M>) {
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const set = <K extends keyof C>(k: K, v: C[K]) => setCfg((c) => ({ ...c, [k]: v }));
  return { cfg, set, isLocked: (k: keyof C) => locked.includes(k) };
}

const btn = 'rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-40';
const ghostBtn = 'rounded-lg border border-line bg-surface px-3 py-1.5 text-xs font-medium text-ink transition hover:bg-canvas disabled:opacity-40';

/**
 * Draws a grayscale array, scaled up with sharp pixels. `range` fixes the black/white values (default: data
 * min..max); `diverging` shows negatives in one colour and positives in another (for filter responses).
 */
function GrayCanvas({ img, size = 160, range, diverging, label, overlay }: { img: Gray; size?: number; range?: [number, number]; diverging?: boolean; label: string; overlay?: Float32Array }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext('2d');
    if (!ctx) return;
    const { w, h, data } = img;
    let lo = range?.[0] ?? Infinity, hi = range?.[1] ?? -Infinity;
    if (!range) for (const v of data) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
    const out = ctx.createImageData(w, h);
    data.forEach((v, i) => {
      let r: number, g: number, b: number;
      if (diverging) {
        const t = Math.min(1, Math.abs(v) / m);
        // Positive → orange, negative → blue, zero → near-white.
        [r, g, b] = v >= 0 ? [255 - 20 * t, 255 - 140 * t, 255 - 230 * t] : [255 - 220 * t, 255 - 130 * t, 255 - 20 * t];
      } else {
        const t = hi > lo ? (v - lo) / (hi - lo) : 0;
        r = g = b = 255 * Math.max(0, Math.min(1, t));
      }
      const a = overlay?.[i] ?? 0;
      out.data.set([r * (1 - a) + 255 * a, g * (1 - a) + 40 * a, b * (1 - a) + 40 * a, 255], i * 4);
    });
    ctx.putImageData(out, 0, 0);
  }, [img, range, diverging, overlay]);
  return <canvas ref={ref} width={img.w} height={img.h} aria-label={label} role="img" style={{ width: size, height: size * (img.h / img.w), imageRendering: 'pixelated' }} className="rounded border border-line" />;
}

// ---------------------------------------------------------------- 6.1

export function PixelsPlayground(props: Base<PixelsConfig, PixelsMetrics>) {
  const t = useTranslations('Vision');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runPixels(cfg), [cfg]);
  const { onFinish } = props;
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);
  const [hover, setHover] = useState<number | null>(null);
  const fmt = (v: number) => (cfg.normalization === 'none' ? String(Math.round(v)) : v.toFixed(1));

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Switch checked={cfg.invert} onChange={(v) => set('invert', v)} label={t('invert')} />
          <Select label={t('normalization')} value={cfg.normalization} options={['none', 'divide255', 'standardize'] as const} format={(v) => t(`norm.${v}`)} onChange={(v) => set('normalization', v)} locked={isLocked('normalization')} />
          <p className="text-xs leading-relaxed text-muted">{t(`normHint.${cfg.normalization}`)}</p>
          <GrayCanvas img={run.img} size={200} label={t('image')} />
        </div>
      </Card>
      <Card title={t('pixelGrid')}>
        <div className="overflow-x-auto">
          <div className="grid w-max grid-cols-[repeat(16,minmax(0,1fr))] gap-px font-mono text-[9px]">
            {Array.from(run.img.data).map((v, i) => {
              const s = run.metrics.max_value > 0 ? Math.max(0, v) / run.metrics.max_value : 0;
              return (
                <span key={i} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}
                  className={`grid size-7 place-items-center rounded-sm ${hover === i ? 'ring-2 ring-accent' : ''}`}
                  style={{ background: `color-mix(in oklab, var(--color-ink) ${Math.round(s * 85)}%, var(--color-canvas))`, color: s > 0.5 ? 'var(--color-canvas)' : 'var(--color-muted)' }}>
                  {fmt(v)}
                </span>
              );
            })}
          </div>
          <p className="mt-2 text-xs text-muted">{hover === null ? t('hoverHint') : t('pixelAt', { x: hover % 16, y: Math.floor(hover / 16), v: run.img.data[hover]!.toFixed(3) })}</p>
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="grid grid-cols-1 gap-2">
          <MetricTile label={t('maxValue')} value={fmtMetric(run.metrics.max_value)} help={help('metrics', 'max_value')} />
          <MetricTile label={t('absMean')} value={fmtMetric(run.metrics.abs_mean)} help={help('metrics', 'abs_mean')} />
          <MetricTile label={t('stdDev')} value={fmtMetric(run.metrics.std_dev)} help={help('metrics', 'std_dev')} />
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 6.2

const presets = {
  identity: [0, 0, 0, 0, 1, 0, 0, 0, 0],
  blur: [1, 1, 1, 1, 1, 1, 1, 1, 1].map((v) => v / 9),
  sharpen: [0, -1, 0, -1, 5, -1, 0, -1, 0],
} as const;

export function ConvolvePlayground(props: Base<ConvolveConfig, ConvolveMetrics>) {
  const t = useTranslations('Vision');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runConvolve(cfg), [cfg]);
  const { onFinish } = props;
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);
  const setCell = (i: number, v: number) => set('kernel', cfg.kernel.map((k, j) => (j === i ? Math.max(-4, Math.min(4, v)) : k)));

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('kernel')}>
        <div className="flex flex-col gap-4">
          <div className="grid w-max grid-cols-3 gap-1.5">
            {cfg.kernel.map((k, i) => (
              <input key={i} type="number" min={-4} max={4} step={0.5} value={Number(k.toFixed(3))} disabled={isLocked('kernel')} aria-label={t('kernelCell', { i: i + 1 })}
                onChange={(e) => setCell(i, Number(e.target.value) || 0)}
                className="h-12 w-16 rounded-lg border border-line bg-canvas text-center font-mono text-sm outline-none focus:border-accent" />
            ))}
          </div>
          <div className="flex flex-wrap gap-1.5">
            {(Object.keys(presets) as (keyof typeof presets)[]).map((p) => (
              <button key={p} type="button" className={ghostBtn} disabled={isLocked('kernel')} onClick={() => set('kernel', [...presets[p]])}>{t(`presets.${p}`)}</button>
            ))}
          </div>
          <Switch checked={cfg.pool} onChange={(v) => set('pool', v)} label={t('maxPool')} />
          <p className="text-xs leading-relaxed text-muted">{t('kernelHint')}</p>
        </div>
      </Card>
      <Card title={t('featureMaps')}>
        <div className="flex flex-wrap items-start gap-4">
          <figure className="flex flex-col items-center gap-1"><GrayCanvas img={run.img} size={180} label={t('input')} /><figcaption className="text-xs text-muted">{t('input')} 32×32</figcaption></figure>
          <figure className="flex flex-col items-center gap-1"><GrayCanvas img={run.out} size={180} diverging label={t('output')} /><figcaption className="text-xs text-muted">{t('output')} 32×32</figcaption></figure>
          {run.pooled && <figure className="flex flex-col items-center gap-1"><GrayCanvas img={run.pooled} size={90} label={t('pooled')} /><figcaption className="text-xs text-muted">{t('pooled')} 16×16</figcaption></figure>}
        </div>
        <p className="mt-3 text-xs text-muted">{t('divergingHint')}</p>
      </Card>
      <Card title={t('results')}>
        <div className="grid grid-cols-1 gap-2">
          <MetricTile label={t('verticalResponse')} value={fmtMetric(run.v)} />
          <MetricTile label={t('horizontalResponse')} value={fmtMetric(run.h)} />
          <MetricTile label={t('selectivity')} value={fmtMetric(run.metrics.selectivity)} help={help('metrics', 'selectivity')} />
          <MetricTile label={t('kernelSum')} value={fmtMetric(run.metrics.kernel_sum)} help={help('metrics', 'kernel_sum')} />
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 6.3–6.5 shared training

type Trained = { tf: typeof TF; model: TF.LayersModel; test: Split; pred: Int32Array; probs: Float32Array; logs: EpochLog[] };
type Status = 'idle' | 'loading' | 'training' | 'done' | 'error';

function useCnnTrainer(cfg: CnnConfig, seed: number) {
  const [status, setStatus] = useState<Status>('idle');
  const [progress, setProgress] = useState(0);
  const [logs, setLogs] = useState<EpochLog[]>([]);
  const [trained, setTrained] = useState<Trained | null>(null);
  const stop = useRef(false);
  const modelRef = useRef<TF.LayersModel | null>(null);

  const dispose = () => { modelRef.current?.dispose(); modelRef.current = null; };
  useEffect(() => () => { stop.current = true; dispose(); }, []);
  // A changed config makes the trained model stale.
  useEffect(() => { setTrained(null); setLogs([]); setProgress(0); setStatus((s) => (s === 'done' || s === 'error' ? 'idle' : s)); }, [cfg]);

  const start = useCallback(async () => {
    stop.current = false;
    dispose();
    setTrained(null);
    setLogs([]);
    setProgress(0);
    setStatus('loading');
    try {
      const [tf, data] = await Promise.all([loadTf(), loadDataset(cfg.dataset, cfg.trainSize)]);
      if (stop.current) { setStatus('idle'); return null; }
      setStatus('training');
      const epochLogs: EpochLog[] = [];
      const model = await train(tf, cfg, seed, data, (log, p) => { epochLogs.push(log); setLogs((l) => [...l, log]); setProgress(p); }, setProgress, () => stop.current);
      modelRef.current = model;
      const { pred, probs } = predictAll(tf, model, data.test);
      const result = { tf, model, test: data.test, pred, probs, logs: epochLogs };
      setTrained(result);
      setStatus('done');
      return result;
    } catch (e) {
      console.error(e);
      setStatus('error');
      return null;
    }
  }, [cfg, seed]);

  return { status, progress, logs, trained, start, stop: () => { stop.current = true; } };
}

const accuracyOf = (r: Trained) => r.pred.reduce((s, p, i) => s + (p === r.test.y[i] ? 1 : 0), 0) / r.test.n;

function CnnControls({ cfg, set, isLocked, disabled }: { cfg: CnnConfig; set: <K extends keyof CnnConfig>(k: K, v: CnnConfig[K]) => void; isLocked: (k: keyof CnnConfig) => boolean; disabled: boolean }) {
  const t = useTranslations('Vision');
  return (
    <div className="flex flex-col gap-3.5">
      <Select label={t('dataset')} value={cfg.dataset} options={['mnist', 'fashion'] as const} format={(v) => t(`datasets.${v}`)} onChange={(v) => set('dataset', v)} locked={isLocked('dataset')} disabled={disabled} />
      <Slider label={t('trainSize')} value={cfg.trainSize} min={500} max={20000} step={500} onChange={(v) => set('trainSize', v)} locked={isLocked('trainSize')} disabled={disabled} />
      <Slider label={t('filters1')} value={cfg.filters1} min={0} max={32} step={4} format={(v) => (v ? String(v) : t('off'))} onChange={(v) => set('filters1', v)} locked={isLocked('filters1')} disabled={disabled} />
      <Slider label={t('filters2')} value={cfg.filters2} min={0} max={64} step={8} format={(v) => (v ? String(v) : t('off'))} onChange={(v) => set('filters2', v)} locked={isLocked('filters2')} disabled={disabled} />
      <Slider label={t('dense')} value={cfg.dense} min={0} max={256} step={16} format={(v) => (v ? String(v) : t('off'))} onChange={(v) => set('dense', v)} locked={isLocked('dense')} disabled={disabled} />
      <Slider label={t('dropout')} value={cfg.dropout} min={0} max={0.7} step={0.1} format={(v) => v.toFixed(1)} onChange={(v) => set('dropout', v)} locked={isLocked('dropout')} disabled={disabled} />
      <Slider label={t('epochs')} value={cfg.epochs} min={1} max={20} step={1} onChange={(v) => set('epochs', v)} locked={isLocked('epochs')} disabled={disabled} />
      <Select label={t('learningRate')} value={cfg.learningRate} options={[0.0003, 0.001, 0.002, 0.003, 0.01, 0.03] as const} onChange={(v) => set('learningRate', v)} locked={isLocked('learningRate')} disabled={disabled} />
      {!isLocked('augment') && <Switch checked={cfg.augment} onChange={(v) => !disabled && set('augment', v)} label={t('augment')} />}
    </div>
  );
}

function Architecture({ cfg }: { cfg: CnnConfig }) {
  const t = useTranslations('Vision');
  const shape = cnnShape(cfg);
  return (
    <table className="w-full text-xs">
      <thead><tr className="text-muted"><th className="py-1 text-left font-medium">{t('layer')}</th><th className="text-right font-medium">{t('shape')}</th><th className="text-right font-medium">{t('params')}</th></tr></thead>
      <tbody className="font-mono">
        <tr className="border-t border-line"><td className="py-1">input</td><td className="text-right">28×28×1</td><td className="text-right">0</td></tr>
        {shape.layers.map((l, i) => <tr key={i} className="border-t border-line"><td className="py-1">{l.name}</td><td className="text-right">{l.shape}</td><td className="text-right">{l.params.toLocaleString()}</td></tr>)}
        <tr className="border-t border-line font-semibold"><td className="py-1">{t('total')}</td><td /><td className="text-right">{shape.params.toLocaleString()}</td></tr>
      </tbody>
    </table>
  );
}

function TrainPanel({ trainer, onTrain }: { trainer: ReturnType<typeof useCnnTrainer>; onTrain: () => void }) {
  const t = useTranslations('Vision');
  const busy = trainer.status === 'loading' || trainer.status === 'training';
  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center gap-2">
        {busy
          ? <button type="button" className={btn} onClick={trainer.stop}>{t('stop')}</button>
          : <button type="button" className={btn} onClick={onTrain}>{t('train')}</button>}
        <span className="text-xs text-muted">{t(`status.${trainer.status}`)}</span>
      </div>
      <div className="h-1.5 overflow-hidden rounded-full bg-line"><div className="h-full bg-accent transition-all" style={{ width: `${Math.round(trainer.progress * 100)}%` }} /></div>
      {trainer.logs.length > 0 && (
        <table className="w-full text-xs">
          <thead><tr className="text-muted"><th className="text-left font-medium">{t('epoch')}</th><th className="text-right font-medium">{t('loss')}</th><th className="text-right font-medium">{t('testAccuracy')}</th></tr></thead>
          <tbody className="font-mono">
            {trainer.logs.map((l) => <tr key={l.epoch} className="border-t border-line"><td className="py-0.5">{l.epoch}</td><td className="text-right">{l.loss.toFixed(3)}</td><td className="text-right">{(l.test_accuracy * 100).toFixed(1)}%</td></tr>)}
          </tbody>
        </table>
      )}
    </div>
  );
}

export function CnnPlayground(props: Base<CnnConfig, CnnMetrics>) {
  const t = useTranslations('Vision');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const trainer = useCnnTrainer(cfg, props.seed);
  const busy = trainer.status === 'loading' || trainer.status === 'training';
  const params = cnnShape(cfg).params;
  const acc = trainer.trained ? accuracyOf(trainer.trained) : undefined;
  const onTrain = async () => {
    const r = await trainer.start();
    if (r) props.onFinish?.({ test_accuracy: accuracyOf(r), params, mistakes_found: 0 }, { metric: 'test_accuracy', values: r.logs.map((l) => l.test_accuracy) });
  };

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_280px]">
      <Card title={t('controls')}><CnnControls cfg={cfg} set={set} isLocked={isLocked} disabled={busy} /></Card>
      <Card title={t('architecture')}>
        <div className="flex flex-col gap-4">
          <Architecture cfg={cfg} />
          <p className="text-xs leading-relaxed text-muted">{t('dataNote')}</p>
        </div>
      </Card>
      <Card title={t('training')}>
        <div className="flex flex-col gap-3">
          <TrainPanel trainer={trainer} onTrain={onTrain} />
          <div className="grid grid-cols-2 gap-2">
            <MetricTile label={t('testAccuracy')} value={acc === undefined ? '–' : `${(acc * 100).toFixed(1)}%`} help={help('metrics', 'testAcc')} />
            <MetricTile label={t('params')} value={params.toLocaleString()} help={help('metrics', 'params')} />
          </div>
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 6.5

const GALLERY = 60;

export function InspectPlayground(props: Base<CnnConfig, CnnMetrics>) {
  const t = useTranslations('Vision');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const trainer = useCnnTrainer(cfg, props.seed);
  const busy = trainer.status === 'loading' || trainer.status === 'training';
  const [found, setFound] = useState<Set<number>>(new Set());
  const [opened, setOpened] = useState<Set<number>>(new Set());
  const [focus, setFocus] = useState<number | null>(null);
  const r = trainer.trained;
  // A fixed spread of test images; the learner does not see predictions until opening one.
  const gallery = useMemo(() => Array.from({ length: GALLERY }, (_, i) => (i * 33 + props.seed * 7) % 2000), [props.seed]);
  const filters = useMemo(() => (r ? firstFilters(r.model) : []), [r]);
  const label = (c: number) => (cfg.dataset === 'fashion' ? t(`fashion.${c}`) : String(c));
  const imgOf = (i: number): Gray => ({ w: 28, h: 28, data: r!.test.x.subarray(i * 784, (i + 1) * 784) as Float32Array });
  const sal = useMemo(() => (r && focus !== null ? saliency(r.tf, r.model, r.test.x.slice(focus * 784, (focus + 1) * 784), r.pred[focus]!) : null), [r, focus]);

  const onTrain = async () => {
    setFound(new Set());
    setOpened(new Set());
    setFocus(null);
    await trainer.start();
  };
  const open = (i: number) => {
    if (!r) return;
    setFocus(i);
    setOpened((o) => new Set(o).add(i));
    if (r.pred[i] !== r.test.y[i] && !found.has(i)) {
      const next = new Set(found).add(i);
      setFound(next);
      props.onFinish?.({ mistakes_found: next.size, test_accuracy: accuracyOf(r), params: cnnShape(cfg).params });
    }
  };
  const top = (i: number) => Array.from(r!.probs.subarray(i * 10, i * 10 + 10)).map((p, c) => ({ p, c })).sort((a, b) => b.p - a.p).slice(0, 3);

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_300px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <CnnControls cfg={cfg} set={set} isLocked={isLocked} disabled={busy} />
          <TrainPanel trainer={trainer} onTrain={onTrain} />
        </div>
      </Card>
      <Card title={t('gallery')} aside={r && <span className="text-xs text-muted">{t('foundCount', { n: found.size })}</span>}>
        {!r ? <p className="rounded-lg border border-dashed border-line px-3 py-10 text-center text-sm text-muted">{t('trainFirst')}</p> : (
          <div className="flex flex-col gap-3">
            <p className="text-xs text-muted">{t('galleryHint')}</p>
            <div className="grid grid-cols-[repeat(auto-fill,minmax(52px,1fr))] gap-1.5">
              {gallery.map((i) => {
                const seen = opened.has(i);
                const wrong = r.pred[i] !== r.test.y[i];
                return (
                  <button key={i} type="button" onClick={() => open(i)} aria-label={t('openImage', { i })}
                    className={`rounded p-0.5 ring-2 ${focus === i ? 'ring-accent' : seen ? (wrong ? 'ring-test' : 'ring-train/60') : 'ring-transparent'}`}>
                    <GrayCanvas img={imgOf(i)} size={48} range={[0, 1]} label={t('openImage', { i })} />
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </Card>
      <Card title={t('inspector')}>
        {!r ? <p className="text-sm text-muted">{t('trainFirst')}</p> : (
          <div className="flex flex-col gap-3">
            {focus === null ? <p className="text-sm text-muted">{t('pickImage')}</p> : (
              <>
                <div className="flex gap-3">
                  <figure className="flex flex-col items-center gap-1"><GrayCanvas img={imgOf(focus)} size={110} range={[0, 1]} label={t('image')} /><figcaption className="text-xs text-muted">{t('image')}</figcaption></figure>
                  {sal && <figure className="flex flex-col items-center gap-1"><GrayCanvas img={imgOf(focus)} size={110} range={[0, 1]} overlay={sal} label={t('saliency')} /><figcaption className="text-xs text-muted">{t('saliency')}</figcaption></figure>}
                </div>
                <p className={`rounded-lg px-3 py-1.5 text-sm font-medium ${r.pred[focus] === r.test.y[focus] ? 'bg-train/10 text-train' : 'bg-test/10 text-test'}`}>
                  {t('verdict', { pred: label(r.pred[focus]!), truth: label(r.test.y[focus]!) })}
                </p>
                <ul className="flex flex-col gap-1 text-xs">
                  {top(focus).map(({ p, c }) => (
                    <li key={c} className="flex items-center gap-2"><span className="w-20 truncate">{label(c)}</span><span className="h-2 flex-1 rounded bg-line"><span className="block h-2 rounded bg-accent" style={{ width: `${p * 100}%` }} /></span><span className="w-10 text-right font-mono">{Math.round(p * 100)}%</span></li>
                  ))}
                </ul>
              </>
            )}
            {filters.length > 0 && (
              <div className="flex flex-col gap-1.5 border-t border-line pt-3">
                <span className="text-xs font-medium text-muted">{t('filters')}</span>
                <div className="flex flex-wrap gap-1.5">{filters.map((f, k) => <GrayCanvas key={k} img={{ w: 3, h: 3, data: f }} size={30} diverging label={t('filterN', { n: k + 1 })} />)}</div>
              </div>
            )}
            <MetricTile label={t('mistakesFound')} value={String(found.size)} help={help('metrics', 'mistakes_found')} />
          </div>
        )}
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 6.6

const CLASSES = 3;

export function TransferPlayground(props: Base<TransferConfig, TransferMetrics>) {
  const t = useTranslations('Vision');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const video = useRef<HTMLVideoElement>(null);
  const [camera, setCamera] = useState<'off' | 'starting' | 'on' | 'denied'>('off');
  const [netStatus, setNetStatus] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  // Frames are kept as small thumbnails; features are computed per training run, so switching features works.
  const [shots, setShots] = useState<{ cls: number; canvas: HTMLCanvasElement }[]>([]);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ accuracy: number; testSize: number } | null>(null);
  const [live, setLive] = useState<number[] | null>(null);
  const headRef = useRef<{ head: TF.LayersModel; features: TransferConfig['features'] } | null>(null);
  const [names, setNames] = useState(() => [t('classDefault', { n: 1 }), t('classDefault', { n: 2 }), t('classDefault', { n: 3 })]);
  const counts = Array.from({ length: CLASSES }, (_, c) => shots.filter((s) => s.cls === c).length);

  useEffect(() => () => { (video.current?.srcObject as MediaStream | null)?.getTracks().forEach((tr) => tr.stop()); headRef.current?.head.dispose(); }, []);
  useEffect(() => { setResult(null); }, [cfg]);

  const startCamera = async () => {
    setCamera('starting');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240, facingMode: 'user' }, audio: false });
      video.current!.srcObject = stream;
      await video.current!.play();
      setCamera('on');
    } catch { setCamera('denied'); }
  };
  const capture = (cls: number) => {
    const v = video.current;
    if (!v || camera !== 'on') return;
    const c = document.createElement('canvas');
    c.width = 112; c.height = 112;
    const side = Math.min(v.videoWidth, v.videoHeight);
    c.getContext('2d')!.drawImage(v, (v.videoWidth - side) / 2, (v.videoHeight - side) / 2, side, side, 0, 0, 112, 112);
    setShots((s) => [...s, { cls, canvas: c }]);
    setResult(null);
  };
  const upload = async (cls: number, files: FileList | null) => {
    if (!files) return;
    const added: { cls: number; canvas: HTMLCanvasElement }[] = [];
    for (const f of Array.from(files)) {
      const bmp = await createImageBitmap(f);
      const c = document.createElement('canvas');
      c.width = 112; c.height = 112;
      const side = Math.min(bmp.width, bmp.height);
      c.getContext('2d')!.drawImage(bmp, (bmp.width - side) / 2, (bmp.height - side) / 2, side, side, 0, 0, 112, 112);
      added.push({ cls, canvas: c });
    }
    setShots((s) => [...s, ...added]);
    setResult(null);
  };

  const trainNow = async () => {
    setBusy(true);
    try {
      const tf = await loadTf();
      let net: TF.LayersModel | null = null;
      if (cfg.features === 'mobilenet') {
        setNetStatus('loading');
        net = await loadMobilenet(tf);
        setNetStatus('ready');
      }
      const samples = shots.map((s) => ({ cls: s.cls, f: featuresOf(tf, net, s.canvas, cfg.features) }));
      headRef.current?.head.dispose();
      const r = await trainHead(tf, samples, CLASSES, cfg, props.seed);
      headRef.current = { head: r.head, features: cfg.features };
      setResult(r);
      props.onFinish?.({ test_accuracy: r.accuracy, images_per_class: Math.max(...counts) });
    } catch (e) {
      console.error(e);
      setNetStatus('error');
    } finally { setBusy(false); }
  };

  // Live prediction on the camera once a head is trained.
  useEffect(() => {
    if (!result || camera !== 'on') return;
    let stop = false;
    (async () => {
      const tf = await loadTf();
      const net = headRef.current?.features === 'mobilenet' ? await loadMobilenet(tf) : null;
      while (!stop && headRef.current && video.current) {
        const f = featuresOf(tf, net, video.current, headRef.current.features);
        setLive(Array.from(tf.tidy(() => (headRef.current!.head.predict(tf.tensor2d(f, [1, f.length])) as TF.Tensor).dataSync())));
        await new Promise((r) => setTimeout(r, 250));
      }
    })();
    return () => { stop = true; };
  }, [result, camera]);

  const ready = counts.every((c) => c >= 2);
  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_280px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Select label={t('features')} value={cfg.features} options={['mobilenet', 'pixels'] as const} format={(v) => t(`featureKinds.${v}`)} onChange={(v) => set('features', v)} locked={isLocked('features')} disabled={busy} />
          <p className="text-xs leading-relaxed text-muted">{t(`featureHints.${cfg.features}`)}</p>
          <Slider label={t('epochs')} value={cfg.epochs} min={5} max={100} step={5} onChange={(v) => set('epochs', v)} locked={isLocked('epochs')} disabled={busy} />
          <Select label={t('learningRate')} value={cfg.learningRate} options={[0.001, 0.003, 0.01, 0.03] as const} onChange={(v) => set('learningRate', v)} locked={isLocked('learningRate')} disabled={busy} />
          <button type="button" className={btn} disabled={!ready || busy} onClick={trainNow}>{busy ? t('status.training') : t('train')}</button>
          {!ready && <p className="text-xs text-muted">{t('needShots')}</p>}
          {netStatus === 'loading' && <p className="text-xs text-muted">{t('loadingMobilenet')}</p>}
          {netStatus === 'error' && <p className="text-xs text-test">{t('status.error')}</p>}
        </div>
      </Card>
      <Card title={t('camera')}>
        <div className="flex flex-col gap-3">
          <div className="relative mx-auto aspect-[4/3] w-full max-w-[360px] overflow-hidden rounded-lg border border-line bg-canvas">
            <video ref={video} muted playsInline className="size-full -scale-x-100 object-cover" />
            {camera !== 'on' && (
              <div className="absolute inset-0 grid place-items-center p-4 text-center">
                <div className="flex flex-col items-center gap-2">
                  <p className="text-xs text-muted">{camera === 'denied' ? t('cameraDenied') : t('cameraPrivacy')}</p>
                  {camera !== 'denied' && <button type="button" className={btn} onClick={startCamera} disabled={camera === 'starting'}>{t('startCamera')}</button>}
                </div>
              </div>
            )}
          </div>
          <div className="grid grid-cols-3 gap-2">
            {names.map((name, c) => (
              <div key={c} className="flex flex-col gap-1.5 rounded-lg border border-line p-2">
                <input value={name} onChange={(e) => setNames((n) => n.map((x, i) => (i === c ? e.target.value : x)))} aria-label={t('className', { n: c + 1 })}
                  className="rounded border border-line bg-canvas px-2 py-1 text-xs outline-none focus:border-accent" />
                <button type="button" className={ghostBtn} disabled={camera !== 'on' || busy} onClick={() => capture(c)}>{t('capture')}</button>
                <label className={`${ghostBtn} cursor-pointer text-center`}>{t('upload')}<input type="file" accept="image/*" multiple className="hidden" onChange={(e) => upload(c, e.target.files)} /></label>
                <span className="text-center font-mono text-xs text-muted">{t('shotCount', { n: counts[c]! })}</span>
                {live && <span className="h-1.5 rounded bg-line"><span className="block h-1.5 rounded bg-accent" style={{ width: `${(live[c] ?? 0) * 100}%` }} /></span>}
              </div>
            ))}
          </div>
          {shots.length > 0 && (
            <div className="flex flex-wrap gap-1">
              {shots.slice(-24).map((s, i) => <img key={i} src={s.canvas.toDataURL()} alt="" className={`size-8 rounded border-2 object-cover ${['border-accent', 'border-train', 'border-star'][s.cls]}`} />)}
            </div>
          )}
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-2">
          <MetricTile label={t('testAccuracy')} value={result ? `${(result.accuracy * 100).toFixed(0)}%` : '–'} help={help('metrics', 'testAcc')} />
          <MetricTile label={t('imagesPerClass')} value={String(Math.max(...counts))} help={help('metrics', 'images_per_class')} />
          {result && <p className="text-xs text-muted">{t('heldOut', { n: result.testSize })}</p>}
          {live && <p className="rounded-lg bg-accent/10 px-3 py-1.5 text-sm font-medium text-accent">{t('livePrediction', { name: names[live.indexOf(Math.max(...live))]! })}</p>}
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 6.7

const classColor = ['var(--color-accent)', 'var(--color-star)'];

export function DetectPlayground(props: Base<DetectConfig, DetectMetrics>) {
  const t = useTranslations('Vision');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runDetect(cfg, props.seed), [cfg, props.seed]);
  const { onFinish } = props;
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);
  const [view, setView] = useState<'raw' | 'threshold' | 'nms'>('nms');
  const [showTruth, setShowTruth] = useState(false);
  const boxes = view === 'raw' ? run.scene.raw : view === 'threshold' ? run.passed : run.kept;
  const { width: W, height: H } = run.scene;

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Slider label={t('scoreThreshold')} value={cfg.scoreThreshold} min={0} max={0.95} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => set('scoreThreshold', v)} locked={isLocked('scoreThreshold')} />
          <Slider label={t('nmsIou')} value={cfg.nmsIou} min={0.05} max={1} step={0.05} format={(v) => (v >= 1 ? t('off') : v.toFixed(2))} onChange={(v) => set('nmsIou', v)} locked={isLocked('nmsIou')} />
          <p className="text-xs leading-relaxed text-muted">{t('nmsHint')}</p>
          <Select label={t('showStage')} value={view} options={['raw', 'threshold', 'nms'] as const} format={(v) => t(`stages.${v}`, { n: v === 'raw' ? run.scene.raw.length : v === 'threshold' ? run.passed.length : run.kept.length })} onChange={setView} />
          <Switch checked={showTruth} onChange={setShowTruth} label={t('showTruth')} />
        </div>
      </Card>
      <Card title={t('scene')}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-lg border border-line bg-canvas" role="img" aria-label={t('scene')}>
          <rect x={0} y={104} width={W} height={16} className="fill-line" />
          {run.scene.truths.map((b, i) => b.cls === 0
            ? <g key={i} className="fill-muted/40"><circle cx={b.x + b.w / 2} cy={b.y + b.w * 0.35} r={b.w * 0.3} /><rect x={b.x + b.w * 0.2} y={b.y + b.w * 0.65} width={b.w * 0.6} height={b.h - b.w * 0.65} rx={2} /></g>
            : <g key={i} className="fill-muted/40"><rect x={b.x} y={b.y + b.h * 0.35} width={b.w} height={b.h * 0.45} rx={3} /><rect x={b.x + b.w * 0.2} y={b.y} width={b.w * 0.55} height={b.h * 0.45} rx={3} /><circle cx={b.x + b.w * 0.22} cy={b.y + b.h * 0.85} r={b.h * 0.15} /><circle cx={b.x + b.w * 0.78} cy={b.y + b.h * 0.85} r={b.h * 0.15} /></g>)}
          <rect x={92} y={20} width={4} height={84} className="fill-muted/40" />
          {showTruth && run.scene.truths.map((b, i) => <rect key={`t${i}`} x={b.x} y={b.y} width={b.w} height={b.h} fill="none" strokeDasharray="2 2" strokeWidth={0.8}
            className={run.matched.has(i) || view !== 'nms' ? 'stroke-train' : 'stroke-test'} />)}
          {boxes.map((b, i) => (
            <g key={i} opacity={0.35 + 0.65 * b.score}>
              <rect x={b.x} y={b.y} width={b.w} height={b.h} fill="none" stroke={classColor[b.cls]} strokeWidth={0.8} />
              {view === 'nms' && <text x={b.x + 1} y={b.y - 1} fontSize={4.5} fill={classColor[b.cls]}>{(b.score * 100).toFixed(0)}</text>}
            </g>
          ))}
        </svg>
        <div className="mt-2 flex gap-4 text-xs text-muted">
          <span style={{ color: classColor[0] }}>■ {t('person')}</span><span style={{ color: classColor[1] }}>■ {t('car')}</span>
          {showTruth && <span>{t('truthLegend')}</span>}
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="grid grid-cols-1 gap-2">
          <MetricTile label={t('detections')} value={`${run.kept.length} / ${run.scene.truths.length}`} />
          <MetricTile label={t('precision')} value={fmtMetric(run.metrics.precision)} help={help('metrics', 'precision')} />
          <MetricTile label={t('recall')} value={fmtMetric(run.metrics.recall)} help={help('metrics', 'recall')} />
          <MetricTile label="F1" value={fmtMetric(run.metrics.f1)} help={help('metrics', 'f1')} />
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 6.8

const ATTACKED = 100;

export function AdversarialPlayground(props: Base<AdversarialConfig, AdversarialMetrics>) {
  const t = useTranslations('Vision');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [target, setTarget] = useState<{ tf: typeof TF; model: TF.LayersModel; x: Float32Array; y: Uint8Array } | null>(null);
  const [status, setStatus] = useState<Status>('idle');
  const [progress, setProgress] = useState(0);
  const [focus, setFocus] = useState(0);
  useEffect(() => () => { target?.model.dispose(); }, [target]);

  const prepare = async () => {
    setStatus('loading');
    try {
      const tf = await loadTf();
      setStatus('training');
      const r = await attackTarget(tf, setProgress);
      // Attack only images the model gets right, so every flip is caused by the perturbation.
      const { pred } = predictAll(tf, r.model, r.test);
      const idx = Array.from({ length: r.test.n }, (_, i) => i).filter((i) => pred[i] === r.test.y[i]).slice(0, ATTACKED);
      const x = new Float32Array(idx.length * 784);
      idx.forEach((k, j) => x.set(r.test.x.subarray(k * 784, (k + 1) * 784), j * 784));
      setTarget({ tf, model: r.model, x, y: Uint8Array.from(idx.map((k) => r.test.y[k]!)) });
      setProgress(1);
      setStatus('done');
    } catch (e) { console.error(e); setStatus('error'); }
  };

  const attack = useMemo(() => (target ? perturb(target.tf, target.model, target.x, target.y, target.y.length, cfg.attack, cfg.epsilon, props.seed) : null), [target, cfg, props.seed]);
  const fooled = attack && target ? attack.pred.reduce((s, p, i) => s + (p !== target.y[i] ? 1 : 0), 0) / target.y.length : undefined;
  const { onFinish } = props;
  useEffect(() => { if (fooled !== undefined) onFinish?.({ fooled_ratio: fooled, epsilon: cfg.epsilon }); }, [fooled, cfg.epsilon, onFinish]);
  const img = (data: Float32Array, i: number): Gray => ({ w: 28, h: 28, data: data.subarray(i * 784, (i + 1) * 784) });
  const noise = useMemo(() => (attack && target ? { w: 28, h: 28, data: Float32Array.from(img(attack.adv, focus).data, (v, k) => v - target.x[focus * 784 + k]!) } : null), [attack, target, focus]);

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Select label={t('attack')} value={cfg.attack} options={['random', 'fgsm'] as const} format={(v) => t(`attacks.${v}`)} onChange={(v) => set('attack', v)} locked={isLocked('attack')} />
          <Slider label="ε" value={cfg.epsilon} min={0} max={0.5} step={0.01} format={(v) => v.toFixed(2)} onChange={(v) => set('epsilon', v)} locked={isLocked('epsilon')} />
          <p className="text-xs leading-relaxed text-muted">{t(`attackHints.${cfg.attack}`)}</p>
          {!target && <button type="button" className={btn} onClick={prepare} disabled={status === 'loading' || status === 'training'}>{t('prepareTarget')}</button>}
          {!target && <span className="text-xs text-muted">{t(`status.${status}`)}</span>}
          {status === 'training' && <div className="h-1.5 overflow-hidden rounded-full bg-line"><div className="h-full bg-accent" style={{ width: `${Math.round(progress * 100)}%` }} /></div>}
        </div>
      </Card>
      <Card title={t('attackView')}>
        {!target || !attack ? <p className="rounded-lg border border-dashed border-line px-3 py-10 text-center text-sm text-muted">{t('prepareFirst')}</p> : (
          <div className="flex flex-col gap-4">
            <div className="flex flex-wrap items-end gap-3">
              <figure className="flex flex-col items-center gap-1"><GrayCanvas img={img(target.x, focus)} size={120} range={[0, 1]} label={t('original')} /><figcaption className="text-xs text-muted">{t('original')}: {target.y[focus]}</figcaption></figure>
              <span className="pb-12 text-lg text-muted">+</span>
              {noise && <figure className="flex flex-col items-center gap-1"><GrayCanvas img={noise} size={120} diverging range={[-0.5, 0.5]} label={t('perturbation')} /><figcaption className="text-xs text-muted">{t('perturbation')}</figcaption></figure>}
              <span className="pb-12 text-lg text-muted">=</span>
              <figure className="flex flex-col items-center gap-1"><GrayCanvas img={img(attack.adv, focus)} size={120} range={[0, 1]} label={t('adversarial')} />
                <figcaption className={`text-xs font-medium ${attack.pred[focus] !== target.y[focus] ? 'text-test' : 'text-train'}`}>{t('modelSays', { d: attack.pred[focus]! })}</figcaption></figure>
            </div>
            <div className="grid grid-cols-[repeat(auto-fill,minmax(34px,1fr))] gap-1">
              {Array.from({ length: target.y.length }, (_, i) => (
                <button key={i} type="button" onClick={() => setFocus(i)} aria-label={t('openImage', { i })} className={`rounded p-0.5 ring-2 ${focus === i ? 'ring-accent' : attack.pred[i] !== target.y[i] ? 'ring-test' : 'ring-transparent'}`}>
                  <GrayCanvas img={img(attack.adv, i)} size={30} range={[0, 1]} label={t('openImage', { i })} />
                </button>
              ))}
            </div>
          </div>
        )}
      </Card>
      <Card title={t('results')}>
        <div className="grid grid-cols-1 gap-2">
          <MetricTile label={t('fooledRatio')} value={fooled === undefined ? '–' : `${Math.round(fooled * 100)}%`} help={help('metrics', 'fooled_ratio')} />
          <MetricTile label="ε" value={cfg.epsilon.toFixed(2)} help={help('metrics', 'epsilon')} />
          <p className="text-xs text-muted">{t('attackedNote', { n: ATTACKED })}</p>
        </div>
      </Card>
    </div>
  );
}
