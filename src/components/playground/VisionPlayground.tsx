'use client';
import type * as TF from '@tensorflow/tfjs';
import { useTranslations } from 'next-intl';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Gray } from '@/core/images';
import { type EpochLog, firstFilters, loadDataset, loadTf, predictAll, saliency, type Split, train } from '@/engine/cnn';
import {
  type CnnConfig, type CnnMetrics, cnnShape, type ConvolveConfig, type ConvolveMetrics, type PixelsConfig, type PixelsMetrics, runConvolve, runPixels,
} from '@/engine/vision';
import { Card } from '../ui/Card';
import { Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { Switch } from '../ui/Switch';
import { useHelp } from '../ui/useHelp';

type Base<C, M> = { initialConfig: C; seed: number; locked?: (keyof C)[]; onFinish?: (m: M) => void; onConfigChange?: (cfg: C) => void };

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

type Trained = { tf: typeof TF; model: TF.LayersModel; test: Split; pred: Int32Array; probs: Float32Array };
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
      const model = await train(tf, cfg, seed, data, (log, p) => { setLogs((l) => [...l, log]); setProgress(p); }, setProgress, () => stop.current);
      modelRef.current = model;
      const { pred, probs } = predictAll(tf, model, data.test);
      const result = { tf, model, test: data.test, pred, probs };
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
    if (r) props.onFinish?.({ test_accuracy: accuracyOf(r), params, mistakes_found: 0 });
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
