'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useRef, useState } from 'react';
import { type MotionConfig, type MotionMetrics, runMotion, SOURCE_FPS } from '@/engine/video';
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

const ghostBtn = 'rounded-lg border border-line bg-surface px-3 py-1.5 text-xs font-medium text-ink transition hover:bg-canvas disabled:opacity-40';

/** Grayscale frame (0..255), or a binary mask in accent colour with the true mask outlined. */
function Frame({ w, h, data, mask, truth, label }: { w: number; h: number; data?: Float32Array; mask?: Uint8Array; truth?: Uint8Array; label: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      let rgb: [number, number, number];
      if (mask) {
        const m = mask[i], tr = truth?.[i];
        rgb = m && tr ? [40, 170, 90] : m ? [230, 80, 60] : tr ? [150, 200, 160] : [245, 245, 245];
      } else {
        const v = Math.max(0, Math.min(255, data![i]!));
        rgb = [v, v, v];
      }
      img.data.set([...rgb, 255], i * 4);
    }
    ctx.putImageData(img, 0, 0);
  }, [w, h, data, mask, truth]);
  return (
    <figure className="flex flex-col gap-1">
      <canvas ref={ref} width={w} height={h} role="img" aria-label={label} className="w-full rounded border border-line [image-rendering:pixelated]" />
      <figcaption className="text-xs text-muted">{label}</figcaption>
    </figure>
  );
}

// ---------------------------------------------------------------- 8.1

export function MotionPlayground(props: Base<MotionConfig, MotionMetrics>) {
  const t = useTranslations('Video');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runMotion(cfg, props.seed), [cfg, props.seed]);
  const { onFinish } = props;
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);
  const [k, setK] = useState(0);
  const [playing, setPlaying] = useState(false);
  const frame = Math.min(k, run.masks.length - 1);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setK((v) => (v + 1) % run.masks.length), 1000 / cfg.fps);
    return () => clearInterval(id);
  }, [playing, run.masks.length, cfg.fps]);
  const src = run.idx[frame]!;
  const { w, h } = run.clip;
  const diffScaled = useMemo(() => Float32Array.from(run.diffs[frame]!, (v) => Math.min(255, v * 2)), [run, frame]);

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_240px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Select label={t('fps')} value={cfg.fps} options={[5, 10, 15, 30] as const} format={(v) => t('fpsValue', { fps: v })} onChange={(v) => set('fps', v)} locked={isLocked('fps')} help={help('fields', 'fps')} />
          <Select label={t('method')} value={cfg.method} options={['diff', 'background'] as const} format={(v) => t(`methods.${v}`)} onChange={(v) => set('method', v)} locked={isLocked('method')} help={help('fields', 'motionMethod')} />
          <Slider label={t('threshold')} value={cfg.threshold} min={0} max={150} step={5} onChange={(v) => set('threshold', v)} locked={isLocked('threshold')} help={help('fields', 'motionThreshold')} />
          <Switch checked={cfg.blur} onChange={(v) => set('blur', v)} label={t('blur')} />
          <p className="text-xs leading-relaxed text-muted">{t(`hints.${cfg.method}`)}</p>
        </div>
      </Card>
      <Card title={t('frames')}>
        <div className="flex flex-col gap-3">
          <div className="grid grid-cols-3 gap-3">
            <Frame w={w} h={h} data={run.clip.frames[src]} label={t('frameAt', { n: src + 1, time: (src / SOURCE_FPS).toFixed(2) })} />
            <Frame w={w} h={h} data={diffScaled} label={t(cfg.method === 'diff' ? 'diffLabel' : 'bgLabel')} />
            <Frame w={w} h={h} mask={run.masks[frame]} truth={run.clip.masks[src]} label={t('maskLabel', { iou: fmtMetric(run.ious[frame]) })} />
          </div>
          <div className="flex items-center gap-3">
            <button type="button" className={ghostBtn} onClick={() => setPlaying((p) => !p)}>{playing ? t('pause') : t('play')}</button>
            <input type="range" min={0} max={run.masks.length - 1} value={frame} onChange={(e) => { setPlaying(false); setK(Number(e.target.value)); }} className="flex-1" aria-label={t('scrub')} />
          </div>
          <p className="text-xs text-muted">{t('maskLegend')}</p>
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="grid grid-cols-1 gap-2">
          <MetricTile label={t('meanIou')} value={fmtMetric(run.metrics.motion_iou)} help={help('metrics', 'motion_iou')} />
          <MetricTile label={t('framesUsed')} value={String(run.masks.length)} />
          <MetricTile label={t('stepPx')} value={`${(1.2 * (SOURCE_FPS / cfg.fps)).toFixed(1)} px`} />
        </div>
      </Card>
    </div>
  );
}
