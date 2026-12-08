'use client';
import { useTranslations } from 'next-intl';
import { type ReactNode, useEffect, useMemo, useState } from 'react';
import { type DecomposeConfig, type DecomposeMetrics, type ForecastConfig, type ForecastMetrics, runDecompose, runForecast } from '@/engine/timeseries';
import { Card } from '../ui/Card';
import { Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { useHelp } from '../ui/useHelp';

type Base<C, M> = { initialConfig: C; seed: number; locked?: (keyof C)[]; onFinish?: (m: M) => void; onConfigChange?: (cfg: C) => void };

function usePlayground<C extends object, M>({ initialConfig, onConfigChange, locked = [] }: Base<C, M>) {
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const set = <K extends keyof C>(k: K, v: C[K]) => setCfg((c) => ({ ...c, [k]: v }));
  return { cfg, set, isLocked: (k: keyof C) => locked.includes(k) };
}

type Line = { values: (number | null)[]; className: string; dashed?: boolean; start?: number };

/** Line chart over a shared x range; `band` draws a shaded interval, `split` a vertical line where the test part starts. */
function LineChart({ lines, length, label, height = 220, band, split, zeroLine }: {
  lines: Line[]; length: number; label: string; height?: number; band?: { lo: number[]; hi: number[]; start: number }; split?: number; zeroLine?: boolean;
}) {
  const W = 640, P = 8;
  const all = lines.flatMap((l) => l.values.filter((v): v is number => v !== null)).concat(band ? [...band.lo, ...band.hi] : []);
  const lo = Math.min(...all), hi = Math.max(...all);
  const x = (i: number) => P + (i / Math.max(1, length - 1)) * (W - 2 * P);
  const y = (v: number) => height - P - ((v - lo) / (hi - lo || 1)) * (height - 2 * P);
  const path = (l: Line) => {
    let d = '', pen = false;
    l.values.forEach((v, i) => {
      if (v === null) { pen = false; return; }
      d += `${pen ? 'L' : 'M'}${x(i + (l.start ?? 0)).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  };
  return (
    <svg viewBox={`0 0 ${W} ${height}`} className="w-full rounded-lg border border-line bg-canvas" role="img" aria-label={label}>
      {zeroLine && lo < 0 && hi > 0 && <line x1={P} x2={W - P} y1={y(0)} y2={y(0)} className="stroke-line" />}
      {band && (
        <path className="fill-accent/15"
          d={`${band.hi.map((v, i) => `${i ? 'L' : 'M'}${x(band.start + i)},${y(v)}`).join('')}${band.lo.map((v, i) => `L${x(band.start + band.lo.length - 1 - i)},${y(band.lo[band.lo.length - 1 - i]!)}`).join('')}Z`} />
      )}
      {split !== undefined && <line x1={x(split)} x2={x(split)} y1={P} y2={height - P} className="stroke-muted" strokeDasharray="4 3" />}
      {lines.map((l, i) => <path key={i} d={path(l)} fill="none" className={l.className} strokeWidth={1.6} strokeDasharray={l.dashed ? '5 3' : undefined} />)}
    </svg>
  );
}

function Layout({ controls, view, results, titles }: { controls: ReactNode; view: ReactNode; results: ReactNode; titles: [string, string, string] }) {
  return (
    <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)_280px]">
      <Card title={titles[0]}><div className="flex flex-col gap-4">{controls}</div></Card>
      <Card title={titles[1]}><div className="flex flex-col gap-3">{view}</div></Card>
      <Card title={titles[2]}><div className="flex flex-col gap-3">{results}</div></Card>
    </div>
  );
}

// ---------------------------------------------------------------- 5.1

export function DecomposePlayground(props: Base<DecomposeConfig, DecomposeMetrics>) {
  const t = useTranslations('TimeSeries');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runDecompose(cfg, props.seed), [cfg, props.seed]);
  const { onFinish } = props;
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);
  const n = run.series.y.length;
  return (
    <Layout titles={[t('controls'), t('decomposition'), t('results')]}
      controls={<>
        <Slider label={t('period')} value={cfg.period} min={2} max={30} step={1} format={(v) => t('days', { n: v })} onChange={(v) => set('period', v)} locked={isLocked('period')} />
        <Slider label={t('trendWidth')} value={cfg.trendWidth} min={2} max={60} step={1} format={(v) => t('days', { n: v })} onChange={(v) => set('trendWidth', v)} locked={isLocked('trendWidth')} />
        <p className="text-xs leading-relaxed text-muted">{t('hints.decompose')}</p>
      </>}
      view={<>
        {([
          ['observed', [{ values: run.series.y, className: 'stroke-ink/70' }, { values: run.parts.trend, className: 'stroke-accent' }]],
          ['trend', [{ values: run.parts.trend, className: 'stroke-accent' }, { values: run.series.trend, className: 'stroke-muted', dashed: true }]],
          ['season', [{ values: run.parts.season.slice(0, 56), className: 'stroke-train' }, { values: run.series.season.slice(0, 56), className: 'stroke-muted', dashed: true }]],
          ['resid', [{ values: run.parts.resid, className: 'stroke-test/70' }]],
        ] as const).map(([key, lines]) => (
          <div key={key} className="flex flex-col gap-1">
            <span className="text-[11px] font-medium tracking-wide text-muted uppercase">{t(`parts.${key}`)}</span>
            <LineChart lines={[...lines]} length={key === 'season' ? 56 : n} label={t(`parts.${key}`)} height={key === 'observed' ? 150 : 90} zeroLine={key !== 'observed' && key !== 'trend'} />
          </div>
        ))}
        <p className="text-xs text-muted">{t('truthHint')}</p>
      </>}
      results={<div className="grid grid-cols-2 gap-2">
        <MetricTile label={t('seasonError')} value={fmtMetric(run.metrics.season_error)} help={help('metrics', 'season_error')} />
        <MetricTile label={t('residStd')} value={fmtMetric(run.metrics.resid_std)} help={help('metrics', 'resid_std')} />
      </div>}
    />
  );
}

// ---------------------------------------------------------------- 5.2–5.5

export function ForecastPlayground(props: Base<ForecastConfig, ForecastMetrics> & { models: ForecastConfig['model'][] }) {
  const t = useTranslations('TimeSeries');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runForecast(cfg, props.seed), [cfg, props.seed]);
  const { onFinish } = props;
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);
  const m = run.metrics;
  const shuffled = cfg.model === 'mlp' && cfg.split === 'shuffle';
  // Show the last 90 training days and the test period.
  const from = Math.max(0, run.cut - 90);
  const len = run.y.length - from;
  const neural = cfg.model === 'mlp' || cfg.model === 'rnn';

  return (
    <Layout titles={[t('controls'), t('forecast'), t('results')]}
      controls={<>
        <Select label={t('model')} value={cfg.model} options={props.models} format={(v) => t(`models.${v}`)} onChange={(v) => set('model', v)} locked={isLocked('model') || props.models.length < 2} />
        {cfg.model === 'movingAverage' && <Slider label={t('window')} value={cfg.window} min={1} max={60} step={1} format={(v) => t('days', { n: v })} onChange={(v) => set('window', v)} locked={isLocked('window')} />}
        {(cfg.model === 'expSmoothing' || cfg.model === 'holtWinters') && <Slider label="α (alpha)" value={cfg.alpha} min={0.01} max={1} step={0.01} format={(v) => v.toFixed(2)} onChange={(v) => set('alpha', v)} locked={isLocked('alpha')} />}
        {cfg.model === 'holtWinters' && <>
          <Slider label="β (beta)" value={cfg.beta} min={0} max={0.5} step={0.01} format={(v) => v.toFixed(2)} onChange={(v) => set('beta', v)} locked={isLocked('beta')} />
          <Slider label="γ (gamma)" value={cfg.gamma} min={0} max={1} step={0.01} format={(v) => v.toFixed(2)} onChange={(v) => set('gamma', v)} locked={isLocked('gamma')} />
        </>}
        {cfg.model === 'mlp' && <>
          <Slider label={t('lags')} value={cfg.lags} min={1} max={30} step={1} format={(v) => t('days', { n: v })} onChange={(v) => set('lags', v)} locked={isLocked('lags')} />
          <Select label={t('split')} value={cfg.split} options={['time', 'shuffle'] as const} format={(v) => t(`splits.${v}`)} onChange={(v) => set('split', v)} locked={isLocked('split')} />
        </>}
        {neural && <>
          <Slider label={t('hidden')} value={cfg.hidden} min={1} max={32} step={1} onChange={(v) => set('hidden', v)} locked={isLocked('hidden')} />
          <Slider label={t('epochs')} value={cfg.epochs} min={5} max={100} step={5} onChange={(v) => set('epochs', v)} locked={isLocked('epochs')} />
          <Select label={t('learningRate')} value={cfg.learningRate} options={[0.001, 0.003, 0.01, 0.02, 0.05, 0.1]} onChange={(v) => set('learningRate', v)} locked={isLocked('learningRate')} />
        </>}
        {!isLocked('interval') && <>
          <Select label={t('interval')} value={cfg.interval} options={['none', 'residual', 'quantile'] as const} format={(v) => t(`intervals.${v}`)} onChange={(v) => set('interval', v)} />
          {cfg.interval === 'residual' && <Slider label={t('k')} value={cfg.k} min={0} max={4} step={0.1} format={(v) => `± ${v.toFixed(1)} σ`} onChange={(v) => set('k', v)} locked={isLocked('k')} />}
          {cfg.interval === 'quantile' && <Slider label={t('level')} value={cfg.level} min={0.5} max={0.98} step={0.01} format={pctFmt} onChange={(v) => set('level', v)} locked={isLocked('level')} />}
        </>}
        <p className="text-xs leading-relaxed text-muted">{t(`hints.${cfg.model}`)}</p>
      </>}
      view={<>
        {shuffled ? (
          <LineChart length={cfg.horizon} label={t('forecast')}
            lines={[{ values: run.actual, className: 'stroke-ink/70' }, { values: run.forecast, className: 'stroke-accent' }]} />
        ) : (
          <LineChart length={len} split={run.cut - from} label={t('forecast')}
            band={run.lo && run.hi ? { lo: run.lo, hi: run.hi, start: run.cut - from } : undefined}
            lines={[{ values: run.y.slice(from), className: 'stroke-ink/70' }, { values: run.forecast, className: 'stroke-accent', start: run.cut - from }]} />
        )}
        <p className="text-xs text-muted">{shuffled ? t('shuffleHint') : t(`evaluations.${cfg.evaluation}`, { h: cfg.horizon })}</p>
      </>}
      results={<>
        <div className="grid grid-cols-2 gap-2">
          <MetricTile label="MAE" value={fmtMetric(m.mae)} help={help('metrics', 'mae')} />
          <MetricTile label="MASE" value={fmtMetric(m.mase)} tone={m.mase < 1 ? 'train' : 'test'} help={help('metrics', 'mase')} />
          {cfg.interval !== 'none' && <>
            <MetricTile label={t('coverage')} value={pctFmt(m.coverage)} help={help('metrics', 'coverage')} />
            <MetricTile label={t('width')} value={fmtMetric(m.width)} help={help('metrics', 'width')} />
          </>}
        </div>
        {m.leak > 0 && <p className="rounded-lg bg-test/10 px-3 py-2 text-sm text-test">{t('leakWarning')}</p>}
        <p className="text-xs leading-relaxed text-muted">{t('maseHint')}</p>
      </>}
    />
  );
}

const pctFmt = (v: number) => `${Math.round(v * 100)}%`;
