'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useState } from 'react';
import { moments } from '@/core/foundations/sampling';
import { runSampling, type SamplingConfig, type SamplingMetrics } from '@/engine/foundations';
import { Card } from '../../ui/Card';
import { Select } from '../../ui/Controls';
import { fmtMetric, MetricTile } from '../../ui/MetricTile';
import { useHelp } from '../../ui/useHelp';

type Props = { initialConfig: SamplingConfig; seed: number; locked?: (keyof SamplingConfig)[]; onFinish?: (m: SamplingMetrics) => void; onConfigChange?: (cfg: SamplingConfig) => void };

const W = 420, H = 180, BINS = 30;

function Histogram({ values, curve, label }: { values: number[]; curve?: { mean: number; sd: number }; label: string }) {
  let lo = Math.min(...values), hi = Math.max(...values);
  if (hi - lo < 1e-9) { lo -= 0.5; hi += 0.5; }
  const w = (hi - lo) / BINS;
  const counts = new Array<number>(BINS).fill(0);
  for (const v of values) counts[Math.min(BINS - 1, Math.floor((v - lo) / w))]!++;
  const density = counts.map((c) => c / (values.length * w));
  const pdf = (x: number) => curve ? Math.exp(-(((x - curve.mean) / curve.sd) ** 2) / 2) / (curve.sd * Math.sqrt(2 * Math.PI)) : 0;
  const top = Math.max(...density, curve ? pdf(curve.mean) : 0) * 1.1;
  const sx = (x: number) => ((x - lo) / (hi - lo)) * W;
  const sy = (d: number) => H - (d / top) * (H - 8);
  const path = curve && Array.from({ length: 121 }, (_, i) => {
    const x = lo + (i / 120) * (hi - lo);
    return `${i ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(pdf(x)).toFixed(1)}`;
  }).join('');
  return (
    <figure>
      <svg viewBox={`0 0 ${W} ${H + 16}`} className="w-full" role="img" aria-label={label}>
        {density.map((d, i) => <rect key={i} x={sx(lo + i * w) + 0.5} y={sy(d)} width={Math.max(0, sx(lo + w) - sx(lo) - 1)} height={H - sy(d)} className="fill-accent/60" />)}
        {path && <path d={path} fill="none" className="stroke-test" strokeWidth={2} />}
        <line x1={0} x2={W} y1={H} y2={H} className="stroke-line" />
        <text x={0} y={H + 13} className="fill-muted text-[10px]">{fmtMetric(lo)}</text>
        <text x={W} y={H + 13} textAnchor="end" className="fill-muted text-[10px]">{fmtMetric(hi)}</text>
      </svg>
      <figcaption className="mt-1 text-center text-xs text-muted">{label}</figcaption>
    </figure>
  );
}

/** Central limit theorem: draws from a skewed distribution, then the distribution of their sample means. */
export function SamplingPlayground({ initialConfig, seed, locked = [], onFinish, onConfigChange }: Props) {
  const t = useTranslations('Sampling');
  const { help } = useHelp();
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const run = useMemo(() => runSampling(cfg, seed), [cfg, seed]);
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);
  const m = moments[cfg.distribution];
  const set = <K extends keyof SamplingConfig>(k: K, v: SamplingConfig[K]) => setCfg((c) => ({ ...c, [k]: v }));

  return (
    <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)_300px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Select label={t('distribution')} help={help('fields', 'distribution')} value={cfg.distribution} options={['uniform', 'exponential', 'dice', 'coin'] as const} format={(v) => t(`dist.${v}`)} onChange={(v) => set('distribution', v)} locked={locked.includes('distribution')} />
          <Select label={t('sampleSize')} help={help('fields', 'sampleSize')} value={cfg.sampleSize} options={[1, 2, 5, 10, 20, 30, 50, 100, 200]} onChange={(v) => set('sampleSize', v)} locked={locked.includes('sampleSize')} />
          <Select label={t('repeats')} help={help('fields', 'repeats')} value={cfg.repeats} options={[100, 1000, 5000]} onChange={(v) => set('repeats', v)} locked={locked.includes('repeats')} />
          <p className="text-xs leading-relaxed text-muted">{t('hint')}</p>
        </div>
      </Card>
      <Card title={t('plot')}>
        <div className="flex flex-col gap-4">
          <Histogram values={run.raw} label={t('rawLabel')} />
          <Histogram values={run.means} curve={{ mean: m.mean, sd: m.sd / Math.sqrt(cfg.sampleSize) }} label={t('meansLabel', { n: cfg.sampleSize })} />
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="grid grid-cols-2 gap-2">
          <MetricTile label={t('mean')} value={fmtMetric(run.stats.mean)} />
          <MetricTile label={t('expected')} value={fmtMetric(m.mean)} />
          <MetricTile label={t('skew')} value={fmtMetric(run.metrics.abs_skew)} help={help('metrics', 'abs_skew')} />
          <MetricTile label={t('stdError')} value={fmtMetric(run.metrics.std_error)} help={help('metrics', 'std_error')} />
        </div>
        <p className="mt-3 text-xs leading-relaxed text-muted">{t('formula', { sd: fmtMetric(m.sd), n: cfg.sampleSize, se: fmtMetric(m.sd / Math.sqrt(cfg.sampleSize)) })}</p>
      </Card>
    </div>
  );
}
