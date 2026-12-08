'use client';
import { useTranslations } from 'next-intl';
import { type ReactNode, useEffect, useMemo, useState } from 'react';
import type { Matrix } from '@/core/unsupervised';
import {
  type AnomalyConfig, type AnomalyMetrics, type ClusterConfig, type ClusterMetrics, elbow, type EmbedConfig, type EmbedMetrics,
  type PcaConfig, type PcaMetrics, runAnomaly, runCluster, runEmbed, runPca,
} from '@/engine/unsupervised';
import { Card } from '../ui/Card';
import { Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { useHelp } from '../ui/useHelp';

/** Categorical colours for cluster / class ids; -1 (noise) is grey. */
// Theme pos/neg are left out: they are both close to the accent blue.
const PALETTE = ['var(--color-accent)', 'var(--color-test)', 'var(--color-train)', 'var(--color-star)', '#a855f7', '#14b8a6', '#f97316', '#ec4899', '#64748b', '#84cc16'];
const colorOf = (c: number) => (c < 0 ? 'var(--color-subtle)' : PALETTE[c % PALETTE.length]!);
const pct = (v: number) => `${Math.round(v * 100)}%`;

type Base<C, M> = { initialConfig: C; seed: number; locked?: (keyof C)[]; onFinish?: (m: M) => void; onConfigChange?: (cfg: C) => void };

/** Config state shared by the playgrounds: reports config changes and live metrics like the classic playground. */
function usePlayground<C extends object, M>({ initialConfig, onConfigChange, locked = [] }: Base<C, M>) {
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const set = <K extends keyof C>(k: K, v: C[K]) => setCfg((c) => ({ ...c, [k]: v }));
  const isLocked = (k: keyof C) => locked.includes(k);
  return { cfg, set, isLocked };
}

/** Scatter plot of 2D points, auto-scaled, coloured by group; optional extra marks drawn on top. */
function Scatter({ points, groups, label, size = 340, marks, ring }: {
  points: Matrix; groups: number[]; label: string; size?: number; marks?: (x: (v: number) => number, y: (v: number) => number) => ReactNode; ring?: boolean[];
}) {
  const xs = points.map((p) => p[0]!), ys = points.map((p) => p[1]!);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const pad = 12;
  const span = Math.max(x1 - x0, y1 - y0) || 1;
  const x = (v: number) => pad + ((v - (x0 + x1) / 2) / span + 0.5) * (size - 2 * pad);
  const y = (v: number) => size - pad - ((v - (y0 + y1) / 2) / span + 0.5) * (size - 2 * pad);
  return (
    <svg viewBox={`0 0 ${size} ${size}`} className="w-full max-w-[420px] rounded-lg border border-line bg-canvas" role="img" aria-label={label}>
      {points.map((p, i) => (
        <circle key={i} cx={x(p[0]!)} cy={y(p[1]!)} r={3.2} fill={colorOf(groups[i]!)} opacity={0.85}
          stroke={ring?.[i] ? 'var(--color-ink)' : 'none'} strokeWidth={ring?.[i] ? 1.6 : 0} />
      ))}
      {marks?.(x, y)}
    </svg>
  );
}

/** Small bar or line chart with one value per index (elbow curve, scree plot). */
function MiniChart({ values, highlight, label, kind, format, cumulative }: { values: number[]; highlight?: number; label: string; kind: 'line' | 'bar'; format?: (i: number) => string; cumulative?: boolean }) {
  const W = 280, H = 130, P = 22;
  const max = Math.max(...values, cumulative ? 1 : 0) || 1;
  const bw = (W - P - 4) / values.length;
  const cx = (i: number) => P + bw * (i + 0.5);
  const cy = (v: number) => H - P - (v / max) * (H - P - 8);
  let acc = 0;
  const cum = values.map((v) => (acc += v));
  return (
    <figure className="flex flex-col gap-1">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={label}>
        <line x1={P} x2={W - 4} y1={H - P} y2={H - P} className="stroke-line" />
        {kind === 'bar'
          ? values.map((v, i) => <rect key={i} x={cx(i) - bw * 0.35} width={bw * 0.7} y={cy(v)} height={H - P - cy(v)} className={highlight !== undefined && i < highlight ? 'fill-accent' : 'fill-line'} />)
          : <path d={values.map((v, i) => `${i ? 'L' : 'M'}${cx(i)},${cy(v)}`).join('')} className="fill-none stroke-accent" strokeWidth={2} />}
        {kind === 'line' && values.map((v, i) => <circle key={i} cx={cx(i)} cy={cy(v)} r={i + 1 === highlight ? 5 : 3} className={i + 1 === highlight ? 'fill-accent' : 'fill-surface stroke-accent'} />)}
        {cumulative && <path d={cum.map((v, i) => `${i ? 'L' : 'M'}${cx(i)},${cy(v)}`).join('')} className="fill-none stroke-train" strokeWidth={1.5} strokeDasharray="4 3" />}
        {cumulative && <line x1={P} x2={W - 4} y1={cy(0.95)} y2={cy(0.95)} className="stroke-test" strokeDasharray="2 3" />}
        {values.map((_, i) => <text key={i} x={cx(i)} y={H - 8} textAnchor="middle" className="fill-muted text-[9px]">{format ? format(i) : i + 1}</text>)}
      </svg>
      <figcaption className="text-center text-xs text-muted">{label}</figcaption>
    </figure>
  );
}

function Layout({ controls, view, results, title }: { controls: ReactNode; view: ReactNode; results: ReactNode; title: { controls: string; view: string; results: string } }) {
  return (
    <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)_300px]">
      <Card title={title.controls}><div className="flex flex-col gap-4">{controls}</div></Card>
      <Card title={title.view}><div className="flex flex-col items-center gap-3">{view}</div></Card>
      <Card title={title.results}><div className="flex flex-col gap-4">{results}</div></Card>
    </div>
  );
}

// ---------------------------------------------------------------- 4.1, 4.2

export function ClusterPlayground(props: Base<ClusterConfig, ClusterMetrics> & { algorithms: ClusterConfig['algorithm'][] }) {
  const t = useTranslations('Unsupervised');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runCluster(cfg, props.seed), [cfg, props.seed]);
  const curve = useMemo(() => (cfg.algorithm === 'kmeans' ? elbow(cfg, props.seed) : null), [cfg, props.seed]);
  const [step, setStep] = useState<number | null>(null);
  useEffect(() => setStep(null), [run]);
  const { onFinish } = props;
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);

  const steps = run.steps;
  const shown = steps ? steps[Math.min(step ?? steps.length - 1, steps.length - 1)]! : null;
  const labels = shown ? shown.labels : run.labels;
  const titles = { controls: t('controls'), view: t('clusters'), results: t('results') };

  return (
    <Layout title={titles}
      controls={<>
        <Select label={t('algorithm')} value={cfg.algorithm} options={props.algorithms} format={(v) => t(`algorithms.${v}`)} onChange={(v) => set('algorithm', v)} locked={isLocked('algorithm') || props.algorithms.length < 2} />
        {cfg.algorithm === 'kmeans' ? <>
          <Slider label="k" value={cfg.k} min={1} max={10} step={1} onChange={(v) => set('k', v)} locked={isLocked('k')} />
          <Select label={t('init')} value={cfg.init} options={['random', 'kmeans++'] as const} format={(v) => t(`inits.${v}`)} onChange={(v) => set('init', v)} locked={isLocked('init')} />
        </> : <>
          <Slider label="eps" value={cfg.eps} min={0.05} max={1.5} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => set('eps', v)} locked={isLocked('eps')} />
          <Slider label="minPts" value={cfg.minPts} min={1} max={20} step={1} onChange={(v) => set('minPts', v)} locked={isLocked('minPts')} />
        </>}
        <p className="text-xs leading-relaxed text-muted">{t(`hints.${cfg.algorithm}`)}</p>
      </>}
      view={<>
        <Scatter points={run.X} groups={labels} label={t('clusters')}
          marks={shown ? (x, y) => shown.centroids.map((c, i) => (
            <g key={i}><circle cx={x(c[0]!)} cy={y(c[1]!)} r={8} fill={colorOf(i)} stroke="var(--color-surface)" strokeWidth={2.5} /><circle cx={x(c[0]!)} cy={y(c[1]!)} r={2} fill="var(--color-surface)" /></g>
          )) : undefined} />
        {steps && steps.length > 1 && (
          <div className="w-full max-w-[420px]">
            <Slider label={t('iteration', { n: (step ?? steps.length - 1) + 1, total: steps.length })} value={step ?? steps.length - 1} min={0} max={steps.length - 1} step={1} onChange={setStep} />
          </div>
        )}
        {cfg.algorithm === 'dbscan' && <p className="text-xs text-muted">{t('noiseHint')}</p>}
      </>}
      results={<>
        <div className="grid grid-cols-3 gap-2">
          <MetricTile label="ARI" value={fmtMetric(run.metrics.ari)} help={help('metrics', 'ari')} />
          <MetricTile label={t('nClusters')} value={String(run.metrics.n_clusters)} help={help('metrics', 'n_clusters')} />
          <MetricTile label={t('noise')} value={pct(run.metrics.noise_ratio)} help={help('metrics', 'noise_ratio')} />
        </div>
        {curve && <MiniChart kind="line" values={curve} highlight={cfg.k} label={t('elbow')} />}
        {shown && <p className="text-xs text-muted">{t('inertia', { v: shown.inertia.toFixed(1) })}</p>}
      </>}
    />
  );
}

// ---------------------------------------------------------------- 4.3

export function PcaPlayground(props: Base<PcaConfig, PcaMetrics>) {
  const t = useTranslations('Unsupervised');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runPca(cfg, props.seed), [cfg, props.seed]);
  const { onFinish } = props;
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);
  return (
    <Layout title={{ controls: t('controls'), view: t('projection'), results: t('results') }}
      controls={<>
        <Slider label={t('components')} value={cfg.components} min={1} max={cfg.dims} step={1} onChange={(v) => set('components', v)} locked={isLocked('components')} />
        <p className="text-xs leading-relaxed text-muted">{t('hints.pca', { dims: cfg.dims })}</p>
      </>}
      view={<>
        <Scatter points={run.projection} groups={run.y} label={t('projection')} />
        <p className="text-xs text-muted">{t('projectionHint')}</p>
      </>}
      results={<>
        <div className="grid grid-cols-2 gap-2">
          <MetricTile label={t('explained')} value={pct(run.metrics.explained_variance)} help={help('metrics', 'explained_variance')} />
          <MetricTile label={t('components')} value={String(run.metrics.components)} help={help('metrics', 'components')} />
        </div>
        <MiniChart kind="bar" values={run.ratios} highlight={cfg.components} label={t('scree')} format={(i) => `PC${i + 1}`} cumulative />
      </>}
    />
  );
}

// ---------------------------------------------------------------- 4.4

export function EmbedPlayground(props: Base<EmbedConfig, EmbedMetrics>) {
  const t = useTranslations('Unsupervised');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  // t-SNE takes a moment: compute after paint so the controls stay responsive.
  const [run, setRun] = useState<ReturnType<typeof runEmbed> | null>(null);
  useEffect(() => {
    setRun(null);
    const id = setTimeout(() => setRun(runEmbed(cfg, props.seed)), 30);
    return () => clearTimeout(id);
  }, [cfg, props.seed]);
  const { onFinish } = props;
  useEffect(() => { if (run) onFinish?.(run.metrics); }, [run, onFinish]);
  return (
    <Layout title={{ controls: t('controls'), view: t('map'), results: t('results') }}
      controls={<>
        <Select label={t('method')} value={cfg.method} options={['pca', 'tsne'] as const} format={(v) => t(`methods.${v}`)} onChange={(v) => set('method', v)} locked={isLocked('method')} />
        {cfg.method === 'tsne' && <Slider label={t('perplexity')} value={cfg.perplexity} min={2} max={50} step={1} onChange={(v) => set('perplexity', v)} locked={isLocked('perplexity')} />}
        <p className="text-xs leading-relaxed text-muted">{t(cfg.method === 'pca' ? 'hints.pcaMap' : 'hints.tsne', { dims: cfg.dims })}</p>
      </>}
      view={run ? <Scatter points={run.Y} groups={run.y} label={t('map')} /> : <div className="aspect-square w-full max-w-[420px] animate-pulse rounded-lg border border-line bg-canvas" />}
      results={<MetricTile label={t('neighbourAcc')} value={run ? pct(run.metrics.neighbour_accuracy) : undefined} help={help('metrics', 'neighbour_accuracy')} />}
    />
  );
}

// ---------------------------------------------------------------- 4.5

export function AnomalyPlayground(props: Base<AnomalyConfig, AnomalyMetrics>) {
  const t = useTranslations('Unsupervised');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runAnomaly(cfg, props.seed), [cfg, props.seed]);
  const { onFinish } = props;
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);
  // Points coloured by the model's decision; true anomalies get a dark ring.
  const groups = run.flagged.map((f) => (f ? 1 : 0));
  return (
    <Layout title={{ controls: t('controls'), view: t('anomalies'), results: t('results') }}
      controls={<>
        <Slider label={t('nTrees')} value={cfg.nTrees} min={1} max={200} step={1} onChange={(v) => set('nTrees', v)} locked={isLocked('nTrees')} />
        <Select label={t('sampleSize')} value={cfg.sampleSize} options={[8, 16, 32, 64, 128, 256]} onChange={(v) => set('sampleSize', v)} locked={isLocked('sampleSize')} />
        <Slider label={t('threshold')} value={cfg.threshold} min={0.3} max={0.9} step={0.01} format={(v) => v.toFixed(2)} onChange={(v) => set('threshold', v)} locked={isLocked('threshold')} />
        <p className="text-xs leading-relaxed text-muted">{t('hints.anomaly')}</p>
      </>}
      view={<>
        <Scatter points={run.X} groups={groups} ring={run.y.map((v) => v === 1)} label={t('anomalies')} />
        <p className="text-xs text-muted">{t('anomalyLegend')}</p>
      </>}
      results={<div className="grid grid-cols-3 gap-2">
        <MetricTile label={t('recall')} value={fmtMetric(run.metrics.recall)} help={help('metrics', 'recall')} />
        <MetricTile label={t('precision')} value={fmtMetric(run.metrics.precision)} help={help('metrics', 'precision')} />
        <MetricTile label="F1" value={fmtMetric(run.metrics.f1)} help={help('metrics', 'f1')} />
      </div>}
    />
  );
}
